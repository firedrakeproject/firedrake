from __future__ import annotations

import abc
from functools import cached_property
from typing import Any, Self

import numpy as np
from mpi4py import MPI
from petsc4py import PETSc

import pyop3.dtypes
import pyop3.obj
import pyop3.record
from pyop3 import utils
from pyop3.dtypes import IntType, get_mpi_dtype

from ._sf_cy import (  # noqa: F401
    create_petsc_section_sf,
    filter_petsc_sf,
    renumber_petsc_sf,
)


class BufferSizeMismatchException(Exception):
    pass


class AbstractStarForest(pyop3.obj.Object):

    # {{{ abstract methods

    @classmethod
    @abc.abstractmethod
    def merge(cls, sfs) -> Self:
        pass

    @abc.abstractmethod
    def __hash__(self) -> int:
        pass

    @abc.abstractmethod
    def __eq__(self, other: Any, /) -> bool:
        pass

    # @property
    # @abc.abstractmethod
    # def iroot(self) -> np.ndarray:
    #     pass

    @property
    @abc.abstractmethod
    def ileaf(self) -> np.ndarray:
        pass

    @property
    @abc.abstractmethod
    def num_owned(self):
        pass

    @property
    @abc.abstractmethod
    def num_ghost(self):
        pass

    @abc.abstractmethod
    def renumber(self, new_to_old: np.ndarray) -> Self:
        """Return a star forest with renumbered points."""
        pass

    @abc.abstractmethod
    def filter(self, indices: np.ndarray) -> Self:
        """Return a star forest that only contains points in ``indices``."""
        pass

    @abc.abstractmethod
    def broadcast_begin(self, *args):
        pass

    @abc.abstractmethod
    def broadcast_end(self, *args):
        pass

    # }}}

    def broadcast(self, *args):
        self.broadcast_begin(*args)
        self.broadcast_end(*args)


def _check_poison(func):
    def wrapper(self, *args):
        assert not self._poisoned
        return func(self, *args)
    return wrapper


@pyop3.record.record()
class StarForest(AbstractStarForest):
    """Convenience wrapper for a `petsc4py.SF`."""

    # {{{ instance attrs

    sf: PETSc.SF
    _comm: MPI.Comm

    _poisoned: bool = False
    """Debugging attribute, turn exchanges into errors."""
    # only for root values, bcasting is fine I think

    def __init__(self, sf: PETSc.SF, comm: MPI.Comm) -> None:
        object.__setattr__(self, "sf", sf)
        object.__setattr__(self, "_comm", comm)

    # }}}

    # {{{ pyop3.obj.Object interface impls

    @property
    def comm(self):
        return self._comm

    # }}}

    # {{{ factory methods

    @classmethod
    def from_graph(cls, size: IntType, ilocal, iremote, comm):
        size = utils.strict_int(size)
        ilocal = ilocal.astype(IntType, casting="safe")
        iremote = iremote.astype(IntType, casting="safe")

        sf = PETSc.SF().create(comm)
        sf.setGraph(size, ilocal, iremote)
        return cls(sf, comm)

    @classmethod
    def merge(cls, sfs) -> Self:
        assert all(isinstance(sf, cls) for sf in sfs)

        if len(sfs) == 1:
            return utils.just_one(sfs)

        size = sum(sf.size for sf in sfs)
        ilocal = np.concatenate([sf.ilocal for sf in sfs])
        iremote = np.concatenate([sf.iremote for sf in sfs])
        comm = utils.single_valued(sf.comm for sf in sfs)
        return cls.from_graph(size, ilocal, iremote, comm)

    # }}}

    # {{{ interface impls

    def __hash__(self) -> int:
        return hash((
            type(self),
            # self.nroots,  # this isn't a meaningful attr
            self.ilocal.data.tobytes(),
            self.iremote.data.tobytes(),
        ))

    def __eq__(self, /, other: Any) -> bool:
        return (
            type(other) is type(self)
            # and other.nroots == self.nroots  # this isn't a meaningful attr
            and (other.ilocal == self.ilocal).all()
            and (other.iremote == self.iremote).all()
        )

    @cached_property
    def iroot(self):
        """Return the indices of roots on the current process."""
        # mark leaves and reduce
        mask = np.full(self.size, False, dtype=bool)
        mask[self.ileaf] = True
        self.reduce(mask, MPI.REPLACE)

        # now clear the leaf indices, the remaining marked indices are roots
        mask[self.ileaf] = False
        return utils.just_one(np.nonzero(mask))

    @property
    def ileaf(self):
        return self.ilocal

    @cached_property
    def icore(self):
        """Return the indices of points that are not roots or leaves."""
        mask = np.full(self.size, True, dtype=bool)
        mask[self.iroot] = False
        mask[self.ileaf] = False
        return np.flatnonzero(mask)

    @property
    def num_owned(self):
        num_owned = self.size - self.nleaves
        assert num_owned >= 0
        return num_owned

    @property
    def nleaves(self):
        return len(self.ileaf)

    # }}}

    @property
    def size(self):
        return self.graph[0]

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.sf}, {self.size})"

    # better alias?
    @property
    def num_ghost(self):
        return self.nleaves

    @property
    def ilocal(self):
        return self.graph[1]

    @property
    def iremote(self):
        return self.graph[2]

    @property
    def graph(self):
        return self.sf.getGraph()

    def renumber(self, new_to_old: np.ndarray) -> Self:
        petsc_sf = renumber_petsc_sf(self.sf, new_to_old)
        return type(self)(petsc_sf, self.comm)

    # @_check_poison
    def broadcast(self, *args):
        self.broadcast_begin(*args)
        self.broadcast_end(*args)

    # @_check_poison
    def broadcast_begin(self, *args):
        bcast_args = self._prepare_args(*args)
        self.sf.bcastBegin(*bcast_args)

    # @_check_poison
    def broadcast_end(self, *args):
        bcast_args = self._prepare_args(*args)
        self.sf.bcastEnd(*bcast_args)

    @_check_poison
    def reduce(self, *args):
        self.reduce_begin(*args)
        self.reduce_end(*args)

    @_check_poison
    def reduce_begin(self, *args):
        reduce_args = self._prepare_args(*args)
        self.sf.reduceBegin(*reduce_args)

    @_check_poison
    def reduce_end(self, *args):
        reduce_args = self._prepare_args(*args)
        self.sf.reduceEnd(*reduce_args)

    def _prepare_args(self, *args):
        if len(args) == 3:
            from_buffer, to_buffer, op = args
        elif len(args) == 2:
            from_buffer, op = args
            to_buffer = from_buffer
        else:
            raise ValueError

        if any(buf.size != self.size for buf in [from_buffer, to_buffer]):
            raise BufferSizeMismatchException

        if np.iscomplexobj(from_buffer):
            # MPI.MAX and MPI.MIN do not work with complex types, roll
            # our own op instead
            if op == MPI.MAX:
                op = pyop3.dtypes._contig_max_op
            elif op == MPI.MIN:
                op = pyop3.dtypes._contig_min_op

        # what about cdim?
        dtype, _ = get_mpi_dtype(from_buffer.dtype)
        return (dtype, from_buffer, to_buffer, op)

    def with_section(self, section: PETSc.Section) -> Self:
        """Create a new star forest via composition with a PETSc section."""
        petsc_sf = create_petsc_section_sf(self.sf, section)
        return type(self)(petsc_sf, self.comm)

    def filter(self, indices) -> Self:
        indices = indices.astype(IntType, casting="same_kind")
        petsc_sf = filter_petsc_sf(self.sf, indices, 0, self.size)
        return type(self)(petsc_sf, self.comm)


@pyop3.record.record()
class LocalStarForest(AbstractStarForest):
    """A star forest that has no leaves on any rank.

    Use this class when the data has no ghost points by construction.

    Parameters
    ----------
    size : int
        The number of points on this rank. Each point is a root of this star forest.
    comm : mpi4py.MPI.Comm
        The communicator over which the data that uses this star
        forest is distributed. Use `mpi4py.MPI.COMM_SELF` for
        data that is local to this rank, or a global communicator
        for data that needs to be collective.

    Notes
    -----
    The ``sf`` property creates an empty `petsc4py.PETSc.SF` lazily.
    One example where this happens is when computing the layout of an axis tree
    where some components have a `StarForest`. The creation of a PETSc SF is
    collective over ``comm``, so every rank in ``comm`` must read this property.
    """

    # {{{ instance attrs

    size: int
    _comm: MPI.Comm

    def __init__(self, size, comm) -> None:
        object.__setattr__(self, "size", size)
        object.__setattr__(self, "_comm", comm)

    # }}}

    # {{{ factory methods

    @classmethod
    def merge(cls, sfs) -> Self:
        """Return a star forest that holds the points of every
        star forest in ``sfs``."""
        assert all(isinstance(sf, cls) for sf in sfs)
        size = sum(sf.size for sf in sfs)
        # raises if pieces are on different comms
        comm = utils.single_valued(sf.comm for sf in sfs)
        return cls(size, comm)

    # {{{ interface impls

    def __hash__(self) -> int:
        return hash((type(self), self.size))

    def __eq__(self, /, other: Any) -> bool:
        return (
            type(other) is type(self)
            and other.size == self.size
            and other.comm == self.comm
        )

    @property
    def comm(self) -> MPI.Comm:
        return self._comm

    @cached_property
    @pyop3.mpi.collective
    def sf(self) -> PETSc.SF:
        sf = PETSc.SF().create(self.comm)
        sf.setGraph(self.size, [], [])
        return sf

    @property
    def ileaf(self):
        return np.empty(0, dtype=IntType)

    @property
    def num_owned(self):
        return self.size

    @property
    def num_ghost(self) -> int:
        return 0

    def renumber(self, new_to_old: np.ndarray) -> Self:
        # Renumbering a star forest involves permuting its leaves
        # and remote positions on the owning rank. Since a local SF
        # has neither, renumbering is an identity operation.
        return self

    def filter(self, indices) -> Self:
        return type(self)(indices.size, self.comm)

    def broadcast_begin(self, *args):
        pass

    def broadcast_end(self, *args):
        pass

    # }}}

    def __repr__(self, /) -> str:
        return f"LocalStarForest({self.size})"

    def reduce_begin(self, *args):
        pass

    def reduce_end(self, *args):
        pass


def single_star_sf(comm: MPI.Comm, size: IntType = IntType.type(1), root: int = 0):
    """Construct a star forest containing a single star.

    The single star has leaves on all ranks apart from the "root" rank that
    point to the same shared data. This is useful for describing globally
    consistent data structures.

    """
    if comm.rank == root:
        # there are no leaves on the root process
        ilocal = np.empty(0, dtype=np.int32)
        iremote = np.empty(0, dtype=np.int32)
    else:
        ilocal = np.arange(size, dtype=np.int32)
        iremote = np.stack([np.full(size, root, dtype=np.int32), ilocal], axis=1)
    return StarForest.from_graph(size, ilocal, iremote, comm)
