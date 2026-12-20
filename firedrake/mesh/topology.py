from __future__ import annotations

import abc
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
import functools
from functools import cached_property
import itertools
import numbers
import weakref
from typing import Any, Literal, TYPE_CHECKING

import FIAT
import finat.ufl
from finat.element_factory import as_fiat_cell
import gem
from immutabledict import immutabledict as idict
import numpy as np
import numpy.typing as npt
import petsctools
from petsctools import get_external_packages
import pyop3 as op3
from pyop3.cache import cached_method, cached_method_until, cached_on, cached_property_until, with_self_heavy_cache
from pyop3.mpi import COMM_WORLD, MPI, collective, temp_internal_comm
from pyop3.utils import readonly
import ufl

from firedrake import utils
from firedrake.cython import dmcommon
from firedrake.cython.dmcommon import DistributedMeshOverlapType
from firedrake.logging import logger
from firedrake.petsc import DEFAULT_PARTITIONER, PETSc
from firedrake.utils import IntType

if TYPE_CHECKING:
    from pyop3.types import *
    from firedrake.cofunction import Cofunction
    from firedrake.function import CoordinatelessFunction
    from firedrake.mesh.geometry import MeshGeometry

    DimT = int | tuple[int, ...]
    """Type alias for mesh 'dims'."""


_cells = {
    0: {0: "vertex"},
    1: {2: "interval"},
    2: {3: "triangle", 4: "quadrilateral"},
    3: {4: "tetrahedron", 6: "hexahedron"}
}

UNMARKED = -1
"""A mesh marker that selects all entities that are not explicitly marked."""


DISTRIBUTION_PARAMETERS_NOOP = {
    "partition": False,
    "overlap_type": (DistributedMeshOverlapType.NONE, 0),
}
"""Distribution parameters for derived meshes (RelabeledMesh/Submesh)."""


cached_property_until_topology_changes = cached_property_until(
    lambda self: self._topology_version
)


def _generate_default_mesh_topology_name(name):
    """Generate the default mesh topology name from the mesh name.

    Parameters
    ----------
    name : str
        The mesh name.

    Returns
    -------
    str
        The default mesh topology name.
    """
    return "_".join([name, "topology"])


def _generate_default_mesh_topology_distribution_name(comm_size, dist_param):
    """Generate the default mesh topology distribution name.

    Parameters
    ----------
    comm_size : int
        The size of comm.
    dist_param : dict
        The distribution_parameter dict.

    Returns
    -------
    str
        The default mesh topology distribution name.
    """
    return "_".join(["firedrake", "default",
                     str(comm_size),
                     str(dist_param["partition"]).replace(' ', ''),
                     str(dist_param["partitioner_type"]),
                     "(" + dist_param["overlap_type"][0].name + "," + str(dist_param["overlap_type"][1]) + ")"])


def _generate_default_mesh_topology_permutation_name(reorder):
    """Generate the default mesh topology permutation name.

    Parameters
    ----------
    reorder : bool | None
        The flag indicating if the reordering happened or not.

    Returns
    -------
    str
        The default mesh topology permutation name.
    """
    return "_".join(["firedrake", "default", str(reorder)])


def cached_method_until_topology_changes(*args, **kwargs):
    """Cache methods that invalidate when the topology changes."""
    return cached_method_until(lambda self: self._topology_version, *args, **kwargs)


class AbstractMeshTopology(abc.ABC):
    r"""A representation of an abstract mesh topology without a concrete
    PETSc DM implementation.

    Parameters
    ----------
    topology_dm : petsc4py.PETSc.DMPlex | petsc4py.PETSc.DMSwarm
        `petsc4py.PETSc.DMPlex` or `petsc4py.PETSc.DMSwarm` representing the mesh topology.
    name : str
        Name of the mesh topology.
    reorder : bool
        Whether to reorder the mesh entities.
    sfXB : petsc4py.PETSc.SF
        `petsc4py.PETSc.SF` that pushes forward the global point number
        slab ``[0, NX)`` to input (naive) plex (only significant when
        the mesh topology is loaded from file and only passed from inside
        `~.CheckpointFile`).
    perm_is : petsc4py.PETSc.IS
        `petsc4py.PETSc.IS` that is used as ``_dm_renumbering``; only
        makes sense if we know the exact parallel distribution of ``plex``
        at the time of mesh topology construction like when we load mesh
        along with its distribution. If given, ``reorder`` param will be ignored.
    distribution_name : str
        Name of the parallel distribution; if `None`, automatically generated.
    permutation_name : str
        Name of the entity permutation (reordering); if `None`, automatically generated.
    comm : mpi4py.MPI.Comm
        Communicator.
    submesh_parent : firedrake.mesh.topology.AbstractMeshTopology | None
        Submesh parent.
    """

    counter = itertools.count()

    def __init__(self, topology_dm, name, reorder, sfXB, perm_is, distribution_name, permutation_name, comm, submesh_parent=None):
        self._topology_version = 0
        r"The current topology version which corresponds to the number of times this topology has been rebuilt in-place"
        dmcommon.validate_mesh(topology_dm)
        topology_dm.setFromOptions()
        self.topology_dm = topology_dm
        r"The PETSc DM representation of the mesh topology."
        self.sfBC = None
        r"The PETSc SF that pushes the input (naive) plex to current (good) plex."
        self.sfXB = sfXB
        r"The PETSc SF that pushes the global point number slab [0, NX) to input (naive) plex."
        self.submesh_parent = submesh_parent
        self.sfBC_orig = None
        # User comm
        self.user_comm = comm
        dmcommon.label_facets(self.topology_dm)
        self._distribute()
        self._grown_halos = False

        if self.comm.size > 1:
            self._add_overlap()
        if self.sfXB is not None:
            self.sfXC = sfXB.compose(self.sfBC) if self.sfBC else self.sfXB
        dmcommon.label_facets(self.topology_dm)  # this is there twice, why?
        dmcommon.complete_facet_labels(self.topology_dm)
        # TODO: Allow users to set distribution name if they want to save
        #       conceptually the same mesh but with different distributions,
        #       e.g., those generated by different partitioners.
        #       This currently does not make sense since those mesh instances
        #       of different distributions in general have different global
        #       point numbers (so they must be saved under different mesh names
        #       even though they are conceptually the same).
        # The name set here almost uniquely identifies a distribution, but
        # there is no guarantee that it really does or it continues to do so
        # there are lots of parameters that can change distributions.
        # Thus, when using CheckpointFile, it is recommended that the user set
        # distribution_name explicitly.

        dmcommon.mark_owned_points(self.topology_dm)

        if perm_is:
            self._old_to_new_point_numbering = perm_is.invertPermutation().indices
            self._new_to_old_point_numbering = perm_is.indices
        else:
            with PETSc.Log.Event("Renumber mesh topology"):
                if isinstance(self.topology_dm, PETSc.DMPlex):
                    if reorder:
                        # Create an IS mapping from new to old cell numbers. This
                        # is unfortunately fairly involved, hopefully my choice of
                        # variable names is sufficient to explain things.
                        old_to_new_rcm_point_numbering = \
                            self.topology_dm.getOrdering(PETSc.Mat.OrderingType.RCM).indices
                        new_to_old_rcm_point_numbering = \
                            utils.invert(old_to_new_rcm_point_numbering)
                        old_to_new_rcm_cell_numbering_section = dmcommon.entity_numbering(
                            slice(0, self.num_cells()), new_to_old_rcm_point_numbering, self.comm
                        )
                        old_to_new_rcm_cell_numbering = dmcommon.section_offsets(
                            old_to_new_rcm_cell_numbering_section, slice(0, self.num_cells())
                        )
                        new_to_old_rcm_cell_numbering = \
                            utils.invert(old_to_new_rcm_cell_numbering)
                    else:
                        new_to_old_rcm_cell_numbering = None
                    new_to_old_point_numbering = dmcommon.compute_dm_renumbering(
                        self.topology_dm, new_to_old_rcm_cell_numbering
                    )
                    # Now take this renumbering and partition owned and ghost points, this
                    # is the part that pyop3 should ultimately be able to handle.
                    # NOTE: probably shouldn't do this for a VoM
                    new_to_old_point_numbering = dmcommon.partition_renumbering(
                        self.topology_dm, new_to_old_point_numbering
                    )

                else:
                    assert isinstance(self.topology_dm, PETSc.DMSwarm)
                    new_to_old_point_numbering = self._compute_new_to_old_point_numbering(reorder)

            self._new_to_old_point_numbering = new_to_old_point_numbering
            self._old_to_new_point_numbering = utils.invert(new_to_old_point_numbering)

        self.name = name
        self._did_reordering = bool(reorder)
        # Set/Generate names to be used when checkpointing.
        self._distribution_name = distribution_name or _generate_default_mesh_topology_distribution_name(self.topology_dm.comm.size, self._distribution_parameters)
        self._permutation_name = permutation_name or _generate_default_mesh_topology_permutation_name(reorder)
        # A cache of shared function space data on this mesh
        self._shared_data_cache = defaultdict(dict)
        self._max_work_functions = {}
        # Cell subsets for integration over subregions
        self._subsets = {}
        # A set of weakrefs to meshes that are explicitly labelled as being
        # parallel-compatible for interpolation/projection/supermeshing
        # To set, do e.g.
        # target_mesh._parallel_compatible = {weakref.ref(source_mesh)}
        self._parallel_compatible = None

        self._uid = f"mesh_{next(self.counter)}"

    extruded = False

    layers = None
    """No layers on unstructured mesh"""

    variable_layers = False
    """No variable layers on unstructured mesh"""

    @property
    @abc.abstractmethod
    def dimension(self):
        pass

    @abc.abstractmethod
    def _distribute(self):
        """Distribute the mesh topology."""
        pass

    @abc.abstractmethod
    def _add_overlap(self):
        """Add overlap."""
        pass

    @cached_method_until_topology_changes()
    def get_work_function_cache(self, ufl_element):
        """Get the cache for work functions.

        Parameters
        ----------
        ufl_element : ufl.AbstractFiniteElement
            The ufl element, used as a key.

        Returns
        -------
        dict
            A dict.

        :class:`.FunctionSpace` objects sharing the same UFL element (and
        therefore comparing equal) share a work function cache.
        """
        return {}

    def get_max_work_functions(self, V):
        """Get the maximum number of work functions.

        Parameters
        ----------
        V : firedrake.functionspaceimpl.WithGeometry
            The function space to get the number of work functions for.

        Returns
        -------
        int
            The maximum number of work functions.

        Notes
        -----
        This number is shared between all function spaces with the same
        :meth:`~.FunctionSpace.ufl_element` and
        :meth:`firedrake.functionspaceimpl.FunctionSpace.mesh`.

        The default is 25 work functions per function space.  This can be
        set using :func:`set_max_work_functions`.
        """
        return self._max_work_functions.get(V.ufl_element(), 25)

    def set_max_work_functions(self, V, val):
        """Set the maximum number of work functions.

        Parameters
        ----------
        V : firedrake.functionspaceimpl.WithGeometry
            The function space to set the number of work functions
            for.
        val : int
            The new maximum number of work functions.

        Notes
        -----
        This number is shared between all function spaces with the same
        :meth:`~.FunctionSpace.ufl_element` and
        :meth:`firedrake.functionspaceimpl.FunctionSpace.mesh`.
        """
        self._max_work_functions[V.ufl_element()] = val

    # {{{ axis trees

    @cached_property_until_topology_changes
    def flat_points(self):
        renumbered_point_sf = self.point_sf.renumber(self._new_to_old_point_numbering)
        # TODO: Allow the label here to be None
        return op3.Axis(
            [op3.AxisComponent(self.num_points, sf=renumbered_point_sf)],
            label="mesh",
        )

    @cached_property
    def _strata_slice(self):
        if self.dimension == 0:
            return op3.Slice("mesh", [op3.AffineSliceComponent(None, 0, None, label=0)], label=self._uid)

        subsets = []
        if self._is_renumbered:
            for dim in self._plex_strata_ordering:
                indices = op3.ArrayBuffer(self._dim_indices_renum(dim), ordered=True)
                # NOTE: We should be able to do this without matching axes I think
                subset_axes = op3.Axis({dim: op3.Scalar(indices.size)}, self._uid)
                subset_array = op3.Dat(subset_axes, buffer=indices)
                subset = op3.SubsetSliceComponent(None, subset_array, label=dim)
                subsets.append(subset)
        else:
            raise NotImplementedError("TODO")
            for dim in self._plex_strata_ordering:
                start, end = self.topology_dm.getDepthStratum(dim)
                slice_component = op3.AffineSliceComponent(None, start, end, label=str(dim))
                subsets.append(slice_component)

        return op3.Slice("mesh", subsets, label=self._uid)

    @cached_method()
    def _dim_indices_renum(self, dim: int) -> np.ndarray:
        p_start, p_end = self.topology_dm.getDepthStratum(dim)
        renumbering = self._old_to_new_point_numbering
        return readonly(np.sort(renumbering[p_start:p_end]))

    @property
    def _plex_strata_ordering(self):
        if self.dimension == 0:
            return (0,)
        elif self.dimension == 1:
            return (1, 0)
        elif self.dimension == 2:
            return (2, 0, 1)
        else:
            assert self.dimension == 3
            return (3, 0, 1, 2)

    @cached_property_until_topology_changes
    def points(self):
        return self.flat_points[self._strata_slice]

    @with_self_heavy_cache
    def _entity_axes(
        self,
        _selector: str | int | tuple[int, ...] | None = None,
        *,
        name: str | None = None,
        dim: int | None = None,
        stratum: int | None = None,
    ) -> op3.IndexedAxisTree:
        if sum(x is not None for x in [_selector, name, dim, stratum]) != 1:
            raise ValueError(
                "Only one of '_selector', 'name', 'dim' or 'stratum' may be specified"
            )

        if _selector is not None:
            if isinstance(_selector, str):
                name = _selector
            else:
                dim = _selector

        if name is not None:
            return self._entity_axes_by_name(name)
        elif dim is not None:
            dim_slice = op3.Slice(self._uid, op3.atom(dim))
            return self.points[dim_slice]
        else:
            if self.extruded:
                raise NotImplementedError
            else:
                return self._entity_axes(dim=stratum)

    @cached_method_until_topology_changes()
    def _entity_axes_by_name(self, name: str):
        if name == "cell":
            # NOTE: not sure this is necessary
            cell_slice = op3.Slice(self._uid, op3.atom(self.cell_label))
            # return self.points[op3.atom(self.cell_label)]
            return self.points[cell_slice]

        match name:
            case "exterior_facet":
                if self.extruded:
                    # TODO: arguably over fussy
                    raise TypeError(
                        "Cannot use 'exterior_facets' for extruded meshes, use 'exterior_facets_vert', "
                        "'exterior_facets_top' or 'exterior_facets_bottom' instead"
                    )
                else:
                    numbering_sec = self._dm_to_entity_numbering_sec(stratum=self.dimension-1)
                    label = self.facet_label

            case "interior_facet":
                if self.extruded:
                    # TODO: arguably over fussy
                    raise TypeError(
                        "Cannot use 'interior_facets' for extruded meshes, use 'interior_facets_vert', "
                        "'interior_facets_horiz'"
                    )
                else:
                    numbering_sec = self._dm_to_entity_numbering_sec(stratum=self.dimension-1)
                    label = self.facet_label

            case "exterior_facet_top" | "exterior_facet_bottom" | "interior_facet_horiz":
                numbering_sec = self._dm_to_entity_numbering_sec("facet_horiz")
                label = self.facet_horiz_label

            case "exterior_facet_vert" | "interior_facet_vert":
                numbering_sec = self._dm_to_entity_numbering_sec("facet_vert")
                label = self.facet_vert_label

            case _:
                raise AssertionError

        dm_idxs = self._entity_dm_indices(name)
        subset_indices = dmcommon.section_offsets(numbering_sec, dm_idxs, sort=True)
        subset_dat = op3.Dat.from_array(subset_indices, comm=self.comm)
        subset = op3.Slice(self._uid, [op3.SubsetSliceComponent(label, subset_dat)], label=name)
        return self.points[subset]

    @cached_property_until_topology_changes
    def cells(self) -> op3.IndexedAxisTree:
        return self._entity_axes("cell")

    @cached_property_until_topology_changes
    def exterior_facets(self) -> op3.IndexedAxisTree:
        return self._entity_axes("exterior_facet")

    @cached_property_until_topology_changes
    def interior_facets(self):
        return self._entity_axes("interior_facet")

    @cached_property_until_topology_changes
    def facets(self):
        return self._entity_axes(stratum=self.dimension-1)

    @cached_property_until_topology_changes
    def edges(self):
        return self._entity_axes(stratum=1)

    @cached_property_until_topology_changes
    def vertices(self):
        return self._entity_axes(stratum=0)

    # }}}

    # {{{ numbering

    @property
    def _dm_renumbering(self):
        return self._new_to_old_point_numbering_is

    @property
    def _is_renumbered(self) -> bool:
        return utils.strictly_all(
            map(
                lambda x: x is not None,
                [
                    self._old_to_new_point_numbering,
                    self._new_to_old_point_numbering,
                ],
            )
        )

    @cached_property_until_topology_changes
    def _global_old_to_new_vertex_numbering(self) -> PETSc.Section:
        # NOTE: This will return negative entries for ghosts

        return self._dm_to_entity_numbering_sec(stratum=0).createGlobalSection(self.point_sf.sf)

    @cached_method_until_topology_changes()
    def _entity_dm_indices(
        self,
        _selector: str | int | tuple[int, ...] | None = None,
        *,
        name: str | None = None,
        dim: int | tuple[int, ...] | None = None,
        stratum: int | None = None,
        force_return_array: bool = False,
    ) -> np.ndarray | slice:
        """Return the DM points corresponding to a particular entity type.

        Parameters
        ----------
        _selector : str | int | tuple[int, ...] | None
            Non-keyword-only entity selector. This is either a named entity type
            or a "dim".
        name : str | None
            The name of the entity type (e.g. ``"interior_facet"``).
        dim : int | tuple[int, ...] | None
            The "dim" of the DM points. Note that this is different to ``stratum`` for
            extruded meshes because the dim can be a tuple to distinguish between
            vertical and horizontal entities - something that a DM cannot do using strata.
        stratum : int | None
            The DM stratum.
        force_return_array : bool
            Should the function always return an integer array even if the
            indices are contiguous? Default is `False`.

        Returns
        -------
        numpy.ndarray | slice
            The points in the DM matching the provided entity type. If they are
            contiguous then a slice is returned.

        """
        if sum(x is not None for x in [_selector, name, dim, stratum]) != 1:
            raise ValueError(
                "Only one of '_selector', 'name', 'dim' or 'stratum' may be specified"
            )

        if _selector is not None:
            if isinstance(_selector, str):
                name = _selector
            else:
                dim = _selector

        if name is not None:
            idxs = self._entity_dm_indices_by_name(name)
        elif dim is not None:
            idxs = self._entity_dm_indices_by_dim(dim)
        else:
            idxs = slice(*self.topology_dm.getDepthStratum(stratum))

        if force_return_array and isinstance(idxs, slice):
            idxs = np.arange(idxs.start, idxs.stop, dtype=IntType)
        return idxs

    def _entity_dm_indices_by_name(self, name: str) -> np.ndarray | slice:
        match name:
            case "cell":
                return self._entity_dm_indices(stratum=self.dimension)

            case "exterior_facet":
                return dmcommon.facets_with_label(self, "exterior_facets")

            case "interior_facet":
                return dmcommon.facets_with_label(self, "interior_facets")

            case "exterior_facet_vert":
                # Consider extruding the following interval mesh:
                #
                #     E-----I-----E
                #
                # to
                #
                #     x--E--x--E--x
                #     |     |     |
                #     E     I     E
                #     |     |     |
                #     x--I--x--I--x
                #     |     |     |
                #     E     I     E
                #     |     |     |
                #     x--E--x--E--x
                #
                # The vertical exterior facets are simply given by all the points coming
                # from exterior facets in the base mesh.
                assert self.extruded
                dm_idxs = utils.safe_is_indices(
                    self.topology_dm.getLabel("base_exterior_facets").getStratumIS(1)
                )

                # Drop non-facet indices (i.e. the extruded vertices)
                f_start, f_end = self.topology_dm.getDepthStratum(self.dimension-1)
                return dm_idxs[np.logical_and(f_start <= dm_idxs, dm_idxs < f_end)]

            case "interior_facet_vert":
                # Consider extruding the following interval mesh:
                #
                #     E-----I-----E
                #
                # to
                #
                #     x--E--x--E--x
                #     |     |     |
                #     E     I     E
                #     |     |     |
                #     x--I--x--I--x
                #     |     |     |
                #     E     I     E
                #     |     |     |
                #     x--E--x--E--x
                #
                # The vertical interior facets are simply given by all the points coming
                # from interior facets in the base mesh.
                dm_idxs = utils.safe_is_indices(
                    self.topology_dm.getLabel("base_interior_facets").getStratumIS(1)
                )

                # Drop non-facet indices (i.e. the extruded vertices)
                f_start, f_end = self.topology_dm.getDepthStratum(self.dimension-1)
                return dm_idxs[np.logical_and(f_start <= dm_idxs, dm_idxs < f_end)]

            case "interior_facet_horiz":
                dm_idxs = self._entity_dm_indices("facet_horiz")
                if not self.periodic:
                    # Periodic extruded meshes have no horizontal exterior facets
                    dm_idxs = functools.reduce(
                        lambda x, y: np.setdiff1d(x, y, assume_unique=True),
                        [
                            dm_idxs,
                            self._entity_dm_indices("exterior_facet_top"),
                            self._entity_dm_indices("exterior_facet_bottom"),
                        ]
                    )
                return dm_idxs

            case "facet_horiz":
                # Consider extruding the following interval mesh:
                #
                #     x-----x-----x
                #
                # to
                #
                #     x--H--x--H--x
                #     |     |     |
                #     |     |     |
                #     |     |     |
                #     x--H--x--H--x
                #     |     |     |
                #     |     |     |
                #     |     |     |
                #     x--H--x--H--x
                #
                # The horizontal facets are those generated from base cells.
                return self._entity_dm_indices_by_dim((self.dimension-1, 0))

            case "facet_vert":
                # Consider extruding the following interval mesh:
                #
                #     x-----x-----x
                #
                # to
                #
                #     x-----x-----x
                #     |     |     |
                #     V     V     V
                #     |     |     |
                #     x-----x-----x
                #     |     |     |
                #     V     V     V
                #     |     |     |
                #     x-----x-----x
                #
                # The vertical facets are those generated from base facets.
                return self._entity_dm_indices_by_dim((self.dimension-2, 1))

            case "exterior_facet_top" | "exterior_facet_bottom":
                # Consider extruding the following interval mesh:
                #
                #     x-----x-----x
                #
                # to
                #
                #     x--E--x--E--x
                #     |     |     |
                #     |     |     |
                #     |     |     |
                #     x--I--x--I--x
                #     |     |     |
                #     |     |     |
                #     |     |     |
                #     x--E--x--E--x
                #
                # The external horizontal facets are the first and last horizontal
                # facets in each column. Since we know DMPlex numbers edges contiguously
                # up the column we can just slice them out.

                if name == "exterior_facet_bottom" and self.periodic:
                    return self._entity_dm_indices_by_name("exterior_facet_top")

                # Periodic extruded meshes have one fewer horizontal facets
                if self.periodic:
                    column_height = self.layers - 1
                    take_index = 0
                else:
                    column_height = self.layers
                    take_index = -1 if name == "exterior_facet_top" else 0

                return (
                    self._entity_dm_indices("facet_horiz")
                    .reshape((-1, column_height))[:, take_index]
                    .ravel()
                )

            case _:
                raise NotImplementedError

    def _entity_dm_indices_by_dim(self, dim: int | tuple[int, ...]) -> np.ndarray | slice:
        if not self.extruded:
            # stratum and dim are the same
            return self._entity_dm_indices(stratum=dim)

        base_dim, extr_dim = dim
        p_start, p_end = self.topology_dm.getDepthStratum(base_dim + extr_dim)

        if dim in {self.cell_label, self.vertex_label}:
            # For extruded meshes we can only use a slice for cells and
            # vertices because for intermediate dimensions the
            # horizontal and vertical entities interleave.
            return slice(p_start, p_end)

        # Get the indices of the right entity type. This is more complicated
        # for extruded meshes because the different facet types (horizontal vs
        # vertical) are not natively distinguished.

        # Get all points that were originally a vertex, say
        dm_idxs = utils.safe_is_indices(
            self.topology_dm.getLabel("base_dim").getStratumIS(base_dim)
        )

        # Filter out the extruded dimension that we don't want
        return dm_idxs[np.logical_and(p_start <= dm_idxs, dm_idxs < p_end)]

    @cached_method_until_topology_changes()
    def _dm_to_entity_numbering_sec(
        self,
        _selector: str | int | tuple[int, ...] | None = None,
        *,
        name: str | None = None,
        dim: int | tuple[int, ...] | None = None,
        stratum: int | None = None,
    ) -> PETSc.Section:
        dm_idxs = self._entity_dm_indices(
            _selector=_selector, name=name, dim=dim, stratum=stratum
        )
        return dmcommon.entity_numbering(
            dm_idxs, self._new_to_old_point_numbering, self.comm
        )

    @property
    def _cell_numbering(self) -> PETSc.Section:
        return self._dm_to_entity_numbering_sec("cell")

    # below need cleaning up

    @cached_property_until_topology_changes
    def _new_to_old_point_numbering_is(self) -> PETSc.IS:
        return PETSc.IS().createGeneral(self._new_to_old_point_numbering, comm=MPI.COMM_SELF)

    @cached_property_until_topology_changes
    def _old_to_new_cell_numbering(self) -> np.ndarray:
        return dmcommon.section_offsets(
            self._dm_to_entity_numbering_sec("cell"),
            slice(0, self.num_cells()),
        )

    @cached_property_until_topology_changes
    def _new_to_old_cell_numbering(self) -> np.ndarray:
        renumbering = dmcommon.section_offsets(
            self._dm_to_entity_numbering_sec("cell"), slice(0, self.num_cells())
        )
        return utils.invert(renumbering)

    @property
    def _new_to_old_interior_facet_numbering(self) -> npt.NDArray[np.integer[Any]]:
        old_to_new_numbering = dmcommon.section_offsets(
            self._dm_to_entity_numbering_sec("interior_facet"),
            self._entity_dm_indices("interior_facet"),
        )
        return utils.invert(old_to_new_numbering)

    @property
    def _new_to_old_exterior_facet_numbering(self) -> npt.NDArray[np.integer[Any]]:
        old_to_new_numbering = dmcommon.section_offsets(
            self._dm_to_entity_numbering_sec("exterior_facet"),
            self._entity_dm_indices("exterior_facet"),
        )
        return utils.invert(old_to_new_numbering)

    # }}}

    # {{{ facet helper attrs

    @cached_property
    def exterior_facet_local_facet_indices(self) -> op3.Dat:
        local_facet_index = dmcommon.local_facet_number(self, "exterior")
        axis_tree = op3.AxisTree.from_iterable([self.exterior_facets.as_axis(), 1])
        return op3.Dat(axis_tree, data=local_facet_index.flatten())

    @cached_property
    def interior_facet_local_facet_indices(self) -> op3.Dat:
        local_facet_index = dmcommon.local_facet_number(self, "interior")
        axis_tree = op3.AxisTree.from_iterable([self.interior_facets.as_axis(), 2])
        return op3.Dat(axis_tree, data=local_facet_index.flatten())

    @cached_property
    def exterior_facet_vert_local_facet_indices(self) -> op3.Dat:
        local_facet_index = dmcommon.local_facet_number(self, "exterior_vert")
        axis_tree = op3.AxisTree.from_iterable([self.exterior_facets_vert.as_axis(), 1])
        return op3.Dat(axis_tree, data=local_facet_index.flatten())

    @cached_property
    def interior_facet_vert_local_facet_indices(self) -> op3.Dat:
        local_facet_index = dmcommon.local_facet_number(self, "interior_vert")
        axis_tree = op3.AxisTree.from_iterable([self.interior_facets_vert.as_axis(), 2])
        return op3.Dat(axis_tree, data=local_facet_index.flatten())

    @cached_property
    def _exterior_facet_local_numbers_dat(self):
        return self._local_facet_numbers_dat("exterior")

    @cached_property
    def _interior_facet_local_numbers_dat(self):
        return self._local_facet_numbers_dat("interior")

    # FIXME: this is basically the same as the above funcs
    # TODO: Make a standalone function
    def _local_facet_numbers_dat(self, facet_type: Literal["exterior"] | Literal["interior"]) -> op3.Dat:
        if facet_type == "exterior":
            facet_axes = self.exterior_facets
            arity = 1
        else:
            assert facet_type == "interior"
            facet_axes = self.interior_facets
            arity = 2

        local_facet_numbers = dmcommon.local_facet_number(self, facet_type)
        # owned_local_facet_numbers = local_facet_numbers[:facet_axes.owned.local_size]

        # only ghost facets can have negative entries
        # utils.debug_assert(lambda: (owned_local_facet_numbers >= 0).all())

        # FIXME: cast dtype, should be avoidable
        # owned_local_facet_numbers = owned_local_facet_numbers.astype(np.uint32)
        local_facet_numbers = local_facet_numbers.astype(np.uint32)

        axes = op3.AxisTree.from_iterable([facet_axes.as_axis(), arity])
        return op3.Dat(axes, data=local_facet_numbers.flatten())

    @cached_property
    def _exterior_facet_local_orientation_dat(self) -> op3.Dat:
        return self._local_facet_orientation_dat("exterior")

    @cached_property
    def _interior_facet_local_orientation_dat(self) -> op3.Dat:
        return self._local_facet_orientation_dat("interior")

    # TODO: make a standalone function
    def _local_facet_orientation_dat(self, facet_type: Literal["exterior", "interior"]) -> op3.Dat:
        if facet_type == "exterior":
            local_facet_numbers_dat = self._exterior_facet_local_numbers_dat
            arity = 1
            facet_to_cell_map = self._support_dat("exterior_facet", only_owned=False).data_ro
        else:
            assert facet_type == "interior"
            local_facet_numbers_dat = self._interior_facet_local_numbers_dat
            arity = 2
            facet_to_cell_map = self._support_dat("interior_facet", only_owned=False).data_ro

        facet_to_cell_map = facet_to_cell_map.reshape((-1, arity))

        dtype = gem.uint_type
        # Make a map from cell to facet orientations.
        fiat_cell = as_fiat_cell(self.ufl_cell())
        topo = fiat_cell.topology
        num_entities = [0]
        for d in range(len(topo)):
            num_entities.append(len(topo[d]))
        offsets = np.cumsum(num_entities)
        local_facet_start = offsets[-3]
        local_facet_end = offsets[-2]
        map_from_cell_to_facet_orientations = self.entity_orientations[:, local_facet_start:local_facet_end]

        # Make output data;
        # this is a map from an exterior/interior facet to the corresponding
        # local facet orientation/orientations.
        # The local facet orientation/orientations of a halo facet is/are also
        # used in some submesh problems.
        #
        #  Example:
        #
        #         +-------+-------+
        #         |       |       |
        #  meshA  |   g   g   o   |
        #         |       |       |
        #         +-------+-------+
        #                 +-------+
        #                 |       |
        #  meshB          o   o   |    o: owned
        #                 |       |    g: ghost
        #                 +-------+
        #
        #  form = FacetNormal(meshA)[0] * ds(meshB, interface)
        #
        # Reshape local_facets as (-1, self._rank) to uniformly handle exterior and interior facets.
        local_facets = local_facet_numbers_dat.data_ro_with_halos.reshape((-1, arity))
        # Make slice for masking out rows for which orientations are not needed.
        slice_ = (facet_to_cell_map != -1).all(axis=1)
        data = np.full_like(local_facets, np.iinfo(dtype).max)
        data[slice_, :] = np.take_along_axis(
            map_from_cell_to_facet_orientations[facet_to_cell_map[slice_, :]],
            local_facets.reshape(local_facets.shape + (1, ))[slice_, :, :],  # reshape as required by take_along_axis.
            axis=2,
        ).reshape((-1, arity))
        return op3.Dat(
            local_facet_numbers_dat.axes, data=data.flatten(),
            name=f"{self._uid}_{facet_type}_local_facet_orientation"
        )

    @cached_property
    def _point_to_exterior_facet(self) -> np.ndarray:
        return self._point_to_facet("exterior")

    @cached_property
    def _point_to_interior_facet(self) -> np.ndarray:
        return self._point_to_facet("interior")

    def _point_to_facet(self, facet_type: Literal["exterior", "interior"]) -> np.ndarray:
        if facet_type == "exterior":
            facets = self._entity_dm_indices("exterior_facet")
            facet_numbering_sec = self._dm_to_entity_numbering_sec("exterior_facet")
        else:
            facets = self._entity_dm_indices("interior_facet")
            facet_numbering_sec = self._dm_to_entity_numbering_sec("interior_facet")
        _, p_end = self.topology_dm.getChart()
        point_to_facet = np.full(p_end, -1, dtype=IntType)
        point_to_facet[facets] = dmcommon.section_offsets(facet_numbering_sec, facets)
        return point_to_facet

    @property
    def cell_to_facets(self):
        """Return a :class:`pyop3.expr.tensor.dat.Dat` that maps from a cell index to the local
        facet types on each cell, including the relevant subdomain markers.

        The `i`-th local facet on a cell with index `c` has data
        `cell_facet[c][i]`. The local facet is exterior if
        `cell_facet[c][i][0] == 0`, and interior if the value is `1`.
        The value `cell_facet[c][i][1]` returns the subdomain marker of the
        facet.
        """
        raise AttributeError

    # }}}

    # {{{ mesh iteration and maps

    @cached_on(
        get_obj=lambda self, *a, **kw: self.topology,
        get_key=lambda self, *a, **kw: utils.freeze((a, kw)),
        get_version=lambda self: self._topology_version
    )
    def iter(
        self,
        integral_type: str,
        subdomain_id: Literal["everywhere", "otherwise"] | int | tuple[int, ...] = "everywhere",
        *,
        all_integer_subdomain_ids: Mapping[str, Sequence[int]] | None = None,
        intersect_meshes=None,
        include_ghosts: bool = False,
    ) -> MeshLoopIndex:
        """Iterate over the mesh.

        Parameters
        ----------
        integral_type : str
            The type of the integral (should be a valid UFL measure).
        subdomain_id : str | int | tuple[int, ...]
            The subdomain of the mesh to iterate over.
            Either an integer, an iterable of integers or the special
            subdomains ``"everywhere"`` or ``"otherwise"``.
        all_integer_subdomain_ids : dict[str, collections.abc.Iterable[int]] | None
            Information to interpret the
            ``"otherwise"`` subdomain.  ``"otherwise"`` means all
            entities not explicitly enumerated by the integer
            subdomains provided here.  For example, if
            all_integer_subdomain_ids is empty, then ``"otherwise" ==
            "everywhere"``.  If it contains ``(1, 2)``, then
            ``"otherwise"`` is all entities except those marked by
            subdomains 1 and 2.  This should be a dict mapping
            ``integral_type`` to the explicitly enumerated subdomain ids.
        intersect_meshes : collections.abc.Sequence[firedrake.mesh.topology.AbstractMeshTopology] | None
            Other meshes to intersect the iteration set with.
        include_ghosts : bool
            Should the iteration include ghost points?

        Returns
        -------
        pyop3.index_tree.tree.LoopIndex
            A loop index object representing the iteration that can be used
            inside a `pyop3.insn.base.Loop`.

        """
        if all_integer_subdomain_ids is None:
            all_integer_subdomain_ids = {}
        if not all_integer_subdomain_ids.get(integral_type) and subdomain_id == "otherwise":
            subdomain_id = "everywhere"

        match integral_type:
            case "cell":
                iterset = self.cells
                dmlabel_name = dmcommon.CELL_SETS_LABEL
                dm_idxs = self._entity_dm_indices("cell", force_return_array=True)
                old_to_new_entity_numbering = self._dm_to_entity_numbering_sec("cell")
            case "exterior_facet":
                iterset = self.exterior_facets
                dmlabel_name = dmcommon.FACE_SETS_LABEL
                dm_idxs = self._entity_dm_indices("exterior_facet", force_return_array=True)
                old_to_new_entity_numbering = self._dm_to_entity_numbering_sec("exterior_facet")
            case "interior_facet":
                iterset = self.interior_facets
                dmlabel_name = dmcommon.FACE_SETS_LABEL
                dm_idxs = self._entity_dm_indices("interior_facet", force_return_array=True)
                old_to_new_entity_numbering = self._dm_to_entity_numbering_sec("interior_facet")
            case "exterior_facet_top":
                iterset = self.exterior_facets_top
                dmlabel_name = dmcommon.FACE_SETS_LABEL
                dm_idxs = self._entity_dm_indices("exterior_facet_top", force_return_array=True)
                old_to_new_entity_numbering = self._dm_to_entity_numbering_sec("exterior_facet_top")
            case "exterior_facet_bottom":
                iterset = self.exterior_facets_bottom
                dmlabel_name = dmcommon.FACE_SETS_LABEL
                dm_idxs = self._entity_dm_indices("exterior_facet_bottom", force_return_array=True)
                old_to_new_entity_numbering = self._dm_to_entity_numbering_sec("exterior_facet_bottom")
            case "exterior_facet_vert":
                iterset = self.exterior_facets_vert
                dmlabel_name = dmcommon.FACE_SETS_LABEL
                dm_idxs = self._entity_dm_indices(name="exterior_facet_vert", force_return_array=True)
                old_to_new_entity_numbering = self._dm_to_entity_numbering_sec("exterior_facet_vert")
            case "interior_facet_horiz":
                iterset = self.interior_facets_horiz
                dmlabel_name = dmcommon.FACE_SETS_LABEL
                dm_idxs = self._entity_dm_indices("interior_facet_horiz", force_return_array=True)
                old_to_new_entity_numbering = self._dm_to_entity_numbering_sec("interior_facet_horiz")
            case "interior_facet_vert":
                iterset = self.interior_facets_vert
                dmlabel_name = dmcommon.FACE_SETS_LABEL
                dm_idxs = self._entity_dm_indices("interior_facet_vert", force_return_array=True)
                old_to_new_entity_numbering = self._dm_to_entity_numbering_sec("interior_facet_vert")
            case _:
                raise AssertionError(f"Integral type {integral_type} not recognised")

        if not include_ghosts:
            iterset = iterset.owned

        needs_subset = False

        # If we are intersecting submeshes then we filter the plex indices
        if intersect_meshes:
            needs_subset = True
            if len(intersect_meshes) != 1:
                raise NotImplementedError
            else:
                intersect_mesh, = intersect_meshes

            # To get the indices in the current mesh we need to figure out what
            # the indices of the intersection mesh are in the common ancestor and
            # then map them down to the mesh.
            common_ancestor = self.submesh_youngest_common_ancestor(intersect_mesh)

            intersect_idxs = np.arange(*intersect_mesh.topology_dm.getChart(), dtype=IntType)
            aa = intersect_mesh.submesh_ancestors
            for a in aa[:aa.index(common_ancestor)]:
                intersect_idxs = a._submesh_to_parent_plex_index_map[intersect_idxs]

            # Now we have the indices at the common ancestor, work back down to give us
            # the indices of the target mesh.
            bb = self.submesh_ancestors
            for b in reversed(bb[:bb.index(common_ancestor)]):
                intersect_idxs = b._submesh_points_from_parent(intersect_idxs)

            dm_idxs = np.intersect1d(dm_idxs, intersect_idxs)

        # Now filter by subdomain
        if subdomain_id == "everywhere":
            pass
        else:
            needs_subset = True
            iterset_dm_idxs = dm_idxs

            if subdomain_id == "otherwise":
                subdomain_ids = all_integer_subdomain_ids[integral_type]
                complement = True
            else:
                subdomain_ids = utils.as_tuple(subdomain_id)
                complement = False

            # Get all points labelled with the subdomain ID
            dm_idxs = np.empty(0, dtype=IntType)
            for subdomain_id in subdomain_ids:
                if subdomain_id == UNMARKED:
                    dm_idxs_to_exclude = np.empty(0, dtype=IntType)
                    # Note that this is different to all_integer_subdomain_ids
                    # because that comes from the integral
                    all_dm_subdomain_ids = self.topology_dm.getLabelIdIS(dmlabel_name).indices
                    for subdomain_id_ in all_dm_subdomain_ids:
                        dm_idxs_to_exclude = np.union1d(
                            dm_idxs_to_exclude,
                            utils.safe_is_indices(
                                self.topology_dm.getStratumIS(dmlabel_name, subdomain_id_)
                            )
                        )
                    matching_indices = np.setdiff1d(iterset_dm_idxs, dm_idxs_to_exclude, assume_unique=True)
                else:
                    matching_indices = utils.safe_is_indices(
                        self.topology_dm.getStratumIS(dmlabel_name, subdomain_id)
                    )
                dm_idxs = np.union1d(dm_idxs, matching_indices)

            # Restrict to indices that exist within the iterset (e.g. drop exterior facets
            # from an interior facet integral)
            dm_idxs = np.intersect1d(dm_idxs, iterset_dm_idxs)

            # If the 'subdomain_id' is 'otherwise' then we now have a list of the
            # indices that we *do not* want
            if complement:
                dm_idxs = np.setdiff1d(iterset_dm_idxs, dm_idxs)

            # NOTE: Should we sort plex indices?

            with temp_internal_comm(self.comm) as icomm:
                num_global_indices = icomm.reduce(dm_idxs.size, MPI.SUM, root=0)
                if num_global_indices == 0 and icomm.rank == 0:
                    logger.warn(f"Subdomain {subdomain_id} is empty. This is likely an error. "
                                "Did you choose the right label?")

        if needs_subset:
            # We now have the correct set of indices represented in DMPlex numbering, now
            # we have to convert this to a numbering specific to the iteration set (e.g.
            # map point 12 to interior facet 3).
            localized_indices = dmcommon.section_offsets(
                old_to_new_entity_numbering, dm_idxs, sort=True
            )

            iterset_axis = iterset.as_axis()
            subset_dat = op3.Dat.from_array(localized_indices, prefix="subset")
            subset = op3.Slice(
                iterset_axis.label, [op3.SubsetSliceComponent(iterset_axis.component.label, subset_dat)]
            )
            iterset = iterset[subset]

        # drop ghost points
        ghost_idxs = utils.safe_is_indices(
            self.topology_dm.getLabel("firedrake_is_ghost").getStratumIS(1)
        )
        dm_idxs = np.setdiff1d(dm_idxs, ghost_idxs)

        # Use a weakref for the mesh here because otherwise we would store a
        # reference to the mesh in the cache and, since the lifetime of the cache
        # is tied to the mesh, things will never be cleaned up.
        mesh_ref = weakref.proxy(self.topology)

        return MeshLoopIndex(
            iterset,
            mesh_ref,
            integral_type,
            utils.readonly(dm_idxs),
            include_ghosts=include_ghosts,
        )

    def closure(self, index, **kwargs) -> op3.CalledMap:
        """Return the closure of mesh entities.

        Parameters
        ----------
        index : pyop3.index_tree.tree.Index
            Index representing an iteration over some mesh entity. This will be
            either a :class:`pyop3.index_tree.tree.LoopIndex`, or another
            :class:`pyop3.index_tree.tree.CalledMap` (if composing maps).
        **kwargs : object
            Extra keyword arguments are passed to the :class:`pyop3.index_tree.tree.CalledMap`
            constructor.

        Returns
        -------
        pyop3.index_tree.tree.CalledMap
            An object representing the closure of the provided index.

        """
        # Adding the 'closure' label here is a bit of a hack to make sure we
        # can detect which axis is generated in the packed axis trees.
        return self._closure_map(index, label="closure", **kwargs)

    @cached_property
    def _closure_sizes(self) -> idict[idict]:
        """
        Return the number of entities of each dimension in each closure.

        Examples
        --------
        UFCInterval::
            return idict({
                # the closure of a vertex is just the vertex
                0: {0: 1, 1: 0},
                # the closure of a cell is the cell and two vertices
                1: {0: 2, 1: 1},
            })
        """
        fiat_cell = as_fiat_cell(self.ufl_cell())

        # This just counts the number of entries to figure out how many
        # entities are in the cell. For example, a UFCInterval has topology
        #
        #     {0: {0: (0,), 1: (1,)}, 1: {0: (0, 1)}}
        #
        # from which we can infer that there are 2 vertices from
        # len(topology[0]) and a single cell from len(topology[1]).

        # TODO: This only works for cell closures, in principle it should be
        # possible to do this for sub-dimensions too.
        return idict({
            self.cell_label: {
                dim: len(dim_topology)
                for dim, dim_topology in fiat_cell.get_topology().items()
            }
        })

    @cached_property_until_topology_changes
    @with_self_heavy_cache
    def _closure_map(self) -> op3.Map:
        """Return the pyop3 map storing the closure of mesh entities."""
        # NOTE: This is very similar to what we do for supports
        # TODO: For the moment we only support cell closures. This is because we
        # specially reorder them to ensure a consistent ordering. To have non-cell
        # closures we would have to have a different strategy.
        from_dim = self.cell_label

        map_components = defaultdict(list)
        for to_dim in self._closure_sizes[from_dim]:
            closure_dat = self._closure_dats(from_dim)[to_dim]
            cpt = op3.TabulatedMapComponent(self._uid, to_dim, closure_dat, label=to_dim)
            map_components["owned+ghost"].append(cpt)

            # In serial there is no need to differentiate between owned and owned+ghost
            if self.comm.size > 1:
                owned_closure_dat = op3.Dat(
                    closure_dat.axes.owned.materialize(), data=closure_dat.data_ro.copy()
                )
                cpt = op3.TabulatedMapComponent(self._uid, to_dim, owned_closure_dat, label=to_dim)
                map_components["owned"].append(cpt)

        closures = {}
        from_path = idict({self._uid: self.cell_label})
        closures[from_path] = [map_components["owned+ghost"]]
        if "owned" in map_components:
            owned_from_path = idict({f"{self._uid}_owned": self.cell_label})
            closures[owned_from_path] = [map_components["owned"]]
        return op3.Map(closures)

    @cached_method_until_topology_changes()
    def _closure_dats(self, from_dim: DimT) -> idict:
        """Return the dats encoding per-entity closures.

        Parameters
        ----------
        from_dim : int | tuple[int, ...]
            The mesh entities whose closures are sought. Currently only cell
            closures are supported.

        Returns
        -------
        immutabledict.immutabledict
            Mapping from target "dim" (e.g. edge or vertex labels) to
            :class:`pyop3.Dat` containing the per-entity mapping.

        Notes
        -----
        The closures returned by this method have been fully renumbered and
        oriented.

        """
        if from_dim != self.cell_label:
            raise NotImplementedError("Only cell closures currently supported")

        from_dm_idxs = self._entity_dm_indices(dim=from_dim)
        from_numbering_sec = self._dm_to_entity_numbering_sec(dim=from_dim)
        iterset = self.points[op3.atom(from_dim)]

        if self._is_globally_orientable:
            dm_closures = self._dm_closures_oriented(from_dim)
        else:
            dm_closures = self._dm_closures(from_dim)

        dats = {}
        for to_dim, size in self._closure_sizes[from_dim].items():
            # Renumber the source and destination points. Source points
            # are renumbered by permuting map rows, and destination points
            # are renumbered by turning DM points into values for the final
            # axis component. For example it might transform DM point 17 into
            # cell 3.
            to_dim_closures = dmcommon.renumber_map_fixed(
                dm_closures[to_dim],
                from_dm_idxs,
                from_numbering_sec,
                self._dm_to_entity_numbering_sec(dim=to_dim),
            )
            closure_axes = op3.AxisTree.from_iterable([iterset.as_axis(), size])
            dats[to_dim] = op3.Dat(closure_axes, data=to_dim_closures.ravel())
        return idict(dats)

    @cached_method_until_topology_changes()
    def _flat_dm_closures(self, dim: DimT) -> np.ndarray:
        """Return the DM points in the closure of each cell.

        The returned arrays have been permuted to agree with the FIAT closure
        ordering, but entities have not yet been permuted to ensure a consistent
        orientation (see :meth:`_flat_dm_closures_oriented`), nor have they
        been renumbered.

        Parameters
        ----------
        dim : int | tuple[int, ...]
            The mesh entities whose closures are sought. Currently only cell
            closures are supported.

        Returns
        -------
        numpy.ndarray
            2D array of closures. Each row contains the closure of a single point.

        """
        if dim != self.cell_label:
            raise NotImplementedError("Only cell closures currently supported")
        if self.extruded:
            return dmcommon.flat_cell_closures_extruded(self)
        elif self.ufl_cell() == ufl.hexahedron:
            return dmcommon.flat_cell_closures_hex(self.topology_dm)
        else:
            return self._flat_cell_closures_and_perms[0]

    @property
    def _is_submesh_inheriting_parent_orientation(self) -> bool:
        # Codim-1 submesh of a hex mesh (i.e. a quad submesh) cannot
        # inherit cell closure from the hex mesh as the cell_closure
        # must follow the special orientation restriction.
        return (
            self.submesh_parent is not None
            and not (
                self.submesh_parent.ufl_cell() == ufl.hexahedron
                and self.ufl_cell() == ufl.quadrilateral
            )
            and len(self.submesh_parent.dm_cell_types) == 1
        )

    @property
    def _is_globally_orientable(self) -> bool:
        """Return whether the mesh can be given a globally consistent orientation."""
        return self.ufl_cell() != ufl.hexahedron

    @cached_method_until_topology_changes()
    def _flat_dm_closures_oriented(self, dim: DimT) -> np.ndarray:
        """Return the oriented DM points in the closure of each cell.

        In comparison with :method:`_flat_dm_closures`, the closure array
        has been permuted to ensure that the orientations of shared faces are
        globally consistent. This enables one to perform packing without any
        runtime orientation transformations.

        Parameters
        ----------
        dim : int | tuple[int, ...]
            The mesh entities whose closures are sought. Currently only cell
            closures are supported.

        Returns
        -------
        numpy.ndarray
            2D array of closures. Each row contains the closure of a single point.

        """
        assert self._is_globally_orientable, \
            "_flat_dm_closures_oriented should not be called on any unorientable mesh"

        if self._is_submesh_inheriting_parent_orientation:
            assert dim == self.cell_label, \
                "Only cell closures of submeshes are supported"
            topology = FIAT.ufc_cell(self.ufl_cell()).get_topology()
            entity_per_cell = np.zeros(len(topology), dtype=IntType)
            for d, ents in topology.items():
                entity_per_cell[d] = len(ents)
            return dmcommon.cell_closures_oriented_submesh(
                self.topology_dm,
                self.submesh_parent.topology_dm,
                self._submesh_to_parent_plex_index_map,
                self.submesh_parent._flat_dm_closures_oriented(self.submesh_parent.cell_label),
                entity_per_cell,
            )
        else:
            orig_closures = self._flat_dm_closures(dim)
            oriented_closures = np.empty_like(orig_closures)
            off = 0
            for to_dim, size in self._closure_sizes[dim].items():
                ii = slice(off, off+size)
                oriented_closures[:, ii] = np.take_along_axis(
                    orig_closures[:, ii], self._cell_closure_perms[to_dim], axis=1
                )
                off += size
            return oriented_closures

    @cached_method_until_topology_changes()
    def _dm_closures(self, dim: DimT) -> idict:
        """Return the (unoriented) DM points in the closure of each cell, split by dim."""
        return self._split_closure_array_by_dim(dim, self._flat_dm_closures(dim))

    @cached_method_until_topology_changes()
    def _dm_closures_oriented(self, dim: DimT) -> idict:
        """Return the oriented DM points in the closure of each cell, split by dim."""
        return self._split_closure_array_by_dim(dim, self._flat_dm_closures_oriented(dim))

    @cached_property_until_topology_changes
    def _cell_closure_perms(self) -> idict:
        """Return the permutation that consistently orients the cell closures.

        Returns
        -------
        immutabledict.immutabledict
            Mapping storing an integer array per entity type representing the
            permutation that would orient a cell closure.

        """
        assert self._is_globally_orientable, \
            "Closure permutations are not valid for unorientable meshes"
        # Orientable submeshes inherit an already oriented closure from the
        # parent mesh. It is not possible (at least for me) to extract a
        # working sub-permutation from the parent closure permutation, and so
        # we only work with already oriented closures when dealing with
        # orientable submeshes. The practical implications of this are merely
        # that one cannot have an oriented mesh that was first submeshed and
        # then extruded.
        assert not self._is_submesh_inheriting_parent_orientation, \
            "Orientable submeshes do not have standalone closure permutations"

        if self.extruded:
            return self._cell_closure_perms_extruded
        else:
            flat_perms = self._flat_cell_closures_and_perms[1]
            return self._split_closure_array_by_dim(self.cell_label, flat_perms)

    def _split_closure_array_by_dim(self, dim: DimT, flat_array: np.ndarray) -> idict:
        """Split a closure array into its different entity types."""
        split = {}
        off = 0
        for to_dim, size in self._closure_sizes[dim].items():
            split[to_dim] = flat_array[:, off:off+size]
            off += size
        return idict(split)

    @cached_property_until_topology_changes
    def _flat_cell_closures_and_perms(self) -> tuple[np.ndarray, np.ndarray]:
        """Return cell closures and the permutation that orients them.

        This method is only suitable for simplex and quadrilateral meshes.

        """
        if self.ufl_cell().is_simplex:
            return dmcommon.cell_closures_and_perms_simplex(self)

        else:
            assert self.ufl_cell() == ufl.quadrilateral, (
                "Closures and permutations can only be computed together for "
                "simplices and quads"
            )
            petsctools.cite("Homolya2016")
            petsctools.cite("McRae2016")

            cell_ranks = dmcommon.get_cell_remote_ranks(self.topology_dm)
            facet_orientations = dmcommon.quadrilateral_facet_orientations(
                self.topology_dm, self._global_old_to_new_vertex_numbering, cell_ranks
            )
            cell_orientations = dmcommon.orientations_facet2cell(
                self, cell_ranks, facet_orientations,
            )
            dmcommon.exchange_cell_orientations(
                self, self._dm_to_entity_numbering_sec("cell"), cell_orientations
            )
            return dmcommon.cell_closures_and_perms_quad(self, cell_orientations)

    @cached_property_until_topology_changes
    def _cell_closure_perms_extruded(self) -> idict:
        """Return the permutations that orient the cell closures of an extruded mesh."""
        # To orient an extruded mesh we have to permute the unoriented cell closures
        # using the permutations of the base mesh. Here we tabulate how the base
        # permutations permute the entities of the extruded cell. For instance, if
        # we permute two of the base vertices we swap 2 pairs of vertices in the
        # extruded mesh.
        if self._base_mesh.ufl_cell() == ufl.interval:
            cell_perms = {
                (0, 0): [[0, 1], [2, 3]],
                (0, 1): [[0], [1]],
                (1, 0): [[0, 1]],
                (1, 1): [[0]],
            }
        elif self._base_mesh.ufl_cell() == ufl.triangle:
            cell_perms = {
                (0, 0): [[0, 1], [2, 3], [4, 5]],
                (0, 1): [[0], [1], [2]],
                (1, 0): [[0, 3], [1, 4], [2, 5]],
                (1, 1): [[0], [1], [2]],
                (2, 0): [[0, 1]],
                (2, 1): [[0]],
            }
        else:
            assert self._base_mesh.ufl_cell() == ufl.quadrilateral
            cell_perms = {
                (0, 0): [[0, 1], [2, 3], [4, 5], [6, 7]],
                (0, 1): [[0], [1], [2], [3]],
                (1, 0): [[0, 4], [1, 5], [2, 6], [3, 7]],
                (1, 1): [[0], [1], [2], [3]],
                (2, 0): [[0, 1]],
                (2, 1): [[0]],
            }
        cell_perms = {d: np.asarray(p, dtype=IntType) for d, p in cell_perms.items()}
        base_perms = self._base_mesh._cell_closure_perms
        perms = {}
        for base_dim, nb in self._base_mesh._closure_sizes[self._base_mesh.cell_label].items():
            for extr_dim in range(2):
                dim = (base_dim, extr_dim)
                size = self._closure_sizes[self.cell_label][dim]
                base_perms_repeated = np.tile(base_perms[base_dim], self.layers-1).reshape((-1, nb))
                perms[dim] = cell_perms[dim][base_perms_repeated].reshape((-1, size))
        return idict(perms)

    def star(self, index, *, k=None):
        return self._star(k=k)(index)

    def _renumber_map_ragged(self, *args, **kwargs):
        raise NotImplementedError
        # sizes_renum = np.empty_like(sizes)
        # offsets = utils.steps(sizes)
        # for src_stratum_pt, src_plex_pt in enumerate(range(src_start, src_end)):
        #     src_stratum_pt_renum = src_renumbering.getOffset(src_plex_pt)
        #     sizes_renum[src_stratum_pt_renum] = sizes[src_stratum_pt]
        #
        # offsets_renum = utils.steps(sizes_renum)
        # map_pts_renum = np.empty_like(map_pts)
        # for src_stratum_pt, src_plex_pt in enumerate(range(src_start, src_end)):
        #     src_stratum_pt_renum = src_renumbering.getOffset(src_plex_pt)
        #     for i in range(sizes[src_stratum_pt]):
        #         dest_pt = map_pts[offsets[src_stratum_pt]+i]
        #         dest_stratum_pt_renum = dest_renumbering.getOffset(dest_pt)
        #         map_pts_renum[offsets_renum[src_stratum_pt_renum]+i] = dest_stratum_pt_renum
        #
        # return readonly(map_pts_renum), readonly(sizes_renum)

    def support(self, index: MeshLoopIndex, **kwargs) -> op3.CalledMap:
        return self._support(index, label="support", **kwargs)

    @cached_property
    def _support(self) -> op3.Map:
        if self.extruded:
            support_names = [
                "exterior_facet_top",
                "exterior_facet_bottom",
                "exterior_facet_vert",
                "interior_facet_horiz",
                "interior_facet_vert",
            ]
        else:
            support_names = ["exterior_facet", "interior_facet"]

        supports = {}
        for support_name in support_names:
            axis = self._entity_axes(support_name).as_axis()
            support_dat = self._support_dat(support_name, only_owned=False)
            supports[idict({axis.label: axis.component.label})] = [[
                op3.TabulatedMapComponent(self._uid, self.cell_label, support_dat, label=None),
            ]]

            owned_axis = axis.owned
            owned_support_dat = self._support_dat(support_name, only_owned=True)
            supports[idict({owned_axis.label: owned_axis.component.label})] = [[
                op3.TabulatedMapComponent(self._uid, self.cell_label, owned_support_dat, label=None),
            ]]
        return op3.Map(supports)

    @cached_method()
    def _support_dat(self, name: str, *, only_owned: bool) -> op3.Dat:
        if "exterior_facet" in name:
            arity = 1
        else:
            assert "interior_facet" in name
            # Even if 'only_owned' is false we have to assume that there are two
            # supported cells for every interior facet (i.e. that the halo overlap
            # is sufficient). Otherwise we cannot compute integrals.
            arity = 2

        periodic_mask = None
        if self.extruded_periodic:
            if name == "exterior_facet_top":
                periodic_mask = "top"
            elif name == "exterior_facet_bottom":
                periodic_mask = "bottom"

        from_axes = self._entity_axes(name)

        if only_owned:
            from_axes = from_axes.owned

        def support_func(pt):
            support = self.topology_dm.getSupport(pt)
            if periodic_mask == "top":
                support = support[:1]
            elif periodic_mask == "bottom":
                support = support[1:]
            return support

        map_data = self._memoize_map(support_func, arity, name, "cell")
        support_axes = from_axes.regionless().materialize()
        support_axes = support_axes.add_axis(None, op3.Axis(arity, "support"))
        return op3.Dat(support_axes, data=map_data, prefix="support")

    def _memoize_map(
        self,
        map_func: Callable,
        arity: IntegerT | None,
        _from_selector: str | int | tuple[int, ...] | None = None,
        _to_selector: str | int | tuple[int, ...] | None = None,
        *,
        from_name: str | None = None,
        from_dim: int | tuple[int, ...] | None = None,
        from_stratum: int | None = None,
        to_name: str | None = None,
        to_dim: int | tuple[int, ...] | None = None,
        to_stratum: int | None = None,
    ) -> np.ndarray:
        if arity is not None:
            map_ = self._memoize_map_fixed(
                map_func,
                arity,
                _from_selector,
                from_name=from_name,
                from_dim=from_dim,
                from_stratum=from_stratum,
            )

            from_plex_indices = self._entity_dm_indices(
                _from_selector, name=from_name, dim=from_dim, stratum=from_stratum
            )
            from_numbering_sec = self._dm_to_entity_numbering_sec(
                _from_selector, name=from_name, dim=from_dim, stratum=from_stratum
            )
            to_numbering_sec = self._dm_to_entity_numbering_sec(
                _to_selector, name=to_name, dim=to_dim, stratum=to_stratum
            )
            return dmcommon.renumber_map_fixed(
                map_, from_plex_indices, from_numbering_sec, to_numbering_sec
            )
        else:
            raise NotImplementedError
            map_ = self._memoize_map_ragged(map_func, _from_selector, _to_selector)

    def _memoize_map_fixed(
        self,
        map_func,
        arity: IntegerT,
        _from_selector: str | int | tuple[int, ...] | None = None,
        *,
        from_name: str | None = None,
        from_dim: int | tuple[int, ...] | None = None,
        from_stratum: int | None = None,
    ):
        from_plex_indices = self._entity_dm_indices(
            _from_selector,
            name=from_name,
            dim=from_dim,
            stratum=from_stratum,
            force_return_array=True,
        )
        map_data = np.empty((from_plex_indices.size, arity), dtype=IntType)
        for i, from_pt in enumerate(from_plex_indices):
            to_pts = map_func(from_pt)
            for j, to_pt in itertools.zip_longest(range(arity), to_pts, fillvalue=-1):
                map_data[i, j] = to_pt
        return map_data

    # def _memoize_map_ragged(self, dim, map_func):
    #     raise NotImplementedError
    #     plex = self.topology_dm
    #     strata = tuple(plex.getDepthStratum(d) for d in range(plex.getDimension()+1))
    #     def get_dim(_pt):
    #         for _d, (_start, _end) in enumerate(strata):
    #             if _start <= _pt < _end:
    #                 return _d
    #         assert False
    #
    #     p_start, p_end = plex.getDepthStratum(dim)
    #     npoints = p_end - p_start
    #
    #     # Store arities
    #     sizes = {to_dim: np.zeros(npoints, dtype=IntType) for to_dim in range(plex.getDimension()+1)}
    #     for stratum_pt, pt in enumerate(range(p_start, p_end)):
    #         for map_pt in map_func(pt):
    #             map_dim = get_dim(map_pt)
    #             sizes[map_dim][stratum_pt] += 1
    #
    #     # Now store map data
    #     map_pts = {to_dim: np.full(sum(sizes[to_dim]), -1, dtype=IntType) for to_dim in range(plex.getDimension()+1)}
    #     offsets = tuple(op3.utils.steps(sizes[d]) for d in range(plex.getDimension()+1))
    #     plex_pt_offsets = np.empty(plex.getDimension()+1, dtype=IntType)
    #     for stratum_pt, plex_pt in enumerate(range(p_start, p_end)):
    #         plex_pt_offsets[...] = 0
    #         for map_pt in map_func(plex_pt):
    #             map_dim = get_dim(map_pt)
    #             map_pts[map_dim][offsets[map_dim][stratum_pt] + plex_pt_offsets[map_dim]] = map_pt
    #             plex_pt_offsets[map_dim] += 1
    #     return map_pts, sizes

    # }}}

    @property
    def comm(self):
        return self.user_comm

    def mpi_comm(self):
        """Return the MPI communicator this mesh is built on (an mpi4py object)."""
        return self.comm

    @cached_property_until_topology_changes
    def point_sf(self) -> op3.LocalStarForest | op3.StarForest:
        if self.comm.size == 1:
            return op3.LocalStarForest(self.num_points, self.comm)
        else:
            return op3.StarForest(self.topology_dm.getPointSF(), self.comm)

    @property
    def topology(self):
        """Return the underlying mesh topology object."""
        return self

    @property
    def topological(self):
        """Return an alias of topology.

        This is to ensure consistent naming for some multigrid codes.
        """
        return self

    @property
    def _topology_dm(self):
        """Return an alias of topology_dm."""
        from warnings import warn
        warn("_topology_dm is deprecated (use topology_dm instead)", DeprecationWarning, stacklevel=2)
        return self.topology_dm

    def ufl_cell(self):
        """Return the UFL :class:`~ufl.classes.Cell` associated with the mesh.

        .. note::

            By convention, the UFL cells which specifically
            represent a mesh topology have geometric dimension equal their
            topological dimension. This is true even for immersed manifold
            meshes.

        """
        return self._ufl_cell

    def ufl_mesh(self):
        """Return the UFL :class:`~ufl.classes.Mesh` associated with the mesh.

        .. note::

            By convention, the UFL cells which specifically
            represent a mesh topology have geometric dimension equal their
            topological dimension. This convention will be reflected in this
            UFL mesh and is true even for immersed manifold meshes.

        """
        return self._ufl_mesh

    @property
    @abc.abstractmethod
    def dm_cell_types(self):
        """Return all DM.PolytopeTypes of cells in the mesh."""
        pass

    @property
    @abc.abstractmethod
    def entity_orientations(self):
        """Return a 2D array of entity orientations

        `entity_orientations` has the same shape as `cell_closure`.
        Each row of this array contains orientations of the entities
        in the closure of the associated cell. Here, for each cell in the mesh,
        orientation of an entity, say e, encodes how the the canonical
        representation of the entity defined by Cone(e) compares to
        that of the associated entity in the reference FInAT (FIAT) cell. (Note
        that `cell_closure` defines how each cell in the mesh is mapped to
        the FInAT (FIAT) reference cell and each entity of the FInAT (FIAT)
        reference cell has a canonical representation based on the entity ids of
        the lower dimensional entities.) Orientations of vertices are always 0.
        See ``FIAT.reference_element.Simplex`` and
        ``FIAT.reference_element.UFCQuadrilateral`` for example computations
        of orientations.
        """
        pass

    def make_dofs_per_plex_entity(self, entity_dofs):
        """Return the number of DoFs per plex entity for each stratum,
        i.e. [#dofs / plex vertices, #dofs / plex edges, ...].

        Parameters
        ----------
        entity_dofs : dict
            FInAT element entity DoFs.
        """
        return tuple(len(entity_dofs[d][0]) for d in sorted(entity_dofs))

    @property
    @abc.abstractmethod
    def num_points(self) -> int:
        pass

    @abc.abstractmethod
    def num_cells(self):
        pass

    @abc.abstractmethod
    def num_facets(self):
        pass

    @abc.abstractmethod
    def num_faces(self):
        pass

    @abc.abstractmethod
    def num_edges(self):
        pass

    @abc.abstractmethod
    def num_vertices(self):
        pass

    @abc.abstractmethod
    def entity_count(self, dim):
        pass

    def size(self, depth):
        return self.num_entities(depth)

    def cell_dimension(self):
        """Return the cell dimension."""
        return self.ufl_cell().topological_dimension

    def facet_dimension(self):
        """Return the facet dimension."""
        # Facets have co-dimension 1
        return self.ufl_cell().topological_dimension - 1

    @abc.abstractmethod
    def mark_entities(self, tf, label_value, label_name=None):
        """Mark selected entities.

        Parameters
        ----------
        tf : firedrake.function.CoordinatelessFunction
            The :class:`.CoordinatelessFunction` object that marks
            selected entities as 1. f.function_space().ufl_element()
            must be "DP" or "DQ" (degree 0) to mark cell entities and
            "P" (degree 1) in 1D or "HDiv Trace" (degree 0) in 2D or 3D
            to mark facet entities.
            Can use "Q" (degree 2) functions for 3D hex meshes until
            we support "HDiv Trace" elements on hex.
        label_value : int
            The value used in the label.
        label_name : str | None
            The name of the label to store entity selections.

        Notes
        -----
        All entities must live on the same topological dimension. Currently,
        one can only mark cell or facet entities.
        """
        pass

    @cached_property
    def extruded_periodic(self) -> bool:
        return self.extruded and self.periodic

    def __iter__(self):
        yield self

    def unique(self):
        return self

    # submesh

    @cached_property
    def submesh_ancestors(self):
        """Return the tuple of submesh ancestors."""
        if self.submesh_parent:
            return (self, ) + self.submesh_parent.submesh_ancestors
        else:
            return (self, )

    def submesh_youngest_common_ancestor(self, other):
        """Return the youngest common ancestor of self and other.

        Parameters
        ----------
        other : firedrake.mesh.topology.AbstractMeshTopology
            The other mesh.

        Returns
        -------
        AbstractMeshTopology or None
            Youngest common ancestor or None if not found.

        """
        # self --- ... --- m --- common --- common --- common
        #                          /
        #       other --- ... --- m
        self_ancestors = list(self.submesh_ancestors)
        other_ancestors = list(other.submesh_ancestors)
        c = None
        while self_ancestors and other_ancestors:
            a = self_ancestors.pop()
            b = other_ancestors.pop()
            if a is b:
                c = a
            else:
                break
        return c

    def submesh_map_child_parent(self, source_integral_type, source_subset_points, reverse=False):
        """Return the map from submesh child entities to submesh parent entities or its reverse.

        Parameters
        ----------
        source_integral_type : str
            Integral type on the source mesh.
        source_subset_points : numpy.ndarray
            Subset points on the source mesh.
        reverse : bool
            If True, return the map from parent entities to child entities.

        Returns
        -------
        tuple
           (map from source to target, integral type on the target mesh, subset points on the target mesh).

        """
        raise NotImplementedError(f"Not implemented for {type(self)}")

    def submesh_map_composed(self, other, other_integral_type, other_subset_points):
        """Create entity-entity map from ``other`` to `self`.

        Parameters
        ----------
        other : firedrake.mesh.topology.AbstractMeshTopology
            Base mesh topology.
        other_integral_type : str
            Integral type on ``other``.
        other_subset_points : numpy.ndarray
            Subset points on ``other``; only used to identify (facet) integral_type on ``self``.

        Returns
        -------
        tuple
            Tuple of `op2.ComposedMap` from other to self, integral_type on self, and points on self.

        """
        common = self.submesh_youngest_common_ancestor(other)
        if common is None:
            raise ValueError(f"Unable to create composed map between (sub)meshes: {self} and {other} are unrelated")
        maps = []
        integral_type = other_integral_type
        subset_points = other_subset_points
        # child -> parent
        aa = other.submesh_ancestors
        for a in aa[:aa.index(common)]:
            m, integral_type, subset_points = a.submesh_map_child_parent(integral_type, subset_points)
            maps.append(m)
        # parent -> child
        bb = self.submesh_ancestors
        for b in reversed(bb[:bb.index(common)]):
            m, integral_type, subset_points = b.submesh_map_child_parent(integral_type, subset_points, reverse=True)
            maps.append(m)

        return tuple(maps), integral_type, subset_points

    # }}}

    # trans mesh

    def trans_mesh_entity_map(self, loop_index: MeshLoopIndex) -> tuple[op3.Index, str]:
        """Map an iteration index from a related mesh to this mesh.

        Parameters
        ----------
        loop_index : firedrake.mesh.topology.MeshLoopIndex
            Loop index that specifies the source mesh and entities.

        Returns
        -------
        tuple[pyop3.index_tree.tree.CalledMap, str]
            Index on this mesh and the target integral type. An index over
            parent interior facets can have the private target type
            ``"broken_facet"`` when it maps to two exterior facets created by
            :func:`~firedrake.mesh.submesh.BrokenMesh`.

        """
        raise NotImplementedError(f"Not implemented for {type(self)}")

    def _register_function(self, function: "CoordinatelessFunction | Cofunction") -> None:
        """Register a function defined on a mesh topology.

        Unless the topology is bound to change, the function does not need to be registered at the topology-level.

        Parameters
        ----------
        function : firedrake.function.CoordinatelessFunction | firedrake.cofunction.Cofunction
            The function to register.
        """


class MeshTopology(AbstractMeshTopology):
    r"""A representation of mesh topology implemented on a PETSc DMPlex.

    Parameters
    ----------
    plex : petsc4py.PETSc.DMPlex
        `petsc4py.PETSc.DMPlex` representing the mesh topology.
    name : str
        Name of the mesh topology.
    reorder : bool
        Whether to reorder the mesh entities.
    distribution_parameters : dict
        Options controlling mesh distribution; see `Mesh` for details.
    sfXB : petsc4py.PETSc.SF
        `petsc4py.PETSc.SF` that pushes forward the global point number
        slab ``[0, NX)`` to input (naive) plex (only significant when
        the mesh topology is loaded from file and only passed from inside
        `~.CheckpointFile`).
    perm_is : petsc4py.PETSc.IS
        `petsc4py.PETSc.IS` that is used as ``_dm_renumbering``; only
        makes sense if we know the exact parallel distribution of ``plex``
        at the time of mesh topology construction like when we load mesh
        along with its distribution. If given, ``reorder`` param will be ignored.
    distribution_name : str
        Name of the parallel distribution; if `None`, automatically generated.
    permutation_name : str
        Name of the entity permutation (reordering); if `None`, automatically generated.
    submesh_parent : firedrake.mesh.topology.MeshTopology | None
        Submesh parent.
    comm : mpi4py.MPI.Comm
        Communicator.
    submesh_parent_point_map : numpy.ndarray | None
        Parent point of each point in this mesh, including repeated parent points.
    """

    @PETSc.Log.EventDecorator("CreateMesh")
    def __init__(
        self,
        plex,
        name,
        reorder,
        distribution_parameters,
        sfXB=None,
        perm_is=None,
        distribution_name=None,
        permutation_name=None,
        submesh_parent=None,
        comm=COMM_WORLD,
        *,
        submesh_parent_point_map: np.ndarray | None = None,
    ):
        if distribution_parameters is None:
            distribution_parameters = {}
        self._distribution_parameters = {}
        distribute = distribution_parameters.get("partition")
        if distribute is None:
            distribute = True
        self._distribution_parameters["partition"] = distribute
        partitioner_type = distribution_parameters.get("partitioner_type")
        self._set_partitioner(plex, distribute, partitioner_type)
        self._distribution_parameters["partitioner_type"] = self._get_partitioner(plex).getType()
        self._distribution_parameters["overlap_type"] = distribution_parameters.get("overlap_type",
                                                                                    (DistributedMeshOverlapType.FACET, 1))
        # Disable auto distribution and reordering before setFromOptions is called.
        plex.distributeSetDefault(False)
        plex.reorderSetDefault(PETSc.DMPlex.ReorderDefaultFlag.FALSE)
        self._submesh_parent_point_map = submesh_parent_point_map
        super().__init__(plex, name, reorder, sfXB, perm_is, distribution_name, permutation_name, comm, submesh_parent=submesh_parent)

    def _distribute(self):
        # Distribute/redistribute the dm to all ranks
        distribute = self._distribution_parameters["partition"]
        if self.comm.size > 1 and distribute:
            plex = self.topology_dm
            # We distribute with overlap zero, in case we're going to
            # refine this mesh in parallel.  Later, when we actually use
            # it, we grow the halo.
            original_name = plex.getName()
            sfBC = plex.distribute(overlap=0)
            plex.setName(original_name)
            self.sfBC = sfBC
            self.sfBC_orig = sfBC
            # plex carries a new dm after distribute, which
            # does not inherit partitioner from the old dm.
            # It probably makes sense as chaco does not work
            # once distributed.

    def _add_overlap(self):
        overlap_type, overlap = self._distribution_parameters["overlap_type"]
        if overlap < 0:
            raise ValueError("Overlap depth must be >= 0")
        if overlap_type == DistributedMeshOverlapType.NONE:
            if overlap > 0:
                raise ValueError("Can't have NONE overlap with overlap > 0")
        elif overlap_type in [DistributedMeshOverlapType.FACET, DistributedMeshOverlapType.RIDGE]:
            dmcommon.set_adjacency_callback(self.topology_dm, overlap_type)
            original_name = self.topology_dm.getName()
            sfBC = self.topology_dm.distributeOverlap(overlap)
            self.topology_dm.setName(original_name)
            self.sfBC = self.sfBC.compose(sfBC) if self.sfBC else sfBC
            dmcommon.clear_adjacency_callback(self.topology_dm)
            self._grown_halos = True
        elif overlap_type == DistributedMeshOverlapType.VERTEX:
            # Default is FEM (vertex star) adjacency.
            original_name = self.topology_dm.getName()
            sfBC = self.topology_dm.distributeOverlap(overlap)
            self.topology_dm.setName(original_name)
            self.sfBC = self.sfBC.compose(sfBC) if self.sfBC else sfBC
            self._grown_halos = True
        else:
            raise ValueError(f"Unknown overlap type {overlap_type!r}")

    @cached_property
    def _ufl_cell(self):
        plex = self.topology_dm
        tdim = plex.getDimension()
        # Allow empty local meshes on a process
        cStart, cEnd = plex.getHeightStratum(0)  # cells
        if cStart == cEnd:
            nfacets = -1
        else:
            nfacets = plex.getConeSize(cStart)

        # TODO: this needs to be updated for mixed-cell meshes.
        with temp_internal_comm(self.comm) as icomm:
            nfacets = icomm.allreduce(nfacets, op=MPI.MAX)

        # Note that the geometric dimension of the cell is not set here
        # despite it being a property of a UFL cell. It will default to
        # equal the topological dimension.
        # Firedrake mesh topologies, by convention, which specifically
        # represent a mesh topology (as here) have geometric dimension
        # equal their topological dimension. This is reflected in the
        # corresponding UFL mesh.
        return ufl.Cell(_cells[tdim][nfacets])

    @cached_property
    def _ufl_mesh(self):
        cell = self._ufl_cell
        return ufl.Mesh(finat.ufl.VectorElement("Lagrange", cell, 1, dim=cell.topological_dimension))

    @property
    def _default_reordering(self):
        with PETSc.Log.Event("Mesh: reorder"):
            old_to_new = self.topology_dm.getOrdering(PETSc.Mat.OrderingType.RCM).indices
            reordering = np.empty_like(old_to_new)
            reordering[old_to_new] = np.arange(old_to_new.size, dtype=old_to_new.dtype)
        return reordering

    @property
    def dm_cell_types(self):
        """Return all DM.PolytopeTypes of cells in the mesh."""
        return dmcommon.get_dm_cell_types(self.topology_dm)

    @cached_property
    def strata_offsets(self) -> tuple[int, ...]:
        return tuple(
            self.topology_dm.getDepthStratum(dim)[0]
            for dim in range(self.dimension+1)
        )

    @cached_property
    def entity_orientations(self):
        # TODO: If the thing is orientable we shouldn't need to compute this
        if self._is_globally_orientable:
            closures = self._flat_dm_closures_oriented(self.cell_label)
        else:
            closures = self._flat_dm_closures(self.cell_label)
        # TODO: rewrite entity_orientations to stop us needing this permutation
        return dmcommon.entity_orientations(self, closures)[self._new_to_old_cell_numbering]

    @cached_property
    def entity_orientations_dat(self):
        # FIXME: the following does not work because the labels change
        cell_axis = self.cells.root
        # # so instead we do
        # cell_axis = op3.Axis([self.points.root.components[0]], self.points.root.label)

        # TODO: This is quite a funky way of getting this. We should be able to get
        # it without calling the map.
        closure_axis = self.closure(self.cells.iter()).axes.root
        axis_tree = op3.AxisTree.from_nest({cell_axis: [closure_axis]})
        assert axis_tree.local_size == self.entity_orientations.size
        return op3.Dat(axis_tree, data=self.entity_orientations.flatten(), prefix="orientations")

    @cached_property
    def local_cell_orientation_dat(self):
        return self.entity_orientations_dat[:, op3.atom(self.cell_label)]

    @cached_property
    @collective
    def facet_markers(self):
        # The IS returned by 'getLabelIdIS' exists on COMM_SELF so if we want
        # a collective IS we must convert to COMM_WORLD before calling 'allGather'.
        local_facet_markers_is = self.topology_dm.getLabelIdIS(dmcommon.FACE_SETS_LABEL)
        global_facet_markers_is = PETSc.IS().createGeneral(
            local_facet_markers_is.indices, comm=self.comm
        ).allGather()
        return utils.readonly(np.unique(np.sort(global_facet_markers_is.indices)))

    @cached_property
    def cell_to_facets(self):
        """Return a :class:`pyop3.expr.tensor.dat.Dat` that maps from a cell index to the local
        facet types on each cell, including the relevant subdomain markers.

        The `i`-th local facet on a cell with index `c` has data
        `cell_facet[c][i]`. The local facet is exterior if
        `cell_facet[c][i][0] == 0`, and interior if the value is `1`.
        The value `cell_facet[c][i][1]` returns the subdomain marker of the
        facet.
        """
        cell_facets = dmcommon.cell_facet_labeling(self.topology_dm,
                                                   self._dm_to_entity_numbering_sec("cell"),
                                                   self.cell_closure)
        axes = op3.AxisTree.from_iterable([self.cells.root, *cell_facets.shape[1:]])
        return op3.Dat(axes, data=cell_facets, name="cell-to-local-facet-dat")

    @cached_property
    def cell_closure(self):
        # old attribute, keeping around for now
        if self._is_globally_orientable:
            closures = self._flat_dm_closures_oriented(self.cell_label)
        else:
            closures = self._flat_dm_closures(self.cell_label)
        return closures[self._new_to_old_cell_numbering]

    @property
    def dimension(self):
        return self.topology_dm.getDimension()

    @property
    def num_points(self) -> int:
        start, end = self.topology_dm.getChart()
        assert start == 0
        return end

    @property
    def num_owned_points(self) -> int:
        return self.num_points - self.num_ghost_points

    @property
    def num_ghost_points(self) -> int:
        return self.topology_dm.getLabel("firedrake_is_ghost").getStratumSize(1)

    def num_cells(self) -> int:
        return self.entity_count(self.dimension)

    def num_facets(self) -> int:
        return self.entity_count(self.dimension - 1)

    def num_faces(self):
        return self.entity_count(2)

    def num_edges(self):
        return self.entity_count(1)

    def num_vertices(self):
        return self.entity_count(0)

    def entity_count(self, dim):
        p_start, p_end = self.topology_dm.getDepthStratum(dim)
        num_points = p_end - p_start

        # if not include_ghost_points:
        #     ghost_label = self.topology_dm.getLabel("firedrake_is_ghost")
        #     ghost_indices = ghost_label.getStratumIS(1).indices
        #     # TODO: This is what ISGeneralFilter() does, but that is not exposed in petsc4py
        #     # https://petsc.org/release/manualpages/IS/ISGeneralFilter/
        #     num_ghost_points = sum((p_start <= ghost_indices) & (ghost_indices < p_end))
        #     num_points -= num_ghost_points

        return num_points

    @property
    def cell_label(self) -> int:
        return self.dimension

    @property
    def facet_label(self) -> int:
        return self.dimension - 1

    @property
    def edge_label(self) -> int:
        return 1

    @property
    def vertex_label(self) -> int:
        return 0

    @property
    @utils.deprecated_rename("cells.owned")
    def cell_set(self):
        return self.cells.owned

    @PETSc.Log.EventDecorator()
    @utils.deprecated(
        "Pass the subdomain ID directly to interpolate(..., subdomain_id=subdomain_id) "
        "or mesh.iter('cell', subdomain_id) instead."
    )
    def cell_subset(self, subdomain_id, all_integer_subdomain_ids=None):
        """Return the subdomain ID unchanged.

        This method is deprecated and will be removed. Pass the subdomain ID
        directly to ``interpolate(..., subdomain_id=subdomain_id)`` for
        interpolation, or use ``mesh.iter('cell', subdomain_id)`` for iteration.

        Parameters
        ----------
        subdomain_id : int | tuple[int, ...] | str
            The subdomain ID to return.
        all_integer_subdomain_ids : collections.abc.Iterable[int] | None
            This argument is ignored.

        Returns
        -------
        int, tuple of int, or str
            The subdomain ID.
        """
        return subdomain_id

    @cached_property
    def _interior_facet_cell_pairs(self):
        """Return the data on both sides of each interior facet whose two cells are known on this rank.

        Returns
        -------
        tuple
            ``((c0, c1), (lf0, lf1), (o0, o1))`` storing for each facet, the two adjacent cells,
            the local number of the facet in each cell, and the orientation of the facet relative to each cell.
        """
        facet_cells = self._support_dat("interior_facet", only_owned=False).data_ro_with_halos
        facet_numbers = self._interior_facet_local_numbers_dat.data_ro_with_halos
        facet_orientations = self._interior_facet_local_orientation_dat.data_ro_with_halos

        # Exclude facets at the outer edge of the halo
        facets_with_known_cells = (facet_cells != -1).all(axis=1)

        return (facet_cells[facets_with_known_cells].T, facet_numbers[facets_with_known_cells].T,
                facet_orientations[facets_with_known_cells].T)

    @cached_property
    def _cell_facet_adjacency(self):
        (c0, c1), (lf0, lf1), _ = self._interior_facet_cell_pairs
        shape = (self.num_cells(), self.ufl_cell().num_facets)
        neighbour_cell = np.full(shape, -1, dtype=IntType)
        neighbour_facet = np.full(shape, -1, dtype=IntType)
        neighbour_cell[c0, lf0], neighbour_cell[c1, lf1] = c1, c0
        neighbour_facet[c0, lf0], neighbour_facet[c1, lf1] = lf1, lf0
        return neighbour_cell, neighbour_facet

    @cached_property
    def cell_facet_neighbours_dat(self):
        """Return the neighbouring cell across each local facet of every cell.

        Returns
        -------
        pyop3.expr.tensor.dat.Dat
            A Dat over all cells on this rank (owned and ghost) with one entry for
            each local facet. Entry ``[c, i]`` is the Firedrake number of the cell
            that shares local facet ``i`` of cell ``c``, or ``-1`` where no
            neighbouring cell is present on this rank.
        """
        axes = op3.AxisTree.from_iterable([self.cells.as_axis(), self.ufl_cell().num_facets])

        return op3.Dat(
            axes,
            data=self._cell_facet_adjacency[0],
            name="cell-facet-neighbours-dat"
        )

    @cached_property
    def cell_facet_coord_transforms_dat(self):
        """Compute affine reference coordinate transforms between neighbouring cells across a given facet.

        For each cell `c` and local facet `i`, this method constructs the affine map

            X' = A[c,i] @ X + b[c,i],

        where `X` are reference coordinates of a point lying on facet `i` in cell `c`
        and `X'` are the coordinates of the same point expressed in neighbouring cell's
        reference frame.

        Returns
        -------
        tuple[pyop3.expr.tensor.dat.Dat, pyop3.expr.tensor.dat.Dat]
            (A_dat, b_dat) indexed are by Firedrake cell number (owned and ghost) and local facet number and
            store respectively the matrix and translation vector of each cell-to-cell reference coordinate transforms.
        """
        ref_cell = self.ufl_cell()
        num_facets = ref_cell.num_facets
        cell_dim = ref_cell.topological_dimension

        # Create local numpy buffers
        A_transform = np.full((self.num_cells(), num_facets, cell_dim, cell_dim), np.nan)
        b_transform = np.full((self.num_cells(), num_facets, cell_dim), np.nan)

        (c0, c1), (lf0, lf1), (o0, o1) = self._interior_facet_cell_pairs

        ref_cell = FIAT.ufc_cell(self.ufl_cell())
        A_table, b_table = ref_cell.facet_neighbour_coord_maps()

        A_transform[c0, lf0] = A_table[lf0, lf1, o0, o1]
        b_transform[c0, lf0] = b_table[lf0, lf1, o0, o1]
        A_transform[c1, lf1] = A_table[lf1, lf0, o1, o0]
        b_transform[c1, lf1] = b_table[lf1, lf0, o1, o0]

        A_axes = op3.AxisTree.from_iterable([self.cells.as_axis(), num_facets, cell_dim, cell_dim])
        b_axes = op3.AxisTree.from_iterable([self.cells.as_axis(), num_facets, cell_dim])

        cell_facet_A = op3.Dat(A_axes, data=A_transform, name="cell-facet-coord-transforms-A-dat")
        cell_facet_b = op3.Dat(b_axes, data=b_transform, name="cell-facet-coord-transforms-b-dat")

        return cell_facet_A, cell_facet_b

    @staticmethod
    @PETSc.Log.EventDecorator()
    def _set_partitioner(plex, distribute, partitioner_type=None):
        """Set partitioner for (re)distributing underlying plex over comm.

        Parameters
        ----------
        plex : petsc4py.PETSc.DMPlex
            The plex whose partitioner is to be set.
        distribute : bool | tuple[numpy.ndarray, numpy.ndarray]
            Boolean or (sizes, points)-tuple.  If (sizes, point)-
            tuple is given, it is used to set shell partition. If Boolean, no-op.
        partitioner_type : str | None
            Partitioner to be used: "chaco", "ptscotch", "parmetis",
            "shell", or `None` (unspecified). Ignored if the distribute parameter
            specifies the distribution.
        """
        if plex.comm.size == 1 or distribute is False:
            return
        partitioner = plex.getPartitioner()
        if distribute is True:
            if partitioner_type:
                if partitioner_type not in ["chaco", "ptscotch", "parmetis", "simple", "shell"]:
                    raise ValueError(
                        f"Unexpected partitioner_type: {partitioner_type}")
                if partitioner_type in ["chaco", "ptscotch", "parmetis"] and \
                        partitioner_type not in get_external_packages():
                    raise ValueError(
                        f"Unable to use {partitioner_type} as PETSc is not "
                        f"installed with {partitioner_type}."
                    )
                if partitioner_type == "chaco" and plex.isDistributed():
                    raise ValueError(
                        "Unable to use 'chaco' mesh partitioner, 'chaco' is a "
                        "serial partitioner, but the mesh is distributed."
                    )
            else:
                partitioner_type = DEFAULT_PARTITIONER

            partitioner.setType({
                "chaco": partitioner.Type.CHACO,
                "ptscotch": partitioner.Type.PTSCOTCH,
                "parmetis": partitioner.Type.PARMETIS,
                "shell": partitioner.Type.SHELL,
                "simple": partitioner.Type.SIMPLE
            }[partitioner_type])
        else:
            sizes, points = distribute
            partitioner.setType(partitioner.Type.SHELL)
            partitioner.setShellPartition(plex.comm.size, sizes, points)
        # Command line option `-petscpartitioner_type <type>` overrides.
        # partitioner.setFromOptions() is called from inside plex.setFromOptions().

    @PETSc.Log.EventDecorator()
    def _get_partitioner(self, plex):
        """Get partitioner actually used for (re)distributing underlying plex over comm."""
        return plex.getPartitioner()

    def mark_entities(self, tf, label_value, label_name=None):
        import firedrake.function as function

        if not isinstance(label_value, numbers.Integral):
            raise TypeError(f"label_value must be an integer: got {label_value}")
        if label_name and not isinstance(label_name, str):
            raise TypeError(f"label_name must be `None` or a string: got {label_name}")
        if label_name in ("depth",
                          "celltype",
                          "ghost",
                          "exterior_facets",
                          "interior_facets",
                          "firedrake_is_ghost"):
            raise ValueError(f"Label name {label_name} is reserved")
        if not isinstance(tf, function.CoordinatelessFunction):
            raise TypeError(f"tf must be an instance of CoordinatelessFunction: {type(tf)} is not CoordinatelessFunction")
        tV = tf.function_space()
        elem = tV.ufl_element()
        if tV.mesh() is not self:
            raise RuntimeError(f"tf must be defined on {self}: {tf.mesh()} is not {self}")
        if elem.reference_value_shape != ():
            raise RuntimeError(f"tf must be scalar: {elem.reference_value_shape} != ()")
        if elem.family() in {"Discontinuous Lagrange", "DQ"} and elem.degree() == 0:
            # cells
            height = 0
            label_name = label_name or dmcommon.CELL_SETS_LABEL
        elif (elem.family() == "HDiv Trace" and elem.degree() == 0 and self.cell_dimension() > 1) or \
                (elem.family() == "Lagrange" and elem.degree() == 1 and self.cell_dimension() == 1) or \
                (elem.family() == "Q" and elem.degree() == 2 and self.ufl_cell().cellname == "hexahedron"):
            # facets
            height = 1
            label_name = label_name or dmcommon.FACE_SETS_LABEL
        else:
            raise ValueError(f"indicator functions must be 'DP' or 'DQ' (degree 0) to mark cells and 'P' (degree 1) in 1D or 'HDiv Trace' (degree 0) in 2D or 3D to mark facets: got (family, degree) = ({elem.family()}, {elem.degree()})")
        plex = self.topology_dm
        if not plex.hasLabel(label_name):
            plex.createLabel(label_name)
        plex.clearLabelStratum(label_name, label_value)
        label = plex.getLabel(label_name)
        section = tV.dm.getLocalSection()
        array = tf.dat.data_ro_with_halos.real.astype(IntType)
        dmcommon.mark_points_with_function_array(plex, section, height, array, label, label_value)

    @cached_method()
    def _submesh_make_entity_entity_map(
        self,
        from_selector: str | int | tuple[int, ...],
        to_selector: str | int | tuple[int, ...],
        child_parent_map: bool,
    ):
        if child_parent_map:
            from_mesh = self
            to_mesh = self.submesh_parent
            plex_index_map = self._submesh_to_parent_plex_index_map
        else:
            from_mesh = self.submesh_parent
            to_mesh = self
            plex_index_map = self._parent_to_submesh_plex_index_map

        from_set = from_mesh._entity_axes(from_selector).as_axis()
        from_dm_idxs = from_mesh._entity_dm_indices(from_selector)
        from_numbering_sec = from_mesh._dm_to_entity_numbering_sec(from_selector)
        to_set = to_mesh._entity_axes(to_selector).as_axis()
        to_numbering_sec = to_mesh._dm_to_entity_numbering_sec(to_selector)

        subpoints = plex_index_map[from_dm_idxs][:, np.newaxis]  # arity 1 map between plex points
        values = dmcommon.renumber_map_fixed(subpoints, from_dm_idxs, from_numbering_sec, to_numbering_sec)
        to_label = to_set.component.label
        map_dat = op3.Dat(from_set, data=values.ravel())
        return op3.ScalarMap(
            {
                idict({from_set.label: from_set.component.label}): [
                    op3.TabulatedMapComponent(to_set.label, to_label, map_dat, label=to_label),
                ],
            },
        )

    @cached_property
    def _broken_facet_map(self) -> op3.Map:
        """Return the map from each interior facet of the parent mesh to its two copies in this mesh.

        :func:`~firedrake.mesh.submesh.BrokenMesh` replaces each facet of a broken surface with two
        exterior facets. Slot ``i`` of the map holds the copy that touches the
        parent cell ``support(facet)[i]``, so that the slots follow the two
        sides of the parent facet. A facet that is not broken has -1 in both slots.
        """
        parent = self.submesh_parent
        copies = self._entity_dm_indices("exterior_facet", force_return_array=True)
        facets = self._submesh_to_parent_plex_index_map[copies]
        broken = np.isin(facets, parent._entity_dm_indices("interior_facet", force_return_array=True))
        copies = dmcommon.section_offsets(self._dm_to_entity_numbering_sec("exterior_facet"), copies[broken])
        facets = dmcommon.section_offsets(parent._dm_to_entity_numbering_sec("interior_facet"), facets[broken])
        # Find the side of each copy from the parent cell that it touches.
        cells = self._support_dat("exterior_facet", only_owned=False).data_ro_with_halos.ravel()[copies]
        parent_cells = parent._old_to_new_cell_numbering[
            self._submesh_to_parent_plex_index_map[self._new_to_old_cell_numbering[cells]]
        ]
        parent_support = parent._support_dat("interior_facet", only_owned=False).data_ro_with_halos.reshape((-1, 2))
        sides = parent_support[facets] == parent_cells[:, np.newaxis]
        values = np.full_like(parent_support, -1)
        values[facets, sides.argmax(axis=1)] = copies
        with temp_internal_comm(self.comm) as icomm:
            invalid = not sides.any(axis=1).all() or np.count_nonzero(values >= 0) != copies.size
            if icomm.allreduce(invalid, op=MPI.LOR):
                raise ValueError("Broken facets could not be matched to distinct cells on the parent facet")

        from_set = parent._entity_axes("interior_facet").as_axis()
        to_set = self._entity_axes("exterior_facet").as_axis()
        to_label = to_set.component.label
        map_dat = op3.Dat(op3.AxisTree.from_iterable([from_set, 2]), data=values.ravel())
        component = op3.TabulatedMapComponent(to_set.label, to_label, map_dat, label=to_label)
        return op3.Map({idict({from_set.label: from_set.component.label}): [[component]]})

    def submesh_map_child_parent(self, source_integral_type, source_subset_points, reverse=False):
        """Return the map from submesh child entities to submesh parent entities or its reverse.

        Parameters
        ----------
        source_integral_type : str
            Integral type on the source mesh.
        source_subset_points : numpy.ndarray
            Subset points on the source mesh.
        reverse : bool
            If True, return the map from parent entities to child entities.

        Returns
        -------
        tuple
           (map from source to target, integral type on the target mesh, subset points on the target mesh).

        """
        if self.submesh_parent is None:
            raise RuntimeError("Must only be called on submesh")
        if reverse:
            source = self.submesh_parent
            target = self
        else:
            source = self
            target = self.submesh_parent
        target_dim = target.topology_dm.getDimension()
        source_dim = source.topology_dm.getDimension()
        if target_dim == source_dim:
            if source_integral_type == "cell":
                target_integral_type_temp = "cell"
            elif source_integral_type in ["interior_facet", "exterior_facet"]:
                target_integral_type_temp = "facet"
            else:
                raise NotImplementedError("Unsupported combination")
        elif target_dim - 1 == source_dim:
            if source_integral_type == "cell":
                target_integral_type_temp = "facet"
            else:
                raise NotImplementedError("Unsupported combination")
        elif target_dim == source_dim - 1:
            if source_integral_type in ["interior_facet", "exterior_facet"]:
                target_integral_type_temp = "cell"
            else:
                raise NotImplementedError("Unsupported combination")
        else:
            raise NotImplementedError("Unsupported combination")

        if target_integral_type_temp == "cell":
            # NOTE: we don't really use target_subset_points at all...
            if reverse:
                target_subset_points = self._submesh_points_from_parent(source_subset_points)
            else:
                target_subset_points = self._submesh_to_parent_plex_index_map[source_subset_points]
            target_integral_type = "cell"

        elif target_integral_type_temp == "facet":
            if reverse:
                target_subset_points = self._submesh_points_from_parent(source_subset_points)
            else:
                target_subset_points = self._submesh_to_parent_plex_index_map[source_subset_points]

            # It is possible for an exterior facet integral on the submesh to correspond to
            # and interior facet integral on the parent mesh (but never the other way around
            # or to a mix of facet types).
            # We don't know a priori what this type is so we instead detect it here.
            target_exterior_facets = np.intersect1d(
                target_subset_points, target._entity_dm_indices("exterior_facet")
            )
            with temp_internal_comm(self.comm) as icomm:
                includes_exterior_facets = icomm.allreduce(
                    target_exterior_facets.size > 0, MPI.LOR
                )

            target_interior_facets = np.intersect1d(
                target_subset_points, target._entity_dm_indices("interior_facet")
            )
            with temp_internal_comm(self.comm) as icomm:
                includes_interior_facets = icomm.allreduce(
                    target_interior_facets.size > 0, MPI.LOR
                )

            if includes_exterior_facets and includes_interior_facets:
                raise RuntimeError("Attempting to target a mix of interior and exterior facets")
            elif includes_exterior_facets:
                target_integral_type = "exterior_facet"
            elif includes_interior_facets:
                target_integral_type = "interior_facet"
            else:
                # should this ever happen? and could we just continue with an empty set if so?
                raise RuntimeError("Can not find a map from source to target.")
        else:
            raise NotImplementedError

        if (reverse and (source_integral_type, target_integral_type) == ("interior_facet", "exterior_facet")
                and self._splits_parent_points):
            map_ = self._broken_facet_map
        else:
            map_ = self._submesh_make_entity_entity_map(
                source_integral_type, target_integral_type, not reverse
            )
        return map_, target_integral_type, target_subset_points

    @cached_property
    def submesh_child_to_parent_map(self):
        if self.dimension != self.submesh_parent.dimension:
            raise NotImplementedError

        maps = [
            self._submesh_make_entity_entity_map(dim, dim, True)
            for dim in range(self.dimension)
        ]
        connectivity = op3.utils.merge_dicts(m.connectivity for m in maps)
        return op3.ScalarMap(connectivity)

    @cached_property
    def submesh_parent_to_child_map(self):
        if self.dimension != self.submesh_parent.dimension:
            raise NotImplementedError

        maps = [
            self._submesh_make_entity_entity_map(dim, dim, False)
            for dim in range(self.dimension)
        ]
        connectivity = op3.utils.merge_dicts(m.connectivity for m in maps)
        return op3.ScalarMap(connectivity)

    @cached_property
    def _submesh_to_parent_plex_index_map(self) -> npt.NDArray[np.integer[Any]]:
        """Return the parent point of each point in this mesh."""
        if self._submesh_parent_point_map is not None:
            return self._submesh_parent_point_map
        return self.topology_dm.getSubpointIS().indices

    def _submesh_points_from_parent(self, parent_points: np.ndarray) -> np.ndarray:
        """Find all child points of the given parent points.

        Parameters
        ----------
        parent_points : numpy.ndarray
            DMPlex points on the parent mesh.

        Returns
        -------
        numpy.ndarray
            DMPlex points on this mesh, including all copies of a split point.
        """
        return np.flatnonzero(np.isin(self._submesh_to_parent_plex_index_map, parent_points)).astype(IntType)

    @cached_property
    def _splits_parent_points(self) -> bool:
        """Whether a parent point has more than one child point, as in :func:`~firedrake.mesh.submesh.BrokenMesh`."""
        counts = np.bincount(self._submesh_to_parent_plex_index_map, minlength=self.submesh_parent.num_points)
        with temp_internal_comm(self.comm) as icomm:
            return icomm.allreduce(counts.max(initial=0) > 1, op=MPI.LOR)

    @cached_property
    def _parent_to_submesh_plex_index_map(self) -> npt.NDArray[np.integer[Any]]:
        """Return the child point of each point in the parent mesh.

        A value of -1 means that the parent point has no child point.

        Raises
        ------
        NotImplementedError
            If a parent point has more than one child point.
        """
        if self._splits_parent_points:
            raise NotImplementedError("A parent point maps to more than one child point")
        submesh_to_parent_map = self._submesh_to_parent_plex_index_map
        parent_to_submesh_map = np.full(self.submesh_parent.num_points, -1, dtype=IntType)
        parent_to_submesh_map[submesh_to_parent_map] = np.arange(submesh_to_parent_map.size, dtype=IntType)
        return parent_to_submesh_map

    def trans_mesh_entity_map(self, loop_index: MeshLoopIndex) -> tuple[op3.Index, str]:
        """Map an iteration index from a related mesh to this mesh.

        Parameters
        ----------
        loop_index : firedrake.mesh.topology.MeshLoopIndex
            Loop index that specifies the source mesh and entities.

        Returns
        -------
        tuple[pyop3.index_tree.tree.CalledMap, str]
            Index on this mesh and the target integral type. An index over
            parent interior facets can have the private target type
            ``"broken_facet"`` when it maps to two exterior facets created by
            :func:`~firedrake.mesh.submesh.BrokenMesh`.

        """
        base_mesh = loop_index.mesh
        base_integral_type = loop_index.integral_type
        base_plex_points = loop_index.dm_indices

        common = self.submesh_youngest_common_ancestor(base_mesh)
        if common is None:
            raise NotImplementedError(f"Currently only implemented for (sub)meshes in the same family: got {self} and {base_mesh}")
        elif base_mesh is self:
            raise NotImplementedError("Currently cannot return identity map")
        composed_map, integral_type, _ = self.submesh_map_composed(base_mesh, base_integral_type, base_plex_points)
        for entity_map in composed_map:
            if isinstance(entity_map, op3.Map):
                loop_index = entity_map(loop_index, label="sides")
                integral_type = "broken_facet"
            else:
                loop_index = entity_map(loop_index)
        return loop_index, integral_type


def plex_from_cell_list(dim, cells, coords, comm, name=None):
    """
    Create a DMPlex from a list of cells and coords.
    (Public interface to `_from_cell_list()`)

    Parameters
    ----------
    dim : int
        The topological dimension of the mesh.
    cells : :data:`numpy.typing.ArrayLike`
        The vertices of each cell.
    coords : :data:`numpy.typing.ArrayLike`
        The coordinates of each vertex.
    comm : mpi4py.MPI.Comm
        Communicator to build the mesh on. Must be a PyOP2 internal communicator.
    name : str | None
        Name of the plex.
    """
    # These types are /correct/, DMPlexCreateFromCellList wants int
    # and double (not PetscInt, PetscReal).
    with temp_internal_comm(comm) as icomm:
        if comm.rank == 0:
            cells = np.asarray(cells, dtype=np.int32)
            coords = np.asarray(coords, dtype=np.double)
            icomm.bcast(cells.shape, root=0)
            icomm.bcast(coords.shape, root=0)
            # Provide the actual data on rank 0.
            plex = PETSc.DMPlex().createFromCellList(dim, cells, coords, comm=comm)
        else:
            cell_shape = list(icomm.bcast(None, root=0))
            coord_shape = list(icomm.bcast(None, root=0))
            cell_shape[0] = 0
            coord_shape[0] = 0
            # Provide empty plex on other ranks
            # A subsequent call to plex.distribute() takes care of parallel partitioning
            plex = PETSc.DMPlex().createFromCellList(dim,
                                                     np.zeros(cell_shape, dtype=np.int32),
                                                     np.zeros(coord_shape, dtype=np.double),
                                                     comm=comm)
    if name is not None:
        plex.setName(name)
    return plex


# TODO: The interface isn't quite right here. These attributes are codependent.
# @op3.record.frozenrecord()
class MeshLoopIndex(op3.LoopContextFreeLoopIndex):
    """Object representing a loop over mesh entities.

    Users are not expected to instantiate this class directly. Instead they
    should use :meth:`firedrake.mesh.topology.AbstractMeshTopology.iter`.

    Parameters
    ----------
    iterset : pyop3.axis_tree.tree.IndexedAxisTree
        The pyop3 iteration set.
    mesh : firedrake.mesh.geometry.MeshGeometry
        The mesh being iterated over.
    integral_type : str
        The integral type (e.g. ``"cell"`` or ``"interior_facet_horiz"``).
    dm_indices : numpy.ndarray
        The DM indices represented by the iteration.
    include_ghosts : bool
        Is the iteration also over ghost points?

    """

    def __init__(
        self,
        iterset: op3.IndexedAxisTree,
        mesh: MeshGeometry,
        integral_type: str,
        dm_indices: np.ndarray | None,
        include_ghosts: bool,
    ) -> None:
        object.__setattr__(self, "mesh", mesh)
        object.__setattr__(self, "integral_type", integral_type)
        object.__setattr__(self, "dm_indices", dm_indices)
        object.__setattr__(self, "include_ghosts", include_ghosts)
        super().__init__(iterset)

    def __str__(self) -> str:
        # TODO: doesn't show plex_indices
        if hasattr(self, "mesh"):
            # with record_new this doesn't carry through (FIXME)
            return f"{self.mesh.name}.iter('{self.integral_type}')"
        else:
            return super().__str__()


def get_mesh_topologies(expr) -> frozenset[AbstractMeshTopology]:
    """Return all `AbstractMeshTopology` objects associated with the expression.

    This valuable as we often like to use the mesh topologies as 'heavy' caches.

    """
    # FIXME: This isn't valid for certain inputs (e.g. ZeroBaseForm) but this
    # is a very heavy-handed way to fix that
    try:
        return op3.collections.OrderedFrozenSet([d_.topology for d in ufl.domain.extract_domains(expr) for d_ in d])
    except:  # noqa: E722
        return ()
