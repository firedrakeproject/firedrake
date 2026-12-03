from __future__ import annotations

import dataclasses
import functools
import itertools
import numpy as np
from numpy.typing import ArrayLike
import ctypes
from contextlib import contextmanager
import os
import sys
from pyop3.cache import cached_on
import ufl
import finat.ufl
import FIAT
import weakref
from collections import OrderedDict, defaultdict
from collections.abc import Sequence, Generator, Callable
from ufl.classes import ReferenceGrad
from ufl.cell import CellSequence
from ufl.domain import extract_unique_domain, extract_domains
import enum
import numbers
from functools import cached_property
import abc
from immutabledict import immutabledict as idict
import firedrake_rtree
from textwrap import dedent
from pathlib import Path
import typing
import warnings
from typing import Any, Iterable
from typing import Literal

from pyop3.mpi import (
    MPI, COMM_WORLD, temp_internal_comm, collective
)
from pyop3.cache import with_self_heavy_cache, cached_method, cached_property_until, cached_method_until
import pyop3 as op3
from pyop3.utils import readonly
from finat.element_factory import as_fiat_cell
import petsctools
from petsctools import OptionsManager, get_external_packages

import firedrake.cython.dmcommon as dmcommon
from firedrake.cython.dmcommon import DistributedMeshOverlapType
import firedrake.extrusion_utils as eutils
import firedrake.cython.rtree as rtree
import firedrake.utils as utils
from firedrake.utils import IntType, IntType_c, RealType, RealType_c, as_ctypes
from firedrake.logging import logger
from firedrake.parameters import parameters
from firedrake.petsc import PETSc, DEFAULT_PARTITIONER
from firedrake.adjoint_utils import MeshGeometryMixin
from firedrake.exceptions import VertexOnlyMeshMissingPointsError, NonUniqueMeshSequenceError, FunctionMigrationError
import gem

try:
    import netgen
except ImportError:
    netgen = None
    ngsPETSc = None
# Only for docstring
import mpi4py  # noqa: F401


if typing.TYPE_CHECKING:
    from firedrake import CoordinatelessFunction, Function, Cofunction

    DimT = int | tuple[int, ...]
    """Type alias for mesh 'dims'."""


__all__ = [
    'Mesh', 'ExtrudedMesh', 'VertexOnlyMesh', 'RelabeledMesh',
    'SubDomainData', 'UNMARKED', 'DistributedMeshOverlapType',
    'DEFAULT_MESH_NAME', 'MeshGeometry', 'MeshTopology',
    'AbstractMeshTopology', 'ExtrudedMeshTopology', 'VertexOnlyMeshTopology',
    'MeshSequenceGeometry', 'MeshSequenceTopology',
    'Submesh'
]


_cells = {
    0: {0: "vertex"},
    1: {2: "interval"},
    2: {3: "triangle", 4: "quadrilateral"},
    3: {4: "tetrahedron", 6: "hexahedron"}
}


_supported_embedded_cell_types_and_gdims = [('interval', 2),
                                            ('interval', 3),
                                            ('triangle', 3),
                                            ("quadrilateral", 3),
                                            ("interval * interval", 3)]


UNMARKED = -1
"""A mesh marker that selects all entities that are not explicitly marked."""

DEFAULT_MESH_NAME = "firedrake_default"
"""The default name of the mesh."""

DISTRIBUTION_PARAMETERS_NOOP = {
    "partition": False,
    "overlap_type": (DistributedMeshOverlapType.NONE, 0),
}
"""Distribution parameters for derived meshes (RelabeledMesh/Submesh)."""

cached_property_until_topology_changes = cached_property_until(
    lambda self: self._topology_version
)


def cached_method_until_topology_changes(*args, **kwargs):
    """Decorator for caching methods that invalidate when the topology changes."""
    return cached_method_until(lambda self: self._topology_version, *args, **kwargs)


def _generate_default_submesh_name(name):
    """Generate the default submesh name from the mesh name.

    Parameters
    ----------
    name : str
        Name of the parent mesh.

    Returns
    -------
    str
        Default submesh name.

    """
    return "_".join([name, "submesh"])


def _generate_default_mesh_coordinates_name(name):
    """Generate the default mesh coordinates name from the mesh name.

    :arg name: the mesh name.
    :returns: the default mesh coordinates name.
    """
    return "_".join([name, "coordinates"])


def _generate_default_mesh_reference_coordinates_name(name):
    """Generate the default mesh reference coordinates name from the mesh name.

    :arg name: the mesh name.
    :returns: the default mesh reference coordinates name.
    """
    return "_".join([name, "reference_coordinates"])


def _generate_default_mesh_topology_name(name):
    """Generate the default mesh topology name from the mesh name.

    :arg name: the mesh name.
    :returns: the default mesh topology name.
    """
    return "_".join([name, "topology"])


def _generate_default_mesh_topology_distribution_name(comm_size, dist_param):
    """Generate the default mesh topology permutation name.

    :arg comm_size: the size of comm.
    :arg dist_param: the distribution_parameter dict.
    :returns: the default mesh topology distribution name.
    """
    return "_".join(["firedrake", "default",
                     str(comm_size),
                     str(dist_param["partition"]).replace(' ', ''),
                     str(dist_param["partitioner_type"]),
                     "(" + dist_param["overlap_type"][0].name + "," + str(dist_param["overlap_type"][1]) + ")"])


def _generate_default_mesh_topology_permutation_name(reorder):
    """Generate the default mesh topology permutation name.

    :arg reorder: the flag indicating if the reordering happened or not.
    :returns: the default mesh topology permutation name.
    """
    return "_".join(["firedrake", "default", str(reorder)])


@PETSc.Log.EventDecorator()
def _from_gmsh(filename, comm=None):
    """Read a Gmsh .msh file from `filename`.

    :kwarg comm: Optional communicator to build the mesh on (defaults to
        COMM_WORLD).
    """
    comm = comm or COMM_WORLD
    gmsh_plex = PETSc.DMPlex().createFromFile(filename, comm=comm)

    return gmsh_plex


@PETSc.Log.EventDecorator()
def _from_exodus(filename, comm):
    """Read an Exodus .e or .exo file from `filename`.

    :arg comm: communicator to build the mesh on.
    """
    plex = PETSc.DMPlex().createExodusFromFile(filename, comm=comm)

    return plex


@PETSc.Log.EventDecorator()
def _from_cgns(filename, comm):
    """Read a CGNS .cgns file from `filename`.

    :arg comm: communicator to build the mesh on.
    """
    plex = PETSc.DMPlex().createCGNSFromFile(filename, comm=comm)
    return plex


@PETSc.Log.EventDecorator()
def _from_triangle(filename, dim, comm):
    """Read a set of triangle mesh files from `filename`.

    :arg dim: The embedding dimension.
    :arg comm: communicator to build the mesh on.
    """
    basename, ext = os.path.splitext(filename)

    with temp_internal_comm(comm) as icomm:
        if icomm.rank == 0:
            try:
                facetfile = open(basename+".face")
                tdim = 3
            except FileNotFoundError:
                try:
                    facetfile = open(basename+".edge")
                    tdim = 2
                except FileNotFoundError:
                    facetfile = None
                    tdim = 1
            if dim is None:
                dim = tdim
            icomm.bcast(tdim, root=0)

            with open(basename+".node") as nodefile:
                header = np.fromfile(nodefile, dtype=np.int32, count=2, sep=' ')
                nodecount = header[0]
                nodedim = header[1]
                assert nodedim == dim
                coordinates = np.loadtxt(nodefile, usecols=list(range(1, dim+1)), skiprows=1, dtype=np.double)
                assert nodecount == coordinates.shape[0]

            with open(basename+".ele") as elefile:
                header = np.fromfile(elefile, dtype=np.int32, count=2, sep=' ')
                elecount = header[0]
                eledim = header[1]
                eles = np.loadtxt(elefile, usecols=list(range(1, eledim+1)), dtype=np.int32, skiprows=1)
                assert elecount == eles.shape[0]

            cells = list(map(lambda c: c-1, eles))
        else:
            tdim = icomm.bcast(None, root=0)
            cells = None
            coordinates = None
        plex = plex_from_cell_list(tdim, cells, coordinates, comm)

        # Apply boundary IDs
        if icomm.rank == 0:
            facets = None
            try:
                header = np.fromfile(facetfile, dtype=np.int32, count=2, sep=' ')
                edgecount = header[0]
                facets = np.loadtxt(facetfile, usecols=list(range(1, tdim+2)), dtype=np.int32, skiprows=0)
                assert edgecount == facets.shape[0]
            finally:
                facetfile.close()

            if facets is not None:
                vStart, vEnd = plex.getDepthStratum(0)   # vertices
                for facet in facets:
                    bid = facet[-1]
                    vertices = list(map(lambda v: v + vStart - 1, facet[:-1]))
                    join = plex.getJoin(vertices)
                    plex.setLabelValue(dmcommon.FACE_SETS_LABEL, join[0], bid)

    return plex


def plex_from_cell_list(dim, cells, coords, comm, name=None):
    """
    Create a DMPlex from a list of cells and coords.
    (Public interface to `_from_cell_list()`)

    :arg dim: The topological dimension of the mesh
    :arg cells: The vertices of each cell
    :arg coords: The coordinates of each vertex
    :arg comm: communicator to build the mesh on. Must be a PyOP2 internal communicator
    :kwarg name: name of the plex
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
    should use :meth:`firedrake.mesh.AbstractMeshTopology.iter`.

    Parameters
    ----------
    iterset : pyop3.IndexedAxisTree
        The pyop3 iteration set.
    mesh : firedrake.mesh.MeshGeometry
        The mesh being iterated over.
    integral_type : str
        The integral type (e.g. ``"cell"`` or ``"interior_facet_horiz"``).
    dm_indices : numpy.ndarray
        The DM indices represented by the iteration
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


class AbstractMeshTopology(abc.ABC):
    """A representation of an abstract mesh topology without a concrete
        PETSc DM implementation"""

    counter = itertools.count()

    def __init__(self, topology_dm, name, reorder, sfXB, perm_is, distribution_name, permutation_name, comm, submesh_parent=None):
        """Initialise a mesh topology.

        Parameters
        ----------
        topology_dm : PETSc.DMPlex or PETSc.DMSwarm
            `PETSc.DMPlex` or `PETSc.DMSwarm` representing the mesh topology.
        name : str
            Name of the mesh topology.
        reorder : bool
            Whether to reorder the mesh entities.
        sfXB : PETSc.PetscSF
            `PETSc.SF` that pushes forward the global point number
            slab ``[0, NX)`` to input (naive) plex (only significant when
            the mesh topology is loaded from file and only passed from inside
            `~.CheckpointFile`).
        perm_is : PETSc.IS
            `PETSc.IS` that is used as ``_dm_renumbering``; only
            makes sense if we know the exact parallel distribution of ``plex``
            at the time of mesh topology construction like when we load mesh
            along with its distribution. If given, ``reorder`` param will be ignored.
        distribution_name : str
            Name of the parallel distribution; if `None`, automatically generated.
        permutation_name : str
            Name of the entity permutation (reordering); if `None`, automatically generated.
        comm : mpi4py.MPI.Comm
            Communicator.
        submesh_parent: AbstractMeshTopology
            Submesh parent.

        """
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
        """Distribute the mesh toplogy."""
        pass

    @abc.abstractmethod
    def _add_overlap(self):
        """Add overlap."""
        pass

    @cached_method_until_topology_changes()
    def get_work_function_cache(self, ufl_element):
        """Get the cache for work functions.

        :arg mesh: The mesh to use.
        :arg ufl_element: The ufl element, used as a key.
        :returns: A dict.

        :class:`.FunctionSpace` objects sharing the same UFL element (and
        therefore comparing equal) share a work function cache.
        """
        return {}

    def get_max_work_functions(self, V):
        """Get the maximum number of work functions.

        :arg V: The function space to get the number of work functions for.
        :returns: The maximum number of work functions.

        This number is shared between all function spaces with the same
        :meth:`~.FunctionSpace.ufl_element` and
        :meth:`firedrake.functionspaceimpl.FunctionSpace.mesh`.

        The default is 25 work functions per function space.  This can be
        set using :func:`set_max_work_functions`.
        """
        return self._max_work_functions.get(V.ufl_element(), 25)

    def set_max_work_functions(self, V, val):
        """Set the maximum number of work functions.

        :arg V: The function space to set the number of work functions
            for.
        :arg val: The new maximum number of work functions.

        This number is shared between all function spaces with the same
        :meth:`~.FunctionSpace.ufl_element` and
        :meth:`firedrake.functionspaceimpl.FunctionSpace.mesh`.
        """
        self._max_work_functions[V.ufl_element()] = val

    # {{{ axis trees

    @cached_property_until_topology_changes
    def flat_points(self):
        # NOTE: In serial the point SF isn't set up in a valid state so we do this. It
        # would be nice to avoid this branch.
        if self.comm.size > 1:
            point_sf = self.topology_dm.getPointSF()
        else:
            point_sf = op3.local_sf(self.num_points, self.comm).sf

        point_sf_renum = op3.sf.renumber_petsc_sf(point_sf, self._new_to_old_point_numbering)
        point_sf_renum = op3.StarForest(point_sf_renum, self.comm)

        # TODO: Allow the label here to be None
        return op3.Axis(
            [op3.AxisComponent(self.num_points, sf=point_sf_renum)],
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
            if isinstance(self, ExtrudedMeshTopology):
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
                if isinstance(self, ExtrudedMeshTopology):
                    # TODO: arguably over fussy
                    raise TypeError(
                        "Cannot use 'exterior_facets' for extruded meshes, use 'exterior_facets_vert', "
                        "'exterior_facets_top' or 'exterior_facets_bottom' instead"
                    )
                else:
                    numbering_sec = self._dm_to_entity_numbering_sec(stratum=self.dimension-1)
                    label = self.facet_label

            case "interior_facet":
                if isinstance(self, ExtrudedMeshTopology):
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
                assert isinstance(self, ExtrudedMeshTopology)
                dm_idxs = utils.safe_is(
                    self.topology_dm.getLabel("base_exterior_facets").getStratumIS(1)
                ).indices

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
                dm_idxs = utils.safe_is(
                    self.topology_dm.getLabel("base_interior_facets").getStratumIS(1)
                ).indices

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
        dm_idxs = utils.safe_is(
            self.topology_dm.getLabel("base_dim").getStratumIS(base_dim)
        ).indices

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
    def _new_to_old_interior_facet_numbering(self) -> np.ndarray[IntType]:
        old_to_new_numbering = dmcommon.section_offsets(
            self._dm_to_entity_numbering_sec("interior_facet"),
            self._entity_dm_indices("interior_facet"),
        )
        return utils.invert(old_to_new_numbering)

    @property
    def _new_to_old_exterior_facet_numbering(self) -> np.ndarray[IntType]:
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
        """Returns a :class:`pyop3.Dat` that maps from a cell index to the local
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
        all_integer_subdomain_ids: Iterable[int] | None = None,
        intersect_meshes=None,
        include_ghosts: bool = False,
    ) -> MeshLoopIndex:
        """Iterate over the mesh.

        Parameters
        ----------
        integral_type
            The type of the integral (should be a valid UFL measure).
        subdomain_id
            The subdomain of the mesh to iterate over.
            Either an integer, an iterable of integers or the special
            subdomains ``"everywhere"`` or ``"otherwise"``.
        all_integer_subdomain_ids
            Information to interpret the
            ``"otherwise"`` subdomain.  ``"otherwise"`` means all
            entities not explicitly enumerated by the integer
            subdomains provided here.  For example, if
            all_integer_subdomain_ids is empty, then ``"otherwise" ==
            "everywhere"``.  If it contains ``(1, 2)``, then
            ``"otherwise"`` is all entities except those marked by
            subdomains 1 and 2.  This should be a dict mapping
            ``integral_type`` to the explicitly enumerated subdomain ids.
        intersect_meshes
            Other meshes to intersect the iteration set with.
        include_ghosts
            Should the iteration include ghost points?

        Returns
        -------
        pyop3.LoopIndex
            A loop index object representing the iteration that can be used
            inside a `pyop3.Loop`.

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
                intersect_idxs = b._parent_to_submesh_plex_index_map[intersect_idxs]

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
                            utils.safe_is(self.topology_dm.getStratumIS(dmlabel_name, subdomain_id_)).indices,
                        )
                    matching_indices = np.setdiff1d(iterset_dm_idxs, dm_idxs_to_exclude, assume_unique=True)
                else:
                    matching_indices = utils.safe_is(
                        self.topology_dm.getStratumIS(dmlabel_name, subdomain_id)
                    ).indices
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
        ghost_idxs = utils.safe_is(
            self.topology_dm.getLabel("firedrake_is_ghost").getStratumIS(1)
        ).indices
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
        index : pyop3.Index
            Index representing an iteration over some mesh entity. This will be
            either a :class:`pyop3.LoopIndex`, or another :class:`pyop3.CalledMap`
            (if composing maps).
        **kwargs
            Extra keyword arguments are passed to the :class:`pyop3.CalledMap`
            constructor.

        Returns
        -------
        pyop3.CalledMap
            An object representing the closure of the provided index.

        """
        # Adding the 'closure' label here is a bit of a hack to make sure we
        # can detect which axis is generated in the packed axis trees.
        return self._closure_map(index, label="closure", **kwargs)

    @cached_property
    def _closure_sizes(self) -> idict[idict]:
        """
        Examples
        --------
        UFCInterval:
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
        """The pyop3 map storing the closure of mesh entities."""
        # NOTE: This is very similar to what we do for supports
        # TODO: For the moment we only support cell closures. This is because we
        # specially reorder them to ensure a consistent ordering. To have non-cell
        # closures we would have to have a different strategy.
        from_dim = self.cell_label

        map_components = defaultdict(list)
        for to_dim, size in self._closure_sizes[from_dim].items():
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

        Return
        ------
        immutabledict.immutabledict
            Mapping from target "dim" (e.g. edge or vertex labels) to
            :class:`pyop3.Dat`\s containing the per-entity mapping.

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
            to_dim_closures = self._renumber_map_fixed(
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
        orientation (see :method:`_flat_dm_closures_oriented`), nor have they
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
            return self._flat_cell_closures_extruded
        elif self.ufl_cell() == ufl.hexahedron:
            return dmcommon.flat_cell_closures_hex(self)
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
    def _is_simply_periodic(self) -> bool:
        # DMPlex has a simplistic view of periodicity where it assumes that the
        # periodic boundaries are axis-aligned. More complicated periodicity is
        # of course possible - it's just a different topology - but we don't know
        # how to permute cell closures to be able to orient them without
        # transformations, like hexes.
        return any(c >= 0 for c, _, _ in self.topology_dm.getPeriodicity())

    @property
    def _is_globally_orientable(self) -> bool:
        """Whether the mesh can be given a globally consistent orientation."""
        # We can't orient complex periodic or hex meshes
        return not (
            (self.topology_dm.getCoordinatesLocalized() and not self._is_simply_periodic)
            or self.ufl_cell() == ufl.hexahedron
        )

    @cached_method_until_topology_changes()
    def _flat_dm_closures_oriented(self, dim: DimT) -> np.ndarray:
        """Return the oriented DM points in the closure of each cell.

        In comparison with :method:`_flat_dm_closures`, the closure array
        has been permuted to ensure that the orientation of shared faces are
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
    def _flat_cell_closures_extruded(self):
        assert self.extruded
        if self._base_mesh.ufl_cell() == ufl.interval:
            # 5----4----6
            # |         |
            # 7    0    8
            # |         |
            # 2----1----3

            # and we want things split by entity type (0,0), (0,1) etc:
            #
            # 1----7----3
            # |         |
            # 4    8    5
            # |         |
            # 0----6----2
            #
            # this is step 2
            closure_perm = utils.invert(np.asarray([8, 6, 0, 2, 7, 1, 3, 4, 5], dtype=IntType))

            # copied from mydemo.py
            # interval x interval
            
                        # 2----6----4
                        # |         |
                        # 7    0    8
                        # |         |
                        # 1----5----3
            
                        # and we want things split by entity type (0,0), (0,1) etc:
                        #
                        # 1----7----3
                        # |         |
                        # 4    8    5
                        # |         |
                        # 0----6----2

        elif self._base_mesh.ufl_cell() == ufl.triangle:
            # I know the PETSc numbering...

            #
            #           6
            #          /.\
            #         / . \
            #        /  .  \
            #      17   .  15
            #      /  (20)   \
            #     /     8     \
            #    /      .      \
            #   2------13-------4
            #   |       .       |
            #   | (11) (5) (10) |
            #   |      . .      |
            #   |     .   .     |
            #  18    .  9  .   19
            #   |  (16)    (14) |
            #   |  .   (7)   .  |
            #   | .           . |
            #   |.             .|
            #   1------12-------3
            #
            #          (cell=0)
            #
            # fiat:
            #           5
            #          /.\
            #         / . \
            #        /  .  \
            #      14   .  13
            #      /   (8)   \
            #     /    19     \
            #    /      .      \
            #   1------12-------3
            #   |       .       |
            #   | (17) (4) (16) |
            #   |      . .      |
            #   |     .   .     |
            #   6    . 15  .    7
            #   |  (11)    (10)  |
            #   |  .  (18)   .  |
            #   | .           . |
            #   |.             .|
            #   0-------9-------2
            #
            #          (cell=20)
            closure_perm = utils.invert(np.asarray([20, 18, 9, 10, 11,  0,  2,  4, 19, 12, 13, 14,  1,  3, 5, 15, 16, 17, 6,7, 8], dtype=IntType))


        elif self._base_mesh.ufl_cell() == ufl.quadrilateral:
            # TODO: update FIAT numbering given DM
            # FIAT
            #
            #          1---------19----------7
            #         /.                    /|
            #        / .                   / |
            #      13  .      25         15  |
            #      /  (8)      (23)      /   11
            #     /    .                /    |
            #    3---------17----------5     |
            #    |     .               |  21 |
            #    |(20)(0). . . .(18) . | . . 6
            #    |    .                |    /
            #    9   .     22         10   /
            #    | (12)     (24)       |  14
            #    | .                   | /
            #    |.                    |/
            #    2---------16----------4
            
            # (cell=26)
            #
            # DMPlex
            #
            
            
            #          2---------20----------6
            #         /.                    /|
            #        / .                   / |
            #      16  .      10         18  |
            #      / (23)      (13)      /   25
            #     /    .                /    |
            #    4---------22----------8     |
            #    |     .               |  12 |
            #    |(11)(1). . . .(19) . | . . 5
            #    |    .                |    /
            #   24   .      14         26  /
            #    | (15)     (9)        |  17
            #    | .                   | /
            #    |.                    |/
            #    3---------21----------7
            
            # (cell = 0
            #

            dm_fiat_pt_map = np.asarray(
                [
                    26,  # cell
                    # 2, 0, 3, 1, 7, 5, 6, 4,  # vertices
                    # 2, 3, 0, 1, 6, 7, 4, 5,  # vertices
                    0, 1, 2, 3, 6, 7, 4, 5,  # vertices
                    24, 25,
                    20, 22, 23, 21,
                    # 12, 13, 14, 15, 18, 19, 16, 17,
                    # 12, 13, 14, 15, 16, 17, 18, 19,
                    # 12, 16, 15, 19, 13, 17, 14, 18,
                    12, 16, 14, 18, 15, 19, 13, 17,
                    8, 9, 11, 10,
                ], dtype=int)

            dm_cell_closure = np.asarray([0, 9, 15, 21, 17, 19,  1,  3,  7,  5, 10, 16, 22, 18, 20,  2,  4,  8,  6, 11, 14, 12, 13, 23, 24, 26, 25])
            closure_perm = utils.invert(dm_fiat_pt_map[dm_cell_closure])

        else:
            raise NotImplementedError("TODO extrusion of this type not yet supported")

        flat_fiat_closures = np.empty((self.num_cells(), sum(self._closure_sizes[self.cell_label].values())), dtype=IntType)
        for cell in range(self.num_cells()):
            closure, _ = self.topology_dm.getTransitiveClosure(cell)

            # cython + dispatch on cell type on the outside
            # TODO: we assume here that we don't get single cell periodic things that aren't quads
            if self._base_mesh.ufl_cell() == ufl.quadrilateral:
                # default closure order for extruded quads:
                #
                #         15---------14---------18
                #         /.                    /|
                #        / .                   / |
                #      11  .      10         13  |
                #      / (23)      (22)      /   26
                #     /    .                /    |
                #   16---------12---------17     |
                #    |     .               |  21 |
                #    |(19)(6). . . . (5) . | . . 9
                #    |    .                |    /
                #   24   .      20         25  /
                #    | (2)      (1)        |  4
                #    | .                   | /
                #    |.                    |/
                #    7----------3----------8
                # (cell = 0

                if closure.size == 27:
                    ...
                elif closure.size == 19:  # bug with duplicate
                    x_periodicity, y_periodicity, z_periodicity = dmcommon._get_periodicity(self.topology_dm)
                    (_, x_unit_periodic) = x_periodicity
                    (_, y_unit_periodic) = y_periodicity
                    (zp, z_unit_periodic) = z_periodicity
                    if x_unit_periodic:
                        # new numbering:
                        #          2---------11----------2
                        #         /.                    /|
                        #        / .                   / |
                        #      15  .       6         15  |
                        #      / (16)       (7)      /   16
                        #     /    .                /    |       (try rotating it)
                        #    4---------13----------4     |
                        #    |     .               |  9  |
                        #    | (9)(1). . . .(10) . | . . 1
                        #    |    .                |    /
                        #   17   .      8          17  /
                        #    |(14)       (5)       |  14
                        #    | .                   | /
                        #    |.                    |/
                        #    3---------12----------3   (cell=0)
                        # and the closure:
                        #         11----------8---------11
                        #         /.                    /|
                        #        / .                   / |
                        #       9  .       7          9  |
                        #      / (15)      (13)      /   15
                        #     /    .                /    |
                        #   12---------10---------12     |
                        #    |     .               |  14 |
                        #    |(14)(5). . . . (2) . | . . 5
                        #    |    .                |    /
                        #   16   .      11         16  /
                        #    | (3)       (1)       |  3
                        #    | .                   | /
                        #    |.                    |/
                        #    6----------4----------6
                        new_closure = np.empty(27, dtype=closure.dtype)
                        # good
                        new_closure[0] = closure[0]
                        new_closure[1] = closure[1]
                        # <bottom edges>
                        new_closure[2] = closure[2]  # think yes
                        new_closure[3] = closure[3]  # think no
                        new_closure[4] = closure[4]
                        new_closure[5] = closure[3]
                        # </bottom edges>
                        # <bottom verts> good
                        new_closure[6] = closure[5]
                        new_closure[7] = closure[6]
                        new_closure[8] = closure[6]
                        new_closure[9] = closure[5]
                        # </bottom verts>
                        # good
                        new_closure[10] = closure[7]
                        # <top edges>
                        new_closure[11] = closure[8]
                        new_closure[12] = closure[9] # think yes
                        new_closure[13] = closure[10]
                        new_closure[14] = closure[9] # think yes
                        # </top edges>
                        # <top verts> good
                        new_closure[15] = closure[11]
                        new_closure[16] = closure[12]
                        new_closure[17] = closure[12]
                        new_closure[18] = closure[11]
                        # </top verts>
                        # <vertical facets> good
                        new_closure[19] = closure[13]
                        new_closure[20] = closure[14]
                        new_closure[21] = closure[15]
                        new_closure[22] = closure[14]
                        # </vertical facets>
                        # <vertical edges> good
                        new_closure[23] = closure[17]
                        new_closure[24] = closure[18]
                        new_closure[25] = closure[18]
                        new_closure[26] = closure[17]
                        # </vertical edges>
                        closure = new_closure
                    elif y_unit_periodic:
                        new_closure = np.empty(27, dtype=closure.dtype)
                        new_closure[0] = closure[0]
                        new_closure[1] = closure[1]
                        # <bottom edges>
                        new_closure[2] = closure[2]  # correct
                        new_closure[3] = closure[3]  # correct?
                        new_closure[4] = closure[3]
                        new_closure[5] = closure[4]
                        # </bottom edges>
                        # <bottom verts> good
                        new_closure[6] = closure[5]
                        new_closure[7] = closure[6]
                        new_closure[8] = closure[6]
                        new_closure[9] = closure[5]
                        # </bottom verts>
                        # good
                        new_closure[10] = closure[7]
                        # <top edges>
                        new_closure[11] = closure[8]  # correct
                        new_closure[12] = closure[9]
                        new_closure[13] = closure[9]
                        new_closure[14] = closure[10]  # correct
                        # </top edges>
                        # <top verts> good
                        new_closure[15] = closure[11]
                        new_closure[16] = closure[12]
                        new_closure[17] = closure[12]
                        new_closure[18] = closure[11]
                        # </top verts>
                        # <vertical facets>
                        new_closure[19] = closure[13]
                        new_closure[20] = closure[14]
                        new_closure[21] = closure[14]
                        new_closure[22] = closure[16]
                        # </vertical facets>
                        # <vertical edges> good
                        new_closure[23] = closure[17]
                        new_closure[24] = closure[18]
                        new_closure[25] = closure[18]
                        new_closure[26] = closure[17]
                        # </vertical edges>
                        closure = new_closure
                    elif zp and z_unit_periodic:
                        raise NotImplementedError
                else:
                    raise NotImplementedError

            # take along axis...
            flat_fiat_closures[cell] = closure[closure_perm]
        return flat_fiat_closures

    @cached_property
    def _cell_closure_perms_extruded(self) -> idict:
        """The permutations that orient the cell closures of an extruded mesh."""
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

    def _renumber_map_fixed(
        self,
        map_data: np.ndarray,
        from_dm_indices: np.ndarray | slice,
        from_numbering_sec: PETSc.Section,
        to_numbering_sec: PETSc.Section,
    ):
        """
        Parameters
        ----------
        map_data
            Array of points (plex numbering)
        """
        if isinstance(from_dm_indices, slice):
            from_dm_indices = range(from_dm_indices.start, from_dm_indices.stop)

        map_data_renum = np.empty_like(map_data)
        for i, (from_pt, to_pts) in enumerate(zip(from_dm_indices, map_data, strict=True)):
            from_pt = from_dm_indices[i]
            from_pt_renum = from_numbering_sec.getOffset(from_pt)
            for j, to_pt in enumerate(to_pts):
                if to_pt == -1:
                    to_pt_renum = -1
                else:
                    to_pt_renum = to_numbering_sec.getOffset(to_pt)
                map_data_renum[from_pt_renum, j] = to_pt_renum
        # return readonly(map_data_renum)
        return map_data_renum  # FIXME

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
        if isinstance(self, ExtrudedMeshTopology):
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
        arity: numbers.Integral | None,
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
            return self._renumber_map_fixed(
                map_, from_plex_indices, from_numbering_sec, to_numbering_sec
            )
        else:
            raise NotImplementedError
            map_ = self._memoize_map_ragged(map_func, _from_selector, _to_selector)

    def _memoize_map_fixed(
        self,
        map_func,
        arity: numbers.Integral,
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
        """The MPI communicator this mesh is built on (an mpi4py object)."""
        return self.comm

    @cached_property_until_topology_changes
    def point_sf(self) -> op3.StarForest:
        if self.comm.size == 1:
            return op3.sf.local_sf(self.num_points, self.comm)
        else:
            return op3.StarForest(self.topology_dm.getPointSF(), self.num_points)

    @property
    def topology(self):
        """The underlying mesh topology object."""
        return self

    @property
    def topological(self):
        """Alias of topology.

        This is to ensure consistent naming for some multigrid codes."""
        return self

    @property
    def _topology_dm(self):
        """Alias of topology_dm"""
        from warnings import warn
        warn("_topology_dm is deprecated (use topology_dm instead)", DeprecationWarning, stacklevel=2)
        return self.topology_dm

    def ufl_cell(self):
        """The UFL :class:`~ufl.classes.Cell` associated with the mesh.

        .. note::

            By convention, the UFL cells which specifically
            represent a mesh topology have geometric dimension equal their
            topological dimension. This is true even for immersed manifold
            meshes.

        """
        return self._ufl_cell

    def ufl_mesh(self):
        """The UFL :class:`~ufl.classes.Mesh` associated with the mesh.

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
        """All DM.PolytopeTypes of cells in the mesh."""
        pass

    @property
    @abc.abstractmethod
    def entity_orientations(self):
        """2D array of entity orientations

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
        """Returns the number of DoFs per plex entity for each stratum,
        i.e. [#dofs / plex vertices, #dofs / plex edges, ...].

        :arg entity_dofs: FInAT element entity DoFs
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
        """Returns the cell dimension."""
        return self.ufl_cell().topological_dimension

    def facet_dimension(self):
        """Returns the facet dimension."""
        # Facets have co-dimension 1
        return self.ufl_cell().topological_dimension - 1

    @abc.abstractmethod
    def mark_entities(self, tf, label_value, label_name=None):
        """Mark selected entities.

        :arg tf: The :class:`.CoordinatelessFunction` object that marks
            selected entities as 1. f.function_space().ufl_element()
            must be "DP" or "DQ" (degree 0) to mark cell entities and
            "P" (degree 1) in 1D or "HDiv Trace" (degree 0) in 2D or 3D
            to mark facet entities.
            Can use "Q" (degree 2) functions for 3D hex meshes until
            we support "HDiv Trace" elements on hex.
        :arg lable_value: The value used in the label.
        :arg label_name: The name of the label to store entity selections.

        All entities must live on the same topological dimension. Currently,
        one can only mark cell or facet entities.
        """
        pass

    @cached_property
    def extruded_periodic(self) -> bool:
        return isinstance(self, ExtrudedMeshTopology) and self.periodic

    def __iter__(self):
        yield self

    def unique(self):
        return self

    # submesh

    @cached_property
    def submesh_ancestors(self):
        """Tuple of submesh ancestors."""
        if self.submesh_parent:
            return (self, ) + self.submesh_parent.submesh_ancestors
        else:
            return (self, )

    def submesh_youngest_common_ancestor(self, other):
        """Return the youngest common ancestor of self and other.

        Parameters
        ----------
        other : AbstractMeshTopology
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
        other : AbstractMeshTopology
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

    def trans_mesh_entity_map(self, iteration_spec):
        """Create entity-entity (composed) map from base_mesh to `self`.

        Parameters
        ----------
        base_mesh : AbstractMeshTopology
            Base mesh topology.
        base_integral_type : str
            Integral type on ``base_mesh``.
        base_subdomain_id : int
            Subdomain ID on ``base_mesh``.
        base_all_integer_subdomain_ids : tuple
            ``all_integer_subdomain_ids`` corresponding to ``base_mesh`` and ``base_integral_type``.

        Returns
        -------
        tuple
            `tuple` of `op2.ComposedMap` from base_mesh to `self` and integral_type on `self`.

        """
        raise NotImplementedError(f"Not implemented for {type(self)}")

    def _register_function(self, function: "CoordinatelessFunction | Cofunction") -> None:
        """Method for registering a function defined on a mesh topology.

        Unless the topology is bound to change, the function does not need to be registered at the topology-level.

        Parameters
        ----------
        function
            The function to register.
        """


class MeshTopology(AbstractMeshTopology):
    """A representation of mesh topology implemented on a PETSc DMPlex."""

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
    ):
        """Initialise a mesh topology.

        Parameters
        ----------
        plex : PETSc.DMPlex
            `PETSc.DMPlex` representing the mesh topology.
        name : str
            Name of the mesh topology.
        reorder : bool
            Whether to reorder the mesh entities.
        distribution_parameters : dict
            Options controlling mesh distribution; see `Mesh` for details.
        sfXB : PETSc.PetscSF
            `PETSc.SF` that pushes forward the global point number
            slab ``[0, NX)`` to input (naive) plex (only significant when
            the mesh topology is loaded from file and only passed from inside
            `~.CheckpointFile`).
        perm_is : PETSc.IS
            `PETSc.IS` that is used as ``_dm_renumbering``; only
            makes sense if we know the exact parallel distribution of ``plex``
            at the time of mesh topology construction like when we load mesh
            along with its distribution. If given, ``reorder`` param will be ignored.
        distribution_name : str
            Name of the parallel distribution; if `None`, automatically generated.
        permutation_name : str
            Name of the entity permutation (reordering); if `None`, automatically generated.
        submesh_parent: MeshTopology
            Submesh parent.
        comm : mpi4py.MPI.Comm
            Communicator.

        """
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
        """All DM.PolytopeTypes of cells in the mesh."""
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
        """Returns a :class:`pyop3.Dat` that maps from a cell index to the local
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
        return self._flat_dm_closures_oriented(self.cell_label)[self._new_to_old_cell_numbering]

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
        subdomain_id : int, tuple of int, or str
            The subdomain ID to return.
        all_integer_subdomain_ids : collections.abc.Iterable of int or None
            This argument is ignored.

        Returns
        -------
        int, tuple of int, or str
            The subdomain ID.
        """
        return subdomain_id

    @staticmethod
    @PETSc.Log.EventDecorator()
    def _set_partitioner(plex, distribute, partitioner_type=None):
        """Set partitioner for (re)distributing underlying plex over comm.

        :arg distribute: Boolean or (sizes, points)-tuple.  If (sizes, point)-
            tuple is given, it is used to set shell partition. If Boolean, no-op.
        :kwarg partitioner_type: Partitioner to be used: "chaco", "ptscotch", "parmetis",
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
        values = self._renumber_map_fixed(subpoints, from_dm_idxs, from_numbering_sec, to_numbering_sec)
        to_label = to_set.component.label
        map_dat = op3.Dat(from_set, data=values.ravel())
        return op3.ScalarMap(
            {
                idict({from_set.label: from_set.component.label}): [
                    op3.TabulatedMapComponent(to_set.label, to_label, map_dat, label=to_label),
                ],
            },
        )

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
                target_subset_points = self._parent_to_submesh_plex_index_map[source_subset_points]
            else:
                target_subset_points = self._submesh_to_parent_plex_index_map[source_subset_points]
            target_integral_type = "cell"

        elif target_integral_type_temp == "facet":
            if reverse:
                target_subset_points = self._parent_to_submesh_plex_index_map[source_subset_points]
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
    def _submesh_to_parent_plex_index_map(self) -> np.ndarray[IntType]:
        return self.topology_dm.getSubpointIS().indices

    @cached_property
    def _parent_to_submesh_plex_index_map(self) -> np.ndarray[IntType]:
        """

        Points that are not present in ``self`` are given as '-1's.

        """
        submesh_to_parent_map = self._submesh_to_parent_plex_index_map
        parent_to_submesh_map = np.full(self.submesh_parent.num_points, -1, dtype=IntType)
        parent_to_submesh_map[submesh_to_parent_map] = np.arange(submesh_to_parent_map.size, dtype=IntType)
        return parent_to_submesh_map

    def trans_mesh_entity_map(self, loop_index):
        """Create entity-entity (composed) map from base_mesh to `self`.

        Parameters
        ----------
        base_mesh : AbstractMeshTopology
            Base mesh topology.
        base_integral_type : str
            Integral type on ``base_mesh``.
        base_subdomain_id : int
            Subdomain ID on ``base_mesh``.
        base_all_integer_subdomain_ids : tuple
            ``all_integer_subdomain_ids`` corresponding to ``base_mesh`` and ``base_integral_type``.

        Returns
        -------
        tuple
            `tuple` of `op2.ComposedMap` from base_mesh to `self` and integral_type on `self`.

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
        for map2 in composed_map:
            loop_index = map2(loop_index)
        return loop_index, integral_type


class ExtrudedMeshTopology(MeshTopology):
    """Representation of an extruded mesh topology."""

    extruded = True

    @PETSc.Log.EventDecorator()
    def __init__(self, mesh, layers, periodic=False, name=None):
        """Build an extruded mesh topology from an input mesh topology

        :arg mesh:           the unstructured base mesh topology
        :arg layers:         number of occurence of base layer in the "vertical" direction.
        :arg periodic:       the flag for periodic extrusion; if True, only constant layer extrusion is allowed.
        :arg name:           optional name of the extruded mesh topology.
        """

        # TODO: refactor to call super().__init__

        # Set this before any versioned cache is read. It can be removed once super().__init__ is called.
        self._topology_version = 0

        petsctools.cite("McRae2016")
        petsctools.cite("Bercea2016")

        if not isinstance(layers, numbers.Integral):
            raise TypeError("Variable layer extrusion is no longer supported")

        if isinstance(mesh.topology, VertexOnlyMeshTopology):
            raise NotImplementedError("Extrusion not implemented for VertexOnlyMeshTopology")

        self._base_mesh = mesh
        self.layers = layers
        self.user_comm = mesh.comm
        if name is not None and name == mesh.name:
            raise ValueError("Extruded mesh topology and base mesh topology can not have the same name")
        self.name = name if name is not None else mesh.name + "_extruded"

        # TODO: These attributes are copied so that FunctionSpaceBase can
        # access them directly.  Eventually we would want a better refactoring
        # of responsibilities between mesh and function space.
        # self.topology_dm = mesh.topology_dm
        base_dm = mesh.topology_dm.clone()
        topology_dm, extr_to_base_pt, extr_to_off = dmcommon.extrude_mesh(base_dm, layers-1, 666, periodic=periodic)
        topology_dm.setName(self.name)

        self.topology_dm = topology_dm
        self._extruded_to_base_point_map = extr_to_base_pt
        self._extruded_to_offset_map = extr_to_off
        r"The PETSc DM representation of the mesh topology."
        self._did_reordering = mesh._did_reordering
        self._distribution_parameters = mesh._distribution_parameters
        self._subsets = {}
        self.periodic = periodic
        # submesh
        self.submesh_parent = None

        # To get the right facet orientation for periodic extrusion we have to
        # invert the support for the periodic horizontal facet
        if periodic:
            for p in self._entity_dm_indices("exterior_facet_bottom"):
                support = self.topology_dm.getSupport(p)
                assert len(support) == 2
                self.topology_dm.setSupport(p, support[::-1])

        self.topology_dm.createLabel("exterior_facets_top")
        self.topology_dm.getLabel("exterior_facets_top").setStratumIS(
            1, _make_is_general(self._entity_dm_indices("exterior_facet_top"))
        )
        self.topology_dm.createLabel("exterior_facets_bottom")
        self.topology_dm.getLabel("exterior_facets_bottom").setStratumIS(
            1, _make_is_general(self._entity_dm_indices("exterior_facet_bottom"))
        )
        dmcommon.complete_facet_labels(self.topology_dm)

        # A cache of shared function space data on this mesh, we need to
        # set this here because ExtrudedMeshTopology doesn't call
        # AbstractMeshTopology.__init__
        self._shared_data_cache = defaultdict(dict)
        self._max_work_functions = {}

        # needed because we don't call super().__init__
        self._uid = f"mesh_{next(self.counter)}"

    @cached_property
    def _ufl_cell(self):
        return ufl.TensorProductCell(self._base_mesh.ufl_cell(), ufl.interval)

    @cached_property
    def _ufl_mesh(self):
        cell = self._ufl_cell
        return ufl.Mesh(finat.ufl.VectorElement("Lagrange", cell, 1, dim=cell.topological_dimension))

    @property
    def dm_cell_types(self):
        """All DM.PolytopeTypes of cells in the mesh."""
        raise NotImplementedError("'dm_cell_types' is not implemented for ExtrudedMeshTopology")

    @cached_property
    def flat_points(self):
        n_extr_cells = int(self.layers) - 1

        column_height = 2 * n_extr_cells
        if not self.periodic:
            column_height += 1

        base_mesh_axis = self._base_mesh.flat_points
        npoints = base_mesh_axis.component.local_size * column_height

        point_sf = self.point_sf.sf
        point_sf_renum = op3.sf.renumber_petsc_sf(point_sf, self._new_to_old_point_numbering)
        point_sf_renum = op3.StarForest(point_sf_renum, self.comm)

        return op3.Axis(
            [op3.AxisComponent(npoints, sf=point_sf_renum)],
            label="mesh",
        )

    @property
    def cell_label(self):
        return (self._base_mesh.cell_label, 1)

    @property
    def facet_label(self):
        raise TypeError("Extruded meshes do not have a unique facet label")

    @property
    def facet_horiz_label(self):
        return (self._base_mesh.cell_label, 0)

    @property
    def facet_vert_label(self):
        return (self._base_mesh.facet_label, 1)

    @property
    def edge_label(self):
        raise NotImplementedError

    @property
    def vertex_label(self) -> tuple:
        return (self._base_mesh.vertex_label, 0)

    def num_cells(self) -> int:
        nlayers = int(self.layers) - 1
        return self._base_mesh.num_cells() * nlayers

    def num_facets(self) -> int:
        raise TypeError

    def num_faces(self):
        raise TypeError

    def num_edges(self):
        raise TypeError

    def num_vertices(self):
        nlayers = int(self.layers) - 1
        return self._base_mesh.num_vertices() * (nlayers+1)

    @cached_property
    def _new_to_old_point_numbering(self) -> PETSc.IS:
        return utils.invert(self._old_to_new_point_numbering)

    @cached_property
    def _old_to_new_point_numbering(self) -> np.ndarray:
        """
        Consider

              x-----x-----x
              2  0  3  1  4
             (1  0  2  3  4)   going to

        When we extrude it will have the following numbering:

              5--2--8-11-14
              |     |     |
              4  1  7 10 13
              |     |     |
              3--0--6--9-12

        whilst the DMPlex will think it is:

              3--9--5-11--7
              |     |     |
             12  0 13  1 14
              |     |     |
              2--8--4-10--6

        (To see this recall that points are numbered cells then vertices then edges.)

        """
        # we always have 2n+1 entities when we extrude
        base_indices = self._base_mesh._old_to_new_point_numbering

        return dmcommon.extrude_point_numbering(
            self.topology_dm,
            self._base_mesh.topology_dm,
            base_indices,
            self.layers-1,
            self.periodic,
            self._extruded_to_base_point_map,
            self._extruded_to_offset_map,
        )

    @cached_method()
    def _dim_indices_renum(self, dim):
        # First get the indices of the right entity type. This is more complicated
        # for extruded meshes because the different facet types are not natively
        # distinguished.
        base_dim_label = self.topology_dm.getLabel("base_dim")

        base_dim, extr_dim = dim

        # Get all points that were originally a vertex, say
        dm_idxs = utils.safe_is(base_dim_label.getStratumIS(base_dim)).indices

        # Filter out the extruded dimension that we don't want
        p_start, p_end = self.topology_dm.getDepthStratum(base_dim+extr_dim)
        dm_idxs = dm_idxs[np.logical_and(p_start <= dm_idxs, dm_idxs < p_end)]
        # Finally do the renumbering
        return utils.readonly(
            np.sort(self._old_to_new_point_numbering[dm_idxs])
        )

    @property
    def _plex_strata_ordering(self):
        return tuple(
            (base_dim, extr_dim)
            for base_dim in self._base_mesh._plex_strata_ordering
            for extr_dim in range(2)
        )

    @cached_property
    def entity_orientations(self):
        # As an example, consider extruding a single-cell interval mesh:
        #
        #     x-----x-----x
        #    o1    o3    o2
        #
        # where 'o1', 'o2', and 'o3' are the orientations of the points in the
        # cell closure. Note that we are ignoring the fact that vertices only
        # have a single orientation.
        #
        # If we extrude this mesh once then we have a new cell with the following
        # orientations:
        #
        #    o1    o3    o2
        #     x-----------x
        #     |           |
        #  o1 |    o3     | o2
        #     |           |
        #     x-----------x
        #    o1    o3    o2
        #
        # The base mesh here has 'entity_orientations' as [o1, o2, o3] but we
        # need the extruded counterpart which looks like:
        #
        #     [ o1, o1, o2, o2 | o1, o2 | o3, o3 |  o3 ]
        #           (0, 0)       (0, 1)   (1, 0)  (1, 1)
        orientationss = []
        base_closure_sizes = self._base_mesh._closure_sizes[self._base_mesh.cell_label]
        base_orientations = self._base_mesh.entity_orientations
        start = 0
        for base_dim, closure_size in base_closure_sizes.items():
            base_entity_selector = slice(start, start+closure_size)

            vert_orientations = (
                np.repeat(base_orientations[:, base_entity_selector], 2).reshape((-1, closure_size*2))
            )
            edge_orientations = base_orientations[:, base_entity_selector]
            orientationss.extend([vert_orientations, edge_orientations])

            start += closure_size
        orientationss = np.concatenate(orientationss, axis=1)

        # We now have the orientation for a single extruded cell, now blow this
        # up for the whole column
        return np.repeat(orientationss, self.layers-1, axis=0)

    # {{{ facet iteration

    @cached_property
    def exterior_facets_top(self) -> op3.IndexedAxisTree:
        return self._entity_axes("exterior_facet_top")

    @cached_property
    def exterior_facets_bottom(self) -> op3.IndexedAxisTree:
        return self._entity_axes("exterior_facet_bottom")

    @cached_property
    def exterior_facets_vert(self) -> op3.IndexedAxisTree:
        return self._entity_axes("exterior_facet_vert")

    @cached_property
    def interior_facets_horiz(self) -> op3.IndexedAxisTree:
        return self._entity_axes("interior_facet_horiz")

    @cached_property
    def interior_facets_vert(self) -> op3.IndexedAxisTree:
        return self._entity_axes("interior_facet_vert")

    # }}}

    @cached_property
    def extr_cell_to_base_cell_map(self) -> op3.Map:
        """Return the map from extruded cells to cells of the base mesh."""
        base_cell_nums = np.arange(
            self._base_mesh.cells.local_size, dtype=IntType
        )
        extr_base_cell_nums = base_cell_nums.repeat(self.layers-1)

        dest_axis = self._base_mesh._uid
        dest_stratum = self._base_mesh.cell_label

        map_axes = op3.AxisTree.from_iterable([
            self.cells.root, op3.Axis(1, "extr_cell_base_cell")
        ])
        dat = op3.Dat(map_axes, data=extr_base_cell_nums)
        map_cpt = op3.TabulatedMapComponent(dest_axis, dest_stratum, dat, label=None)

        connectivity = {idict({self._uid: self.cell_label}): [[map_cpt]]}

        # In serial there is no need to differentiate between owned and owned+ghost
        if self.comm.size > 1:
            owned_map_axes = op3.AxisTree.from_iterable([
                self.cells.owned.root, op3.Axis(1, "extr_cell_base_cell")
            ])
            owned_dat = op3.Dat(owned_map_axes, data=dat.data_ro.copy())
            owned_map_cpt = op3.TabulatedMapComponent(dest_axis, dest_stratum, owned_dat, label=None)
            connectivity[idict({f"{self._uid}_owned": self.cell_label})] = [[owned_map_cpt]]

        # TODO: This could be a ScalarMap
        return op3.Map(connectivity)

    def make_dofs_per_plex_entity(self, entity_dofs):
        """Returns the number of DoFs per plex entity for each stratum,
        i.e. [#dofs / plex vertices, #dofs / plex edges, ...].

        each entry is a 2-tuple giving the number of dofs on, and
        above the given plex entity.

        :arg entity_dofs: FInAT element entity DoFs

        """
        dofs_per_entity = np.zeros((1 + self._base_mesh.cell_dimension(), 2), dtype=IntType)
        for (b, v), entities in entity_dofs.items():
            dofs_per_entity[b, v] += len(entities[0])

        # Convert to a tuple of tuples with int (not numpy.intXX) values. This is
        # to give us a string representation like ((0, 1), (2, 3)) instead of
        # ((numpy.int32(0), numpy.int32(1)), (numpy.int32(2), numpy.int32(3))).
        return tuple(
            tuple(int(d_) for d_ in d)
            for d in dofs_per_entity
        )

    @cached_property
    def num_cells_per_column(self) -> op3.Scalar:
        """The number of cells in each column."""
        return op3.Scalar(self.layers-1, self.comm, constant=True)

    @cached_property
    def cell_column_nums(self) -> op3.Dat:
        """The number of each cell up the column."""
        column_nums = np.concatenate(
            [np.arange(self.layers-1, dtype=np.int32)]*self._base_mesh.num_cells(),
        )
        return op3.Dat(self.cells.materialize(), data=column_nums, constant=True)

    def cell_dimension(self):
        """Returns the cell dimension."""
        return (self._base_mesh.cell_dimension(), 1)

    def facet_dimension(self):
        """Returns the facet dimension.

        .. note::

            This only returns the dimension of the "side" (vertical) facets,
            not the "top" or "bottom" (horizontal) facets.

        """
        return (self._base_mesh.facet_dimension(), 1)

    def _order_data_by_cell_index(self, column_list, cell_data):
        assert False, "old code"
        cell_list = []
        for col in column_list:
            cell_list += list(range(col, col + (self.layers - 1)))
        return cell_data[cell_list]

    @property
    def _distribution_name(self):
        return self._base_mesh._distribution_name

    @property
    def _permutation_name(self):
        return self._base_mesh._permutation_name

    def mark_entities(self, tf, label_value, label_name=None):
        raise NotImplementedError("Currently not implemented for ExtrudedMesh")


# TODO: Could this be merged with MeshTopology given that dmcommon.pyx
# now covers DMSwarms and DMPlexes?
class VertexOnlyMeshTopology(AbstractMeshTopology):
    """
    Representation of a vertex-only mesh topology immersed within
    another mesh.
    """

    @PETSc.Log.EventDecorator()
    def __init__(self, swarm, parentmesh, name, reorder, input_ordering_swarm=None, perm_is=None, distribution_name=None, permutation_name=None):
        """Initialise a mesh topology.

        Parameters
        ----------
        swarm : ``FiredrakeDMSwarm``
            DMSwarm representing particle-in-cell vertices immersed within a
            PETSc DM stored in ``parentmesh``.
        parentmesh : AbstractMeshTopology
            Mesh topology within which the vertex-only mesh topology is immersed.
        name : str
            Name of the mesh topology.
        reorder : bool
            Whether to reorder the mesh entities.
        input_ordering_swarm : ``FiredrakeDMSwarm``
            The swarm from which the input-ordering vertex-only mesh is constructed.
        perm_is : PETSc.IS
            `PETSc.IS` that is used as ``_dm_renumbering``; only
            makes sense if we know the exact parallel distribution of ``plex``
            at the time of mesh topology construction like when we load mesh
            along with its distribution. If given, ``reorder`` param will be ignored.
        distribution_name : str
            Name of the parallel distribution; if `None`, automatically generated.
        permutation_name : str
            Name of the entity permutation (reordering); if `None`, automatically generated.

        """
        if MPI.Comm.Compare(parentmesh.comm, swarm.comm.tompi4py()) not in {MPI.CONGRUENT, MPI.IDENT}:
            raise ValueError("Parent mesh communicator and swarm communicator are not congruent")
        self._distribution_parameters = {"partition": False,
                                         "partitioner_type": None,
                                         "overlap_type": (DistributedMeshOverlapType.NONE, 0)}
        self.input_ordering_swarm = input_ordering_swarm
        self._parent_mesh = parentmesh

        # Define a dictionary for storing SFs that map each topology version to the version before it,
        # keyed by the newer version.
        # NOTE: SF-based migration is currently used for fields defined on VOMs only.
        # For other meshes, we may possibly consider another (non SF-based) migration mechanism.
        self._topology_step_sfs = {}

        # Define a dictionary for storing all Functions defined on this VOM, keyed by their ``uid``.
        self._live_functions = weakref.WeakValueDictionary()

        super().__init__(swarm, name, reorder, None, perm_is, distribution_name, permutation_name, parentmesh.comm)
        self._init_particle_ids()

    @property
    def dimension(self):
        return 0

    def _distribute(self):
        pass

    def _add_overlap(self):
        pass

    def _init_particle_ids(self):
        from firedrake.functionspace import FunctionSpace
        from firedrake.function import CoordinatelessFunction

        # Attach persistent IDs to VOM points
        P0 = FunctionSpace(self, "DG", 0)
        pid = CoordinatelessFunction(P0, dtype=IntType, name="firedrake_particle_ids")
        n_owned = self.cells.owned.local_size
        offset = self.comm.scan(n_owned) - n_owned
        pid.dat.data_wo[:] = np.arange(offset, offset + n_owned, dtype=IntType)
        self._particle_ids = pid

    def _compute_new_to_old_point_numbering(self, reorder: bool) -> np.ndarray:
        """Compute the (old) DMSwarm point number of each (new) VOM point."""
        if reorder:
            swarm = self.topology_dm
            cell_id_name = swarm.getCellDMActive().getCellID()
            parent_pt_nums = self._parent_mesh._old_to_new_point_numbering
            with (
                swarm.field(cell_id_name) as swarm_parent_cell_nums,
                swarm.field("globalindex") as swarm_global_indices,
            ):
                parent_order = parent_pt_nums[swarm_parent_cell_nums.ravel()]
                # Sort by parent cell order, and break ties with the global index of the point.
                return np.lexsort((swarm_global_indices.ravel(), parent_order)).astype(IntType)
        else:
            return dmcommon.compute_dm_renumbering(self.topology_dm, None)

    def _recompute_point_numbering(self) -> None:
        """Recompute the point numbering after the swarm has mutated."""
        new_to_old_point_numbering = self._compute_new_to_old_point_numbering(self._did_reordering)
        self._new_to_old_point_numbering = new_to_old_point_numbering
        self._old_to_new_point_numbering = utils.invert(new_to_old_point_numbering)

    @cached_property
    def _ufl_cell(self):
        return ufl.Cell(_cells[0][0])

    @cached_property
    def _ufl_mesh(self):
        cell = self._ufl_cell
        return ufl.Mesh(finat.ufl.VectorElement("DG", cell, 0, dim=cell.topological_dimension))

    @property
    def dm_cell_types(self):
        """All DM.PolytopeTypes of cells in the mesh."""
        return (PETSc.DM.PolytopeType.POINT,)

    entity_orientations = None

    @cached_property  # TODO: Recalculate if mesh moves
    def cell_closure(self):
        """2D array of ordered cell closures

        Each row contains ordered cell entities for a cell, one row per cell.
        """
        swarm = self.topology_dm
        tdim = 0

        # Cell numbering and global vertex numbering
        cell_numbering = self._cell_numbering
        vertex_numbering = self._vertex_numbering.createGlobalSection(swarm.getPointSF())

        cell = self.ufl_cell()
        assert tdim == cell.topological_dimension
        assert cell.is_simplex

        import FIAT
        topology = FIAT.ufc_cell(cell).get_topology()
        entity_per_cell = np.zeros(len(topology), dtype=IntType)
        for d, ents in topology.items():
            entity_per_cell[d] = len(ents)

        return dmcommon.closure_ordering(swarm, vertex_numbering,
                                         cell_numbering, entity_per_cell)

    entity_orientations = None

    @property
    def local_cell_orientation_dat(self):
        """Local cell orientation dat."""
        raise NotImplementedError("Not implemented for VertexOnlyMeshTopology")

    def _facets(self, kind):
        """Raises an AttributeError since cells in a
        `VertexOnlyMeshTopology` have no facets.
        """
        if kind not in ["interior", "exterior"]:
            raise ValueError(f"Unknown facet type '{kind}'")
        raise AttributeError("Cells in a VertexOnlyMeshTopology have no facets.")

    @property
    def num_points(self) -> int:
        return self.num_vertices()

    def num_cells(self) -> int:
        return self.num_vertices()

    def num_facets(self):
        return 0

    def num_faces(self):
        return 0

    def num_edges(self):
        return 0

    def num_vertices(self):
        return self.topology_dm.getLocalSize()

    def num_entities(self, d):
        if d > 0:
            return 0
        else:
            return self.num_vertices()

    # TODO: Clean this all up
    def entity_count(self, dim):
        if dim == 0:
            return self.num_vertices()
        else:
            return 0

    @cached_property_until_topology_changes
    @utils.deprecated_rename("cells.owned")
    def cell_set(self):
        return self.cells.owned

    @property
    def exterior_facets(self) -> op3.IndexedAxisTree:
        raise AttributeError("Should be empty")

    @property
    def interior_facets(self):
        raise AttributeError("Should be empty")

    @property
    def cell_label(self) -> int:
        return self.dimension

    @property
    def facet_label(self):
        raise RuntimeError

    @property
    def edge_label(self):
        raise RuntimeError

    @property
    def vertex_label(self) -> int:
        return 0

    @cached_property_until_topology_changes
    def _composed_topology_migration_sfs(self) -> dict[int, PETSc.SF]:
        "Stores a SF to current topology version, keyed by their source version"
        return {}

    @cached_property_until_topology_changes
    def cell_parent_cell_dat(self):
        """The Dat that stores the parent cell numbers behind ``cell_parent_cell_map``."""
        with self.topology_dm.field("parentcellnum") as parentcellnum_field:
            swarm_parent_cells = parentcellnum_field.ravel().copy()
        parent_cells = swarm_parent_cells[utils.invert(self._old_to_new_cell_numbering)]
        return op3.Dat(self.points, data=parent_cells)

    @cached_property_until_topology_changes
    def cell_parent_cell_list(self):
        """The parent-mesh cell number of each point, in the point ordering of this mesh."""
        return self.cell_parent_cell_dat.data_ro

    @cached_property_until_topology_changes
    def cell_parent_cell_map(self):
        """Return the :class:`pyop3.ScalarMap` from vertex only mesh cells to
        parent mesh cells.
        """
        dest_axis = self._parent_mesh._uid
        dest_stratum = self._parent_mesh.cell_label

        dat = self.cell_parent_cell_dat
        return op3.ScalarMap(
            {
                idict({self._uid: self.cell_label}): [
                    op3.TabulatedMapComponent(dest_axis, dest_stratum, dat, label=None),
                ]
            },
        )

    def mark_entities(self, tf, label_value, label_name=None):
        raise NotImplementedError("Currently not implemented for VertexOnlyMesh")

    @cached_property_until_topology_changes
    def cell_global_index(self):
        """Return a list of unique cell IDs in vertex only mesh cell order."""
        with self.topology_dm.field("globalindex") as globalindex_field:
            cell_global_index = globalindex_field.ravel().copy()
        return cell_global_index

    @cached_property  # cached once and never changed so that we always have a link to the original input ordering
    def input_ordering(self):
        """
        Return the input ordering of the mesh vertices as a
        :class:`~.VertexOnlyMeshTopology` whilst preserving other information, such as
        the global indices and parent mesh cell information.

        Notes
        -----
        If ``redundant=True`` at mesh creation, all the vertices will
        be returned on rank 0.

        Any points that were not found in the original mesh when it was created
        will still be present here in their originally supplied order.
        """
        if not isinstance(self.topology, VertexOnlyMeshTopology):
            raise AttributeError("Input ordering is only defined for vertex-only meshes.")
        # Make the VOM which uses the original ordering of the points
        if self.input_ordering_swarm:
            return VertexOnlyMeshTopology(
                self.input_ordering_swarm,
                self,
                name=self.input_ordering_swarm.getName(),
                reorder=False,
            )

    @staticmethod
    def _make_input_ordering_sf(swarm, nroots, ilocal):
        # ilocal = None -> leaves are swarm points [0, 1, 2, ...).
        # ilocal can also be Firedrake cell numbers.
        sf = PETSc.SF().create(comm=swarm.comm)
        with (
            swarm.field("inputrank") as input_ranks,
            swarm.field("inputindex") as input_indices,
        ):
            input_ranks = input_ranks.ravel()
            input_indices = input_indices.ravel()
            nleaves = len(input_ranks)
            if ilocal is not None and nleaves != len(ilocal):
                raise RuntimeError(f"Mismatching leaves: nleaves {nleaves} != len(ilocal) {len(ilocal)}")
            input_ranks_and_idxs = np.empty(2 * nleaves, dtype=IntType)
            input_ranks_and_idxs[0::2] = input_ranks
            input_ranks_and_idxs[1::2] = input_indices
        sf.setGraph(nroots, ilocal, input_ranks_and_idxs)
        return sf

    @cached_property_until_topology_changes
    def input_ordering_sf(self):
        """
        Return a PETSc SF which has :func:`~.VertexOnlyMesh` input ordering
        vertices as roots and this mesh's vertices as leaves.
        """
        if not isinstance(self.topology, VertexOnlyMeshTopology):
            raise AttributeError("Input ordering is only defined for vertex-only meshes.")
        nroots = self.input_ordering.num_cells()
        e_p_map = self._new_to_old_cell_numbering  # cell-entity -> swarm-point map
        ilocal = np.empty_like(e_p_map)
        if len(e_p_map) > 0:
            cStart = e_p_map.min()  # smallest swarm point number
            ilocal[e_p_map - cStart] = np.arange(len(e_p_map))
        return VertexOnlyMeshTopology._make_input_ordering_sf(self.topology_dm, nroots, ilocal)

    @cached_property_until_topology_changes
    def input_ordering_without_halos_sf(self):
        """
        Return a PETSc SF which has :func:`~.VertexOnlyMesh` input ordering
        vertices as roots and this mesh's non-halo vertices as leaves.
        """
        warnings.warn(
            "The property `input_ordering_without_halos_sf` has been deprecated. "
            "VertexOnlyMeshes now do not include halo points. Access `input_ordering_sf` "
            "for the underlying PETScSF. ", FutureWarning
        )
        return self.input_ordering_sf

    def _register_function(self, function):
        self._live_functions[function.uid] = function

    def _check_mutation_support(self) -> None:
        """Raises an error if the vertex-only mesh cannot be mutated in-place.

        Raises
        ------
        NotImplementedError
            If the parent mesh is extruded.
        """
        if isinstance(self._parent_mesh, ExtrudedMeshTopology):
            raise NotImplementedError(
                "The mutation of vertex-only meshes is not yet supported "
                "for extruded parent-mesh topologies."
            )

    def _migration_sf_from(self, source_version: int) -> PETSc.SF:
        """Return the SF that moves cell data from an older topology version to the current one.

        Parameters
        ----------
        source_version
            The topology version on which the data is stored.

        Raises
        ------
        FunctionMigrationError
            If the step SF for one of the intermediate versions is not available.
        """
        target_version = self._topology_version
        if not source_version < target_version:
            raise ValueError(
                f"Expected a source version older than {target_version}, got {source_version}.")
        composed = self._composed_topology_migration_sfs
        if source_version not in composed:
            # Start from the nearest newer version whose SF (to current topology) has already been composed,
            # or from the current version at worse.
            version = source_version + 1
            while version < target_version and version not in composed:
                version += 1
            migration_sf = composed.get(version)
            # Compose backwards all the down to ``source_version``.
            for v in range(version-1, source_version-1, -1):
                try:
                    step_sf = self._topology_step_sfs[v+1]  # v -> v+1
                except KeyError as err:
                    raise FunctionMigrationError(f"The step SF to topology version {v+1} could not be found.") from err
                migration_sf = step_sf if migration_sf is None else step_sf.compose(migration_sf)
                composed[v] = migration_sf
        return composed[source_version]

    def _migrate_all_functions(self) -> None:
        """Move the data of every live function on this topology to the current version.

        Every rank must call this method, because data migration is collective.
        Only the functions that are alive on every rank are migrated.
        """
        # NOTE: migration is collective since it relies on SF.bcast and SF.compose which
        # are collective operations.
        # To migrate consistently, we need all ranks to migrate the same functions in the same order.
        # Sorting by ``uid`` guarantees a consistent migration order since ``uid`` is built out of a communicator-level counter
        # and creating Functions is collective in Firedrake.

        # ``dict`` copies weak references into ordinary ones:
        # no function can be freed from this point until the method returns.
        # This keeps every function alive until migration is complete
        live_functions = dict(self._live_functions.items())
        common_uids = sorted(self.comm.allreduce(frozenset(live_functions), op=MPI.BAND))

        # Do a safeguard check: make sure every rank agrees on the topology version of every function
        live_topo_versions = [live_functions[uid]._mesh_topology_version for uid in common_uids]
        if self.comm.allreduce(live_topo_versions != self.comm.bcast(live_topo_versions, root=0), op=MPI.LOR):
            raise FunctionMigrationError(
                "A function defined on this vertex-only mesh has been found to have different topology versions on different ranks. "
                "This may be caused by accessing the function's Dat non-collectively."
            )

        # Migrate the functions
        # This composes and caches the SFs needed for the migration
        for uid in common_uids:
            live_functions[uid]._migrate_to_current_topology()

        # Every live function is now on the current version, so no step SF is needed any more.
        self._topology_step_sfs.clear()
        self._composed_topology_migration_sfs.clear()

    def update_parent_cells(self, parent_cells: np.ndarray) -> None:
        """Update the parent cell of each locally owned point.

        Parameters
        ----------
        parent_cells
            The parent-mesh cell number of each locally owned point, in the
            current VOM ordering. The shape is expected to be ``(n_owned,)``.
        """
        self._check_mutation_support()
        parent_cells = np.asarray(parent_cells, dtype=IntType)
        n_owned = self.cells.owned.local_size
        if parent_cells.shape != (n_owned,):
            raise ValueError("Expected the parent cells to be supplied as a 1D array of shape (n_owned,)")
        self.cell_parent_cell_dat.data_wo[:n_owned] = parent_cells

    def _migrate_swarm_and_recompute_point_numbering(self, coordinates: np.ndarray, reference_coordinates: np.ndarray, absorbed: ArrayLike | None = None) -> None:
        """Migrate the DMSwarm and recompute the vertex-only mesh point numbering given updated point coordinates and,
        optionally, a set of particles to be removed.

        Parameters
        ----------
        coordinates
            The new physical coordinates of the locally owned points, provided in the current VOM ordering.

        reference_coordinates
            The new reference coordinates of the locally owned points, provided in the current VOM ordering.

        absorbed_vom_indices : array_like of int, optional
            Local VOM indices of the particles to remove. By default, no particles are removed.
        """
        swarm = self.topology_dm
        n_owned = self.cells.owned.local_size

        # Read data from the current topology
        parent_cell_nums_local = self.cell_parent_cell_list[:n_owned].copy()

        # Read data from the parent DMPlex
        parent_plex = self._parent_mesh.topology_dm
        plex_parent_cells_local = self._parent_mesh._new_to_old_cell_numbering[parent_cell_nums_local]

        # Figure out where each VOM point needs to go.
        owner_ranks_local = np.full(n_owned, self.comm.rank, dtype=IntType)
        owner_plex_parent_cells_local = plex_parent_cells_local.copy()
        # The pointSF of the parent DMPlex is not set up in serial so use it only in parallel
        if self.comm.size > 1:
            # PointSF example:
            # ----------------
            # On rank 0:
            # leaf 37  <-  (1, 12) -> plex point 37 on rank 0 is a copy of rank 1's plex point 12
            # leaf 41  <-  (1, 15) -> plex point 41 on rank 0 is a copy of rank 1's plex point 15
            # ...
            nroots, ilocal, iremote = parent_plex.getPointSF().getGraph()
            vom_cell_owner_ranks = np.full(self._parent_mesh.num_points, self.comm.rank, dtype=IntType)
            vom_cell_owner_indices = np.arange(self._parent_mesh.num_points, dtype=IntType)

            vom_cell_owner_ranks[ilocal] = iremote[:, 0]
            vom_cell_owner_indices[ilocal] = iremote[:, 1]

            owner_ranks_local = vom_cell_owner_ranks[plex_parent_cells_local]
            owner_plex_parent_cells_local = vom_cell_owner_indices[plex_parent_cells_local]

        # Get the global index of each particle in the current version.
        offset = self.comm.exscan(n_owned) or 0  # offset for this rank in global arrays
        global_idxs_local = np.arange(offset, offset + n_owned, dtype=IntType)  # indices for this rank's owned particles in global arrays

        # Keep the position (rank, index) of each VOM cell in the (original) input-ordering VOM
        # Read from the swarm then reorder the values to match the current VOM order
        vom_to_swarm = self._new_to_old_point_numbering[:n_owned]
        with swarm.field("inputrank") as input_ranks, swarm.field("inputindex") as input_indices:
            input_ranks_local = input_ranks.ravel()[vom_to_swarm].copy()
            input_indices_local = input_indices.ravel()[vom_to_swarm].copy()

        # Remove cells from the VOM
        absorbed = (
            np.empty(0, dtype=IntType)
            if absorbed is None
            else np.asarray(absorbed, dtype=IntType)
        )

        survivors = np.ones(n_owned, dtype=bool)
        survivors[absorbed] = False
        n_survivors_local = int(survivors.sum())  # total number of survivors on this rank

        # Mutate the DMSwarm in-place
        # First compact the swarm to the new particles count
        swarm.setLocalSizes(n_survivors_local, 0)

        # Rewrite the swarm's fields using data read from the current VOM topology
        # NOTE: The result is that the mutated swarm's point order now becomes the current VOM order
        cell_id_name = swarm.getCellDMActive().getCellID()  # returns the name of the swarm field that stores each particle's parent cell number (in the old ordering)
        swarm.set_field("DMSwarmPIC_coor", coordinates[survivors])
        swarm.set_field(cell_id_name, owner_plex_parent_cells_local[survivors])
        swarm.set_field("globalindex", global_idxs_local[survivors])
        swarm.set_field("refcoord", reference_coordinates[survivors])
        swarm.set_field("DMSwarm_rank", owner_ranks_local[survivors])
        swarm.set_field("inputrank", input_ranks_local[survivors])
        swarm.set_field("inputindex", input_indices_local[survivors])

        # A particle's old local index is its position in the current VOM's order
        # This is valid since the swarm's been rewritten with data listed in the current VOM's order
        origin = np.column_stack([
            np.full(n_owned, self.comm.rank, dtype=IntType),
            np.arange(n_owned, dtype=IntType)
        ])
        swarm.set_field("migration_origin", origin[survivors])

        # Redistribute particles across ranks
        # TODO: change the swarm's migration type to ``DMSWARM_MIGRATE_BASIC``
        # so that particles are sent to the destination ranks set in ``DMSwarm_rank``.
        # See https://github.com/firedrakeproject/firedrake/issues/5592.
        swarm.migrate(remove_sent_points=True)

        # Convert the received plex cell numbers to Firedrake cell numbers
        with swarm.field(cell_id_name) as swarm_plex_parent_cells:
            plex_parent_cells = swarm_plex_parent_cells.ravel().copy()
            swarm.set_field("parentcellnum", self._parent_mesh._old_to_new_cell_numbering[plex_parent_cells])

        # NOTE: with `remove_sent_points=True`, the previous owning rank deletes its local copy of the particle
        # so each point ends up exactly on one rank.
        # The pointSF of the DMSwarm is therefore empty.
        empty = np.empty(0, dtype=IntType)
        swarm.set_halo_sf(swarm.getLocalSize(), empty, empty)

        # Rebuild the point numbering after swarm migration.
        self._recompute_point_numbering()

        self._topology_version += 1

    def _build_topology_step_sf(self, old_local_size: int) -> PETSc.SF:
        """Create and record the SF for the latest topology change.

        Parameters
        ----------
        old_local_size
            Number of VOM cells on this rank before swarm migration.

        Returns
        -------
        PETSc.SF
            SF with the cells of the rebuilt topology as leaves and the cells
            of the previous topology as roots.
        """
        swarm = self.topology_dm

        with swarm.field("migration_origin") as origin:
            remote = origin.ravel().copy()  # (origin rank, origin index) pairs in swarm order (which is the previous VOM's order)
            step_sf = PETSc.SF().create(comm=self.comm)
            # SF: iremote[j] -> ilocal[j]
            # - iremote = (origin rank, origin index) -> old VOM cell on the old rank
            # - ilocal -> new VOM cell
            step_sf.setGraph(old_local_size, self._old_to_new_point_numbering, remote)

        #  The SF stored under key k maps VOM version k-1 (roots) to VOM version k (leaves).
        self._topology_step_sfs[self._topology_version] = step_sf
        return step_sf

    def _rebuild(self, coordinates: np.ndarray, reference_coordinates: np.ndarray, absorbed: ArrayLike | None = None) -> None:
        """Rebuild the vertex-only mesh in-place following a topological change (e.g., a change in the number of particles
        or a redistribution of particles across ranks).

        Parameters
        ----------
        coordinates
            The new physical coordinates of the locally owned points, provided in the current VOM ordering.

        reference_coordinates
            The new reference coordinates of the locally owned points, provided in the current VOM ordering.

        absorbed : array_like, optional
            1D array containing the local indices of VOM points to remove.
            Indices are assumed to be in the current (pre-rebuild) VOM ordering.
            By default, no particles are removed.
        """
        self._check_mutation_support()
        old_local_size = self.cells.owned.local_size
        self._migrate_swarm_and_recompute_point_numbering(coordinates, reference_coordinates, absorbed)
        self._build_topology_step_sf(old_local_size)


class CellOrientationsRuntimeError(RuntimeError):
    """Exception raised when there are problems with cell orientations."""
    pass


@dataclasses.dataclass(frozen=True)
class _MultiCellTypeDummyCoordinates:
    """Placeholder object for the coordinates of a mesh with >1 cell types."""
    topology: AbstractMeshTopology
    _ufl_element: finat.ufl.FiniteElementBase

    def ufl_element(self) -> finat.ufl.FiniteElementBase:
        return self._ufl_element

    @property
    def comm(self) -> MPI.Comm:
        return self.topology.comm


class MeshGeometry(ufl.Mesh, MeshGeometryMixin):
    """A representation of mesh topology and geometry."""

    @MeshGeometryMixin._ad_annotate_init
    def __init__(self, coordinates):
        """Initialise a mesh geometry from coordinates.

        Parameters
        ----------
        coordinates : CoordinatelessFunction
            The `CoordinatelessFunction` containing the coordinates.

        """
        import firedrake.functionspaceimpl as functionspaceimpl
        import firedrake.function as function

        element = coordinates.ufl_element()
        uid = utils._new_uid(coordinates.comm)
        super().__init__(element, ufl_id=uid)

        if isinstance(coordinates, _MultiCellTypeDummyCoordinates):
            topology = coordinates.topology
        else:
            topology = coordinates.function_space().mesh()

        # this is codegen information so we attach it to the MeshGeometry rather than its cargo
        self.extruded = isinstance(topology, ExtrudedMeshTopology)
        self.variable_layers = self.extruded and topology.variable_layers
        self._base_mesh = None  # this is set by extruded meshes in a later step
        # these are set by firedrake.adapt.refine_marked_elements
        self._adaptive_parent = None
        self._adaptive_fine_to_coarse_points = None

        self.topology = topology
        self.geometric_shared_data_cache = defaultdict(dict)

        # A lot of the infrastructure of MeshGeometry does not work for meshes
        # with multiple cell types
        if isinstance(coordinates, _MultiCellTypeDummyCoordinates):
            return

        # submesh
        self.submesh_parent = None

        # Cache mesh object on the coordinateless coordinates function
        coordinates._as_mesh_geometry = weakref.ref(self)

        # Save the coordinates as a 'CoordinatelessFunction' and as a 'Function'
        self._coordinates = coordinates
        V = functionspaceimpl.WithGeometry(coordinates.function_space(), self)
        self._coordinates_function = function.Function(V, val=coordinates)

    def __eq__(self, other: object) -> bool:
        return other is self

    # Defining __eq__ disables inherited hashing, but mesh objects are used as
    # keys in Firedrake and UFL caches. Use the matching identity hash.
    __hash__ = object.__hash__

    def _ufl_signature_data_(self, *args, **kwargs):
        return (type(self), self.extruded, self.variable_layers,
                super()._ufl_signature_data_(*args, **kwargs))

    @property
    def topological(self):
        """Alias of topology.

        This is to ensure consistent naming for some multigrid codes."""
        return self.topology

    @property
    def coordinates(self) -> "Function":
        """The coordinates of the mesh."""
        return self._coordinates_function

    @coordinates.setter
    def coordinates(self, value):
        if value is self.coordinates:
            return
        message = """Cannot re-assign the coordinates.

You are free to change the coordinate values, but if you need a
different coordinate function space, use Mesh(f) to create a new mesh
object whose coordinates are f's values.  (This will not copy the
values from f.)"""

        raise AttributeError(message)

    @cached_property
    def cell_sizes(self):
        """A :class:`firedrake.function.Function` in the :math:`P^1` space containing the local mesh size.

        This is computed by the :math:`L^2` projection of the local mesh element size."""
        from firedrake.ufl_expr import CellSize
        from firedrake.functionspace import FunctionSpace
        from firedrake.projection import project
        P1 = FunctionSpace(self, "Lagrange", 1)
        return project(CellSize(self), P1)

    def clear_cell_sizes(self):
        """Reset the :attr:`cell_sizes` field on this mesh geometry.

        Use this if you move the mesh.
        """
        try:
            del self.cell_size
        except AttributeError:
            pass

    @property
    def tolerance(self):
        """The relative tolerance (i.e. as defined on the reference cell) for
        the distance a point can be from a cell and still be considered to be
        in the cell.

        Increase this if points at mesh boundaries (either rank local or
        global) are reported as being outside the mesh, for example when
        creating a :class:`VertexOnlyMesh`. Note that this tolerance uses an L1
        distance (aka 'manhattan', 'taxicab' or rectilinear distance) so will
        scale with the dimension of the mesh.

        If this property is not set (i.e. set to ``None``) no tolerance is
        added to the bounding box and points deemed at all outside the mesh,
        even by floating point error distances, will be deemed to be outside
        it.

        Notes
        -----
        After changing tolerance any requests for :attr:`rtree` or
        :attr:`partition_rtree` will cause the tree to be rebuilt with the
        new tolerance which may take some time.
        """
        return self._tolerance

    @tolerance.setter
    def tolerance(self, value):
        if not isinstance(value, numbers.Number):
            raise TypeError("tolerance must be a number")
        if value != self._tolerance:
            self._tolerance = value

    def clear_rtree(self):
        """Reset the :attr:`rtree` on this mesh geometry.

        Use this if you move the mesh (for example by reassigning to
        the coordinate field)."""
        warnings.warn(
            "The ``clear_rtree`` method is deprecated and will be removed in a future release. "
            "There is no need to manually clear the rtree after changing the mesh coordinates;"
            "the rtree will be automatically rebuilt.", FutureWarning
        )
        # `cached_property_until` stores the cached rtree in self._rtree_cache
        # setting it to None will force the rtree to be rebuilt on next access.
        self._rtree_cache = None

    @cached_property_until(lambda self: self.coordinates.dat.dat_version)
    @PETSc.Log.EventDecorator()
    def bounding_box_coords(self) -> tuple:
        """Calculates bounding boxes of owned cells for the mesh rtree.

        Returns
        -------
        Tuple of arrays of shape (num_cells, gdim) containing
        the minimum and maximum coordinates of each cell's bounding box.

        Notes
        -----
        If we have a higher-order (bendy) mesh we project the mesh coordinates into
        a Bernstein finite element space. Functions on a Bernstein element are
        Bezier curves and are completely contained in the convex hull of the mesh nodes.
        Hence the bounding box will contain the entire element.
        """
        from firedrake import function, functionspace

        coord_element = self.ufl_coordinate_element()
        coord_degree = coord_element.degree()
        if np.all(np.asarray(coord_degree) == 1):
            mesh = self
        elif coord_element.family() == "Bernstein":
            # Already have Bernstein coordinates, no need to project
            mesh = self
        else:
            # For bendy meshes we project the coordinate function onto Bernstein
            if self.extruded:
                bernstein_fs = functionspace.VectorFunctionSpace(
                    self, "Bernstein", coord_degree[0], vfamily="Bernstein", vdegree=coord_degree[1]
                )
            else:
                bernstein_fs = functionspace.VectorFunctionSpace(self, "Bernstein", coord_degree)
            f = function.Function(bernstein_fs)
            f.interpolate(self.coordinates)
            mesh = Mesh(f)

        if utils.complex_mode:
            if not np.allclose(mesh.coordinates.dat.data_ro.imag, 0):
                raise ValueError("Coordinate field has non-zero imaginary part")
            coords = function.Function(mesh.coordinates.function_space(),
                                       val=mesh.coordinates.dat.data_ro_with_halos.real.copy(),
                                       dtype=RealType)
        else:
            coords = mesh.coordinates

        cell_node_list = mesh.coordinates.function_space().cell_node_list
        n_owned_cells = mesh.cells.owned.local_size
        all_coords = coords.dat.data_ro_with_halos[cell_node_list[:n_owned_cells]]
        return np.min(all_coords, axis=1), np.max(all_coords, axis=1)

    @cached_property_until(lambda self: (self.coordinates.dat.dat_version, self.tolerance))
    @PETSc.Log.EventDecorator()
    def rtree(self):
        """Builds an rtree from bounding box coordinates, expanding
        the bounding boxes by the mesh tolerance.

        The Rtree is build from bounding boxes of owned cells only.

        Returns
        -------
        :class:`~.rtree.RTree`

        Notes
        -----
        If this mesh has a :attr:`tolerance` property, which
        should be a float, this tolerance is added to the extrema of the
        rtree so that points just outside the mesh, within tolerance,
        can be found.

        """
        # Change min and max to refer to an n-hypercube, where n is the
        # geometric dimension of the mesh, centred on the midpoint of the
        # bounding box. Its side length is the L1 diameter of the bounding box.
        # This aids point evaluation on immersed manifolds and other cases
        # where points may be just off the mesh but should be evaluated.
        # TODO: This is perhaps unnecessary when we aren't in these special
        # cases.
        # We also push max and min out so we can find points on the boundary
        # within the mesh tolerance.
        # NOTE: getattr doesn't work here due to the inheritance games that are
        # going on in getattr.
        coords_min, coords_max = self.bounding_box_coords
        if self.geometric_dimension == 1:
            coords_min = coords_min.reshape(-1, 1)
            coords_max = coords_max.reshape(-1, 1)

        tolerance = self.tolerance if hasattr(self, "tolerance") else 0.0
        if self.topological_dimension < self.geometric_dimension:
            # Immersed manifold case: Change min and max to refer to an n-hypercube,
            # where n is the geometric dimension of the mesh, centred on the midpoint of the
            # bounding box. Its side length is the L1 diameter of the bounding box.
            # This aids point evaluation where points may be just off the mesh but should be evaluated.
            # We also push max and min out so we can find points on the boundary
            # within the mesh tolerance.
            coords_mid = (coords_max + coords_min) / 2
            d = np.max(coords_max - coords_min, axis=1)[:, None]
            coords_min = coords_mid - (tolerance + 0.5) * d
            coords_max = coords_mid + (tolerance + 0.5) * d
        else:
            coords_extent = coords_max - coords_min
            coords_min = coords_min - tolerance * coords_extent
            coords_max = coords_max + tolerance * coords_extent
        with PETSc.Log.Event("rtree_build"):
            return rtree.build_from_aabb(coords_min, coords_max)

    def _bounding_boxes_total_volume(self, bounding_boxes: np.ndarray):
        side_lengths = bounding_boxes[:, 1, :] - bounding_boxes[:, 0, :]
        return np.prod(side_lengths, axis=1).sum()

    @cached_property_until(lambda self: (self.coordinates.dat.dat_version, self.tolerance))
    @PETSc.Log.EventDecorator()
    def _box_ratio_heuristic(self):
        """Return partition bounding boxes at some 'optimal' Rtree level.

        Descends the local Rtree top-down breadth-first, stopping when the total
        bounding box volume stops decreasing (ratio of next level to current
        level >= 1).

        Returns
        -------
        numpy.ndarray
            Array of shape `(n_boxes, 2, gdim)` containing bounding boxes
        """
        tree_depth = rtree.tree_depth(self.rtree)
        if tree_depth == 0:
            # This indicates an empty tree, which can happen if the mesh has no cells on this rank.
            return np.empty((0, 2, self.geometric_dimension), dtype=utils.RealType)
        gdim = self.geometric_dimension
        prev_bboxes = rtree.bounding_boxes_at_level(self.rtree, 0, gdim)
        prev_vol = self._bounding_boxes_total_volume(prev_bboxes)

        for level in range(1, tree_depth):
            next_bboxes = rtree.bounding_boxes_at_level(self.rtree, level, gdim)
            next_vol = self._bounding_boxes_total_volume(next_bboxes)

            if next_vol >= prev_vol:
                break

            prev_bboxes = next_bboxes
            prev_vol = next_vol
        return prev_bboxes

    @cached_property_until(lambda self: (self.coordinates.dat.dat_version, self.tolerance))
    @PETSc.Log.EventDecorator()
    def partition_rtree(self):
        """Build a global Rtree from all ranks' partition bounding boxes.

        Each rank contributes bounding boxes chosen by `box_ratio_heuristic`.
        The boxes are gathered from all ranks and a single Rtree is built
        on every rank. The owning MPI rank is stored as the id of each leaf,
        so querying the tree with a point will return a list of candidate ranks
        who may have a cell containing that point.

        Returns
        -------
        :class:`~firedrake.cython.rtree.RTree`
            A global Rtree whose leaf ids are MPI rank numbers.
        """
        gdim = self.geometric_dimension

        local_bboxes = self._box_ratio_heuristic  # (n_local, 2, gdim)
        n_local = local_bboxes.shape[0]

        with temp_internal_comm(self.comm) as comm:
            # Allgather per-rank box counts
            counts = np.empty(comm.size, dtype=IntType)
            comm.Allgather(np.array([n_local], dtype=IntType), counts)
            n_total = int(counts.sum())

            # Allgatherv the bbox data
            all_bboxes_flat = np.empty(n_total * 2 * gdim, dtype=RealType)
            comm.Allgatherv(sendbuf=local_bboxes.ravel(), recvbuf=(all_bboxes_flat, counts * 2 * gdim))

        # Reshape to (n_total, 2, gdim) and split into lo/hi corner arrays.
        all_bboxes = all_bboxes_flat.reshape(n_total, 2, gdim)
        regions_lo = np.ascontiguousarray(all_bboxes[:, 0, :])  # (n_total, gdim)
        regions_hi = np.ascontiguousarray(all_bboxes[:, 1, :])  # (n_total, gdim)

        # Set the owning rank as the leaf id so queries return rank numbers.
        ids = np.repeat(np.arange(self.comm.size, dtype=np.int64), counts)

        return rtree.build_from_aabb(regions_lo, regions_hi, ids)

    @PETSc.Log.EventDecorator()
    def locate_cell(self, x, tolerance=None, cell_ignore=None):
        """Locate cell containing a given point.

        :arg x: point coordinates
        :kwarg tolerance: Tolerance for checking if a point is in a cell.
            Default is this mesh's :attr:`tolerance` property. Changing
            this from default will cause the rtree to be rebuilt which
            can take some time.
        :kwarg cell_ignore: Cell number to ignore in the search.
        :returns: cell number (int), or None (if the point is not
            in the domain)
        """
        return self.locate_cell_and_reference_coordinate(x, tolerance=tolerance, cell_ignore=cell_ignore)[0]

    def locate_reference_coordinate(self, x, tolerance=None, cell_ignore=None):
        """Get reference coordinates of a given point in its cell. Which
        cell the point is in can be queried with the locate_cell method.

        :arg x: point coordinates
        :kwarg tolerance: Tolerance for checking if a point is in a cell.
            Default is this mesh's :attr:`tolerance` property. Changing
            this from default will cause the rtree to be rebuilt which
            can take some time.
        :kwarg cell_ignore: Cell number to ignore in the search.
        :returns: reference coordinates within cell (numpy array) or
            None (if the point is not in the domain)
        """
        return self.locate_cell_and_reference_coordinate(x, tolerance=tolerance, cell_ignore=cell_ignore)[1]

    def locate_cell_and_reference_coordinate(self, x, tolerance=None, cell_ignore=None):
        """Locate cell containing a given point and the reference
        coordinates of the point within the cell.

        :arg x: point coordinates
        :kwarg tolerance: Tolerance for checking if a point is in a cell.
            Default is this mesh's :attr:`tolerance` property. Changing
            this from default will cause the rtree to be rebuilt which
            can take some time.
        :kwarg cell_ignore: Cell number to ignore in the search.
        :returns: tuple either
            (cell number, reference coordinates) of type (int, numpy array),
            or, when point is not in the domain, (None, None).
        """
        x = np.asarray(x)
        if x.size != self.geometric_dimension:
            raise ValueError("Point must have the same geometric dimension as the mesh")
        x = x.reshape((1, self.geometric_dimension))
        cells, ref_coords, _ = self.locate_cells_ref_coords_and_dists(x, tolerance=tolerance, cells_ignore=[[cell_ignore]])
        if cells[0] == -1:
            return None, None
        return cells[0], ref_coords[0]

    @PETSc.Log.EventDecorator()
    def locate_cells_ref_coords_and_dists(self, xs, tolerance=None, cells_ignore=None):
        """Locate cell containing a given a point, the reference coordinates w.r.t this cell,
        and the L^1 distance of the point to this cell. Searches through owned cells only.

        Parameters
        ----------
        xs : numpy.ndarray
            Array of points to locate, of shape (npoints, gdim)
        tolerance : float
            Tolerance for determining if a point is in a cell. By default this is the
            mesh's :attr:`tolerance` property.
        cells_ignore : numpy.ndarray
            Array of cell IDs to ignore in the cell location, of shape (npoints, n_points_ignore).
            Each column corresponds to a single coordinate in xs. By default, we don't ignore any cells.

        Returns
        -------
        tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]
            An array of cell IDs containing each point, an array containing the reference coordinates of each point,
            and an array containing reference L^1 distances to the cell.
            If the point is not found, then the cell ID will be -1.
        """
        if tolerance is None:
            tolerance = self.tolerance
        else:
            self.tolerance = tolerance
        # `xs` are the physical coordinates we query the rtree with.
        # firedrake-rtree requires these to be of type double
        xs = np.asarray(xs).real.astype(np.float64, order="C")
        if xs.shape[1] != self.geometric_dimension:
            raise ValueError("Point coordinate dimension does not match mesh geometric dimension")
        Xs = np.empty_like(xs, dtype=RealType)
        npoints = len(xs)
        if cells_ignore is None or cells_ignore[0][0] is None:
            cells_ignore = np.full((npoints, 1), -1, dtype=IntType, order="C")
        else:
            cells_ignore = np.asarray(cells_ignore, dtype=IntType, order="C")
        if cells_ignore.shape[0] != npoints:
            raise ValueError("Number of cells to ignore does not match number of points")
        assert cells_ignore.shape == (npoints, cells_ignore.shape[1])
        ref_cell_dists_l1 = np.empty(npoints, dtype=RealType)
        cells = np.empty(npoints, dtype=IntType)
        assert xs.size == npoints * self.geometric_dimension
        run_c = self._c_locator(tolerance=tolerance)
        cells_data = cells.ctypes.data_as(ctypes.POINTER(as_ctypes(IntType)))
        ref_cells_dists = ref_cell_dists_l1.ctypes.data_as(ctypes.POINTER(as_ctypes(RealType)))
        xs_data = xs.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        Xs_data = Xs.ctypes.data_as(ctypes.POINTER(as_ctypes(RealType)))
        with PETSc.Log.Event("c_locator_run"):
            err = run_c(
                self.coordinates._ctypes,
                xs_data,
                Xs_data,
                ref_cells_dists,
                cells_data,
                npoints,
                cells_ignore.shape[1],
                cells_ignore,
            )
        if err != 0:
            raise RuntimeError(f"C locator failed with error code {err}")
        return cells, Xs, ref_cell_dists_l1

    @PETSc.Log.EventDecorator()
    def _c_locator(self, tolerance=None):
        """Generates C code to compute containing cells and reference coordinates for a set of points.

        First, the rtree is queried to find candidate cells for each point. Then, for each point, we locate
        the cell which is closest to the point in the L1 norm in reference coordinates.
        """
        import firedrake.function as function
        import firedrake.pointquery_utils as pq_utils

        cache = self.__dict__.setdefault("_c_locator_cache", {})
        try:
            return cache[tolerance]
        except KeyError:
            src = pq_utils.src_locate_cell(self, tolerance=tolerance)
            src += dedent(f"""
                PetscErrorCode locator(struct Function *f,
                                       double *x,
                                       {RealType_c} *X,
                                       {RealType_c} *ref_cell_dists_l1,
                                       {IntType_c} *cells,
                                       size_t npoints,
                                       size_t ncells_ignore,
                                       {IntType_c} *cells_ignore)
                {{
                    PetscErrorCode locate_err = PETSC_SUCCESS;
                    int64_t *candidate_ids = NULL;
                    size_t *candidate_offsets = NULL;

                    RTreeError rtree_err = rtree_locate_all_at_points(
                        (const struct RTreeH *)f->rtree, x, npoints, &candidate_ids, &candidate_offsets);
                    if (rtree_err != Success) {{
                        fputs("ERROR: rtree_locate_all_at_points failed.\\n", stderr);
                        return PETSC_ERR_LIB;
                    }}

                    size_t j = 0;  /* index into x and X */
                    for(size_t i=0; i<npoints; i++) {{
                        /* i is the index into cells and ref_cell_dists_l1 */

                        /* The type definitions and arguments used here are defined as
                        statics in pointquery_utils.py */
                        struct ReferenceCoords temp_reference_coords, found_reference_coords;

                        size_t nids_i = candidate_offsets[i + 1] - candidate_offsets[i];
                        int64_t *ids_i = candidate_ids + candidate_offsets[i];

                        /* to_reference_coords is defined in
                        pointquery_utils.py. If they contain python calls, this loop will
                        not run at c-loop speed. */
                        /* cells_ignore has shape (npoints, ncells_ignore) - find the ith row */
                        {IntType_c} *cells_ignore_i = cells_ignore + i*ncells_ignore;

                        locate_err = locate_cell_from_candidates(
                            f, &x[j], &to_reference_coords,
                            &temp_reference_coords, &found_reference_coords,
                            &ref_cell_dists_l1[i], nids_i, ids_i,
                            ncells_ignore, cells_ignore_i, &cells[i]);

                        if (locate_err != PETSC_SUCCESS) {{
                            break;
                        }}

                        for (int k = 0; k < {self.geometric_dimension}; k++) {{
                            X[j] = found_reference_coords.X[k];
                            j++;
                        }}
                    }}
                    rtree_free_ids(candidate_ids, candidate_offsets[npoints]);
                    rtree_free_offsets(candidate_offsets, npoints + 1);
                    return locate_err;
                }}
            """)

            dll = op3.cc.load(
                src, "c",
                cppargs=[
                    f"-I{os.path.dirname(__file__)}",
                    f"-I{sys.prefix}/include",
                    f"-I{firedrake_rtree.get_include()}",
                    *petsctools.get_petsc_dirs(prefix="-I", subdir="include"),
                ],
                ldargs=[
                    f"-L{sys.prefix}/lib",
                    f"-L{firedrake_rtree.get_library().parent}",
                    "-lfiredrake_rtree",
                    f"-Wl,-rpath,{sys.prefix}/lib",
                    f"-Wl,-rpath,{firedrake_rtree.get_library().parent}"
                ],
                comm=self.comm
            )
            locator = getattr(dll, "locator")
            locator.argtypes = [ctypes.POINTER(function._CFunction),
                                ctypes.POINTER(ctypes.c_double),
                                ctypes.POINTER(as_ctypes(RealType)),
                                ctypes.POINTER(as_ctypes(RealType)),
                                ctypes.POINTER(as_ctypes(IntType)),
                                ctypes.c_size_t,
                                ctypes.c_size_t,
                                np.ctypeslib.ndpointer(as_ctypes(IntType), flags="C_CONTIGUOUS")]
            locator.restype = ctypes.c_int
            return cache.setdefault(tolerance, locator)

    @cached_property  # TODO: Recalculate if mesh moves. Extend this for regular meshes.
    def input_ordering(self):
        """
        Return the input ordering of the mesh vertices as a
        :func:`~.VertexOnlyMesh` whilst preserving other information, such as
        the global indices and parent mesh cell information.

        Notes
        -----
        If ``redundant=True`` at mesh creation, all the vertices will
        be returned on rank 0.

        Any points that were not found in the original mesh when it was created
        will still be present here in their originally supplied order.

        """
        if not isinstance(self.topology, VertexOnlyMeshTopology):
            raise AttributeError("Input ordering is only defined for vertex-only meshes.")
        _input_ordering = make_vom_from_vom_topology(self.topology.input_ordering, self.name + "_input_ordering")
        if _input_ordering:
            _input_ordering._parent_mesh = self
            return _input_ordering

    def cell_orientations(self):
        """Return the orientation of each cell in the mesh.

        Use :meth:`.init_cell_orientations` to initialise."""
        # View `_cell_orientations` (`CoordinatelessFunction`) as a property of
        # `MeshGeometry` as opposed to one of `MeshTopology`, and treat it just like
        # `_coordinates` (`CoordinatelessFunction`) so that we have:
        # -- Regular MeshGeometry  = MeshTopology + `_coordinates`,
        # -- Immersed MeshGeometry = MeshTopology + `_coordinates` + `_cell_orientations`.
        # Here, `_coordinates` and `_cell_orientations` both represent some geometric
        # properties (i.e., "coordinates" and "cell normals").
        #
        # Two `MeshGeometry`s can share the same `MeshTopology` and `_coordinates` while
        # having distinct definition of "cell normals"; they are then simply regarded as two
        # distinct meshes as `dot(expr, cell_normal) * dx` in general gives different results.
        #
        # Storing `_cell_orientations` in `MeshTopology` would make the `MeshTopology`
        # object only useful for specific definition of "cell normals".
        if not hasattr(self, '_cell_orientations'):
            raise CellOrientationsRuntimeError("No cell orientations found, did you forget to call init_cell_orientations?")
        return self._cell_orientations

    @PETSc.Log.EventDecorator()
    def init_cell_orientations(self, expr):
        """Compute and initialise meth:`cell_orientations` relative to a specified orientation.

        Parameters
        ----------
        expr : ufl.core.expr.Expr
            A UFL expression for the reference direction. This is a normal
            direction, except for intervals embedded in 3D, where it is a
            tangent direction because a curve in 3D has no unique normal.

        """
        import firedrake.function as function
        import firedrake.functionspace as functionspace

        if (self.ufl_cell().cellname, self.geometric_dimension) not in _supported_embedded_cell_types_and_gdims:
            raise NotImplementedError('Only implemented for intervals embedded in 2d or 3d and triangles and quadrilaterals embedded in 3d')

        if hasattr(self, '_cell_orientations'):
            raise CellOrientationsRuntimeError("init_cell_orientations already called, did you mean to do so again?")

        if not isinstance(expr, ufl.classes.Expr):
            raise TypeError("UFL expression expected!")

        if expr.ufl_shape != (self.geometric_dimension, ):
            raise ValueError(f"Mismatching shapes: expr.ufl_shape ({expr.ufl_shape}) != (self.geometric_dimension, ) (({self.geometric_dimension}, ))")

        fs = functionspace.FunctionSpace(self, 'DG', 0)
        x = ufl.SpatialCoordinate(self)
        f = function.Function(fs)

        if self.topological_dimension == 1 and self.geometric_dimension == 3:
            normal = ReferenceGrad(x)[:, 0]
        elif self.topological_dimension == 1:
            normal = ufl.as_vector((-ReferenceGrad(x)[1, 0], ReferenceGrad(x)[0, 0]))
        else:  # self.topological_dimension == 2
            normal = ufl.cross(ReferenceGrad(x)[:, 0], ReferenceGrad(x)[:, 1])

        f.interpolate(ufl.dot(expr, normal))

        cell_orientations = function.Function(fs, name="cell_orientations", dtype=np.int32)
        cell_orientations.dat.data[:] = (f.dat.data_ro < 0)
        self._cell_orientations = cell_orientations.topological

    def __getattr__(self, name):
        return getattr(self.topology, name)

    def __dir__(self):
        current = super(MeshGeometry, self).__dir__()
        return list(OrderedDict.fromkeys(dir(self.topology) + current))

    def mark_entities(self, f, label_value, label_name=None):
        """Mark selected entities.

        :arg f: The :class:`firedrake.function.Function` object that marks
            selected entities as 1. f.function_space().ufl_element()
            must be "DP" or "DQ" (degree 0) to mark cell entities and
            "P" (degree 1) in 1D or "HDiv Trace" (degree 0) in 2D or 3D
            to mark facet entities.
            Can use "Q" (degree 2) functions for 3D hex meshes until
            we support "HDiv Trace" elements on hex.
        :arg lable_value: The value used in the label.
        :arg label_name: The name of the label to store entity selections.

        All entities must live on the same topological dimension. Currently,
        one can only mark cell or facet entities.
        """
        self.topology.mark_entities(f.topological, label_value, label_name)

    def __iter__(self):
        yield self

    def unique(self):
        return self

    @PETSc.Log.EventDecorator()
    def refine_marked_elements(self, mark):
        """Adaptively refine a mesh using a DG0 marking function.

        Parameters
        ----------
        mark
            A DG0 `~firedrake.function.Function` on this mesh: cells
            with a positive value ``n`` are refined ``n`` times.

        Returns
        -------
        MeshGeometry
            The adaptively refined mesh, recording this mesh as its
            ``_adaptive_parent`` and the DMPlex points relative to it as its
            ``_adaptive_fine_to_coarse_points``, ready to be passed to
            :meth:`~firedrake.mg.mesh.HierarchyBase.add_mesh`.
        """
        from firedrake.adapt import refine_marked_elements
        return refine_marked_elements(self, mark)

    @PETSc.Log.EventDecorator()
    def curve_field(self, order, permutation_tol=None, cg_field=None):
        '''Return a function containing the curved coordinates of the mesh.

        This method requires that the mesh has been constructed from a
        netgen mesh.

        :arg order: the order of the curved mesh.
        :arg permutation_tol: ignored.
        :arg cg_field: return a CG function field representing the mesh, as opposed to a DG field.
            Defaults to the continuity of the coordinates of the original mesh.

        '''
        utils.check_netgen_installed()
        from firedrake.netgen import find_permutation, netgen_distribute
        from firedrake.functionspace import FunctionSpace
        from firedrake.function import Function

        if not hasattr(self, "netgen_mesh"):
            raise ValueError("Cannot curve a mesh that has not been generated by netgen.")
        if permutation_tol is not None:
            warnings.warn(
                "permutation_tol is no longer required to obtain the curved coordinates. "
                "This kwarg will be removed in a future release.",
                FutureWarning,
            )

        if cg_field is None:
            cg_field = not self.coordinates.function_space().finat_element.is_dg()

        # Check if the mesh is a surface mesh or two dimensional mesh
        if self.topological_dimension == 2:
            ng_element = self.netgen_mesh.Elements2D()
        else:
            ng_element = self.netgen_mesh.Elements3D()
        ng_dimension = len(ng_element)

        # Construct the coordinates as a Firedrake function
        coords_space = self.coordinates.function_space().reconstruct(degree=order)
        broken_space = coords_space.broken_space()
        if not cg_field:
            coords_space = broken_space
        new_coordinates = Function(coords_space).interpolate(self.coordinates)

        # Compute reference points using fiat
        fiat_element = new_coordinates.function_space().finat_element.fiat_equivalent
        nodes = fiat_element.dual_basis()
        ref_pts = []
        entity_ids = fiat_element.entity_dofs()
        for dim in sorted(entity_ids):
            for entity in sorted(entity_ids[dim]):
                for i in entity_ids[dim][entity]:
                    # Assert singleton point for each node.
                    pt, = nodes[i].get_point_dict().keys()
                    ref_pts.append(pt)
        reference_points = np.array(ref_pts)

        # Construct numpy arrays for physical domain data
        physical_points = np.zeros(
            (ng_dimension, reference_points.shape[0], self.geometric_dimension)
        )
        curved_points = np.zeros(
            (ng_dimension, reference_points.shape[0], self.geometric_dimension)
        )
        self.netgen_mesh.Curve(1)
        self.netgen_mesh.CalcElementMapping(reference_points, physical_points)
        self.netgen_mesh.Curve(order)
        self.netgen_mesh.CalcElementMapping(reference_points, curved_points)
        curved = ng_element.NumPy()["curved"]

        # Distribute curved cell data
        cell_node_map = new_coordinates.function_space().cell_node_list
        num_cells = cell_node_map.shape[0]
        DG0 = FunctionSpace(self, "DG", 0)
        own_curved = netgen_distribute(DG0, DG0, curved)
        own_curved = np.flatnonzero(own_curved[:num_cells])

        # Distribute coordinate data
        # Create a scalar broken space because we want the scalar section
        # from it
        scalar_broken_space = broken_space.reconstruct(
            element=broken_space.ufl_element().sub_elements[0]
        )
        own_curved_points = netgen_distribute(broken_space, scalar_broken_space, curved_points)[own_curved]
        own_physical_points = netgen_distribute(broken_space, scalar_broken_space, physical_points)[own_curved]

        # Get broken indices
        cstart, cend = self.topology_dm.getHeightStratum(0)
        cellNum = np.array(list(map(self._dm_to_entity_numbering_sec("cell").getOffset, range(cstart, cend))))
        broken_indices = cell_node_map[cellNum[own_curved]]

        # Find the correct coordinate permutation for each cell
        permutation = find_permutation(
            own_physical_points,
            new_coordinates.dat.data_ro_with_halos[broken_indices].real,
        )
        self.comm.Barrier()
        # Apply the permutation to each cell in turn
        for i in range(own_curved_points.shape[0]):
            own_curved_points[i] = own_curved_points[i, permutation[i]]

        # Assign the curved coordinates to the dat
        new_coordinates.dat.buffer.sync_roots()
        new_coordinates.dat.data_wo_with_halos[broken_indices] = own_curved_points
        return new_coordinates

    @collective
    def _rebuild(self, absorbed: ArrayLike | None = None) -> None:
        """Rebuild the topology of this mesh in-place.

        This method is currently only supported for vertex-only meshes where the topology is rebuilt
        following a change in the point set and/or a redistribution of points across ranks.

        Rebuilding the topology of a VOM is done via the following steps:
            1. Updating the underlying DMSwam
                - Removing the points listed in ``absorbed`` (if any).
                - Migrating the DMSwarm i.e., sending each remaining point to its new destination rank.
            2. Recomputing the point numbering at the level of the `MeshTopology`.
            3. Eagerly migrating the coordinate fields over to the new topology.
                Every other function on the mesh keeps its values and migrates lazily the next time its data is accessed.

        This method does not locate points and/or update the coordinates of the mesh.
        If the points of a vertex-only mesh have moved, do these steps before you call this method:
            1. Write the new positions of the points into :attr:`coordinates`.
            2. Locate the points in the parent mesh, e.g., by calling :meth:`locate_cells_ref_coords_and_dists`.
            3. Call :meth:`VertexOnlyMeshTopology.update_parent_cells` with the parent cells that step 2 gives.
            4. Write the reference coordinates that step 2 gives into :attr:`reference_coordinates`.

        Parameters
        ----------
        absorbed
            The local indices of the points to remove, in the current point ordering.

        Raises
        ------
        NotImplementedError
            If this mesh is not a vertex-only mesh.
        """
        if not isinstance(self.topology, VertexOnlyMeshTopology):
            raise NotImplementedError("In-place mutation is currently supported only for vertex-only meshes.")

        self.topology._rebuild(self.coordinates.dat.data_ro, self.reference_coordinates.dat.data_ro, absorbed)

        # Migrate coordinate fields
        self.coordinates._migrate_to_current_topology()
        self.reference_coordinates._migrate_to_current_topology()


@PETSc.Log.EventDecorator()
def make_mesh_from_coordinates(coordinates, name, tolerance=0.5):
    """Given a coordinate field build a new mesh, using said coordinate field.

    Parameters
    ----------
    coordinates : CoordinatelessFunction
        The `CoordinatelessFunction` from which mesh is made.
    name : str
        The name of the mesh.
    tolerance : numbers.Number
        The tolerance; see `Mesh`.
    comm: mpi4py.Intracomm
        Communicator.

    Returns
    -------
    MeshGeometry
        The mesh.

    """
    if hasattr(coordinates, '_as_mesh_geometry'):
        mesh = coordinates._as_mesh_geometry()
        if mesh is not None:
            return mesh

    V = coordinates.function_space()
    element = coordinates.ufl_element()
    if V.rank != 1 or len(element.reference_value_shape) != 1:
        raise ValueError("Coordinates must be from a rank-1 FunctionSpace with rank-1 value_shape.")
    orig_mesh = V.mesh()
    assert orig_mesh.ufl_cell().topological_dimension <= V.value_size

    mesh = MeshGeometry(coordinates)
    mesh.name = name
    # Mark mesh as being made from coordinates
    mesh._made_from_coordinates = True
    mesh._tolerance = tolerance
    mesh._did_reordering = orig_mesh._did_reordering
    mesh._distribution_parameters = orig_mesh._distribution_parameters
    return mesh


def _fully_localize_coordinates(dm):
    """Expand sparsely localized coordinates to cover all cells.

    For file-based periodic meshes (e.g. Gmsh), PETSc only creates
    cell-local (DG) coordinates for cells touching the periodic
    boundary. This fills in the remaining cells using CG vertex
    coordinates via ``vecGetClosure``.
    """
    gdim = dm.getCoordinateDim()
    cStart, cEnd = dm.getHeightStratum(0)
    cell_sec = dm.getCellCoordinateSection()
    coord_sec = dm.getCoordinateSection()
    coord_vec = dm.getCoordinatesLocal()
    old_cell_vec = dm.getCellCoordinatesLocal()

    # Find dofs_per_cell from an existing cell entry
    dofs_per_cell = None
    for c in range(cStart, cEnd):
        dof = cell_sec.getDof(c)
        if dof > 0:
            dofs_per_cell = dof
            break
    if dofs_per_cell is None:
        return

    # Build new section and vector covering all cells
    new_sec = PETSc.Section().create(comm=PETSc.COMM_SELF)
    new_sec.setNumFields(1)
    new_sec.setFieldComponents(0, gdim)
    new_sec.setChart(cStart, cEnd)
    for c in range(cStart, cEnd):
        new_sec.setDof(c, dofs_per_cell)
        new_sec.setFieldDof(c, 0, dofs_per_cell)
    new_sec.setUp()

    new_vec = PETSc.Vec().create(comm=PETSc.COMM_SELF)
    new_vec.setSizes((new_sec.getStorageSize(), PETSc.DETERMINE), gdim)
    new_vec.setType(coord_vec.getType())

    arr = new_vec.array
    old_arr = old_cell_vec.array
    for c in range(cStart, cEnd):
        off = new_sec.getOffset(c)
        old_dof = cell_sec.getDof(c)
        if old_dof > 0:
            old_off = cell_sec.getOffset(c)
            arr[off:off + dofs_per_cell] = old_arr[old_off:old_off + old_dof]
        else:
            arr[off:off + dofs_per_cell] = dm.vecGetClosure(
                coord_sec, coord_vec, c)[:dofs_per_cell]

    coord_dm = dm.getCoordinateDM()
    dm.setCellCoordinateDM(coord_dm.clone())
    dm.setCellCoordinateSection(gdim, new_sec)
    dm.setCellCoordinatesLocal(new_vec)


def make_mesh_from_mesh_topology(topology, name, tolerance=0.5):
    """Make mesh from topology.

    Parameters
    ----------
    topology : MeshTopology
        The `MeshTopology` from which mesh is made.
    name : str
        The name of the mesh.
    tolerance : numbers.Number
        The tolerance; see `Mesh`.

    Returns
    -------
    MeshGeometry
        The mesh.

    """
    # Construct coordinate element
    # TODO: meshfile might indicates higher-order coordinate element
    cell = topology.ufl_cell()
    dm = topology.topology_dm
    geometric_dim = dm.getCoordinateDim()
    # For periodic meshes loaded from file (e.g. Gmsh), PETSc creates
    # cell-local (DG) coordinates only for cells touching the periodic
    # boundary (sparse localization). Firedrake needs every cell to
    # have an entry, so we expand to full localization.
    if dm.getCoordinatesLocalized():
        _fully_localize_coordinates(dm)
    if not dm.getCoordinatesLocalized():
        element = finat.ufl.VectorElement("Lagrange", cell, 1, dim=geometric_dim)
    else:
        element = finat.ufl.VectorElement("DQ" if cell in [ufl.quadrilateral, ufl.hexahedron] else "DG", cell, 1, dim=geometric_dim, variant="equispaced")

    coords = coordinates_from_topology(topology, element)
    mesh = MeshGeometry(coords)
    mesh.name = name
    mesh._tolerance = tolerance
    return mesh


@PETSc.Log.EventDecorator()
def make_vom_from_vom_topology(topology, name, tolerance=0.5):
    """Make `VertexOnlyMesh` from a mesh topology.

    Parameters
    ----------
    topology : VertexOnlyMeshTopology
        The `VertexOnlyMeshTopology`.
    name : str
        The name of the mesh.
    tolerance : numbers.Number
        The tolerance; see `Mesh`.

    Returns
    -------
    MeshGeometry
        The mesh.

    """
    import firedrake.functionspaceimpl as functionspaceimpl
    import firedrake.functionspace as functionspace
    import firedrake.function as function

    gdim = topology.topology_dm.getCoordinateDim()
    cell = topology.ufl_cell()
    element = finat.ufl.VectorElement("DG", cell, 0, dim=gdim)
    coords = coordinates_from_topology(topology, element)
    vmesh = MeshGeometry(coords)
    vmesh.name = name
    vmesh._tolerance = tolerance

    # Save vertex reference coordinate (within reference cell) in function
    parent_tdim = topology._parent_mesh.ufl_cell().topological_dimension
    if parent_tdim > 0:
        reference_coordinates_fs = functionspace.VectorFunctionSpace(topology, "DG", 0, dim=parent_tdim)
        reference_coordinates_data = dmcommon.reordered_coords(topology.topology_dm, reference_coordinates_fs.dm.getLocalSection(),
                                                               (topology.num_vertices(), parent_tdim),
                                                               reference_coord=True)
        reference_coordinates = function.CoordinatelessFunction(reference_coordinates_fs, name=_generate_default_mesh_reference_coordinates_name(name))
        reference_coordinates.dat.data_wo_with_halos[...] = reference_coordinates_data
        refCoordV = functionspaceimpl.WithGeometry(reference_coordinates_fs, vmesh)
        vmesh.reference_coordinates = function.Function(refCoordV, val=reference_coordinates)
    else:
        # We can't do this in 0D so leave it undefined.
        # NOTE: We only hit this case when creating the input-ordering VOM.
        vmesh.reference_coordinates = None
    return vmesh


@PETSc.Log.EventDecorator("CreateMesh")
def Mesh(meshfile, **kwargs):
    """Construct a mesh object.

    Meshes may either be created by reading from a mesh file, or by
    providing a PETSc DMPlex object defining the mesh topology.

    :param meshfile: the mesh file name, a DMPlex object or a Netgen mesh object defining
           mesh topology.  See below for details on supported mesh
           formats.
    :param name: optional name of the mesh object.
    :param dim: optional specification of the geometric dimension
           of the mesh (ignored if not reading from mesh file).
           If not supplied the geometric dimension is deduced from
           the topological dimension of entities in the mesh.
    :param reorder: optional flag indicating whether to reorder
           meshes for better cache locality.  If not supplied the
           default value in ``parameters["reorder_meshes"]``
           is used.
    :param distribution_parameters:  an optional dictionary of options for
           parallel mesh distribution.  Supported keys are:

             - ``"partition"``: which may take the value ``None`` (use
                 the default choice), ``False`` (do not) ``True``
                 (do), or a 2-tuple that specifies a partitioning of
                 the cells (only really useful for debugging).
             - ``"partitioner_type"``: which may take ``"chaco"``,
                 ``"ptscotch"``, ``"parmetis"``, or ``"shell"``.
             - ``"overlap_type"``: a 2-tuple indicating how to grow
                 the mesh overlap.  The first entry should be a
                 :class:`DistributedMeshOverlapType` instance, the
                 second the number of levels of overlap.

    :param distribution_name: the name of parallel distribution used
           when checkpointing; if not given, the name is automatically
           generated.

    :param permutation_name: the name of entity permutation (reordering) used
           when checkpointing; if not given, the name is automatically
           generated.

    :param comm: the communicator to use when creating the mesh.  If
           not supplied, then the mesh will be created on COMM_WORLD.
           If ``meshfile`` is a DMPlex object then must be indentical
           to or congruent with the DMPlex communicator.

    :param tolerance: The relative tolerance (i.e. as defined on the reference
           cell) for the distance a point can be from a cell and still be
           considered to be in the cell. Defaults to 0.5. Increase
           this if point at mesh boundaries (either rank local or global) are
           reported as being outside the mesh, for example when creating a
           :class:`VertexOnlyMesh`. Note that this tolerance uses an L1
           distance (aka 'manhattan', 'taxicab' or rectilinear distance) so
           will scale with the dimension of the mesh.

    :param netgen_flags: The dictionary of flags to be passed to ngsPETSc.

    When the mesh is read from a file the following mesh formats
    are supported (determined, case insensitively, from the
    filename extension):

    * GMSH: with extension `.msh`
    * Exodus: with extension `.e`, `.exo`
    * CGNS: with extension `.cgns`
    * Triangle: with extension `.node`
    * HDF5: with extension `.h5`, `.hdf5`
      (Can only load HDF5 files created by
      :meth:`~.CheckpointFile.save_mesh` method.)

    .. note::

        When the mesh is created directly from a DMPlex object or a Netgen
        mesh object, the ``dim`` parameter is ignored (the DMPlex already
        knows its geometric and topological dimensions).

    """
    import firedrake.function as function

    user_comm = kwargs.get("comm", COMM_WORLD)
    name = kwargs.get("name", DEFAULT_MESH_NAME)
    reorder = kwargs.get("reorder", None)
    if reorder is None:
        reorder = parameters["reorder_meshes"]
    distribution_parameters = kwargs.get("distribution_parameters", None)
    if distribution_parameters is None:
        distribution_parameters = {}
    if isinstance(meshfile, Path):
        meshfile = str(meshfile)
    if isinstance(meshfile, str) and \
       any(meshfile.lower().endswith(ext) for ext in ['.h5', '.hdf5']):
        from firedrake.output import CheckpointFile

        with CheckpointFile(meshfile, 'r', comm=user_comm) as afile:
            return afile.load_mesh(name=name, reorder=reorder,
                                   distribution_parameters=distribution_parameters)
    elif isinstance(meshfile, function.Function):
        coordinates = meshfile.topological
    elif isinstance(meshfile, function.CoordinatelessFunction):
        coordinates = meshfile
    else:
        coordinates = None
    if coordinates is not None:
        return make_mesh_from_coordinates(coordinates, name)

    tolerance = kwargs.get("tolerance", 0.5)

    from_netgen = netgen and isinstance(meshfile, netgen.libngpy._meshing.Mesh)

    # We don't need to worry about using a user comm in these cases as
    # they all immediately call a petsc4py which in turn uses a PETSc
    # internal comm
    geometric_dim = kwargs.get("dim", None)
    if isinstance(meshfile, PETSc.DMPlex):
        plex = meshfile
        if MPI.Comm.Compare(user_comm, plex.comm.tompi4py()) not in {MPI.CONGRUENT, MPI.IDENT}:
            raise ValueError("Communicator used to create `plex` must be at least congruent to the communicator used to create the mesh")
    elif from_netgen:
        from firedrake.netgen import FiredrakeMesh

        petsctools.cite("Betteridge2024")
        netgen_flags = kwargs.get("netgen_flags", {"quad": False, "transform": None, "purify_to_tets": False})
        netgen_firedrake_mesh = FiredrakeMesh(meshfile, netgen_flags, user_comm)
        plex = netgen_firedrake_mesh.meshMap.petscPlex
        plex.setName(_generate_default_mesh_topology_name(name))

    else:
        basename, ext = os.path.splitext(meshfile)
        if ext.lower() in ['.e', '.exo']:
            plex = _from_exodus(meshfile, user_comm)
        elif ext.lower() == '.cgns':
            plex = _from_cgns(meshfile, user_comm)
        elif ext.lower() == '.msh':
            if geometric_dim is not None:
                opts = {"dm_plex_gmsh_spacedim": geometric_dim}
            else:
                opts = {}
            opts = OptionsManager(opts, "")
            with opts.inserted_options():
                plex = _from_gmsh(meshfile, user_comm)
        elif ext.lower() == '.node':
            plex = _from_triangle(meshfile, geometric_dim, user_comm)
        else:
            raise RuntimeError(f"Mesh file {meshfile} has unknown format '{ext[1:]}'.")
        plex.setName(_generate_default_mesh_topology_name(name))
    # Create mesh topology
    submesh_parent = kwargs.get("submesh_parent", None)
    topology = MeshTopology(plex, name=plex.getName(), reorder=reorder,
                            distribution_parameters=distribution_parameters,
                            distribution_name=kwargs.get("distribution_name"),
                            permutation_name=kwargs.get("permutation_name"),
                            submesh_parent=submesh_parent.topology if submesh_parent else None,
                            comm=user_comm)
    mesh = make_mesh_from_mesh_topology(topology, name)

    if from_netgen:
        mesh.netgen_mesh = netgen_firedrake_mesh.meshMap.ngMesh
        mesh.netgen_flags = netgen_flags

        # Curve the mesh, if requested
        degree = netgen_flags.get("degree", 1)
        if degree != 1:
            permutation_tol = netgen_flags.get("permutation_tol", None)
            cg = netgen_flags.get("cg", None)
            coordinates = mesh.curve_field(
                order=degree,
                permutation_tol=permutation_tol,
                cg_field=cg,
            )
            # Do not redistribute the mesh
            reorder_noop = None
            temp = Mesh(coordinates,
                        reorder=reorder_noop,
                        perm_is=mesh._dm_renumbering,
                        distribution_parameters=DISTRIBUTION_PARAMETERS_NOOP,
                        comm=mesh.comm)
            temp.netgen_mesh = mesh.netgen_mesh
            temp.netgen_flags = mesh.netgen_flags
            temp.sfBC = mesh.sfBC
            temp.sfBC_orig = mesh.sfBC_orig
            temp._distribution_parameters = mesh._distribution_parameters
            temp._did_reordering = mesh._did_reordering
            mesh = temp

    mesh.submesh_parent = submesh_parent
    mesh._tolerance = tolerance
    return mesh


@PETSc.Log.EventDecorator("CreateExtMesh")
def ExtrudedMesh(
    mesh: MeshGeometry,
    layers: numbers.Integral,
    layer_height: numbers.Number | np.ndarray | None = None,
    extrusion_type: Literal["uniform", "radial", "radial_hedgehog", "custom"] = "uniform",
    periodic: bool = False,
    kernel=None,
    gdim=None,
    name=None,
    tolerance=0.5,
):
    """Build an extruded mesh from an input mesh.

    Parameters
    ----------
    mesh : firedrake.mesh.MeshGeometry
        The unstructured base mesh.
    layers : numbers.Integral
        The number of extruded cell layers in the "vertical" direction.
    layer_height : numbers.Number | numpy.ndarray | None
        The layer height. A scalar value will result in evenly-spaced layers,
        whereas an array of values will vary the layer height through the extrusion.
        If this is omitted, the value defaults to 1/layers (i.e. the extruded mesh
        has total height 1.0) unless a custom kernel is used.
    extrusion_type : str
        The algorithm to employ to calculate the extruded coordinates. One of
        "uniform", "radial", "radial_hedgehog" or "custom". See below.

        The various values of ``extrusion_type`` have the following meanings:

        ``"uniform"``
            the extruded mesh has an extra spatial
            dimension compared to the base mesh. The layers exist
            in this dimension only.

        ``"radial"``
            the extruded mesh has the same number of
            spatial dimensions as the base mesh; the cells are
            radially extruded outwards from the origin. This
            requires the base mesh to have topological dimension
            strictly smaller than geometric dimension.

        ``"radial_hedgehog"``
            similar to `radial`, but the cells
            are extruded in the direction of the outward-pointing
            cell normal (this produces a P1dgxP1 coordinate field).
            In this case, a radially extruded coordinate field
            (generated with ``extrusion_type="radial"``) is
            available in the ``radial_coordinates`` attribute.

        ``"custom"``
            use a custom kernel to generate the extruded coordinates
    periodic : bool
        The flag for periodic extrusion. Can be used with any ``extrusion_type``
        to make annulus, torus, etc.
    kernel : pyop3.Function | None
        A :class:`pyop3.Function` to produce coordinates for the extruded mesh.
        See :func:`firedrake.extrusion_utils.make_extruded_coords` for more details.
    gdim : int | None
        The number of spatial dimensions of the resulting mesh (this is only used
        if a custom kernel is provided).
    name : str | None
        Optional name for the extruded mesh.
    tolerance : float
        The relative tolerance (i.e. as defined on the reference cell) for the
        distance a point can be from a cell and still be considered to be in the
        cell. Note that this tolerance uses an L1 distance (a.k.a. 'manhattan',
        'taxicab' or rectilinear distance) so will scale with the dimension of the
        mesh.

    Notes
    -----
    For more details see the :doc:`manual section on extruded meshes </extruded-meshes>`.

    """
    import firedrake.functionspace as functionspace
    import firedrake.function as function

    if name is not None and name == mesh.name:
        raise ValueError("Extruded mesh and base mesh can not have the same name")
    name = name if name is not None else mesh.name + "_extruded"
    layers = np.asarray(layers, dtype=IntType)
    if layer_height is None:
        # Default to unit
        layer_height = 1 / layers

    num_layers = layers

    # All internal logic works with layers of base mesh (not layers of cells)
    layers = layers + 1

    try:
        assert num_layers == len(layer_height)
    except TypeError:
        # layer_height is a scalar; equi-distant layers are fine
        pass

    topology = ExtrudedMeshTopology(mesh.topology, layers, periodic=periodic)

    if extrusion_type == "uniform":
        pass
    elif extrusion_type in ("radial", "radial_hedgehog"):
        # do not allow radial extrusion if tdim = gdim
        if mesh.geometric_dimension == mesh.topological_dimension:
            raise RuntimeError("Cannot radially-extrude a mesh with equal geometric and topological dimension")
    else:
        # check for kernel
        if kernel is None:
            raise RuntimeError("If the custom extrusion_type is used, a kernel must be provided")
        # otherwise, use the gdim that was passed in
        if gdim is None:
            raise RuntimeError("The geometric dimension of the mesh must be specified if a custom extrusion kernel is used")

    helement = mesh._coordinates.ufl_element().sub_elements[0]
    if extrusion_type == 'radial_hedgehog':
        helement = helement.reconstruct(family="DG", variant="equispaced")
    if periodic:
        velement = finat.ufl.FiniteElement("DP", ufl.interval, 1, variant="equispaced")
    else:
        velement = finat.ufl.FiniteElement("Lagrange", ufl.interval, 1)
    element = finat.ufl.TensorProductElement(helement, velement)

    if gdim is None:
        gdim = mesh.geometric_dimension + (extrusion_type == "uniform")
    coordinates_fs = functionspace.VectorFunctionSpace(topology, element, dim=gdim)

    coordinates = function.CoordinatelessFunction(coordinates_fs, name=_generate_default_mesh_coordinates_name(name))

    eutils.make_extruded_coords(topology, mesh._coordinates, coordinates,
                                layer_height, extrusion_type=extrusion_type, kernel=kernel)

    self = make_mesh_from_coordinates(coordinates, name)
    self._base_mesh = mesh

    if extrusion_type == "radial_hedgehog":
        helement = mesh._coordinates.ufl_element().sub_elements[0].reconstruct(family="CG")
        element = finat.ufl.TensorProductElement(helement, velement)
        fs = functionspace.VectorFunctionSpace(self, element, dim=gdim)
        self.radial_coordinates = function.Function(fs, name=name + "_radial_coordinates")
        eutils.make_extruded_coords(topology, mesh._coordinates, self.radial_coordinates,
                                    layer_height, extrusion_type="radial", kernel=kernel)
    self._tolerance = tolerance
    return self


class MissingPointsBehaviour(enum.Enum):
    IGNORE = "ignore"
    ERROR = "error"
    WARN = "warn"


@PETSc.Log.EventDecorator()
def VertexOnlyMesh(mesh, vertexcoords, reorder=None, missing_points_behaviour='error',
                   tolerance=None, redundant=True, name=None):
    """
    Create a vertex only mesh, immersed in a given mesh, with vertices defined
    by a list of coordinates.

    :arg mesh: The unstructured mesh in which to immerse the vertex only mesh.
    :arg vertexcoords: A list of coordinate tuples which defines the vertices.
    :kwarg reorder: optional flag indicating whether to reorder
           meshes for better cache locality.  If not supplied the
           default value in ``parameters["reorder_meshes"]``
           is used.
    :kwarg missing_points_behaviour: optional string argument for what to do
        when vertices which are outside of the mesh are discarded. If
        ``'warn'``, will print a warning. If ``'error'`` will raise a
        :class:`~.VertexOnlyMeshMissingPointsError`. If ``'ignore'``, will do
        nothing. Default is ``'error'``.
    :kwarg tolerance: The relative tolerance (i.e. as defined on the reference
        cell) for the distance a point can be from a mesh cell and still be
        considered to be in the cell. Note that this tolerance uses an L1
        distance (aka 'manhattan', 'taxicab' or rectilinear distance) so
        will scale with the dimension of the mesh. The default is the parent
        mesh's ``tolerance`` property. Changing this from default will
        cause the parent mesh's rtree to be rebuilt which can take some
        time.
    :kwarg redundant: If True, the mesh will be built using just the vertices
        which are specified on rank 0. If False, the mesh will be built using
        the vertices specified by each rank. Care must be taken when using
        ``redundant = False``: see the note below for more information.
    :kwarg name: Optional name for the new ``VertexOnlyMesh``. If none is
        specified a name will be generated from the parent mesh name.

    .. note::

        The vertex only mesh uses the same communicator as the input ``mesh``.

    .. note::

        Extruded meshes with variable extrusion layers are not yet supported.
        See note below about ``VertexOnlyMesh`` as input.

    .. note::
        When running in parallel with ``redundant = False``, ``vertexcoords``
        will redistribute to the mesh partition where they are located. This
        means that if rank A has ``vertexcoords`` {X} that are not found in the
        mesh cells owned by rank A but are found in the mesh cells owned by
        rank B, then they will be moved to rank B.

    .. note::
        If the same coordinates are supplied more than once, they are always
        assumed to be a new vertex.

    """
    petsctools.cite("nixonhill2023consistent")

    if mesh.topological_dimension == 0:
        raise NotImplementedError(
            "A vertex-only mesh cannot be immersed in a mesh of topological dimension 0."
        )

    if tolerance is None:
        tolerance = mesh.tolerance
    else:
        mesh.tolerance = tolerance

    vertexcoords = np.asarray(vertexcoords, dtype=RealType)

    if reorder is None:
        reorder = parameters["reorder_meshes"]

    gdim = mesh.geometric_dimension
    _, pdim = vertexcoords.shape

    if not np.isclose(np.sum(abs(vertexcoords.imag)), 0):
        raise ValueError("Point coordinates must have zero imaginary part")
    if pdim != gdim:
        raise ValueError(f"Mesh geometric dimension {gdim} must match point list dimension {pdim}")

    swarm, input_ordering_swarm, n_missing_points = _pic_swarm_in_mesh(
        mesh, vertexcoords, tolerance=tolerance, redundant=redundant
    )

    missing_points_behaviour = MissingPointsBehaviour(missing_points_behaviour)
    if missing_points_behaviour != MissingPointsBehaviour.IGNORE:
        n_missing_points_global = mesh.comm.allreduce(n_missing_points, op=MPI.SUM)
        if n_missing_points_global:
            error = VertexOnlyMeshMissingPointsError(n_missing_points_global)
            if missing_points_behaviour == MissingPointsBehaviour.ERROR:
                raise error
            elif missing_points_behaviour == MissingPointsBehaviour.WARN:
                from warnings import warn
                warn(str(error))
            else:
                raise ValueError("missing_points_behaviour must be IGNORE, ERROR or WARN")

    name = name if name is not None else mesh.name + "_immersed_vom"
    swarm.setName(_generate_default_mesh_topology_name(name))
    input_ordering_swarm.setName(_generate_default_mesh_topology_name(name) + "_input_ordering")

    topology = VertexOnlyMeshTopology(
        swarm,
        mesh.topology,
        name=swarm.getName(),
        reorder=reorder,
        input_ordering_swarm=input_ordering_swarm,
    )
    vmesh_out = make_vom_from_vom_topology(topology, name, tolerance)
    vmesh_out._parent_mesh = mesh

    return vmesh_out


class VertexOnlyMeshSF:
    """A PETSc.SF to use for VertexOnlyMesh. Provides convenience
    methods of constructing and broadcasting/reducing using a star forest."""

    def __init__(self, sf: PETSc.SF) -> None:
        if not isinstance(sf, PETSc.SF):
            raise TypeError(f"`sf` must be a `PETSc.SF`, not a {type(sf).__name__}")

        self.sf = sf

    @cached_property
    def graph(self) -> tuple[int, np.ndarray, np.ndarray]:
        """The graph defining the star forest."""
        nroots, ilocal, iremote = self.sf.getGraph()
        ilocal.setflags(write=False)
        iremote.setflags(write=False)
        return nroots, ilocal, iremote

    @property
    def nroots(self) -> int:
        """Number of root vertices on this rank."""
        return self.graph[0]

    @property
    def leaf_indices(self) -> np.ndarray:
        """Local indices into the leafdata buffer."""
        return self.graph[1]

    @property
    def remote(self) -> np.ndarray:
        """The remote array defining the connectivity of the star forest.
        These are (rank, index) pairs determining the root associated with each leaf.
        """
        return self.graph[2]

    @property
    def nleaves(self) -> int:
        """Number of leaves, equal to len(self.leaf_indices)."""
        return len(self.leaf_indices)

    @property
    def input_ranks(self) -> np.ndarray:
        """MPI ranks owning the corresponding roots."""
        return self.remote[:, 0]

    @property
    def input_indices(self) -> np.ndarray:
        """Indices of the input roots, local to `self.input_ranks`."""
        return self.remote[:, 1]

    @cached_property
    def leaf_buffer_size(self) -> int:
        """Length required for a buffer for broadcasting to leaves.
        """
        # implemented here since petsc4py doesn't expose `PetscSFGetLeafRange`.
        return 0 if self.nleaves == 0 else int(self.leaf_indices.max()) + 1

    @classmethod
    @PETSc.Log.EventDecorator()
    def candidate_sf(cls, parent_mesh: MeshGeometry, root_coordinates: np.ndarray) -> "VertexOnlyMeshSF":
        """Return the candidate star forest used for embedding a VertexOnlyMesh.
        This is star forest which maps input coordinates (the `root_coordinates`)
        to candidate points on MPI ranks determined by the parent mesh's partition R-tree.

        Parameters
        ----------
        parent_mesh : MeshGeometry
            The parent mesh of the VertexOnlyMesh.
        root_coordinates : np.ndarray
            The coordinates of the input points.
        """
        root_coordinates = np.asarray(
            root_coordinates.real,
            dtype=np.float64,
            order="C",
        )
        remote = rtree.discover_remote_roots(
            parent_mesh.partition_rtree,
            root_coordinates,
            parent_mesh.comm,
        )
        sf = PETSc.SF().create(comm=parent_mesh.comm)
        sf.setGraph(len(root_coordinates), None, remote)

        return cls(sf)

    @contextmanager
    def _mpi_unit(self, values: np.ndarray):
        item_count = np.prod(values.shape[1:])

        try:
            base_type = MPI._typedict[values.dtype.char]
        except KeyError:
            base_type = MPI.BYTE
            item_count *= values.dtype.itemsize

        if item_count == 1:
            # No need to create contiguous unit
            # freeing is handled automatically
            yield base_type
            return

        unit = base_type.Create_contiguous(item_count)
        unit.Commit()
        try:
            yield unit
        finally:
            unit.Free()

    def _check_arrays(
        self,
        root_values: np.ndarray,
        leaf_values: np.ndarray,
    ) -> None:
        if root_values.shape[0] != self.nroots:
            raise ValueError("Number of root values does not match number of roots in the SF.")
        if not root_values.flags.c_contiguous:
            raise ValueError("`root_values` must have row-major ordering, do not pass a transposed view")
        if leaf_values.shape[0] < self.leaf_buffer_size:
            raise ValueError("Leaf array is too small for the SF leaf indices.")
        if leaf_values.shape[1:] != root_values.shape[1:]:
            raise ValueError("`leaf_values` shape does not match `root_values`.")
        if leaf_values.dtype != root_values.dtype:
            raise TypeError("`leaf_values` dtype does not match `root_values`.")
        if not leaf_values.flags.c_contiguous:
            raise ValueError("`leaf_values` must have row-major ordering, do not pass a transposed view")

    def broadcast(
        self,
        root_values: np.ndarray,
        leaf_values: np.ndarray | None = None,
        op: MPI.Op = MPI.REPLACE,
    ) -> np.ndarray:
        if leaf_values is None:
            leaf_shape = (self.leaf_buffer_size,) + root_values.shape[1:]
            leaf_values = np.empty(leaf_shape, dtype=root_values.dtype)

        self._check_arrays(root_values, leaf_values)

        with self._mpi_unit(root_values) as unit:
            self.sf.bcastBegin(unit, root_values, leaf_values, op)
            self.sf.bcastEnd(unit, root_values, leaf_values, op)
        return leaf_values

    def reduce(
        self,
        leaf_values: np.ndarray,
        root_values: np.ndarray,
        op: MPI.Op = MPI.REPLACE,
    ) -> np.ndarray:
        self._check_arrays(root_values, leaf_values)

        with self._mpi_unit(root_values) as unit:
            self.sf.reduceBegin(unit, leaf_values, root_values, op)
            self.sf.reduceEnd(unit, leaf_values, root_values, op)
        return root_values

    def create_embedded_leaf_sf(
        self,
        mask: np.ndarray,
    ) -> "VertexOnlyMeshSF":
        if mask.shape != (self.nleaves,):
            raise ValueError("mask must contain one entry per leaf")
        selected_leaf_indices = self.leaf_indices[mask]
        return type(self)(self.sf.createEmbeddedLeafSF(selected_leaf_indices))


class FiredrakeDMSwarm(PETSc.DMSwarm):
    """A DMSwarm for use with :func:`VertexOnlyMesh`. This class provides
    convenience methods for creating the swarm, and accessing fields defined
    on the swarm.
    """
    @classmethod
    def from_fields(
        cls,
        cell_dm: PETSc.DM,
        gdim: int,
        fields: dict[str, np.ndarray],
    ) -> "FiredrakeDMSwarm":
        """Create a Firedrake DMSwarm and populate its fields from numpy arrays.

        Parameters
        ----------
        cell_dm : PETSc.DM
            The PETSc DM containing the cells in which the swarm is embedded.
        gdim : int
            The geometric dimension of the embedding mesh.
        fields : dict[str, numpy.ndarray]
            Fields to register on the DMSwarm. Size and dtype is determined
            automatically from the arrays.

        Returns
        -------
        FiredrakeDMSwarm
            The swarm with all supplied field values copied into it.
        """
        swarm = cls()
        PETSc.DMSwarm.create(swarm, comm=cell_dm.comm)

        swarm.setDimension(gdim)
        swarm.setCoordinateDim(gdim)
        swarm.setCellDM(cell_dm)
        if not isinstance(cell_dm, PETSc.DMSwarm):
            swarm.setType(PETSc.DMSwarm.Type.PIC)

        # PETSc registers these fields automatically when creating a DMSWarm, so skip
        # registering them here.
        builtin_fields = {"DMSwarmPIC_coor", "DMSwarm_rank", f"{cell_dm.getName()}_cellid"}
        for name, values in fields.items():
            if name not in builtin_fields:
                size = int(np.prod(values.shape[1:]))
                swarm.registerField(name, size, dtype=values.dtype)

        swarm.finalizeFieldRegister()
        swarm.setLocalSizes(len(fields["DMSwarmPIC_coor"]), -1)
        for name, values in fields.items():
            swarm.set_field(name, values)
        return swarm

    def set_halo_sf(
        self,
        n_owned: int,
        owner_ranks: np.ndarray,
        owner_indices: np.ndarray,
    ) -> None:
        """Set the point SF connecting halo points to their owners.

        Parameters
        ----------
        n_owned : int
            Number of owned points, which precede halo points in the swarm.
        owner_ranks : numpy.ndarray
            Owning MPI rank for each halo point.
        owner_indices : numpy.ndarray
            Local index on the owning rank for each halo point.
        """
        npoints = self.getLocalSize()
        local = np.arange(n_owned, npoints, dtype=IntType)
        remote = np.empty((len(owner_ranks), 2), dtype=IntType)
        remote[:, 0] = owner_ranks
        remote[:, 1] = owner_indices

        sf = self.getPointSF()
        sf.setGraph(npoints, local, remote)
        self.setPointSF(sf)

    @contextmanager
    def field(self, name: str) -> Generator[np.ndarray]:
        """Context manager to access a field on the DMSwarm.

        Parameters
        ----------
        name : str
            The name of the field to access.

        Yields
        ------
        numpy.ndarray
            The field as a NumPy array. The array and views derived from it
            must not be used after leaving the context.
        """
        # petsc4py will error if you try to access an active field without first restoring it.
        values = self.getField(name)
        try:
            yield values
        finally:
            self.restoreField(name)

    def set_field(self, name: str, values: np.ndarray) -> None:
        """Set the values of a DMSwarm field.

        Parameters
        ----------
        name : str
            Name of the field.
        values : numpy.ndarray
            Values to copy into the field.
        """
        with self.field(name) as field:
            field[...] = np.asarray(values).reshape(field.shape)

    def getDepthStratum(self, dimension: int) -> tuple[int, int]:
        assert dimension == 0
        return (0, self.getLocalSize())

    def getHeightStratum(self, dimension: int) -> tuple[int, int]:
        return self.getDepthStratum(dimension)

    def getTransitiveClosure(self, point: int) -> tuple[np.ndarray, np.ndarray]:
        return (np.asarray([point], dtype=IntType), [0])

    def getChart(self):
        return self.getDepthStratum(0)


@PETSc.Log.EventDecorator()
def _pic_swarm_in_mesh(
    parent_mesh: MeshGeometry,
    coords: np.ndarray,
    fields: Sequence[tuple] = (),
    tolerance: float | None = None,
    redundant: bool = True,
) -> tuple[FiredrakeDMSwarm, FiredrakeDMSwarm, int]:
    """Create the immersed and input-ordering DMSwarms of the given `coords` in
    the `parent_mesh`.

    Parameters
    ----------
    parent_mesh : MeshGeometry
        The mesh in which to immerse the points.
    coords : numpy.ndarray
        Point coordinates with shape ``(npoints, gdim)``.
    fields : sequence of tuple, optional
        Additional ``(name, block_size, dtype)`` fields to register on the
        distributed swarm.
    tolerance : float, optional
        Reference-cell tolerance used when locating points.
    redundant : bool
        If true, use only the coordinates supplied on MPI rank zero.

    Returns
    -------
    FiredrakeDMSwarm
        The swarm distributed according to the parent mesh.
    FiredrakeDMSwarm
        A swarm preserving the input rank and point ordering, including
        points not found in the parent mesh.
    int
        Number of input points not found in the parent mesh on this rank.

    Notes
    -----
    The input-ordering swarm uses the distributed swarm's PETSc DM as its
    CellDM. Its cell IDs are therefore local indices into the distributed
    swarm rather than parent-mesh cell numbers.
    """

    if tolerance is None:
        tolerance = parent_mesh.tolerance
    else:
        parent_mesh.tolerance = tolerance

    if parent_mesh.extruded and parent_mesh.variable_layers:
        raise NotImplementedError(
            "Cannot create a DMSwarm in an ExtrudedMesh with variable layers."
        )
    coords = np.asarray(coords, dtype=RealType)
    gdim = parent_mesh.geometric_dimension
    # in the redundant=True case we discard all the points not on rank zero
    # TODO: Here rank 0 queries the partition rtree while all other ranks wait.
    # We should load balance this by scattering chunks from rank 0 to all other ranks.
    # This would change the semantics of the input-ordering, however, so we would
    # need a 'work-to-input' SF which we would compose with the candidate SF.
    if redundant and parent_mesh.comm.rank != 0:
        coords = np.empty((0, gdim), dtype=RealType)

    (
        winner_sf,
        winner_cells,
        winner_ref_coords,
        winner_ranks,
        parent_cell_nums,
        reference_coords,
        physical_coords,
    ) = _parent_mesh_embedding(
        parent_mesh,
        coords,
        tolerance,
    )

    nroots = len(winner_cells)
    missing_roots = winner_ranks == -1
    n_missing_points = int(np.count_nonzero(missing_roots))
    input_owner_ranks = np.where(
        missing_roots, parent_mesh.comm.size + 1, winner_ranks
    )  # missing points receive an invalid rank

    # assign global indices
    start_idx = parent_mesh.comm.exscan(nroots) or 0
    global_idxs = start_idx + np.arange(nroots, dtype=IntType)
    global_idxs_leaves = winner_sf.broadcast(global_idxs)[winner_sf.leaf_indices]

    n_owned = winner_sf.nleaves
    cell_numbers = parent_cell_nums
    # convert firedrake local cell numbering into DMPlex numbering
    cell_ids = parent_mesh._new_to_old_cell_numbering[cell_numbers]

    # Create and populate the immersed DMSwarm.
    cell_dm = parent_mesh.topology.topology_dm
    swarm_fields = {
        "DMSwarmPIC_coor": physical_coords,
        f"{cell_dm.getName()}_cellid": cell_ids,  # Stores DMPlex numbering
        "parentcellnum": parent_cell_nums,  # Stores firedrake cell numbering
        "refcoord": reference_coords,
        "globalindex": global_idxs_leaves,
        "DMSwarm_rank": np.full(n_owned, parent_mesh.comm.rank, dtype=IntType),
        "inputrank": winner_sf.input_ranks.astype(IntType),
        "inputindex": winner_sf.input_indices.astype(IntType),
        "migration_origin": np.column_stack([
            np.full(n_owned, parent_mesh.comm.rank, dtype=IntType),
            np.arange(n_owned, dtype=IntType)
        ])  # Stores the pair (origin rank, origin local index) of each particle in the previous topology
    }
    for name, size, dtype in fields:
        swarm_fields[name] = np.empty((n_owned, size), dtype=dtype)
    swarm = FiredrakeDMSwarm.from_fields(cell_dm, gdim, swarm_fields)

    # The distributed swarm contains owned points only.
    empty = np.empty(0, dtype=IntType)
    swarm.set_halo_sf(n_owned, empty, empty)

    # Send each winner's local swarm index to its input root.
    # The input-ordering swarm uses these as cell IDs into the distributed swarm.
    winner_swarm_idx_buf = np.full(winner_sf.leaf_buffer_size, -1, dtype=IntType)
    winner_swarm_idx_buf[winner_sf.leaf_indices] = np.arange(n_owned, dtype=IntType)
    winner_swarm_idx_roots = np.full(nroots, -1, dtype=IntType)
    winner_sf.reduce(winner_swarm_idx_buf, winner_swarm_idx_roots, op=MPI.MAX)

    # Create the corresponding input-ordering swarm.
    input_fields = {
        "DMSwarmPIC_coor": coords,
        f"{swarm.getName()}_cellid": winner_swarm_idx_roots,
        "parentcellnum": winner_cells,
        "refcoord": winner_ref_coords,
        "globalindex": global_idxs,
        "DMSwarm_rank": input_owner_ranks.astype(IntType),
        "inputrank": np.full(nroots, parent_mesh.comm.rank, dtype=IntType),
        "inputindex": np.arange(nroots, dtype=IntType),
    }
    original_ordering_swarm = FiredrakeDMSwarm.from_fields(swarm, gdim, input_fields)
    original_ordering_swarm.set_halo_sf(nroots, empty, empty)
    return swarm, original_ordering_swarm, n_missing_points


@PETSc.Log.EventDecorator()
def _parent_mesh_embedding(
    parent_mesh,
    coords,
    tolerance,
):
    """Find the parent mesh cells containing the given coordinates.

    Uses a distributed R-tree to identify candidate ranks for each point,
    then assigns owning cells using sparse communication.

    Parameters
    ----------
    parent_mesh : Mesh
        The parent mesh to embed in.
    coords : np.ndarray
        The coordinates to embed, of shape `(npoints, dim)`.
    tolerance : float
        The relative tolerance (i.e. as defined on the reference cell) for the
        distance a point can be from a cell and still be considered to be in
        the cell. Note that this tolerance uses an L1
        distance (aka 'manhattan', 'taxicab' or rectilinear distance) so
        will scale with the dimension of the mesh. The default is the parent
        mesh's `tolerance` property. Changing this from default will
        cause the parent mesh's rtree to be rebuilt which can take some
        time.

    Returns
    -------
    winner_sf : VertexOnlyMeshSF
        The star forest connecting each located root point to its unique winning
        leaf on the rank owning the selected parent cell.
    winner_cells : np.ndarray
        An array of shape `(nroots,)` containing the Firedrake cell number on
        the winner rank for each root point. -1 for missing points.
    winner_ref_coords : np.ndarray
        An array of shape `(nroots, ref_dim)`, containing the reference
        coordinates inside the winner cell of each point. NaN for missing points.
    winner_ranks : np.ndarray
        An array of shape `(nroots,)` containing the MPI ranks that own the winning
        cells for each point. -1 for missing points.
    parent_cell_nums : np.ndarray
        Firedrake parent cell numbers for the embedded leaves.
    reference_coords : np.ndarray
        Reference coordinates for the embedded leaves.
    physical_coords : np.ndarray
        Physical coordinates for the winning leaves.
    """
    # `candidate_sf` is a star forest where each root is an input point,
    # and its leaves are candidate points on ranks which may own the point
    candidate_sf = VertexOnlyMeshSF.candidate_sf(parent_mesh, coords)
    nroots = candidate_sf.nroots  # nroots == coords.shape[0]

    # send coords to the candidates, and locate each candidate point
    coords = candidate_sf.broadcast(coords)
    parent_cell_nums, ref_coords, ref_cell_dists = (
        parent_mesh.locate_cells_ref_coords_and_dists(coords, tolerance)
    )
    # Immersed manifold case: the reference coords have an extra dimension we can safely drop
    if parent_mesh.geometric_dimension > parent_mesh.topological_dimension:
        ref_coords = np.ascontiguousarray(ref_coords[:, :parent_mesh.topological_dimension])

    # Keep candidates which are found in a cell locally.
    keep = parent_cell_nums != -1
    # Keep candidates which attain the minimum L1 distance.
    # TODO: try packing these next two reductions into (distance, -owner_rank) and reduce with MPI.MINLOC
    root_distance_min = np.full(nroots, np.inf, dtype=RealType)
    candidate_sf.reduce(
        np.where(keep, ref_cell_dists, np.inf),
        root_distance_min,
        op=MPI.MIN,
    )
    keep &= ref_cell_dists == candidate_sf.broadcast(root_distance_min)

    # Multiple ranks may own cells at the minimum distance.
    # Break ties by choosing the highest rank.
    winner_ranks = np.full(nroots, -1, dtype=IntType)
    candidate_sf.reduce(
        np.where(keep, parent_mesh.comm.rank, -1).astype(IntType),
        winner_ranks,
        op=MPI.MAX,
    )
    keep &= parent_mesh.comm.rank == candidate_sf.broadcast(winner_ranks)

    # This SF maps every located root to its unique winning owned leaf.
    winner_sf = candidate_sf.create_embedded_leaf_sf(keep)

    # send winning cell number and ref coords to roots
    # TODO: Fuse these into a single reduction.
    winner_cells = np.full(nroots, -1, dtype=IntType)
    winner_sf.reduce(parent_cell_nums, winner_cells)

    winner_ref_coords = np.full((nroots, ref_coords.shape[1]), np.nan, dtype=RealType)
    winner_sf.reduce(ref_coords, winner_ref_coords)

    return (
        winner_sf,
        winner_cells,
        winner_ref_coords,
        winner_ranks,
        parent_cell_nums[winner_sf.leaf_indices],
        ref_coords[winner_sf.leaf_indices],
        coords[winner_sf.leaf_indices],
    )


def RelabeledMesh(mesh, indicator_functions, subdomain_ids, **kwargs):
    """Construct a new mesh that has new subdomain ids.

    :arg mesh: base :class:`~.MeshGeometry` object using which the
        new one is constructed.
    :arg indicator_functions: list of indicator functions that mark
        selected entities (cells or facets) as 1; must use
        "DP"/"DQ" (degree 0) functions to mark cell entities and
        "P" (degree 1) functions in 1D or "HDiv Trace" (degree 0) functions
        in 2D or 3D to mark facet entities.
        Can use "Q" (degree 2) functions for 3D hex meshes until
        we support "HDiv Trace" elements on hex.
    :arg subdomain_ids: list of subdomain ids associated with
        the indicator functions in indicator_functions; thus,
        must have the same length as indicator_functions.
    :kwarg name: optional name of the output mesh object.
    """
    import firedrake.function as function

    if not isinstance(mesh, MeshGeometry):
        raise TypeError(f"mesh must be a MeshGeometry, not a {type(mesh)}")
    tmesh = mesh.topology
    if isinstance(tmesh, VertexOnlyMeshTopology):
        raise NotImplementedError("Currently does not work with VertexOnlyMesh")
    elif isinstance(tmesh, ExtrudedMeshTopology):
        raise NotImplementedError("Currently does not work with ExtrudedMesh; use RelabeledMesh() on the base mesh and then extrude")
    if not isinstance(indicator_functions, Sequence) or \
       not isinstance(subdomain_ids, Sequence):
        raise ValueError("indicator_functions and subdomain_ids must be `list`s or `tuple`s of the same length")
    if len(indicator_functions) != len(subdomain_ids):
        raise ValueError("indicator_functions and subdomain_ids must be `list`s or `tuple`s of the same length")
    if len(indicator_functions) == 0:
        raise RuntimeError("At least one indicator function must be given")
    for f in indicator_functions:
        if not isinstance(f, function.Function):
            raise TypeError(f"indicator functions must be instances of function.Function: got {type(f)}")
        if f.function_space().mesh() is not mesh:
            raise ValueError(f"indicator functions must be defined on {mesh}")
    for subid in subdomain_ids:
        if not isinstance(subid, numbers.Integral):
            raise TypeError(f"subdomain id must be an integer: got {subid}")
    name1 = kwargs.get("name", DEFAULT_MESH_NAME)
    plex = tmesh.topology_dm
    # Clone plex: plex1 will share topology with plex.
    plex1 = plex.clone()
    plex1.setName(_generate_default_mesh_topology_name(name1))
    # Remove pyop2 labels.
    plex1.removeLabel("firedrake_is_ghost")
    # Do not remove "exterior_facets" and "interior_facets" labels;
    # those should be reused as the mesh has already been distributed (if size > 1).
    for label_name in [dmcommon.CELL_SETS_LABEL, dmcommon.FACE_SETS_LABEL]:
        if not plex1.hasLabel(label_name):
            plex1.createLabel(label_name)
    for f, subid in zip(indicator_functions, subdomain_ids):
        elem = f.topological.function_space().ufl_element()
        if elem.reference_value_shape != ():
            raise RuntimeError(f"indicator functions must be scalar: got {elem.reference_value_shape} != ()")
        if elem.family() in {"Discontinuous Lagrange", "DQ"} and elem.degree() == 0:
            # cells
            height = 0
            dmlabel_name = dmcommon.CELL_SETS_LABEL
        elif (elem.family() == "HDiv Trace" and elem.degree() == 0 and mesh.topological_dimension > 1) or \
                (elem.family() == "Lagrange" and elem.degree() == 1 and mesh.topological_dimension == 1) or \
                (elem.family() == "Q" and elem.degree() == 2 and mesh.topology.ufl_cell().cellname == "hexahedron"):
            # facets
            height = 1
            dmlabel_name = dmcommon.FACE_SETS_LABEL
        else:
            raise ValueError(f"indicator functions must be 'DP' or 'DQ' (degree 0) to mark cells and 'P' (degree 1) in 1D or 'HDiv Trace' (degree 0) in 2D or 3D to mark facets: got (family, degree) = ({elem.family()}, {elem.degree()})")
        # Clear label stratum; this is a copy, so safe to change.
        plex1.clearLabelStratum(dmlabel_name, subid)
        dmlabel = plex1.getLabel(dmlabel_name)
        section = f.topological.function_space().local_section
        dmcommon.mark_points_with_function_array(plex, section, height, f.dat.data_ro_with_halos.real.astype(IntType), dmlabel, subid)
    reorder_noop = None
    tmesh1 = MeshTopology(plex1, name=plex1.getName(), reorder=reorder_noop,
                          distribution_parameters=DISTRIBUTION_PARAMETERS_NOOP,
                          perm_is=tmesh._new_to_old_point_numbering_is,
                          distribution_name=tmesh._distribution_name,
                          permutation_name=tmesh._permutation_name,
                          comm=tmesh.comm)

    # Create a new coordinates function with the same values as before but
    # living on the new topology
    coordinates_fs = mesh.coordinates.function_space().reconstruct(mesh=tmesh1)
    relabeled_coordinates = function.CoordinatelessFunction(
        coordinates_fs,
        val=mesh.coordinates.dat.data_rw_with_halos,
        name=_generate_default_mesh_coordinates_name(tmesh1.name),
    )
    rmesh = MeshGeometry(relabeled_coordinates)
    rmesh.name = name1
    rmesh._tolerance = mesh.tolerance

    # Tag the relabeled mesh with the original distribution parameters
    rmesh._distribution_parameters = mesh._distribution_parameters
    rmesh._did_reordering = mesh._did_reordering
    return rmesh


@PETSc.Log.EventDecorator()
def SubDomainData(geometric_expr):
    """Creates a subdomain data object from a boolean-valued UFL expression.

    The result can be attached as the subdomain_data field of a
    :class:`ufl.Measure`. For example:

    .. code-block:: python

        x = mesh.coordinates
        sd = SubDomainData(x[0] < 0.5)
        assemble(f*dx(subdomain_data=sd))

    """
    import firedrake.functionspace as functionspace
    import firedrake.projection as projection

    # Find domain from expression
    m = extract_unique_domain(geometric_expr)

    # Find selected cells
    fs = functionspace.FunctionSpace(m, 'DG', 0)
    f = projection.project(ufl.conditional(geometric_expr, 1, 0), fs)

    # FIXME: This is nearly there, expecting a mesh IterationSpec
    # Create cell subset
    indices, = np.nonzero(f.dat.data_ro_with_halos > 0.5)
    subset_dat = op3.Dat.from_array(indices, prefix="subset")
    return m.cells.owned[subset_dat]


def Submesh(mesh, subdim=None, subdomain_id=None, label_name=None, name=None, ignore_halo=False, reorder=None, comm=None):
    """Construct a submesh from a given mesh.

    Parameters
    ----------
    mesh : MeshGeometry
        Parent mesh (`MeshGeometry`).
    subdim : int | None
        Topological dimension of the submesh.
        Defaults to ``mesh.topological_dimension``.
    subdomain_id : int | Sequence | None
        Subdomain ID representing the submesh.
        If multiple subdomain IDs are provided, their union is taken.
        If `None` the submesh will cover the entire domain,
        this is useful to obtain a codim-1 submesh over all facets or
        a submesh over a different communicator.
    label_name : str | None
        Name of the label to search ``subdomain_id`` in.
        Defaults to ``'Cell Sets'`` or ``'Face Sets'`` depending on ``subdim``.
    name : str |  None
        Name of the submesh.
        Defaults to ``mesh.name + "_submesh"``·
    ignore_halo : bool
        Whether to exclude the halo from the submesh.
    reorder : bool | None
        Whether to reorder the mesh entities. By default,
        the submesh will be reordered if the parent mesh was reordered.
    comm : PETSc.Comm | None
        An optional sub-communicator to define the submesh.
        By default, the submesh is defined on `mesh.comm`.

    Returns
    -------
    MeshGeometry
        Submesh.

    Notes
    -----
    Currently, one can only make submeshes of co-dimension 0 or 1.

    To make a submesh of co-dimension 1, the parent mesh must have
    been overlapped with :class:`DistributedMeshOverlapType` of
    {``None``, `VERTEX``, ``RIDGE``}; see ``distribution_parameters``
    kwarg of :func:`~.Mesh`.

    To use interior facet integration on a submesh of co-dimension 1,
    the parent mesh must have been overlapped with
    ``DistributedMeshOverlapType`` of {`VERTEX``, ``RIDGE``}, and the
    facets of the parent mesh must have been labeled such that the
    ridges (entities of co-dim 2) to be contained in the submesh are
    shared by at most two facets.

    Currently, to make a quadrilateral submesh from a hexahedral mesh,
    the facets of the hex mesh must have been labeled such that the
    ridges to be contained in the quad mesh are shared by at most two
    facets to make the quad mesh orientation algorithm work.

    Examples
    --------
    >>> mesh = UnitSquareMesh(4, 4)
    >>> x, y = SpatialCoordinate(mesh)
    >>> DG = FunctionSpace(mesh, "DG", 0)
    >>> DGT = FunctionSpace(mesh, "DGT", 0)

    Mark a cell subdomain and construct a codim-0 submesh from all cells in the subdomain

    >>> cell_marker = assemble(interpolate(conditional(lt(x, 0.5), 1, 0), DG))
    >>> mesh.mark_entities(cell_marker, 111)
    >>> submesh = Submesh(mesh, subdomain_id=111)

    Mark a facet subdomain and construct a codim-1 submesh from all facets in the subdomain

    >>> facet_marker = assemble(interpolate(conditional(lt(abs(x-0.5), 1E-12), 1, 0), DGT))
    >>> mesh.mark_entities(facet_marker, 222)
    >>> submesh = Submesh(mesh, subdim=mesh.topological_dimension-1, subdomain_id=222)

    Construct a codim-0 submesh of the union of multiple subdomains by passing a list

    >>> mesh.mark_entities(assemble(interpolate(conditional(lt(x, 0.5), 1, 0), DG)), 1)
    >>> mesh.mark_entities(assemble(interpolate(conditional(lt(y, 0.5), 1, 0), DG)), 2)
    >>> submesh = Submesh(mesh, subdomain_id=[1, 2])

    Construct a codim-1 submesh of all the facets (the skeleton mesh)

    >>> submesh = Submesh(mesh, subdim=1)

    Construct a codim-1 submesh of the entire boundary

    >>> submesh = Submesh(mesh, subdomain_id="on_boundary")

    Construct a codim-1 submesh of the union of multiple boundaries

    >>> submesh = Submesh(mesh, subdim=mesh.topological_dimension-1, subdomain_id=[1, 2, 3])

    Construct a codim-0 submesh of the part of the mesh owned by each MPI rank

    >>> submesh = Submesh(mesh, ignore_halo=True, comm=COMM_SELF)

    """
    if not isinstance(mesh, MeshGeometry):
        raise TypeError("Parent mesh must be a `MeshGeometry`")
    if isinstance(mesh.topology, ExtrudedMeshTopology):
        raise NotImplementedError("Can not create a submesh of an ``ExtrudedMesh``")
    elif isinstance(mesh.topology, VertexOnlyMeshTopology):
        raise NotImplementedError("Can not create a submesh of a ``VertexOnlyMesh``")

    subplex = dmcommon.submesh_create(mesh.topology_dm, subdim, label_name, subdomain_id, ignore_halo, comm=comm)

    comm = comm or mesh.comm
    name = name or _generate_default_submesh_name(mesh.name)
    subplex.setName(_generate_default_mesh_topology_name(name))
    if reorder is None:
        # Ideally we should set perm_is = mesh._dm_renumbering[label_indices]
        reorder = mesh._did_reordering

    submesh = Mesh(
        subplex,
        submesh_parent=mesh,
        name=name,
        comm=comm,
        reorder=reorder,
        distribution_parameters=DISTRIBUTION_PARAMETERS_NOOP,
    )
    # Tag the relabeled mesh with the original distribution parameters
    submesh._distribution_parameters = mesh._distribution_parameters
    return submesh


def coordinates_from_topology(topology: AbstractMeshTopology, element: finat.ufl.FiniteElement) -> "CoordinatelessFunction":
    """Convert DMPlex coordinates into Firedrake coordinates.

    Parameters
    ----------
    topology :
        The mesh topology.
    element :
        The finite element defining the coordinate function space.

    Returns
    -------
    CoordinatelessFunction :
        The coordinates of the DMPlex reordered to agree with Firedrake's
        element numbering.

    """
    import firedrake.functionspace as functionspace
    import firedrake.function as function

    if not isinstance(topology, ExtrudedMeshTopology) and len(topology.dm_cell_types) > 1:
        return _MultiCellTypeDummyCoordinates(topology, element)

    (gdim,) = element.reference_value_shape
    coordinates_fs = functionspace.FunctionSpace(topology, element)
    coordinates_data = dmcommon.reordered_coords(topology.topology_dm, coordinates_fs.dm.getLocalSection(),
                                                 (topology.num_vertices(), gdim))
    coords = function.CoordinatelessFunction(coordinates_fs, name=_generate_default_mesh_coordinates_name(topology.name))
    coords.dat.data_wo_with_halos[...] = coordinates_data
    return coords


class MeshSequenceGeometry(ufl.MeshSequence):
    """A representation of mixed mesh geometry."""

    def __init__(self, meshes, set_hierarchy=True):
        """Initialise.

        Parameters
        ----------
        meshes : tuple or list
            `MeshGeometry`s to make `MeshSequenceGeometry` with.
        set_hierarchy : bool
            Flag for making hierarchy.

        """
        for m in meshes:
            if not isinstance(m, MeshGeometry):
                raise ValueError(f"Got {type(m)}")
        super().__init__(meshes)
        self.comm = meshes[0].comm
        # Only set hierarchy at top level.
        if set_hierarchy:
            self.set_hierarchy()

    @cached_property
    def topology(self):
        return MeshSequenceTopology([m.topology for m in self._meshes])

    @property
    def topological(self):
        """Alias of topology.

        This is to ensure consistent naming for some multigrid codes."""
        return self.topology

    def __eq__(self, other):
        if type(other) != type(self):
            return False
        if len(other) != len(self):
            return False
        for o, s in zip(other, self):
            if o is not s:
                return False
        return True

    def __ne__(self, other):
        return not self.__eq__(other)

    def __hash__(self):
        return hash(self._meshes)

    def __len__(self):
        return len(self._meshes)

    def __iter__(self):
        return iter(self._meshes)

    def __getitem__(self, i):
        return self._meshes[i]

    @cached_property
    def extruded(self):
        m = self.unique()
        return m.extruded

    def unique(self):
        """Return a single component or raise exception."""
        if len(set(self._meshes)) > 1:
            raise NonUniqueMeshSequenceError(f"Found multiple meshes in {self} where a single mesh is expected")
        m, = set(self._meshes)
        return m

    def set_hierarchy(self):
        """Set mesh hierarchy if needed."""
        from firedrake.mg.utils import set_level, get_level, has_level

        # TODO: Think harder on how mesh hierarchy should work with mixed meshes.
        if all(not has_level(m) for m in self._meshes):
            return
        else:
            if not all(has_level(m) for m in self._meshes):
                raise RuntimeError("Found inconsistent component meshes")
        hierarchy_list = []
        level_list = []
        for m in self:
            hierarchy, level = get_level(m)
            hierarchy_list.append(hierarchy)
            level_list.append(level)
        nlevels, = set(len(hierarchy) for hierarchy in hierarchy_list)
        level, = set(level_list)
        result = []
        for ilevel in range(nlevels):
            if ilevel == level:
                result.append(self)
            else:
                result.append(MeshSequenceGeometry([hierarchy[ilevel] for hierarchy in hierarchy_list], set_hierarchy=False))
        result = tuple(result)
        for i, m in enumerate(result):
            set_level(m, result, i)


class MeshSequenceTopology:
    """A representation of mixed mesh topology."""

    def __init__(self, meshes):
        """Initialise.

        Parameters
        ----------
        meshes : tuple or list
            `MeshTopology`s to make `MeshSequenceTopology` with.

        """
        for m in meshes:
            if not isinstance(m, AbstractMeshTopology):
                raise ValueError(f"Got {type(m)}")
        self._meshes = tuple(meshes)
        self.comm = meshes[0].comm

    @property
    def topology(self):
        """The underlying mesh topology object."""
        return self

    @property
    def _topology_version(self):
        """The sum of the topology versions of the component meshes."""
        return sum(mesh._topology_version for mesh in self._meshes)

    @property
    def topological(self):
        """Alias of topology.

        This is to ensure consistent naming for some multigrid codes."""
        return self

    def ufl_cell(self):
        return CellSequence([m.ufl_cell() for m in self._meshes])

    def ufl_mesh(self):
        dim = self.ufl_cell().topological_dimension
        return ufl.MeshSequence(
            [ufl.Mesh(finat.ufl.VectorElement("Lagrange", cell, 1, dim=dim))
             for cell in self.ufl_cell().cells]
        )

    def __eq__(self, other):
        if type(other) != type(self):
            return False
        if len(other) != len(self):
            return False
        for o, s in zip(other, self):
            if o is not s:
                return False
        return True

    def __ne__(self, other):
        return not self.__eq__(other)

    def __hash__(self):
        return hash(self._meshes)

    def __len__(self):
        return len(self._meshes)

    def __iter__(self):
        return iter(self._meshes)

    def __getitem__(self, i):
        return self._meshes[i]

    @cached_property
    def extruded(self):
        m = self.unique()
        return m.extruded

    def unique(self):
        """Return a single component or raise exception."""
        if len(set(self._meshes)) > 1:
            raise NonUniqueMeshSequenceError(f"Found multiple meshes in {self} where a single mesh is expected")
        m, = set(self._meshes)
        return m

    def _register_function(self, function: "CoordinatelessFunction | Cofunction") -> None:
        """Record a function that is defined on this topology.

        Functions on a mesh sequence cannot be migrated, so this method does not record the function.

        Parameters
        ----------
        function
            The function to record.
        """


def get_mesh_topologies(expr) -> frozenset[AbstractMeshTopology]:
    """Return all `AbstractMeshTopology` objects associated with the expression.

    This valuable as we often like to use the mesh topologies as 'heavy' caches.

    """
    # FIXME: This isn't valid for certain inputs (e.g. ZeroBaseForm) but this
    # is a very heavy-handed way to fix that
    try:
        return op3.collections.OrderedFrozenSet([d_.topology for d in extract_domains(expr) for d_ in d])
    except:  # noqa: E722
        return ()


def extract_mesh_topologies(mesh) -> frozenset[MeshTopology]:
    if isinstance(mesh, MeshSequenceTopology | MeshSequenceGeometry):
        return op3.collections.OrderedFrozenSet([m.topology for m in mesh])
    else:
        return op3.collections.OrderedFrozenSet([mesh.topology])


# def mesh_cached(func):
#     return cached_on(lambda self: extract_mesh_topologies(self))(func)
#
#
# with_mesh_heavy_cache = with_heavy_caches(lambda self, *a, **kw: extract_mesh_topologies(self.mesh()))


# Helper functions to reduce boilerplate

def _make_is_stride(start, end):
    return PETSc.IS().createStride(
        end-start, start, comm=MPI.COMM_SELF,
    )


def _make_is_general(indices):
    return PETSc.IS().createGeneral(indices, comm=MPI.COMM_SELF)
