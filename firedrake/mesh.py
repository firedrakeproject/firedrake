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










@PETSc.Log.EventDecorator("CreateMesh")
def Mesh(
    meshfile,
    *,
    name: str = DEFAULT_MESH_NAME,
    dim: int | None = None,
    reorder: bool | None = None,
    distribution_parameters: dict | None = None,
    distribution_name: str | None = None,
    permutation_name: str | None = None,
    comm: MPI.Comm = COMM_WORLD,
    tolerance: float = 0.5,
    netgen_flags: dict | None = None,
    submesh_parent: MeshGeometry | None = None,
) -> MeshGeometry:
    """Construct a mesh object.

    Meshes may either be created by reading from a mesh file, or by
    providing a PETSc DMPlex object defining the mesh topology.

    Parameters
    ----------
    meshfile : str | pathlib.Path | PETSc.DMPlex | ``netgen.meshing.Mesh`` | firedrake.function.Function | firedrake.function.CoordinatelessFunction
        The mesh file name, a DMPlex object or a Netgen mesh object defining
        mesh topology.  See below for details on supported mesh
        formats.
    name : str
        Optional name of the mesh object.
    dim : int | None
        Optional specification of the geometric dimension
        of the mesh (ignored if not reading from mesh file).
        If not supplied the geometric dimension is deduced from
        the topological dimension of entities in the mesh.
    reorder : bool | None
        Optional flag indicating whether to reorder
        meshes for better cache locality.  If not supplied the
        default value in ``parameters["reorder_meshes"]``
        is used.
    distribution_parameters : dict | None
        An optional dictionary of options for parallel mesh distribution.
        Supported keys are

        - ``"partition"``, which may take the value ``None`` (use
          the default choice), ``False`` (do not), ``True``
          (do), or a 2-tuple that specifies a partitioning of
          the cells (only really useful for debugging).
        - ``"partitioner_type"``, which may take ``"chaco"``,
          ``"ptscotch"``, ``"parmetis"``, or ``"shell"``.
        - ``"overlap_type"``, a 2-tuple indicating how to grow
          the mesh overlap.  The first entry should be a
          :class:`DistributedMeshOverlapType` instance, and the
          second the number of levels of overlap.
    distribution_name : str | None
        The name of parallel distribution used when checkpointing.
        If not given, the name is automatically generated.
    permutation_name : str | None
        The name of entity permutation (reordering) used when checkpointing.
        If not given, the name is automatically generated.
    comm : mpi4py.MPI.Comm
        The communicator to use when creating the mesh.  If
        not supplied, then the mesh will be created on COMM_WORLD.
        If ``meshfile`` is a DMPlex object, the communicator must be identical
        to or congruent with the DMPlex communicator.
    tolerance : float
        The relative tolerance (i.e. as defined on the reference
        cell) for the distance a point can be from a cell and still be
        considered to be in the cell. Defaults to 0.5. Increase
        this if point at mesh boundaries (either rank local or global) are
        reported as being outside the mesh, for example when creating a
        :class:`VertexOnlyMesh`. Note that this tolerance uses an L1
        distance (aka 'manhattan', 'taxicab' or rectilinear distance) so
        will scale with the dimension of the mesh.
    netgen_flags : dict | None
        The dictionary of flags to be passed to ngsPETSc. If not given,
        ``{"quad": False, "transform": None, "purify_to_tets": False}``
        is used.
    submesh_parent : MeshGeometry | None
        The mesh that this mesh is a submesh of. :func:`.Submesh` sets it.

    Returns
    -------
    MeshGeometry
        The mesh.

    Notes
    -----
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

    if reorder is None:
        reorder = parameters["reorder_meshes"]
    if distribution_parameters is None:
        distribution_parameters = {}
    if isinstance(meshfile, Path):
        meshfile = str(meshfile)
    if isinstance(meshfile, str) and \
       any(meshfile.lower().endswith(ext) for ext in ['.h5', '.hdf5']):
        from firedrake.output import CheckpointFile

        with CheckpointFile(meshfile, 'r', comm=comm) as afile:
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

    from_netgen = netgen and isinstance(meshfile, netgen.libngpy._meshing.Mesh)

    # We don't need to worry about using a user comm in these cases as
    # they all immediately call a petsc4py which in turn uses a PETSc
    # internal comm
    if isinstance(meshfile, PETSc.DMPlex):
        plex = meshfile
        if MPI.Comm.Compare(comm, plex.comm.tompi4py()) not in {MPI.CONGRUENT, MPI.IDENT}:
            raise ValueError("Communicator used to create `plex` must be at least congruent to the communicator used to create the mesh")
    elif from_netgen:
        from firedrake.netgen import FiredrakeMesh

        petsctools.cite("Betteridge2024")
        if netgen_flags is None:
            netgen_flags = {"quad": False, "transform": None, "purify_to_tets": False}
        netgen_firedrake_mesh = FiredrakeMesh(meshfile, netgen_flags, comm)
        plex = netgen_firedrake_mesh.meshMap.petscPlex
        plex.setName(_generate_default_mesh_topology_name(name))

    else:
        basename, ext = os.path.splitext(meshfile)
        if ext.lower() in ['.e', '.exo']:
            plex = _from_exodus(meshfile, comm)
        elif ext.lower() == '.cgns':
            plex = _from_cgns(meshfile, comm)
        elif ext.lower() == '.msh':
            if dim is not None:
                opts = {"dm_plex_gmsh_spacedim": dim}
            else:
                opts = {}
            opts = OptionsManager(opts, "")
            with opts.inserted_options():
                plex = _from_gmsh(meshfile, comm)
        elif ext.lower() == '.node':
            plex = _from_triangle(meshfile, dim, comm)
        else:
            raise RuntimeError(f"Mesh file {meshfile} has unknown format '{ext[1:]}'.")
        plex.setName(_generate_default_mesh_topology_name(name))
    # Create mesh topology
    topology = MeshTopology(plex, name=plex.getName(), reorder=reorder,
                            distribution_parameters=distribution_parameters,
                            distribution_name=distribution_name,
                            permutation_name=permutation_name,
                            submesh_parent=submesh_parent.topology if submesh_parent else None,
                            comm=comm)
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


_mesh_sequence_topologies = weakref.WeakValueDictionary()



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
