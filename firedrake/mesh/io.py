from __future__ import annotations

from collections.abc import Sequence
import os
from typing import TYPE_CHECKING

import numpy as np
import petsctools
from petsctools import OptionsManager
from pyop3.mpi import MPI, temp_internal_comm

from firedrake.cython import dmcommon
from firedrake.petsc import PETSc
from firedrake.mesh.topology import plex_from_cell_list

if TYPE_CHECKING:
    import netgen.meshing


def _named_subdomain_labels(plex: PETSc.DMPlex) -> list[str]:
    """Return the names of the labels that describe individual subdomains."""
    standard_labels = {
        "depth", "celltype", "marker",
        dmcommon.VERTEX_SETS_LABEL, dmcommon.EDGE_SETS_LABEL,
        dmcommon.FACE_SETS_LABEL, dmcommon.CELL_SETS_LABEL,
    }
    names = (plex.getLabelName(i) for i in range(plex.getNumLabels()))
    return [name for name in names if name not in standard_labels]


def _subdomain_names(
    plex: PETSc.DMPlex, names: Sequence[str], dimensions: Sequence[int],
) -> list[tuple[int, int, str]]:
    """Return the dimension, subdomain id, and name of each subdomain stratum."""
    depth_strata = [plex.getDepthStratum(dim) for dim in dimensions]
    subdomain_names = []
    for name in names:
        for subdomain_id in plex.getLabelIdIS(name).indices:
            points = plex.getStratumIS(name, subdomain_id)
            if points:
                # PETSc sorts these points. A label can span several dimensions
                # if groups of different dimensions share a name.
                indices = points.array
                offsets = np.searchsorted(indices, depth_strata)
                for dim, (start, end) in zip(dimensions, offsets):
                    if start < end:
                        subdomain_names.append((dim, int(subdomain_id), name))
    return subdomain_names


def _pop_subdomain_names(plex: PETSc.DMPlex) -> list[tuple[int, int, str]]:
    """Return the subdomain names of every entity dimension and remove their labels."""
    names = _named_subdomain_labels(plex)
    subdomain_names = _subdomain_names(plex, names, range(plex.getDimension() + 1))
    # Remove per-group labels before distribution and before Firedrake creates its labels.
    for name in names:
        plex.removeLabel(name)
    return subdomain_names


@PETSc.Log.EventDecorator()
def _from_netgen(
    ngmesh: netgen.meshing.Mesh, netgen_flags: dict, comm: MPI.Comm,
) -> tuple[PETSc.DMPlex, netgen.meshing.Mesh, list[tuple[int, int, str]]]:
    """Make the mesh and read the region names from a Netgen mesh.

    Return the DMPlex, the Netgen mesh after the transformations that
    ``netgen_flags`` requests, and the subdomain names.
    """
    from firedrake.netgen import FiredrakeMesh

    petsctools.cite("Betteridge2024")
    with OptionsManager({"dm_plex_netgen_use_regions": True}, "").inserted_options():
        mesh_map = FiredrakeMesh(ngmesh, netgen_flags, comm).meshMap
    plex = mesh_map.petscPlex
    return plex, mesh_map.ngMesh, _pop_subdomain_names(plex)


@PETSc.Log.EventDecorator()
def _from_gmsh(filename: str, comm: MPI.Comm, geometric_dim: int | None) -> tuple[PETSc.DMPlex, list[tuple[int, int, str]]]:
    """Read the mesh and physical names from a Gmsh file."""
    options = {"dm_plex_gmsh_use_regions": True, "dm_plex_gmsh_use_generic": True}
    if geometric_dim is not None:
        options["dm_plex_gmsh_spacedim"] = geometric_dim
    with OptionsManager(options, "").inserted_options():
        plex = PETSc.DMPlex().createFromFile(filename, comm=comm)
    return plex, _pop_subdomain_names(plex)


@PETSc.Log.EventDecorator()
def _from_exodus(filename: str, comm: MPI.Comm) -> tuple[PETSc.DMPlex, list[tuple[int, int, str]]]:
    """Read the mesh and side set names from an Exodus file."""
    plex = PETSc.DMPlex().createExodusFromFile(filename, comm=comm)
    return plex, _subdomain_names(plex, _named_subdomain_labels(plex), (plex.getDimension() - 1,))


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
            with open(basename+".ele") as elefile:
                header = np.fromfile(elefile, dtype=np.int32, count=2, sep=' ')
                elecount = header[0]
                eledim = header[1]
                eles = np.loadtxt(elefile, usecols=list(range(1, eledim+1)), dtype=np.int32, skiprows=1, ndmin=2)
                assert elecount == eles.shape[0]
            # Each cell is a simplex with tdim + 1 vertices.
            tdim = eledim - 1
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

            cells = list(map(lambda c: c-1, eles))
        else:
            tdim = icomm.bcast(None, root=0)
            cells = None
            coordinates = None
        plex = plex_from_cell_list(tdim, cells, coordinates, comm)

        # Apply boundary IDs
        if icomm.rank == 0:
            # Triangle (2D) and TetGen (3D) write the optional facet file.
            facetfilename = basename + {2: ".edge", 3: ".face"}[tdim]
            facets = None
            if os.path.isfile(facetfilename):
                with open(facetfilename) as facetfile:
                    header = np.fromfile(facetfile, dtype=np.int32, count=2, sep=' ')
                    edgecount = header[0]
                    facets = np.loadtxt(facetfile, usecols=list(range(1, tdim+2)), dtype=np.int32, skiprows=0, ndmin=2)
                    assert edgecount == facets.shape[0]

            if facets is not None:
                vStart, vEnd = plex.getDepthStratum(0)   # vertices
                for facet in facets:
                    bid = facet[-1]
                    vertices = list(map(lambda v: v + vStart - 1, facet[:-1]))
                    join = plex.getFullJoin(vertices)
                    plex.setLabelValue(dmcommon.FACE_SETS_LABEL, join[0], bid)

    return plex
