from __future__ import annotations

import os
from typing import Any

import numpy as np
import petsctools
from petsctools import OptionsManager
from pyop3.mpi import MPI, temp_internal_comm

from firedrake.cython import dmcommon
from firedrake.petsc import PETSc
from firedrake.mesh.topology import plex_from_cell_list


@PETSc.Log.EventDecorator()
def _from_netgen(
    ngmesh: Any, netgen_flags: dict, comm: MPI.Comm,
) -> tuple[PETSc.DMPlex, Any]:
    """Make the mesh and read the region names from a Netgen mesh.

    Return the DMPlex and the Netgen mesh after the transformations that
    ``netgen_flags`` specifies.
    """
    from firedrake.netgen import FiredrakeMesh

    petsctools.cite("Betteridge2024")
    with OptionsManager({"dm_plex_netgen_use_regions": True}, "").inserted_options():
        mesh_map = FiredrakeMesh(ngmesh, netgen_flags, comm).meshMap
    return mesh_map.petscPlex, mesh_map.ngMesh


@PETSc.Log.EventDecorator()
def _from_gmsh(filename: str, comm: MPI.Comm, geometric_dim: int | None) -> PETSc.DMPlex:
    """Read the mesh and physical names from a Gmsh file."""
    options = {"dm_plex_gmsh_use_regions": True, "dm_plex_gmsh_use_generic": True}
    if geometric_dim is not None:
        options["dm_plex_gmsh_spacedim"] = geometric_dim
    with OptionsManager(options, "").inserted_options():
        return PETSc.DMPlex().createFromFile(filename, comm=comm)


@PETSc.Log.EventDecorator()
def _from_exodus(filename: str, comm: MPI.Comm) -> PETSc.DMPlex:
    """Read the mesh and side set names from an Exodus file."""
    return PETSc.DMPlex().createExodusFromFile(filename, comm=comm)


@PETSc.Log.EventDecorator()
def _from_cgns(filename, comm):
    """Read a CGNS .cgns file from `filename`.

    Parameters
    ----------
    filename : str
        The mesh filename.
    comm : mpi4py.MPI.Comm | None
        Communicator to build the mesh on.

    Returns
    -------
    petsc4py.PETSc.DMPlex
        The mesh topology.
    """
    plex = PETSc.DMPlex().createCGNSFromFile(filename, comm=comm)
    return plex


@PETSc.Log.EventDecorator()
def _from_triangle(filename, dim, comm):
    """Read a set of triangle mesh files from `filename`.

    Parameters
    ----------
    filename : str
        The mesh filename.
    dim : int
        The embedding dimension.
    comm : mpi4py.MPI.Comm
        Communicator to build the mesh on.

    Returns
    -------
    petsc4py.PETSc.DMPlex
        The mesh topology.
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
