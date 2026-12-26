# cython: language_level=3

# Utility functions common to all DMs used in Firedrake
import enum
from collections.abc import Sequence, Iterable
from contextlib import contextmanager
from numbers import Integral
from typing import Iterator

import cython
import numpy as np
from mpi4py import MPI
import petsctools

import ufl
import firedrake
from firedrake.petsc import PETSc
from firedrake.utils import IntType, ScalarType
from finat.element_factory import as_fiat_cell
from pyop3.mpi import temp_internal_comm

# ---

from libc.string cimport memcpy, memset
from libc.stdlib cimport qsort

cimport numpy as np
cimport mpi4py.MPI as MPI
cimport petsc4py.PETSc as PETSc

np.import_array()

include "petschdr.pxi"


FACE_SETS_LABEL = "Face Sets"
CELL_SETS_LABEL = "Cell Sets"


class DistributedMeshOverlapType(enum.Enum):
    """How should the mesh overlap be grown for distributed meshes?

    Possible options are:

     - :attr:`NONE`:  Don't overlap distributed meshes, only useful for problems with
              no interior facet integrals.
     - :attr:`FACET`: Add ghost entities in the closure of the star of
              facets.
     - :attr:`RIDGE`: Add ghost entities in the closure of the star of
              ridges.
     - :attr:`VERTEX`: Add ghost entities in the closure of the star
              of vertices.

    Defaults to :attr:`FACET`.
    """
    NONE = 4
    FACET = 1
    RIDGE = 2
    VERTEX = 3


def get_topological_dimension(PETSc.DM dm):
    """Get the topological dimension of a DMPlex or DMSwarm.  Assumes that
    a DMSwarm represents a mesh of vertices (tdim 0).

    Parameters
    ----------
    dm : petsc4py.PETSc.DM
        A DMPlex or DMSwarm.

    Returns
    -------
    int
        For a DMPlex ``dm.getDimension()``, for a DMSwarm ``0``.
    """
    if isinstance(dm, PETSc.DMPlex):
        return dm.getDimension()
    elif isinstance(dm, PETSc.DMSwarm):
        return 0
    else:
        raise ValueError("dm must be a DMPlex or DMSwarm")


@cython.boundscheck(False)
@cython.wraparound(False)
def transform_source_points(PETSc.DM dm, PETSc.DMPlexTransform transform=None) -> np.ndarray:
    """Find the source point for each point in a transformed DMPlex.

    Parameters
    ----------
    dm : PETSc.DM
        A DMPlex made by a transform, such as a refinement.
    transform : PETSc.DMPlexTransform or None
        The transform that produced ``dm``. If ``None``, the transform saved
        on ``dm`` is used.

    Returns
    -------
    numpy.ndarray
        For each point of ``dm``, the point of the original DMPlex that
        produced it. Repeated source points are retained when a transform
        duplicates points.

    """
    cdef:
        PETSc.PetscDMPlexTransform source_transform = NULL
        PetscInt pStart, pEnd, p
        PetscInt[::1] source_points

    if transform is None:
        CHKERR(DMPlexGetTransform(dm.dm, &source_transform))
    else:
        source_transform = transform.tr
    if source_transform == NULL:
        raise ValueError(
            "No DMPlex transform was provided or saved on the DMPlex; call "
            "setSaveTransform before creating it so source point maps can "
            "be built"
        )
    pStart, pEnd = dm.getChart()
    source_points = np.empty(pEnd - pStart, dtype=IntType)
    for p in range(pStart, pEnd):
        CHKERR(DMPlexTransformGetSourcePoint(source_transform, p, NULL, NULL, &source_points[p - pStart], NULL))
    return np.asarray(source_points)


cdef inline void get_height_stratum(PETSc.PetscDM dm, PetscInt stratum, PetscInt *start, PetscInt *end):
    """Get the bounds [start, end) for all points at a certain height in
    the topology of a DM.

    Parameters
    ----------
    dm : ``PetscDM``
        The input ``PETSc.PetscDM`` - must be DMPlex or DMSwarm.
    stratum : int
        The height to get.
    start : ``PetscInt *``
        Output parameter for the first point at the requested
        height.
    end : ``PetscInt *``
        Output parameter for one beyond the last point at the
        requested height.

    Notes
    -----
    For DMPlex calls
    ``CHKERR(DMPlexGetHeightStratum(dm, stratum, start, end))``.

    For DMSwarm sets ``start[0] = 0`` then calls
    ``CHKERR(DMSwarmGetLocalSize(dm, end))`` if ``stratum`` is 0 otherwise
    sets ``end[0] = 0`` since a DMSwarm is assumed to consist only of
    vertices.
    """
    cdef:
        PetscBool isplex, isswarm

    CHKERR(PetscObjectTypeCompare(<PETSc.PetscObject>dm, PETSc.DM.Type.PLEX.encode(), &isplex))
    CHKERR(PetscObjectTypeCompare(<PETSc.PetscObject>dm, PETSc.DM.Type.SWARM.encode(), &isswarm))
    if isswarm:
        start[0] = 0
        if stratum == 0:
            CHKERR(DMSwarmGetLocalSize(dm, end))
        else:
            end[0] = 0
    elif isplex:
        CHKERR(DMPlexGetHeightStratum(dm, stratum, start, end))
    else:
        raise ValueError("dm must be a DMPlex or DMSwarm")


cdef inline void get_depth_stratum(PETSc.PetscDM dm, PetscInt stratum, PetscInt *start, PetscInt *end):
    """Get the bounds [start, end) for all points at a certain depth in
    the topology of a DM.

    Parameters
    ----------
    dm : ``PetscDM``
        The input ``PETSc.PetscDM`` - must be DMPlex or DMSwarm.
    stratum : int
        The depth to get.
    start : ``PetscInt *``
        Output parameter for the first point at the requested
        depth.
    end : ``PetscInt *``
        Output parameter for one beyond the last point at the
        requested depth.

    Notes
    -----
    For DMPlex calls
    ``CHKERR(DMPlexGetDepthStratum(dm, stratum, start, end))``.

    For DMSwarm sets ``start[0] = 0`` then calls
    ``CHKERR(DMSwarmGetLocalSize(dm, end))`` if ``stratum`` is 0 otherwise
    sets ``end[0] = 0`` since a DMSwarm is assumed to consist only of
    vertices.
    """
    cdef:
        PetscBool isplex, isswarm

    CHKERR(PetscObjectTypeCompare(<PETSc.PetscObject>dm, PETSc.DM.Type.PLEX.encode(), &isplex))
    CHKERR(PetscObjectTypeCompare(<PETSc.PetscObject>dm, PETSc.DM.Type.SWARM.encode(), &isswarm))
    if isswarm:
        start[0] = 0
        if stratum == 0:
            CHKERR(DMSwarmGetLocalSize(dm, end))
        else:
            end[0] = 0
    elif isplex:
        CHKERR(DMPlexGetDepthStratum(dm, stratum, start, end))
    else:
        raise ValueError("dm must be a DMPlex or DMSwarm")


cdef inline void get_transitive_closure(PETSc.PetscDM dm, PetscInt p, PetscBool useCone, PetscInt *nclosure, PetscInt **closure):
    """Get the points on the transitive closure of the in-edges or
    out-edges for the point ``p`` in the topology DAG.

    Parameters
    ----------
    dm : ``PetscDM``
        The input ``PETSc.PetscDM`` - must be DMPlex or DMSwarm.
    p : int
        A point which lies in the interval of all mesh entities.
    useCone : ``PetscBool``
        ``PETSC_TRUE`` for in-edges, otherwise use out-edges.
    nclosure : ``PetscInt *``
        The number of points in the closure, so points[] is
        of size 2*nclosure.
    closure : ``PetscInt **``
        The points and point orientations, interleaved as pairs
        ``[p0, o0, p1, o1, ...]``. If ``closure`` is ``NULL`` on input,
        internal storage will be returned, otherwise the provided array
        is used.

    Notes
    -----
    For DMPlex calls
    ``CHKERR(DMPlexGetTransitiveClosure(dm, p, useCone, nclosure, closure))``

    For DMSwarm sets ``nclosure[0] = 1``, allocates if needed, then sets
    ``closure[0][0] = p`` and ``closure[0][1] = 0`` (orientation is
    unimportant for a mesh of disconnected vertices).

    ..note:: If ``closure`` is ``NULL`` on input, be sure to call
             `restore_transitive_closure` to deallocate memory!
    """
    cdef:
        PetscBool isplex, isswarm

    CHKERR(PetscObjectTypeCompare(<PETSc.PetscObject>dm, PETSc.DM.Type.PLEX.encode(), &isplex))
    CHKERR(PetscObjectTypeCompare(<PETSc.PetscObject>dm, PETSc.DM.Type.SWARM.encode(), &isswarm))
    if isswarm:
        if closure[0] == NULL:
            CHKERR(PetscMalloc1(2, closure))
        if nclosure != NULL:
            # though not documented in DMPlexGetTransitiveClosure,
            # *nclosure can be NULL on input
            nclosure[0] = 1
        closure[0][0] = p
        closure[0][1] = 0
    elif isplex:
        CHKERR(DMPlexGetTransitiveClosure(dm, p, useCone, nclosure, closure))
    else:
        raise ValueError("dm must be a DMPlex or DMSwarm")


cdef inline void restore_transitive_closure(PETSc.PetscDM dm, PetscInt p, PetscBool useCone, PetscInt *nclosure, PetscInt **closure):
    """Restore the transitive closure accessed with get_transitive_closure

    Parameters
    ----------
    dm : ``PetscDM``
        The input ``PETSc.PetscDM`` - must be DMPlex or DMSwarm.
    p : int
        A point which lies in the interval of all mesh entities.
    useCone : ``PetscBool``
        ``PETSC_TRUE`` for in-edges, otherwise use out-edges.
    nclosure : ``PetscInt *``
        The number of points in the closure, so points[] is
        of size 2*nclosure. Zero after calling this.
    closure : ``PetscInt **``
        The points and point orientations, interleaved as pairs
        ``[p0, o0, p1, o1, ...]``. Deallocated after calling this.

    Notes
    -----
    For DMPlex calls
    ``CHKERR(DMPlexRestoreTransitiveClosure(dm, p, useCone, nclosure, closure))``

    For DMSwarm restores memory if allocated in get_transitive_closure.
    """
    cdef:
        PetscBool isplex, isswarm

    CHKERR(PetscObjectTypeCompare(<PETSc.PetscObject>dm, PETSc.DM.Type.PLEX.encode(), &isplex))
    CHKERR(PetscObjectTypeCompare(<PETSc.PetscObject>dm, PETSc.DM.Type.SWARM.encode(), &isswarm))
    if isswarm:
        CHKERR(PetscFree(closure[0]))
        if nclosure != NULL:
            # though not documented in DMPlexGetTransitiveClosure,
            # *nclosure can be NULL on input
            nclosure[0] = 0
    elif isplex:
        CHKERR(DMPlexRestoreTransitiveClosure(dm, p, useCone, nclosure, closure))
    else:
        raise ValueError("dm must be a DMPlex or DMSwarm")

cdef inline void get_chart(PETSc.PetscDM dm, PetscInt *pStart, PetscInt *pEnd):
    """Get the bounds [pStart, pEnd) for all mesh points.

    Parameters
    ----------
    dm : ``PetscDM``
        The input ``PETSc.PetscDM`` - must be DMPlex or DMSwarm.
    pStart : ``PetscInt *``
        Output parameter for the first point in the mesh.
    pEnd : ``PetscInt *``
        Output parameter for one beyond the last point at the
        requested depth.

    Notes
    -----
    For DMPlex calls
    ``CHKERR(DMPlexGetChart(dm, pStart, pEnd))``.

    For DMSwarm sets ``pStart[0] = 0`` then calls
    ``CHKERR(DMSwarmGetLocalSize(dm, pEnd))`` to get the upper bound.
    """
    cdef:
        PetscBool isplex, isswarm

    CHKERR(PetscObjectTypeCompare(<PETSc.PetscObject>dm, PETSc.DM.Type.PLEX.encode(), &isplex))
    CHKERR(PetscObjectTypeCompare(<PETSc.PetscObject>dm, PETSc.DM.Type.SWARM.encode(), &isswarm))
    if isswarm:
        pStart[0] = 0
        CHKERR(DMSwarmGetLocalSize(dm, pEnd))
    elif isplex:
        CHKERR(DMPlexGetChart(dm, pStart, pEnd))
    else:
        raise ValueError("dm must be a DMPlex or DMSwarm")


def entity_numbering(
    selected_points: np.ndarray | slice,
    new_to_old_numbering: np.ndarray | Integral,
    MPI.Comm comm,
) -> PETSc.Section:
    """Return a PETSc section representing the renumbering of a set of points.

    The section maps from 'DM' indices (i.e. point numbers as seen by PETSc) to
    entity-wise indices in the range ``[0, selected_points.size)``. This mapping is
    achieved by calling ``section.getOffset(dm_point)``.

    Parameters
    ----------
    selected_points : numpy.ndarray | slice
        The DM indices that we wish to include in the numbering. If the indices
        are contiguous this is allowed to be a `slice`.
    new_to_old_numbering : numpy.ndarray | numbers.Integral
        The mesh point numbering. If the renumbering is identity then the
        chart size (an integer) is passed instead.
    comm : mpi4py.MPI.Comm
        The communicator.

    Returns
    -------
    petsc4py.PETSc.Section
        A PETSc section encoding the numbering.
    """
    if isinstance(selected_points, slice):
        selected_points = range(selected_points.start, selected_points.stop)

    section = PETSc.Section().create(comm=comm)
    if isinstance(new_to_old_numbering, Integral):
        section.setChart(0, new_to_old_numbering)
    else:
        section.setChart(0, new_to_old_numbering.size)
        perm = PETSc.IS().createGeneral(new_to_old_numbering, comm=MPI.COMM_SELF)
        section.setPermutation(perm)
    for pt in selected_points:
        section.setDof(pt, 1)
    section.setUp()
    return section


def section_offsets(
    section: PETSc.Section,
    selected_points: np.ndarray | slice,
    *,
    sort: bool = False,
) -> np.ndarray:
    """Return the section offsets for a given set of points.

    Parameters
    ----------
    section : petsc4py.PETSc.Section
        The section to gather offsets from.
    selected_points : numpy.ndarray | slice
        The points in the chart of the section to gather the offsets of.
    sort : bool
        Should the returned array be sorted? Default is `False`.

    Returns
    -------
    numpy.ndarray
        The offsets given by the section at the selected points.

    """
    # Dispatch on the type of selected points here so we can generate faster,
    # type-specific code
    if isinstance(selected_points, slice):
        start = selected_points.start
        stop = selected_points.stop
        offsets = np.empty(stop-start, dtype=IntType)
        for i, pt in enumerate(range(start, stop)):
            offsets[i] = section.getOffset(pt)
    else:
        offsets = _section_offsets_with_array(section, selected_points)

    if sort:
        offsets.sort()
    return offsets


def _section_offsets_with_array(section: PETSc.Section, const PetscInt[::1] selected_points) -> np.ndarray:
    offsets = np.empty(selected_points.size, dtype=IntType)
    for i, pt in enumerate(selected_points):
        offsets[i] = section.getOffset(pt)
    return offsets


def section_permute(section: PETSc.Section, PetscInt[::1] perm) -> PETSc.Section:
    cdef:
        PetscInt p, pnew, n

    p_start, p_end = section.getChart()
    new_section: PETSc.Section = PETSc.Section().create(comm=section.comm)
    new_section.setChart(p_start, p_end)

    # This isn't actually needed in this routine because we set the DoFs and
    # offsets directly but without it we get other garbled sections later on.
    perm_is = PETSc.IS().createGeneral(perm, comm=MPI.COMM_SELF)
    new_section.setPermutation(perm_is)

    for p in range(p_start, p_end):
        pnew = perm[p]
        CHKERR(PetscSectionGetDof(section.sec, p, &n))
        CHKERR(PetscSectionSetDof(new_section.sec, pnew, n))
        CHKERR(PetscSectionGetOffset(section.sec, p, &n))
        CHKERR(PetscSectionSetOffset(new_section.sec, pnew, n))

    return new_section


@cython.boundscheck(False)
@cython.wraparound(False)
def renumber_map_fixed(
    const PetscInt[:, :] map_data,
    from_dm_indices: np.ndarray | slice,
    from_numbering: PETSc.Section,
    to_numbering: PETSc.Section,
) -> np.ndarray:
    """Renumber a map with fixed arity from DM to entity indices.

    Parameters
    ----------
    map_data : numpy.ndarray
        2D array of DM indices that are the points mapped to.
    from_dm_indices : numpy.ndarray | slice
        Source DM indices.
    from_numbering : petsc4py.PETSc.Section
        Source renumbering mapping DM indices to entity numbers.
    to_numbering : petsc4py.PETSc.Section
        Destination renumbering mapping DM indices to entity numbers.

    Returns
    -------
    numpy.ndarray
        The renumbered array. Has the same shape as ``map_data``.

    """
    cdef:
        PetscInt i, j, arity
        PetscInt from_pt, to_pt, from_pt_renum, to_pt_renum
        const PetscInt[::1] from_pts
        PetscInt[:, ::1] map_data_renum

    if isinstance(from_dm_indices, slice):
        from_dm_indices = np.arange(from_dm_indices.start, from_dm_indices.stop, dtype=IntType)
    from_pts = from_dm_indices

    map_data_renum = np.empty((map_data.shape[0], map_data.shape[1]), dtype=IntType)
    arity = map_data.shape[1]
    for i in range(from_pts.shape[0]):
        from_pt = from_pts[i]
        CHKERR(PetscSectionGetOffset(from_numbering.sec, from_pt, &from_pt_renum))
        for j in range(arity):
            to_pt = map_data[i, j]
            if to_pt == -1:
                to_pt_renum = -1
            else:
                CHKERR(PetscSectionGetOffset(to_numbering.sec, to_pt, &to_pt_renum))
            map_data_renum[from_pt_renum, j] = to_pt_renum
    return np.asarray(map_data_renum)


def count_labelled_points(PETSc.DM dm, name,
                          PetscInt start, PetscInt end):
    """Return the number of points in the chart [start, end)
    that are marked by the given label.

    .. note::

       This destroys any index on the label.

    Parameters
    ----------
    dm : petsc4py.PETSc.DM
        The DM containing the label.
    name : str
        The label name.
    start : int
        The smallest point to consider.
    end : int
        One past the largest point to consider.
    """
    cdef PetscInt pStart, pEnd, p, n
    cdef PetscBool has_point
    cdef DMLabel label
    get_chart(dm.dm, &pStart, &pEnd)
    CHKERR(DMGetLabel(dm.dm, name.encode(), &label))
    CHKERR(DMLabelCreateIndex(label, pStart, pEnd))
    n = 0
    for p in range(start, end):
        CHKERR(DMLabelHasPoint(label, p, &has_point))
        if has_point:
            n += 1
    CHKERR(DMLabelDestroyIndex(label))
    return n


# TODO: don't pass the mesh, it screws with the abstraction
def local_facet_number(mesh, facet_type):
    cdef:
        const PetscInt *cells=NULL
        PetscInt ncells_per_facet, nfacets_in_closure
        PetscInt nfacets, ncells,
        PetscInt facet, facet_renum, cell, cell_renum
        PetscInt ci
        PETSc.DM plex
        np.ndarray facets
        PETSc.Section cell_numbering
        PETSc.Section facet_numbering
        np.ndarray closure_facets

    plex = mesh.topology_dm
    cell_numbering = mesh._dm_to_entity_numbering_sec(stratum=mesh.dimension)

    if facet_type == "exterior":
        closure_facets = mesh._closure_dats(mesh.cell_label)[mesh.facet_label].data_ro_with_halos
        ncells_per_facet = 1
        facets = mesh._entity_dm_indices("exterior_facet")
        facet_numbering = mesh._dm_to_entity_numbering_sec(dim=mesh.dimension-1)
        specific_numbering = mesh._dm_to_entity_numbering_sec("exterior_facet")
    elif facet_type == "interior":
        closure_facets = mesh._closure_dats(mesh.cell_label)[mesh.facet_label].data_ro_with_halos
        ncells_per_facet = 2
        facets = mesh._entity_dm_indices("interior_facet")
        facet_numbering = mesh._dm_to_entity_numbering_sec(dim=mesh.dimension-1)
        specific_numbering = mesh._dm_to_entity_numbering_sec("interior_facet")
    elif facet_type == "exterior_vert":
        closure_facets = mesh._closure_dats(mesh.cell_label)[mesh.facet_vert_label].data_ro_with_halos
        ncells_per_facet = 1
        facets = mesh._entity_dm_indices("exterior_facet_vert")
        facet_numbering = mesh._dm_to_entity_numbering_sec("facet_vert")
        specific_numbering = mesh._dm_to_entity_numbering_sec("exterior_facet_vert")
    else:
        assert facet_type == "interior_vert"
        closure_facets = mesh._closure_dats(mesh.cell_label)[mesh.facet_vert_label].data_ro_with_halos
        ncells_per_facet = 2
        facets = mesh._entity_dm_indices("interior_facet_vert")
        facet_numbering = mesh._dm_to_entity_numbering_sec("facet_vert")
        specific_numbering = mesh._dm_to_entity_numbering_sec("interior_facet_vert")

    nfacets_in_closure = closure_facets.shape[1]
    nfacets = len(facets)
    facet_number = np.empty((nfacets, ncells_per_facet), dtype=np.uintc)
    for facet in facets:
        facet_renum = facet_numbering.getOffset(facet)
        specific_facet_renum = specific_numbering.getOffset(facet)

        CHKERR(DMPlexGetSupport(plex.dm, facet, &cells))
        CHKERR(DMPlexGetSupportSize(plex.dm, facet, &ncells))

        for ci in range(ncells):
            cell = cells[ci]
            cell_renum = cell_numbering.getOffset(cell)
            for closure_fi in range(nfacets_in_closure):
                if closure_facets[cell_renum, closure_fi] == facet_renum:
                    facet_number[specific_facet_renum, ci] = closure_fi
                    break

    return facet_number


cdef inline PetscInt _reorder_plex_cone(PETSc.DM dm,
                                        PetscInt p,
                                        const PetscInt *plex_cone_old,
                                        PetscInt *plex_cone_new):
    """Reorder DMPlex cones for tensor product cells of intervals.

    Parameters
    ----------
    dm : petsc4py.PETSc.DM
        The DMPlex object.
    p : int
        The plex point.
    plex_cone_old : ``const PetscInt *``
        The original DMPlex cone.
    plex_cone_new : ``PetscInt *``
        The reordered cone (output).

    Notes
    -----
    This function defines fixed rules to reorder DMPlex cones that facilitates
    comparison with the associated FIAT cones.
    The reordered DMPlex cones are later used to construct cell_closure and to
    compute orientations.
    """
    if dm.getCellType(p) == PETSc.DM.PolytopeType.POINT:
        raise RuntimeError("POINT has no cone")
    elif dm.getCellType(p) == PETSc.DM.PolytopeType.SEGMENT:
        raise NotImplementedError(f"Not implemented for {dm.getCellType(p)}")
    elif dm.getCellType(p) == PETSc.DM.PolytopeType.TRIANGLE:
        raise NotImplementedError(f"Not implemented for {dm.getCellType(p)}")
    elif dm.getCellType(p) == PETSc.DM.PolytopeType.TETRAHEDRON:
        raise NotImplementedError(f"Not implemented for {dm.getCellType(p)}")
    elif dm.getCellType(p) == PETSc.DM.PolytopeType.QUADRILATERAL:
        # UFCQuadrilateral:       +---3---+
        #                         |       |
        #                         0       1
        #                         |       |
        #                         +---2---+
        #
        # PETSc.DM.PolytopeType.  +---3---+
        # QUADRILATERAL:          |       |
        #                         0       2
        #                         |       |
        #                         +---1---+
        plex_cone_new[0] = plex_cone_old[0]
        plex_cone_new[1] = plex_cone_old[2]
        plex_cone_new[2] = plex_cone_old[1]
        plex_cone_new[3] = plex_cone_old[3]
    elif dm.getCellType(p) == PETSc.DM.PolytopeType.HEXAHEDRON:
        # UFCHexahedron:            +-------+     +-------+
        #                          /.       |    /   5   /|
        #                         + .   3   |   +-------+ |
        #                         |0.       |   |       |1|
        #                         | . . . . +   |   2   | +
        #                         |.   4   /    |       |/
        #                         +-------+     +-------+
        #
        # PETSc.DM.PolytopeType.    +-------+     +-------+
        # HEXAHEDRON:              /.       |    /   1   /|
        #                         + .   3   |   +-------+ |
        #                         |5.       |   |       |4|
        #                         | . . . . +   |   2   | +
        #                         |.   0   /    |       |/
        #                         +-------+     +-------+
        plex_cone_new[0] = plex_cone_old[5]
        plex_cone_new[1] = plex_cone_old[4]
        plex_cone_new[2] = plex_cone_old[2]
        plex_cone_new[3] = plex_cone_old[3]
        plex_cone_new[4] = plex_cone_old[0]
        plex_cone_new[5] = plex_cone_old[1]
    else:
        raise NotImplementedError(f"Not implemented for {dm.getCellType(p)}")


@cython.boundscheck(False)
@cython.wraparound(False)
def flat_cell_closures_hex(PETSc.DM dm) -> np.ndarray:
    """Gather DMPlex closures and reorder to match FIAT entity numbering for hexes.

    Parameters
    ----------
    dm : petsc4py.PETSc.DMPlex
        The DMPlex of the mesh topology.

    Returns
    -------
    numpy.ndarray
        2D array of cell closures using the FIAT canonical ordering. Note
        that things are not renumbered: we are still using DMPlex entity
        numbering here. Only the *order* is changing.
    """
    cdef:
        PetscInt c, ncells, nclosure
        PetscInt *dm_closure=NULL
        PetscInt[:, ::1] fiat_closure

    # UFCHexahedron:            3--19---7     3--19---7
    #                         13.       |   13  25  15|
    # cell = 26               1 9  23  11   1--17---5 11
    #                         |20       |   |       |21
    #                         8 2...18..6   8  22  10 6
    #                         |12  24  14   |       |14
    #                         0---16--4     0--16---4
    #
    # PETSc.DM.PolytopeType.   26--13--25    26--13---25
    # HEXAHEDRON:             14.       |   14   2  12|
    #                        23 17  4  18  23--11--24 18
    # cell = 0                |6.       |   |       |5|
    #                        16 20..8..21  16   3  15 21
    #                         |7   1   9    |       |9
    #                        19---10--22   19--10--22
    #
    # To check, run the following with "-dm_view ascii::ascii_info_detail":
    #
    # >>> mesh = UnitCubeMesh(1, 1, 1, hexahedral=True)
    # >>> fiat_cell = as_fiat_cell(mesh.ufl_cell())
    # >>> print(fiat_cell.vertices)
    # >>> print(fiat_cell.topology)
    # >>> mesh.topology_dm.viewFromOptions("-dm_view")
    # >>> closure, _ = mesh.topology_dm.getTransitiveClosure(0)
    # >>> print(closure)
    c_start, c_end = dm.getHeightStratum(0)
    ncells = c_end - c_start
    fiat_closure = np.empty((ncells, 27), dtype=IntType)
    for c in range(ncells):
        get_transitive_closure(dm.dm, c, PETSC_TRUE, &nclosure, &dm_closure)
        fiat_closure[c, 0] = dm_closure[2*19]
        fiat_closure[c, 1] = dm_closure[2*23]
        fiat_closure[c, 2] = dm_closure[2*20]
        fiat_closure[c, 3] = dm_closure[2*26]
        fiat_closure[c, 4] = dm_closure[2*22]
        fiat_closure[c, 5] = dm_closure[2*24]
        fiat_closure[c, 6] = dm_closure[2*21]
        fiat_closure[c, 7] = dm_closure[2*25]
        fiat_closure[c, 8] = dm_closure[2*16]
        fiat_closure[c, 9] = dm_closure[2*17]
        fiat_closure[c, 10] = dm_closure[2*15]
        fiat_closure[c, 11] = dm_closure[2*18]
        fiat_closure[c, 12] = dm_closure[2*7]
        fiat_closure[c, 13] = dm_closure[2*14]
        fiat_closure[c, 14] = dm_closure[2*9]
        fiat_closure[c, 15] = dm_closure[2*12]
        fiat_closure[c, 16] = dm_closure[2*10]
        fiat_closure[c, 17] = dm_closure[2*11]
        fiat_closure[c, 18] = dm_closure[2*8]
        fiat_closure[c, 19] = dm_closure[2*13]
        fiat_closure[c, 20] = dm_closure[2*6]
        fiat_closure[c, 21] = dm_closure[2*5]
        fiat_closure[c, 22] = dm_closure[2*3]
        fiat_closure[c, 23] = dm_closure[2*4]
        fiat_closure[c, 24] = dm_closure[2*1]
        fiat_closure[c, 25] = dm_closure[2*2]
        fiat_closure[c, 26] = dm_closure[2*0]

    if dm_closure != NULL:
        restore_transitive_closure(dm.dm, 0, PETSC_TRUE, &nclosure, &dm_closure)
    return np.asarray(fiat_closure)


@cython.boundscheck(False)
@cython.wraparound(False)
def flat_cell_closures_extruded(mesh) -> np.ndarray:
    """Reorder DMPlex closures to match FIAT entity numbering for extruded meshes.

    Parameters
    ----------
    mesh : firedrake.mesh.topology.MeshTopology
        The mesh topology.

    Returns
    -------
    numpy.ndarray
        2D array of cell closures using the FIAT canonical ordering. Note
        that things are not renumbered: we are still using DMPlex entity
        numbering here. Only the *order* is changing.
    """
    cdef:
        PETSc.DM dm = mesh.topology_dm
        PetscInt[::1] closure_perm
        PetscInt[:, ::1] closures
        PetscInt nclosure, cell, i
        PetscInt *closure = NULL
        PetscInt[27] closure_tmp
        bint xper = False, yper = False, zper = False

    # To gather the cell closures of an extruded mesh we have to permute the
    # closure ordering given to us by DMPlex into the one expected by FIAT.
    # To determine these permutations you have to: (1) construct a single cell
    # mesh of the required type and see how DMPlex numbers the entities, and (2)
    # run `mesh.topology_dm.getTransitiveClosure(0)` to see how the entities
    # are ordered within the closure.
    if mesh._base_mesh.ufl_cell() == ufl.interval:
        #      FIAT           DMPlex
        #
        #   1----7----3     5----4----6
        #   |         |     |         |
        #   4    8    5     7    0    8
        #   |         |     |         |
        #   0----6----2     2----1----3
        closure_perm = np.asarray([2, 5, 3, 6, 7, 8, 1, 4, 0], dtype=IntType)
    elif mesh._base_mesh.ufl_cell() == ufl.triangle:
        #         FIAT                    DMPlex
        #
        #           5                       14
        #          /.\                      /.\
        #         / . \                    / . \
        #        /  .  \                  /  .  \
        #      14   .  13               11   .  10
        #      /   (8)   \              /  (20)   \
        #     /    19     \            /     8     \
        #    /      .      \          /      .      \
        #   1------12-------3       12-------9-------13
        #   |       .       |        |       .       |
        #   | (17) (4) (16) |        | (17) (7) (16) |
        #   |      . .      |        |      . .      |
        #   |     .   .     |        |     .   .     |
        #   6    . 15  .    7       18    . 15  .   19
        #   |  (11)   (10)  |        |  (4)     (3)  |
        #   |  .  (18)   .  |        |  .   (1)   .  |
        #   | .           . |        | .           . |
        #   |.             .|        |.             .|
        #   0-------9-------2        5-------2-------6
        #
        #      (cell = 20)               (cell = 0)
        closure_perm = np.asarray(
            [5, 12, 6, 13, 7, 14, 18, 19, 20, 2, 3, 4, 9, 10, 11, 15, 16, 17, 1, 8, 0],
            dtype=IntType,
        )
    elif mesh._base_mesh.ufl_cell() == ufl.quadrilateral:
        #                 FIAT                                    DMPlex
        #
        #          1---------19----------7               15---------14---------18
        #         /.                    /|               /.                    /|
        #        / .                   / |              / .                   / |
        #      13  .      25         15  |             3  .      10          5  |
        #      /  (8)      (23)      /   11           / (23)      (22)      /   26
        #     /    .                /    |           /    .                /    |
        #    3---------17----------5     |         16---------12---------17     |
        #    |     .               |  21 |          |     .               |  20 |
        #    |(20)(0). . . .(18) . | . . 6          |(19)(6). . . .(13) . | . . 9
        #    |    .                |    /           |    .                |    /
        #    9   .     22         10   /           24   .      21         25  /
        #    | (12)     (24)       |  14            | (2)      (1)        |  4
        #    | .                   | /              | .                   | /
        #    |.                    |/               |.                    |/
        #    2---------16----------4                7---------11----------8
        #
        #          (cell = 26)                            (cell = 0)
        closure_perm = np.asarray(
            [
                6, 15, 7, 16, 8, 17, 9, 18, 23, 24, 25, 26, 2, 3, 4, 5, 11,
                12, 13, 14, 19, 20, 21, 22, 1, 10, 0,
            ],
            dtype=IntType,
        )

        # Am I unit periodic in any direction? (only implemented for quads)
        (_, xper), (_, yper), (_, zper) = _get_periodicity(dm)
        if sum((xper, yper)) == 2:
            raise NotImplementedError("Cannot be unit periodic in both x and y")
        if zper:
            raise NotImplementedError("Unit periodicity in the z direction is not supported")
    else:
        raise NotImplementedError("Extrusion of this type is not yet supported")

    c_start, c_end = dm.getHeightStratum(0)
    ncells = c_end - c_start
    nclosure = closure_perm.size
    closures = np.empty((ncells, nclosure), dtype=IntType)
    for cell in range(c_start, c_end):
        get_transitive_closure(dm.dm, cell, PETSC_TRUE, &nclosure, &closure)

        if xper or yper:
            # If we are periodic in the x or y directions (extruded quad only)
            # then we have to duplicate the degenerate entries in the closure.
            # Figuring out the right permutations is a frustratingly manual
            # process. The best approach I found was to intersect the entries
            # in the closure with the output from
            # `mesh._entity_dm_indices("interior_facet_vert")` etc to figure
            # out which points are the degenerate entries.
            if xper:
                closure_tmp[0] = closure[2*0]
                closure_tmp[1] = closure[2*1]
                closure_tmp[2] = closure[2*2]
                closure_tmp[3] = closure[2*3]
                closure_tmp[4] = closure[2*4]
                closure_tmp[5] = closure[2*3]
                closure_tmp[6] = closure[2*5]
                closure_tmp[7] = closure[2*6]
                closure_tmp[8] = closure[2*6]
                closure_tmp[9] = closure[2*5]
                closure_tmp[10] = closure[2*7]
                closure_tmp[11] = closure[2*8]
                closure_tmp[12] = closure[2*9]
                closure_tmp[13] = closure[2*10]
                closure_tmp[14] = closure[2*9]
                closure_tmp[15] = closure[2*11]
                closure_tmp[16] = closure[2*12]
                closure_tmp[17] = closure[2*12]
                closure_tmp[18] = closure[2*11]
                closure_tmp[19] = closure[2*13]
                closure_tmp[20] = closure[2*14]
                closure_tmp[21] = closure[2*15]
                closure_tmp[22] = closure[2*14]
                closure_tmp[23] = closure[2*17]
                closure_tmp[24] = closure[2*18]
                closure_tmp[25] = closure[2*18]
                closure_tmp[26] = closure[2*17]
            else:
                closure_tmp[0] = closure[2*0]
                closure_tmp[1] = closure[2*1]
                closure_tmp[2] = closure[2*2]
                closure_tmp[3] = closure[2*3]
                closure_tmp[4] = closure[2*3]
                closure_tmp[5] = closure[2*4]
                closure_tmp[6] = closure[2*5]
                closure_tmp[7] = closure[2*6]
                closure_tmp[8] = closure[2*6]
                closure_tmp[9] = closure[2*5]
                closure_tmp[10] = closure[2*7]
                closure_tmp[11] = closure[2*8]
                closure_tmp[12] = closure[2*9]
                closure_tmp[13] = closure[2*9]
                closure_tmp[14] = closure[2*10]
                closure_tmp[15] = closure[2*11]
                closure_tmp[16] = closure[2*12]
                closure_tmp[17] = closure[2*12]
                closure_tmp[18] = closure[2*11]
                closure_tmp[19] = closure[2*13]
                closure_tmp[20] = closure[2*14]
                closure_tmp[21] = closure[2*14]
                closure_tmp[22] = closure[2*16]
                closure_tmp[23] = closure[2*17]
                closure_tmp[24] = closure[2*18]
                closure_tmp[25] = closure[2*18]
                closure_tmp[26] = closure[2*17]
            for i in range(27):
                closures[cell, i] = closure_tmp[closure_perm[i]]

        else:
            for i in range(nclosure):
                closures[cell, i] = closure[2*closure_perm[i]]
        restore_transitive_closure(dm.dm, 0, PETSC_TRUE, &nclosure, &closure)

    return np.asarray(closures)


@cython.boundscheck(False)
@cython.wraparound(False)
def cell_closures_and_perms_simplex(mesh) -> tuple[np.ndarray, np.ndarray]:
    """Collect cell closures and determine orientation permutations.

    The reordering is achieved by ordering vertices according to their global
    number and by ordering edges and facets according to a lexicographical
    order of the non-incident vertices. It is used to ensure that cell closures
    are always packed in a globally oriented way.

    Parameters
    ----------
    mesh : firedrake.mesh.topology.MeshTopology
        The mesh providing the closures.

    Returns
    -------
    numpy.ndarray
        Array storing the cell closures. These have been permuted to align with
        the FIAT ordering of a closure, but have not been oriented or renumbered.
    numpy.ndarray
        Array storing the entity-wise permutation per cell closure needed to
        orient them.
    """
    cdef:
        PETSc.DM dm
        PetscInt tdim, cell, v_start, v_end
        PetscInt vi, vj, ei, ej, fi, v, vert, edge, facet
        PetscInt cell_offset_plex, facet_offset_plex, edge_offset_plex, vert_offset_plex
        PetscInt cell_offset_fiat, facet_offset_fiat, edge_offset_fiat, vert_offset_fiat
        PetscInt nverts_per_cell, nedges_per_cell, nfacets_per_cell
        PetscInt *verts=NULL
        PetscInt *edge_incident_verts=NULL
        PetscInt *edges=NULL
        PetscInt *global_verts=NULL
        PetscInt *closure=NULL
        PetscInt nclosure
        PetscInt *facet_closure=NULL
        PetscInt nfacet_closure
        PetscInt *facet_verts=NULL
        const PetscInt *edge_verts=NULL
        PetscInt[:, :] closures
        PetscInt[:, :] closure_perms
        PETSc.Section vertex_numbering

    dm = mesh.topology_dm
    vertex_numbering = mesh._global_old_to_new_vertex_numbering
    tdim = mesh.dimension
    assert tdim <= 3

    c_start, c_end = dm.getHeightStratum(0)
    ncells = c_end - c_start

    nverts_per_cell = mesh._closure_sizes[tdim][0] if tdim > 0 else 0
    nedges_per_cell = mesh._closure_sizes[tdim][1] if tdim > 2 else 0
    nfacets_per_cell = mesh._closure_sizes[tdim][tdim-1] if tdim > 1 else 0
    nclosure = nverts_per_cell + nedges_per_cell + nfacets_per_cell + 1

    v_start, v_end = dm.getDepthStratum(0)

    cell_offset_plex = 0
    facet_offset_plex = cell_offset_plex + 1
    edge_offset_plex = facet_offset_plex + nfacets_per_cell
    vert_offset_plex = edge_offset_plex + nedges_per_cell

    vert_offset_fiat = 0
    edge_offset_fiat = vert_offset_fiat + nverts_per_cell
    facet_offset_fiat = edge_offset_fiat + nedges_per_cell
    cell_offset_fiat = facet_offset_fiat + nfacets_per_cell

    CHKERR(PetscMalloc1(nverts_per_cell, &verts))
    CHKERR(PetscMalloc1(nedges_per_cell, &edges))
    CHKERR(PetscMalloc1(nverts_per_cell, &global_verts))
    CHKERR(PetscMalloc1(nedges_per_cell, &edge_incident_verts))

    # upper bound
    CHKERR(PetscMalloc1(nverts_per_cell, &facet_verts))

    # Must call this before loop collectively.
    mesh._global_old_to_new_vertex_numbering

    closures = np.empty((ncells, nclosure), dtype=IntType)
    closure_perms = np.empty_like(closures)
    for cell in range(c_start, c_end):
        get_transitive_closure(dm.dm, cell, PETSC_TRUE, &nclosure, &closure)

        # 1. Order vertices
        for vi in range(nverts_per_cell):
            vert = closure[2*(vert_offset_plex+vi)]
            closures[cell, vert_offset_fiat+vi] = vert

            verts[vi] = vert
            CHKERR(PetscSectionGetOffset(vertex_numbering.sec, vert, &v))

            # Correct -ve offsets for non-owned entities
            if v >= 0:
                global_verts[vi] = v
            else:
                global_verts[vi] = -(v+1)

        # Sort vertices by their global number
        CHKERR(PetscSortIntWithArray(nverts_per_cell, global_verts, verts))

        # Record the permutation
        for vi in range(nverts_per_cell):
            # Correct 1D edge numbering
            vert = verts[vi] if tdim != 1 else verts[nverts_per_cell-vi-1]
            for vj in range(nverts_per_cell):
                if closure[2*(vert_offset_plex+vj)] == vert:
                    closure_perms[cell, vert_offset_fiat+vi] = vj
                    break

        # 2. Order edges (3D only, in 2D facets and edges are equivalent)
        if tdim > 2:
            # Edges are tricky because we need a lexicographical sort with two
            # keys (the local numbers of the two non-incident vertices)
            for ei in range(nedges_per_cell):
                edge = closure[2*(edge_offset_plex+ei)]
                closures[cell, edge_offset_fiat+ei] = edge
                edges[ei] = edge

                # Collect incident vertices
                CHKERR(DMPlexGetCone(dm.dm, edge, &edge_verts))

                # Find non-incident vertices and store lexicographically
                edge_incident_verts[ei] = 0
                ptr = 0
                for vi in range(nverts_per_cell):
                    incident = False
                    for vj in range(2):
                        if edge_verts[vj] == verts[vi]:
                            incident = True
                            break
                    if not incident:
                        edge_incident_verts[ei] += vi * <PetscInt> 10**(1-ptr)
                        ptr += 1

            # Sort by local numbers of non-incident vertices
            CHKERR(PetscSortIntWithArray(nedges_per_cell, edge_incident_verts, edges))

            # Insert into the closure
            for ei in range(nedges_per_cell):
                for ej in range(nedges_per_cell):
                    if closure[2*(edge_offset_plex+ej)] == edges[ei]:
                        closure_perms[cell, edge_offset_fiat+ei] = ej
                        break

        # 3. Order facets
        if tdim > 1:
            for fi in range(nfacets_per_cell):
                facet = closure[2*(facet_offset_plex+fi)]
                # Collect vertices that are in the closure of the facet
                get_transitive_closure(
                    dm.dm, facet, PETSC_TRUE, &nfacet_closure, &facet_closure
                )
                vi = 0
                for i in range(nfacet_closure):
                    pt = facet_closure[2*i]
                    if v_start <= pt < v_end:
                        facet_verts[vi] = pt
                        vi += 1

                # Find the non-incident vertex
                for vi in range(nverts_per_cell):
                    incident = False
                    for vj in range(nverts_per_cell-1):
                        if facet_verts[vj] == verts[vi]:
                            incident = True
                            break
                    # Only one non-incident vertex per facet, so the local facet
                    # number is the same as the non-incident vertex number
                    if not incident:
                        closures[cell, facet_offset_fiat+fi] = facet
                        closure_perms[cell, facet_offset_fiat+vi] = fi
                        break

        # 4. And finally the cell
        closures[cell, cell_offset_fiat] = cell
        closure_perms[cell, cell_offset_fiat] = 0

    # Cleanup
    CHKERR(PetscFree(verts))
    CHKERR(PetscFree(edges))
    CHKERR(PetscFree(global_verts))
    CHKERR(PetscFree(edge_incident_verts))
    CHKERR(PetscFree(facet_verts))
    if closure != NULL:
        restore_transitive_closure(dm.dm, 0, PETSC_TRUE, &nclosure, &closure)
    if facet_closure != NULL:
        restore_transitive_closure(dm.dm, 0, PETSC_TRUE, &nfacet_closure, &facet_closure)

    return np.asarray(closures), np.asarray(closure_perms)


@cython.boundscheck(False)
@cython.wraparound(False)
@cython.cdivision(True)
def cell_closures_and_perms_quad(mesh, const PetscInt[::1] cell_orientations):
    """Return cell closures and orientation permutations for a quadrilateral mesh.

    Parameters
    ----------
    mesh : firedrake.mesh.topology.MeshTopology
        The mesh topology.
    cell_orientations : numpy.ndarray
        Cell orientation array that specifies the starting vertex for each cell,
        and the order of traversal (CCW or CW).

    Returns
    -------
    numpy.ndarray
        2D array of unoriented cell closures.
    numpy.ndarray
        2D array of permutations that would yield an oriented cell closure.

    """
    cdef:
        PETSc.DM plex
        PETSc.Section cell_numbering, vertex_numbering
        PetscInt c, cStart, cEnd, cell
        PetscInt fStart, fEnd, vStart, vEnd
        PetscInt ncells
        PetscInt nclosure, p, vi, vj, fi, fj, i
        PetscInt start_v, off, g_vertex
        PetscInt *closure = NULL
        PetscInt closure_tmp[2*9]
        PetscInt c_vertices[4]
        PetscInt c_facets[4]
        PetscInt g_vertices[4]
        PetscInt vertices[4]
        PetscInt facets[4]
        const PetscInt *cell_cone = NULL
        PetscInt[4] vert_perm = [0, 1, 3, 2]
        PetscInt[4] facet_perm = [0, 3, 1, 2]
        PetscInt[:, :] cell_closure
        PetscInt[:, :] closure_perms

    plex = mesh.topology_dm
    get_height_stratum(plex.dm, 0, &cStart, &cEnd)
    get_height_stratum(plex.dm, 1, &fStart, &fEnd)
    get_depth_stratum(plex.dm, 0, &vStart, &vEnd)

    # Is the mesh one cell thick in either direction?
    (_, horiz_per), (_, vert_per) = _get_periodicity(plex)

    cell_numbering = mesh._dm_to_entity_numbering_sec("cell")
    vertex_numbering = mesh._global_old_to_new_vertex_numbering

    ncells = cEnd - cStart
    cell_closure = np.empty((ncells, 9), dtype=IntType)
    closure_perms = np.empty_like(cell_closure)
    CHKERR(PetscMalloc1(2*9, &closure))
    for c in range(cStart, cEnd):
        get_transitive_closure(plex.dm, c, PETSC_TRUE, &nclosure, &closure)

        # Here we assume that DMPlex gives entities in the order:
        #
        #   8--3--7
        #   |     |
        #   4  0  2
        #   |     |
        #   5--1--6
        #
        # where the starting vertex and order of traversal is arbitrary.
        # (We fix that later.)

        # If we have a periodic mesh with only a single cell in the periodic
        # direction then the closure will look like
        #
        #   4--1--5
        #   |     |
        #   3  0  2   (vertical periodicity)
        #   |     |
        #   4--1--5
        #
        # or
        #
        #   5--3--5
        #   |     |
        #   2  0  2   (horizontal periodicity)
        #   |     |
        #   4--1--4
        #
        # and only have 6 entries instead of 9. For the following to work we have
        # to blow this out to a 9 entry array including the repeats.
        if horiz_per or vert_per:
            if vert_per:
                assert not horiz_per
                closure_tmp[2*0] = closure[2*0]
                closure_tmp[2*1] = closure[2*1]
                closure_tmp[2*2] = closure[2*2]
                closure_tmp[2*3] = closure[2*1]
                closure_tmp[2*4] = closure[2*3]
                closure_tmp[2*5] = closure[2*4]
                closure_tmp[2*6] = closure[2*5]
                closure_tmp[2*7] = closure[2*5]
                closure_tmp[2*8] = closure[2*4]
            else:
                assert horiz_per
                assert not vert_per
                closure_tmp[2*0] = closure[2*0]
                closure_tmp[2*1] = closure[2*1]
                closure_tmp[2*2] = closure[2*2]
                closure_tmp[2*3] = closure[2*3]
                closure_tmp[2*4] = closure[2*2]
                closure_tmp[2*5] = closure[2*4]
                closure_tmp[2*6] = closure[2*4]
                closure_tmp[2*7] = closure[2*5]
                closure_tmp[2*8] = closure[2*5]
            for i in range(9):
                closure[2*i] = closure_tmp[2*i]

        # Extract the facets (edges) and the vertices
        # from the transitive closure into c_facets and c_vertices.
        # For the vertices, we also retrieve the global numbers into g_vertices.
        vi = 0
        fi = 0
        for p in range(9):
            pt = closure[2*p]
            if vStart <= pt < vEnd:
                c_vertices[vi] = pt
                CHKERR(PetscSectionGetOffset(vertex_numbering.sec, pt, &g_vertex))
                g_vertices[vi] = cabs(g_vertex)
                vi += 1
            elif fStart <= pt < fEnd:
                c_facets[fi] = pt
                fi += 1
        assert vi == 4
        assert fi == 4

        # The first vertex is given by the entry in cell_orientations.
        CHKERR(PetscSectionGetOffset(cell_numbering.sec, c, &cell))
        start_v = cell_orientations[cell]

        # Based on the cell orientation, we reorder the vertices and facets
        # (edges) from 'c_vertices' and 'c_facets' into 'vertices' and 'facets'.
        off = 0
        while off < 4 and g_vertices[off] != start_v:
            off += 1
        assert off < 4

        # The second vertex is chosen so that the first facet appering in
        # the cone of c (cell_cone[0] in the below) would match up with
        # the first facet or the second facet of the FInAT cell.
        # The plex-intrinsic quadrilateral cell in general can be oriented
        # in 8 different ways relative to the FInAT reference cell, but
        # embedding this constraint in the construction of cell_closure
        # reduces the total number of possible orientations by a factor of
        # 2, letting the remaining 4 orientations naturally represented by
        # the tensor product of the orientations (= (0, 1)) of the two
        # intervals that compose the tensor-product quadrilateral cell of FInAT.
        #
        # Our using cell_one(c)[0] here ensures that cells in the halo are
        # consistently oriented across MPI processes, and allows us to
        # order global DoFs in the plex-intrinsic way that is meaningful
        # during the save/load cycles.
        CHKERR(DMPlexGetCone(plex.dm, c, &cell_cone))
        if cell_cone[0] == c_facets[off] or cell_cone[0] == c_facets[(off + 2) % 4]:
            for i in range(off, 4):
                vertices[i - off] = c_vertices[i]
                facets[i - off] = c_facets[i]
            for i in range(0, off):
                vertices[i + (4-off)] = c_vertices[i]
                facets[i + (4-off)] = c_facets[i]
        else:
            for i in range(off, -1, -1):
                vertices[off - i] = c_vertices[i]
            for i in range(3, off, -1):
                vertices[off+1 + (3-i)] = c_vertices[i]
            for i in range(off-1, -1, -1):
                facets[off-1 - i] = c_facets[i]
            for i in range(3, off-1, -1):
                facets[off + (3-i)] = c_facets[i]

        # Save the closures
        cell_closure[c, 0] = c_vertices[0]
        cell_closure[c, 1] = c_vertices[1]
        cell_closure[c, 2] = c_vertices[2]
        cell_closure[c, 3] = c_vertices[3]
        cell_closure[c, 4] = c_facets[0]
        cell_closure[c, 5] = c_facets[1]
        cell_closure[c, 6] = c_facets[2]
        cell_closure[c, 7] = c_facets[3]
        cell_closure[c, 8] = c

        # At this point the cell "has" the right starting vertex
        # and order of traversal. If the starting vertex is one with an X,
        # and arrows on the edges show the order of traversal:
        #
        #   o--<--o
        #   |     |
        #   v     ^
        #   |     |
        #   o-->--X
        #
        # then outer product elements assume edge directions like this:
        #
        #   o--<--o
        #   |     |
        #   ^     ^
        #   |     |
        #   o--<--X
        #
        # ... and a vertex ordering like this:
        #
        #   3-----1
        #   |     |
        #   |     |
        #   |     |
        #   2-----0
        #
        # ... and a facet (edge) ordering like this:
        #
        #   o--3--o
        #   |     |
        #   1     0
        #   |     |
        #   o--2--o
        #
        # So let us permute.
        for vi in range(4):
            for vj in range(4):
                if c_vertices[vj] == vertices[vi]:
                    closure_perms[c, vert_perm[vi]] = vj
                    break
        for fi in range(4):
            for fj in range(4):
                if c_facets[fj] == facets[fi]:
                    closure_perms[c, 4+facet_perm[fi]] = fj
                    break
        closure_perms[c, 8] = 0

    CHKERR(PetscFree(closure))
    return np.asarray(cell_closure), np.asarray(closure_perms)


cdef inline PetscInt _fact(PetscInt m):
    """Compute the integer factorial.

    Integer factorial (m <= 4 for the cones here); replaces math.factorial to
    avoid a Python call per entity in the orientation hot loop.
    """
    cdef PetscInt r = 1, i
    for i in range(2, m + 1):
        r = r * i
    return r


cdef inline PetscInt _compute_orientation_simplex(PetscInt *fiat_cone,
                                                  const PetscInt *plex_cone,
                                                  PetscInt coneSize):
    """Compute orientation of a simplex cell/facet etc.

    Example:
    Compute orientaion of an edge (interval) of a triange

    cell_closure[cell, :] = [32, 31, 33, 41, 44, 47, 53]
    fiat_cone = [32, 33]  # DMPlex cone of the interval of interest
    plex_cone = [33, 32]  # DMPlex cone of the interval of interest
    coneSize = 2

    UFCTriangle

     2
     | \
     4   3
     | 6   \
     0--5---1

    physical triangle mapped onto UFCTriangle

    33
     | \
    44  41
     |53   \
    32--47--31

    Conceptually, the following happens:

    inds = []
    for e in fiat_cone:
        if e in plex_cone:
            inds.append(plex_cone.index(e))
            plex_cone.remove(e)

    -> inds = [1, 0]
    o = 1! * inds[0] + 0! * inds[1] = 1
    """
    cdef:
        PetscInt k, n, e, q, o = 0, coneSize1 = coneSize
        PetscInt *cone1 = NULL
        PetscInt *inds = NULL

    CHKERR(PetscMalloc1(coneSize, &cone1))
    CHKERR(PetscMalloc1(coneSize, &inds))
    for k in range(coneSize1):
        cone1[k] = plex_cone[k]
    n = 0
    for e in range(coneSize):
        q = fiat_cone[e]
        for k in range(coneSize1):
            if q == cone1[k]:
                inds[n] = k
                n += 1
                break
        else:
            raise ValueError(f"Point {q} is in fiat_cone, but not in plex_cone")
        while k < coneSize1 - 1:
            cone1[k] = cone1[k + 1]
            k += 1
        coneSize1 -= 1
    assert n == coneSize
    for k in range(n):
        o += _fact(n - 1 - k) * inds[k]
    CHKERR(PetscFree(cone1))
    CHKERR(PetscFree(inds))
    return o


cdef inline PetscInt _compute_orientation_interval_tensor_product(PetscInt *fiat_cone,
                                                                  const PetscInt *plex_cone,
                                                                  PetscInt *plex_cone_copy,
                                                                  PetscInt dim):
    """Compute orientation of tensor product entity of intervals.

    Parameters
    ----------
    fiat_cone : ``PetscInt *``
        The FIAT cone.
    plex_cone : ``const PetscInt *``
        The plex cone (reordered).
    plex_cone_copy : ``PetscInt *``
        A work array.
    dim : int
        The dimension.

    Returns
    -------
    ``PetscInt``
        The orientation.
    """
    cdef:
        PetscInt i, j, k, eo = 0, io = 0, dim1

    # eo (extrinsic orientation): swap axes
    # io (intrinsic orientation): reflect component intervals
    # o (total orientation): (2 ** dim) * eo + io
    #
    # Example:
    #
    # UFCQuadrilateral:
    #
    #  eo\io    0      1      2      3
    #
    #         1---3  0---2  3---1  2---0
    #    0    |   |  |   |  |   |  |   |
    #         0---2  1---3  2---0  3---1
    #
    #         2---3  3---2  0---1  1---0
    #    1    |   |  |   |  |   |  |   |
    #         0---1  1---0  2---3  3---2
    #
    dim1 = dim
    for i in range(2 * dim):
        plex_cone_copy[i] = plex_cone[i]
    for i in range(dim):
        for j in range(dim1):
            if plex_cone_copy[2 * j] == fiat_cone[2 * i] or plex_cone_copy[2 * j + 1] == fiat_cone[2 * i]:
                if plex_cone_copy[2 * j] == fiat_cone[2 * i] and plex_cone_copy[2 * j + 1] == fiat_cone[2 * i + 1]:
                    # io += (2**(dim - 1 - i)) * 0
                    pass
                elif plex_cone_copy[2 * j + 1] == fiat_cone[2 * i] and plex_cone_copy[2 * j] == fiat_cone[2 * i + 1]:
                    io += <PetscInt> (2**(dim - 1 - i)) * 1
                else:
                    raise RuntimeError("Found inconsistent fiat_cone and plex_cone")
                eo += _fact(dim - 1 - i) * j
                for k in range(j, dim1 - 1):
                    plex_cone_copy[2 * k] = plex_cone_copy[2 * k + 2]
                    plex_cone_copy[2 * k + 1] = plex_cone_copy[2 * k + 3]
                dim1 -= 1
                break
        else:
            raise RuntimeError("Found inconsistent fiat_cone and plex_cone")
    assert dim1 == 0
    return <PetscInt> (2**dim) * eo + io


@cython.boundscheck(False)
@cython.wraparound(False)
cdef inline PetscInt _compute_orientation(PETSc.DM dm,
                                          const PetscInt[:, ::1] cell_closure,
                                          PetscInt cell,
                                          PetscInt e,
                                          PetscInt *fiat_cone,
                                          PetscInt *plex_cone,
                                          PetscInt *plex_cone_copy,
                                          PetscInt *entity_cone_map,
                                          PetscInt *entity_cone_map_offset):
    """Compute orientation of a given entity on a given cell.

    Parameters
    ----------
    dm : petsc4py.PETSc.DM
        The DMPlex object.
    cell_closure : numpy.ndarray
        The cell_closure array that defines a map
        from FIAT entities to plex points for each cell.
    cell : int
        The cell (Firedrake numbering).
    e : int
        The entity (FIAT numbering).
    fiat_cone : ``PetscInt *``
        The work array to store a FIAT cone.
    plex_cone : ``const PetscInt *``
        The work array to store a plex cone.
    plex_cone_copy : ``PetscInt *``
        A work array.
    entity_cone_map : ``PetscInt *``
        The concatenated array of entity cones in FIAT local entity numbers.
    entity_cone_map_offset : ``PetscInt *``
        The map from FIAT local entity numbers to offsets into entity_cone_map.

    Notes
    -----
    Dispatches on PETSc.DM.PolytopeType.
    """
    cdef:
        PetscInt p, coneSize, offset, i, dim
        const PetscInt *cone = NULL
        PetscDMPolytopeType ct

    p = cell_closure[cell, e]
    CHKERR(DMPlexGetCellType(dm.dm, p, &ct))
    if ct == DM_POLYTOPE_POINT:
        return 0
    CHKERR(DMPlexGetConeSize(dm.dm, p, &coneSize))
    CHKERR(DMPlexGetCone(dm.dm, p, &cone))
    if (entity_cone_map_offset[e + 1] - entity_cone_map_offset[e]) != coneSize:
        raise RuntimeError("FIAT entity cone size != plex point cone size")
    offset = entity_cone_map_offset[e]
    for i in range(coneSize):
        fiat_cone[i] = cell_closure[cell, entity_cone_map[offset + i]]
    if ct == DM_POLYTOPE_SEGMENT or ct == DM_POLYTOPE_TRIANGLE or ct == DM_POLYTOPE_TETRAHEDRON:
        # UFCInterval / UFCTriangle / UFCTetrahedron
        return _compute_orientation_simplex(fiat_cone, cone, coneSize)
    elif ct == DM_POLYTOPE_QUADRILATERAL:
        # UFCQuadrilateral
        dim = 2
        _reorder_plex_cone(dm, p, cone, plex_cone)
        return _compute_orientation_interval_tensor_product(fiat_cone, plex_cone, plex_cone_copy, dim)
    elif ct == DM_POLYTOPE_HEXAHEDRON:
        # UFCHexahedron
        dim = 3
        _reorder_plex_cone(dm, p, cone, plex_cone)
        return _compute_orientation_interval_tensor_product(fiat_cone, plex_cone, plex_cone_copy, dim)
    else:
        raise ValueError(f"Unknown cell type: {ct}")


def make_node_to_node_map(
    pt_to_pt_map: np.ndarray,
    from_sec: PETSc.Section,
    to_sec: PETSc.Section,
    block_size: Integral,
):
    start, end = from_sec.getOffsetRange()
    assert start == 0

    node_to_node_map = np.full(end//block_size, -1, dtype=IntType)
    for from_pt, to_pt in enumerate(pt_to_pt_map):
        if to_pt == -1:
            continue

        from_offset = from_sec.getOffset(from_pt) // block_size
        to_offset = to_sec.getOffset(to_pt) // block_size
        for ni in range(from_sec.getDof(from_pt) // block_size):
            node_to_node_map[from_offset+ni] = to_offset+ni
    return node_to_node_map


@cython.boundscheck(False)
@cython.wraparound(False)
@cython.cdivision(True)
def entity_orientations(mesh, np.ndarray cell_closure):
    """Compute entity orientations.

    Parameters
    ----------
    mesh : firedrake.mesh.topology.MeshTopology
        The :class:`~firedrake.mesh.topology.MeshTopology` object encapsulating the mesh topology.
    cell_closure : numpy.ndarray
        The two-dimensional array, each row of which contains
        the closure of the associated cell.

    Returns
    -------
    numpy.ndarray
        A 2D array of the same shape as cell_closure, each row of which
        contains orientations of the entities in the closure of the associated cell.

    Notes
    -----
    See :meth:`~.AbstractMeshTopology.entity_orientations` for details on the
    returned array.
    """
    cdef:
        PETSc.DM dm
        PetscInt numCells, numEntities, cell, e, maxConeSize
        PetscInt *fiat_cone = NULL
        PetscInt *plex_cone = NULL
        PetscInt *plex_cone_copy = NULL
        PetscInt *entity_cone_map = NULL
        PetscInt *entity_cone_map_offset = NULL
        const PetscInt[:, ::1] cell_closure_view
        PetscInt[:, ::1] entity_orientations

    if not isinstance(mesh, firedrake.mesh.MeshTopology):
        raise TypeError(f"Unexpected mesh type: {type(mesh)}")

    # Make entity-cone map for the FIAT cell.
    def make_entity_cone_lists(fiat_cell):
        _dim = fiat_cell.get_dimension()
        _connectivity = fiat_cell.connectivity
        _list = []
        _offset_list = [0 for _ in _connectivity[(0, 0)]]  # vertices have no cones
        _offset = 0
        _n = 0  # num. of entities up to dimension = _d
        for _d in range(_dim):
            _n1 = len(_offset_list)
            for _conn in _connectivity[(_d + 1, _d)]:
                _list += [_c + _n for _c in _conn]  # These are indices into cell_closure[some_cell]
                _offset_list.append(_offset)
                _offset += len(_conn)
            _n = _n1
        _offset_list.append(_offset)
        return _list, _offset_list

    fiat_cell = as_fiat_cell(mesh.ufl_cell())
    entity_cone_list, entity_cone_list_offset = make_entity_cone_lists(fiat_cell)
    CHKERR(PetscMalloc1(len(entity_cone_list), &entity_cone_map))
    CHKERR(PetscMalloc1(len(entity_cone_list_offset), &entity_cone_map_offset))
    for i in range(len(entity_cone_list)):
        entity_cone_map[i] = entity_cone_list[i]
    for i in range(len(entity_cone_list_offset)):
        entity_cone_map_offset[i] = entity_cone_list_offset[i]
    #
    dm = mesh.topology_dm
    numCells = cell_closure.shape[0]
    numEntities = cell_closure.shape[1]
    entity_orientations = np.zeros_like(cell_closure)
    # Define work arrays to avoid repeated mallocs/frees.
    CHKERR(DMPlexGetMaxSizes(dm.dm, &maxConeSize, NULL))
    CHKERR(PetscMalloc1(maxConeSize, &fiat_cone))  # work array
    CHKERR(PetscMalloc1(maxConeSize, &plex_cone))  # work array
    CHKERR(PetscMalloc1(maxConeSize, &plex_cone_copy))  # work array
    # typed memoryviews so the hot loop indexes cell_closure / output in C
    # instead of via slow np.ndarray scalar indexing.
    cell_closure_view = cell_closure
    for cell in range(numCells):
        for e in range(numEntities):
            entity_orientations[cell, e] = _compute_orientation(dm, cell_closure_view, cell, e,
                                                                fiat_cone,
                                                                plex_cone,
                                                                plex_cone_copy,
                                                                entity_cone_map,
                                                                entity_cone_map_offset)
    CHKERR(PetscFree(fiat_cone))
    CHKERR(PetscFree(plex_cone))
    CHKERR(PetscFree(plex_cone_copy))
    CHKERR(PetscFree(entity_cone_map))
    CHKERR(PetscFree(entity_cone_map_offset))
    return np.asarray(entity_orientations)


def get_boundary_set_points(dm: PETSc.DM, boundary_set: Iterable, extruded: bool) -> PETSc.IS:
    """Return the points in the DM that match the boundary set."""
    points = PETSc.IS().createGeneral(np.empty(0, dtype=IntType), comm=MPI.COMM_SELF)
    for marker in boundary_set:
        if marker == "on_boundary":
            if extruded:
                marker_pointss = [dm.getStratumIS("base_exterior_facets", 1)]
            else:
                marker_pointss = [dm.getStratumIS("exterior_facets", 1)]
        elif marker == "top":
            assert extruded
            marker_pointss = [dm.getStratumIS("exterior_facets_top", 1)]
        elif marker == "bottom":
            assert extruded
            marker_pointss = [dm.getStratumIS("exterior_facets_bottom", 1)]
        elif isinstance(marker, tuple | list):
            marker_pointss = [dm.getStratumIS(FACE_SETS_LABEL, i) for i in marker]
        else:
            marker_pointss = [dm.getStratumIS(FACE_SETS_LABEL, marker)]

        for marker_points in marker_pointss:
            if marker_points:
                points = points.union(marker_points)
    return points


def restrict_dm_renumbering(orig_renumbering: PETSc.IS, dm: PETSc.DM, nowned, boundary_set, extruded: bool) -> PETSc.IS:
    """'Restrict' a renumbering of DM points by moving constrained points to the end."""
    # IS.indices returns a new copy of the whole array on every access, so the
    # points are read once and membership is tested with a mask over the chart.
    boundary_pts = get_boundary_set_points(dm, boundary_set, extruded).indices
    pStart, pEnd = dm.getChart()
    is_boundary = np.zeros(pEnd - pStart, dtype=bool)
    is_boundary[boundary_pts - pStart] = True

    ghostlabel = dm.getLabel("firedrake_is_ghost")

    num_owned_cons = 0
    num_ghost_cons = 0
    for bpt in boundary_pts:
        if ghostlabel.getValue(bpt) != 1:
            num_owned_cons += 1
        else:
            num_ghost_cons += 1

    # very inefficient to do this
    new_renumbering = np.empty_like(orig_renumbering)
    ptr_owned_free = 0
    ptr_owned_cons = nowned - num_owned_cons
    ptr_ghost_free = nowned
    ptr_ghost_cons = orig_renumbering.size - num_ghost_cons
    for n in orig_renumbering.indices:
        if ghostlabel.getValue(n) != 1:
            if is_boundary[n - pStart]:
                new_renumbering[ptr_owned_cons] = n
                ptr_owned_cons += 1
            else:
                new_renumbering[ptr_owned_free] = n
                ptr_owned_free += 1
        else:
            if is_boundary[n - pStart]:
                new_renumbering[ptr_ghost_cons] = n
                ptr_ghost_cons += 1
            else:
                new_renumbering[ptr_ghost_free] = n
                ptr_ghost_free += 1

    assert ptr_owned_free == nowned - num_owned_cons
    assert ptr_owned_cons == nowned
    assert ptr_ghost_free == orig_renumbering.size - num_ghost_cons
    assert ptr_ghost_cons == orig_renumbering.size

    return PETSc.IS().createGeneral(new_renumbering, comm=MPI.COMM_SELF)


def restrict_section(
    section: PETSc.Section,
    dm: PETSc.DM,
    nowned,
    boundary_set: Iterable,
    extruded: bool,
) -> PETSc.Section:
    """'Restrict' a section by moving constrained DoFs to the end."""
    restricted_section = PETSc.Section().create(comm=section.comm)
    start, end = section.getChart()
    restricted_section.setChart(start, end)

    # To build the restricted section we need a custom permutation of the plex
    # points that put the restricted points at the end
    restricted_perm = restrict_dm_renumbering(section.getPermutation(), dm, nowned, boundary_set, extruded)
    restricted_section.setPermutation(restricted_perm)

    # the rest of the section is unchanged from the original
    for pt in range(start, end):
        d = section.getDof(pt)
        restricted_section.setDof(pt, d)
    restricted_section.setUp()
    return restricted_section


@cython.boundscheck(False)
@cython.wraparound(False)
def _make_entity_permutations_c(entity_dofs,
                                entity_permutations):
    entity_permutations_list = []
    num_orientations_list = []
    for dim in sorted(entity_dofs.keys()):
        for entity_num in xrange(len(entity_dofs[dim])):
            perm = entity_permutations[dim][entity_num]
            # Remember number of possible orientations for this entity
            num_orientations_list.append(len(perm))
            # Assert orientations are [0, 1, 2, ..., n-1]
            assert sorted(perm) == list(range(len(perm)))
            for orient in sorted(perm):
                # Concatenate all permutation arrays
                entity_permutations_list.extend(perm[orient])
    entity_permutations_size = len(entity_permutations_list)
    num_orientations_size = len(num_orientations_list)
    entity_permutations_c = np.empty(entity_permutations_size, dtype=IntType)
    num_orientations_c = np.empty(num_orientations_size, dtype=IntType)
    for i in range(entity_permutations_size):
        entity_permutations_c[i] = entity_permutations_list[i]
    for i in range(num_orientations_size):
        num_orientations_c[i] = num_orientations_list[i]
    return entity_permutations_c, num_orientations_c


@cython.boundscheck(False)
@cython.wraparound(False)
def facet_closure_nodes(V, sub_domain):
    """Extract nodes in the closure of facets with a given marker.

    This works fine for interior as well as exterior facets.

    Parameters
    ----------
    V : firedrake.functionspaceimpl.WithGeometry
        The function space.
    sub_domain : tuple[int, ...] | str
        A tuple of mesh markers selecting the facets, or
        the magic string "on_boundary" indicating the entire boundary.

    Returns
    -------
    numpy.ndarray
        A numpy array of unique nodes in the closure of facets
        with the given marker.
    """
    cdef:
        PETSc.DM dm = V.mesh().topology_dm
        PETSc.Section sec = V._restricted_section

        PetscInt nnodes, p, i, dof, offset, j, d
        np.ndarray points
        np.ndarray nodes

    # Identify the facets we want to mark
    points_is = get_boundary_set_points(dm, [sub_domain], V.extruded)

    if points_is.size == 0:
        return np.empty(0, dtype=IntType)

    nnodes = 0
    points = points_is.indices
    for i in range(points.size):
        p = points[i]
        CHKERR(PetscSectionGetDof(sec.sec, p, &dof))
        nnodes += dof // V.block_size

    nodes = np.empty(nnodes, dtype=IntType)
    j = 0
    points = points_is.indices
    for i in range(points.size):
        p = points[i]
        CHKERR(PetscSectionGetDof(sec.sec, p, &dof))
        CHKERR(PetscSectionGetOffset(sec.sec, p, &offset))
        for d in range(dof//V.block_size):
            nodes[j] = offset//V.block_size + d
            j += 1
    assert j == nnodes
    return np.unique(nodes)


@cython.boundscheck(False)
@cython.wraparound(False)
def label_facets(PETSc.DM plex):
    """Add labels to facets in the plex

    Facets on the boundary are marked with "exterior_facets" while all
    others are marked with "interior_facets".
    """
    cdef:
        PetscInt tdim, fStart, fEnd, facet, pStart, pEnd
        char *ext_label = <char *>"exterior_facets"
        char *int_label = <char *>"interior_facets"
        DMLabel lbl_ext, lbl_int
        PetscBool has_point

    tdim = get_topological_dimension(plex)
    if tdim == 0:
        return
    plex.removeLabel(ext_label)
    plex.removeLabel(int_label)
    plex.createLabel(ext_label)
    plex.createLabel(int_label)
    get_height_stratum(plex.dm, 1, &fStart, &fEnd)
    get_chart(plex.dm, &pStart, &pEnd)
    CHKERR(DMGetLabel(plex.dm, ext_label, &lbl_ext))

    # Mark boundaries as exterior_facets
    plex.markBoundaryFaces(ext_label)

    CHKERR(DMGetLabel(plex.dm, int_label, &lbl_int))
    CHKERR(DMLabelCreateIndex(lbl_ext, pStart, pEnd))
    for facet in range(fStart, fEnd):
        CHKERR(DMLabelHasPoint(lbl_ext, facet, &has_point))
        # Not marked, must be interior
        if not has_point:
            CHKERR(DMLabelSetValue(lbl_int, facet, 1))
    CHKERR(DMLabelDestroyIndex(lbl_ext))


def complete_facet_labels(PETSc.DM dm):
    """Transfer label values from the facet labels to everything in
    the closure of the facets."""
    cdef PETSc.DMLabel label

    if get_topological_dimension(dm) == 0:
        return
    for name in [FACE_SETS_LABEL, "exterior_facets", "interior_facets", "exterior_facets_top", "exterior_facets_bottom"]:
        if dm.hasLabel(name):
            label = dm.getLabel(name)
            CHKERR(DMPlexLabelComplete(dm.dm, label.dmlabel))


@cython.boundscheck(False)
@cython.wraparound(False)
def cell_facet_labeling(PETSc.DM plex,
                        PETSc.Section cell_numbering,
                        np.ndarray cell_closures):
    """Compute a labeling for the facet numbers on a particular cell
    (interior and exterior facet labels with subdomain markers). The
    i-th local facet is represented as:

    cell_facets[c, i]

    If `cell_facets[c, i, 0]` is ``0``, then the local facet
    ``i`` is an exterior facet, otherwise if the result is ``1``
    it is interior. `cell_facets[c, i, 1]` returns the subdomain marker
    for the local facet.

    Parameters
    ----------
    plex : petsc4py.PETSc.DMPlex
        The DMPlex object representing the mesh topology.
    cell_numbering : petsc4py.PETSc.Section
        PETSc.Section describing the global cell numbering.
    cell_closures : numpy.ndarray
        2D array of ordered cell closures.
    """
    cdef:
        PetscInt c, cstart, cend, fi, cell, nfacet, p, nclosure
        PetscInt fstart, fend, point, marker, pstart, pend
        PetscBool is_exterior
        DMLabel exterior = NULL, subdomain = NULL
        np.ndarray[np.int8_t, ndim=3, mode="c"] cell_facets

    from firedrake.slate.slac.compiler import cell_to_facets_dtype
    nclosure = cell_closures.shape[1]
    get_height_stratum(plex.dm, 0, &cstart, &cend)
    # FIXME: wrong for mixed element meshes
    nfacet = plex.getConeSize(cstart)
    get_height_stratum(plex.dm, 1, &fstart, &fend)
    cell_facets = np.full((cend - cstart, nfacet, 2), -1, dtype=cell_to_facets_dtype)

    get_chart(plex.dm, &pstart, &pend)
    CHKERR(DMGetLabel(plex.dm, "exterior_facets".encode(), &exterior))
    CHKERR(DMGetLabel(plex.dm, FACE_SETS_LABEL.encode(), &subdomain))
    CHKERR(DMLabelCreateIndex(exterior, pstart, pend))

    for c in range(cstart, cend):
        CHKERR(PetscSectionGetOffset(cell_numbering.sec, c, &cell))
        fi = 0
        for p in range(nclosure):
            point = cell_closures[cell, p]
            # This is a facet point
            if fstart <= point < fend:
                # Get exterior label
                DMLabelHasPoint(exterior, point, &is_exterior)
                cell_facets[cell, fi, 0] = <np.int8_t>(not is_exterior)
                if subdomain != NULL:
                    # Get subdomain marker
                    CHKERR(DMLabelGetValue(subdomain, point, &marker))
                    cell_facets[cell, fi, 1] = <np.int8_t>marker
                else:
                    cell_facets[cell, fi, 1] = -1

                fi += 1

    CHKERR(DMLabelDestroyIndex(exterior))
    return cell_facets


def _get_firedrake_plex_permutation_dg_transitive_closure(PETSc.DM dm):
    # PETSc DG1 whose DoFs are ordered according to the order
    # of vertices appering in the transitive closure of the cell.
    # This is the default PETSc DG coordinate representation,
    # which works with the default PETSc CG coordinate FE
    # in refinement.
    cStart, cEnd = dm.getHeightStratum(0)
    if cEnd == cStart:
        dm_cell_type = -1
    else:
        dm_cell_type = dm.getCellType(0)  # assume single cell type
    # Reduce the integer value because MPI cannot pickle the petsc4py enum.
    dm_cell_type = dm.comm.tompi4py().allreduce(int(dm_cell_type), op=MPI.MAX)
    if dm_cell_type == PETSc.DM.PolytopeType.POINT:
        ndofs = np.array([1], dtype=IntType)
        perm = np.array([0], dtype=IntType)
    elif dm_cell_type == PETSc.DM.PolytopeType.SEGMENT:
        ndofs = np.array([2, 0], dtype=IntType)
        perm = np.array([0, 1], dtype=IntType)
    elif dm_cell_type == PETSc.DM.PolytopeType.TRIANGLE:
        ndofs = np.array([3, 0, 0], dtype=IntType)
        perm = np.array([2, 0, 1], dtype=IntType)
    elif dm_cell_type == PETSc.DM.PolytopeType.TETRAHEDRON:
        ndofs = np.array([4, 0, 0, 0], dtype=IntType)
        perm = np.array([3, 2, 1, 0], dtype=IntType)
    elif dm_cell_type == PETSc.DM.PolytopeType.QUADRILATERAL:
        ndofs = np.array([4, 0, 0], dtype=IntType)
        perm = np.array([1, 0, 2, 3], dtype=IntType)
    elif dm_cell_type == PETSc.DM.PolytopeType.HEXAHEDRON:
        ndofs = np.array([8, 0, 0, 0], dtype=IntType)
        perm = np.array([0, 4, 1, 7, 3, 5, 2, 6], dtype=IntType)
    else:
        raise NotImplementedError(f"Not implemented for dm_cell_type ({dm_cell_type})")
    perm_offsets = np.add.accumulate(np.concatenate((np.array([0], dtype=IntType), ndofs)), dtype=IntType)
    return ndofs, perm, perm_offsets


@cython.boundscheck(False)
@cython.wraparound(False)
def transform_vec_from_firedrake_to_petsc(PETSc.DM dm,
                                          finat_element,
                                          PETSc.Section firedrake_sec,
                                          PETSc.Vec firedrake_vec,
                                          PETSc.Section petsc_sec,
                                          PETSc.Vec petsc_vec,
                                          use_transitive_closure_dg=False):
    """Transform Firedrake vec to PETSc vec.

    Parameters
    ----------
    dm : petsc4py.PETSc.DM
        `PETSc.DM`.
    finat_element : finat.finiteelementbase.FiniteElementBase
        FInAT element.
    firedrake_sec : petsc4py.PETSc.Section
        `PETSc.Section` representing the Firedrake DoF layout.
    firedrake_vec : petsc4py.PETSc.Vec
        `PETSc.Vec` representing the Firedrake DoF vector.
    petsc_sec : petsc4py.PETSc.Section
        `PETSc.Section` representing the PETSc DoF layout.
    petsc_vec : petsc4py.PETSc.Vec
        `PETSc.Vec` representing the PETSc DoF vector.
    use_transitive_closure_dg : bool
        Whether to use PETSc DG element whose DoFs are ordered according to the transitive closure of the cell.
    """
    cdef:
        const PetscScalar *firedrake_array
        PetscScalar *petsc_array
        PetscInt n, bs, petsc_n, petsc_bs, pStart, pEnd, firedrake_pStart, firedrake_pEnd, petsc_pStart, petsc_pEnd, p, firedrake_dof, petsc_dof, total_dof = 0, firedrake_offset, petsc_offset, i, j, height
        np.ndarray ndofs, perm, perm_offsets

    n, _ = firedrake_vec.getSizes()
    petsc_n, _ = petsc_vec.getSizes()
    if petsc_n != n:
        raise RuntimeError(f"petsc_vec local size ({petsc_n}) != firedrake_vec local size ({n})")
    bs = firedrake_vec.getBlockSize()
    petsc_bs = petsc_vec.getBlockSize()
    if petsc_bs != bs:
        raise RuntimeError(f"petsc_vec block size ({petsc_bs}) != firedrake_vec block size ({bs})")
    firedrake_pStart, firedrake_pEnd = firedrake_sec.getChart()
    petsc_pStart, petsc_pEnd = petsc_sec.getChart()
    pStart = firedrake_pStart if firedrake_pStart > petsc_pStart else petsc_pStart
    pEnd = firedrake_pEnd if firedrake_pEnd < petsc_pEnd else petsc_pEnd
    if use_transitive_closure_dg:
        ndofs, perm, perm_offsets = _get_firedrake_plex_permutation_dg_transitive_closure(dm)
    else:
        raise NotImplementedError("Currently not implemented for {finat_element}")
    CHKERR(VecGetArrayRead(firedrake_vec.vec, &firedrake_array))
    CHKERR(VecGetArray(petsc_vec.vec, &petsc_array))
    for p in range(pStart, pEnd):
        CHKERR(PetscSectionGetDof(firedrake_sec.sec, p, &firedrake_dof))
        CHKERR(PetscSectionGetDof(petsc_sec.sec, p, &petsc_dof))
        if petsc_dof != firedrake_dof:
            raise RuntimeError(f"petsc_dof ({petsc_dof}) != firedrake_dof ({firedrake_dof})")
        CHKERR(DMPlexGetPointHeight(dm.dm, p, &height))
        CHKERR(PetscSectionGetOffset(firedrake_sec.sec, p, &firedrake_offset))
        CHKERR(PetscSectionGetOffset(petsc_sec.sec, p, &petsc_offset))
        for i in range(ndofs[height]):
            for j in range(bs):
                petsc_array[petsc_offset + bs * perm[perm_offsets[height] + i] + j] = firedrake_array[firedrake_offset + bs * i + j]
        total_dof += petsc_dof
    CHKERR(VecRestoreArray(petsc_vec.vec, &petsc_array))
    CHKERR(VecRestoreArrayRead(firedrake_vec.vec, &firedrake_array))
    if total_dof != n:
        raise RuntimeError(f"total number of local dofs ({total_dof}) != local vec size ({n})")


@cython.boundscheck(False)
@cython.wraparound(False)
def _set_dg_coordinates(PETSc.DM dm,
                        finat_element,
                        PETSc.Section firedrake_dg_coord_sec,
                        PETSc.Vec firedrake_dg_coord_vec):
    """Set DG coordinates in plex for a periodic mesh.

    Parameters
    ----------
    dm : petsc4py.PETSc.DM
        `PETSc.DM` representing the periodic mesh topology.
    finat_element : finat.finiteelementbase.FiniteElementBase
        Scalar DG finat element.
    firedrake_dg_coord_sec : petsc4py.PETSc.Section
        `PETSc.Section` containing the Firedrake scalar DG DoF layout.
    firedrake_dg_coord_vec : petsc4py.PETSc.Vec
        `PETSc.Vec` containing the Firedrake DG coordinates.
    """
    cdef:
        PETSc.DM coord_dm, dg_coord_dm
        PETSc.Section dg_coord_sec
        PETSc.Vec dg_coord_vec
        PetscInt gdim, cStart, cEnd, c, coord_size, ndof

    gdim = firedrake_dg_coord_vec.getBlockSize()
    coord_dm = dm.getCoordinateDM()
    dg_coord_dm = coord_dm.clone()
    dm.setCellCoordinateDM(dg_coord_dm)
    dg_coord_sec = PETSc.Section().create(comm=dm.comm)
    dg_coord_sec.setNumFields(1)
    dg_coord_sec.setFieldComponents(0, gdim)
    cStart, cEnd = dm.getHeightStratum(0)
    dg_coord_sec.setChart(cStart, cEnd)
    if finat_element.entity_closure_dofs() != finat_element.entity_dofs():
        raise RuntimeError(f"Expecting discontinuous element: got {finat_element}")
    ndof = finat_element.space_dimension()
    for c in range(cStart, cEnd):
        CHKERR(PetscSectionSetDof(dg_coord_sec.sec, c, ndof * gdim))
        CHKERR(PetscSectionSetFieldDof(dg_coord_sec.sec, c, 0, ndof * gdim))
    dg_coord_sec.setUp()
    dm.setCellCoordinateSection(gdim, dg_coord_sec)  # gdim ignored
    dm.setCoordinateDim(gdim)
    coord_size = dg_coord_sec.getStorageSize()
    dg_coord_vec = PETSc.Vec().create(comm=PETSc.COMM_SELF)
    dg_coord_vec.setName("coordinates_dg")
    dg_coord_vec.setSizes((coord_size, PETSc.DETERMINE), gdim)
    dg_coord_vec.setType(dm.getCoordinatesLocal().getType())
    transform_vec_from_firedrake_to_petsc(dm,
                                          finat_element,
                                          firedrake_dg_coord_sec,
                                          firedrake_dg_coord_vec,
                                          dg_coord_sec,
                                          dg_coord_vec,
                                          True)
    dm.setCellCoordinatesLocal(dg_coord_vec)


@cython.boundscheck(False)
@cython.wraparound(False)
def reordered_coords(PETSc.DM dm, PETSc.Section global_numbering, shape, reference_coord=False):
    """Return coordinates for the dm, reordered according to the
    global numbering permutation for the coordinate function space.

    Shape is a tuple of (mesh.num_vertices(), geometric_dim)."""
    cdef:
        PETSc.Section dm_sec
        PetscInt v, vStart, vEnd, offset, dm_offset, c, cStart, cEnd
        PetscInt i, j, dim = shape[1]
        np.ndarray dm_coords, coords
        np.ndarray ndofs, perm, perm_offsets

    get_depth_stratum(dm.dm, 0, &vStart, &vEnd)
    if isinstance(dm, PETSc.DMPlex):
        if not dm.getCoordinatesLocalized():
            # Use CG coordinates.
            dm_sec = dm.getCoordinateSection()
            dm_coords = dm.getCoordinatesLocal().array_r.reshape(shape)
            coords = np.empty_like(dm_coords)
            for v in range(vStart, vEnd):
                CHKERR(PetscSectionGetOffset(global_numbering.sec, v, &offset))
                CHKERR(PetscSectionGetOffset(dm_sec.sec, v, &dm_offset))
                for i in range(dim):
                    coords[offset//dim, i] = dm_coords[dm_offset//dim, i]
        else:
            # Use DG coordinates.
            get_height_stratum(dm.dm, 0, &cStart, &cEnd)
            dim = dm.getCoordinateDim()
            ndofs, perm, perm_offsets = _get_firedrake_plex_permutation_dg_transitive_closure(dm)
            dm_coords, dm_sec = _get_expanded_dm_dg_coords(dm, ndofs)
            coords = np.empty_like(dm_coords)
            for c in range(cStart, cEnd):
                CHKERR(PetscSectionGetOffset(global_numbering.sec, c, &offset))
                CHKERR(PetscSectionGetOffset(dm_sec.sec, c, &dm_offset))
                for j in range(ndofs[0]):
                    for i in range(dim):
                        coords[offset//dim + j, i] = dm_coords[dm_offset//dim + perm[perm_offsets[0] + j], i]
    elif isinstance(dm, PETSc.DMSwarm):
        # NOTE DMSwarm coords field isn't copied so make sure
        # dm.restoreField is called too!
        # NOTE DMSwarm coords field DMSwarmPIC_coor always stored as real
        if reference_coord:
            swarm_field_name = "refcoord"
        else:
            swarm_field_name = "DMSwarmPIC_coor"
        dm_coords = dm.getField(swarm_field_name).reshape(shape).astype(ScalarType)
        coords = np.empty_like(dm_coords)
        for v in range(vStart, vEnd):
            CHKERR(PetscSectionGetOffset(global_numbering.sec, v, &offset))
            for i in range(dim):
                coords[offset//dim, i] = dm_coords[v - vStart, i]
        dm.restoreField(swarm_field_name)
    else:
        raise ValueError("Only DMPlex and DMSwarm are supported.")
    return coords


def _get_expanded_dm_dg_coords(dm: PETSc.DM, ndofs: np.ndarray):
    cdef:
        const PetscReal *L

        PETSc.Section dm_sec_expanded

    cStart, cEnd = dm.getHeightStratum(0)
    dim = dm.getCoordinateDim()
    coords_shape = ((cEnd-cStart) * ndofs[0], dim)

    if dm.getCellCoordinateSection().getDof(cStart) < ndofs[0] * dim:
        # Fewer cell coordinates available, we must be single-cell periodic
        if dm.getCellType(cStart) == PETSc.DM.PolytopeType.QUADRILATERAL:
            # If we have a periodic mesh with only a single cell in the periodic
            # direction then the cell coordinates will be
            #
            #   1-----2
            #   |     |
            #   |     |   (vertical periodicity)
            #   |     |
            #   1-----2
            #
            # or
            #
            #   2-----2
            #   |     |
            #   |     |   (horizontal periodicity)
            #   |     |
            #   1-----1
            #
            # when the standard layout is
            #
            #   4-----3
            #   |     |
            #   |     |
            #   |     |
            #   1-----2
            assert ndofs[0] == 4, "Not expecting high order coords here"
            dm_coords_orig = dm.getCellCoordinatesLocal().array_r.reshape(((cEnd-cStart) * 2, dim))
            dm_coords_expanded = np.empty(coords_shape, dtype=dm_coords_orig.dtype)

            # Create a new cell coordinate section
            dm_sec_orig = dm.getCellCoordinateSection()
            dm_sec_expanded = PETSc.Section().create(comm=dm_sec_orig.comm)
            dm_sec_expanded.setChart(*dm_sec_orig.getChart())
            dm_sec_expanded.setPermutation(dm_sec_orig.getPermutation())

            horiz_periodicity, vert_periodicity = _get_periodicity(dm)
            (_, horiz_unit_periodic) = horiz_periodicity
            (_, vert_unit_periodic) = vert_periodicity

            # Find the domain sizes
            CHKERR(DMGetPeriodicity(dm.dm, NULL, NULL, &L))

            if horiz_unit_periodic:
                if vert_unit_periodic:
                    raise NotImplementedError("Single-cell periodic quad meshes are "
                                              "not supported")
                else:
                    cell_width = L[0]

                    for c in range(cStart, cEnd):
                        CHKERR(PetscSectionSetDof(dm_sec_expanded.sec, c, 8))

                        dm_coords_expanded[4*c+0, 0] = dm_coords_orig[2*c+0, 0]
                        dm_coords_expanded[4*c+1, 0] = dm_coords_orig[2*c+0, 0] + cell_width
                        dm_coords_expanded[4*c+2, 0] = dm_coords_orig[2*c+1, 0] + cell_width
                        dm_coords_expanded[4*c+3, 0] = dm_coords_orig[2*c+1, 0]
                        dm_coords_expanded[4*c+0, 1] = dm_coords_orig[2*c+0, 1]
                        dm_coords_expanded[4*c+1, 1] = dm_coords_orig[2*c+0, 1]
                        dm_coords_expanded[4*c+2, 1] = dm_coords_orig[2*c+1, 1]
                        dm_coords_expanded[4*c+3, 1] = dm_coords_orig[2*c+1, 1]

            else:
                assert vert_unit_periodic
                cell_height = L[1]

                for c in range(cStart, cEnd):
                    CHKERR(PetscSectionSetDof(dm_sec_expanded.sec, c, 8))

                    dm_coords_expanded[4*c+0, 0] = dm_coords_orig[2*c+0, 0]
                    dm_coords_expanded[4*c+1, 0] = dm_coords_orig[2*c+1, 0]
                    dm_coords_expanded[4*c+2, 0] = dm_coords_orig[2*c+1, 0]
                    dm_coords_expanded[4*c+3, 0] = dm_coords_orig[2*c+0, 0]
                    dm_coords_expanded[4*c+0, 1] = dm_coords_orig[2*c+0, 1]
                    dm_coords_expanded[4*c+1, 1] = dm_coords_orig[2*c+1, 1]
                    dm_coords_expanded[4*c+2, 1] = dm_coords_orig[2*c+1, 1] + cell_height
                    dm_coords_expanded[4*c+3, 1] = dm_coords_orig[2*c+0, 1] + cell_height

            dm_sec_expanded.setUp()

            dm_coords = dm_coords_expanded
            dm_sec = dm_sec_expanded

        else:
            raise NotImplementedError("Single cell periodicity for cell type "
                                      f"{dm.getCellType(cStart)} is not supported")

    else:
        dm_coords = dm.getCellCoordinatesLocal().array_r.reshape(coords_shape)
        dm_sec = dm.getCellCoordinateSection()

    return dm_coords, dm_sec


def _get_periodicity(dm: PETSc.DM) -> tuple[tuple[bool, bool], ...]:
    """Return mesh periodicity information.

    This function returns a 2-tuple of bools per dimension where the first entry indicates
    whether the mesh is periodic in that dimension, and the second indicates whether the
    mesh is single-cell periodic in that dimension.

    """
    cdef:
        const PetscReal *maxCell
        const PetscReal *L

    dim = dm.getDimension()
    CHKERR(DMGetPeriodicity(dm.dm, &maxCell, NULL, &L))
    if L == NULL:  # not periodic in any direction
        return tuple((False, False) for _ in range(dim))
    else:
        return tuple(
            (L[d] >= 0, L[d] >= 0 and maxCell[d] >= L[d])
            for d in range(dim)
        )


@cython.boundscheck(False)
@cython.wraparound(False)
def mark_owned_points(PETSc.DM dm) -> None:
    """Mark points in a DM as being either owned or ghost (owned by another process).

    The points are marked using the label ``firedrake_is_ghost``, with ``1``
    indicating ghost and ``0`` owned.

    Point ownership is determined by inspecting the point star forest of the DM.

    Parameters
    ----------
    dm : petsc4py.PETSc.DM
        The DM object encapsulating the mesh topology.

    """
    cdef:
        PETSc.SF point_sf

        PetscInt p
        PetscInt nleaves
        const PetscInt *ilocal = NULL
        DMLabel clabel

    # It is possible to call this function multiple times on the same DM - for
    # example when creating a periodic mesh. If that is the case then we
    # do nothing the second time around.
    if dm.hasLabel("firedrake_is_ghost"):
        return

    dm.createLabel("firedrake_is_ghost")
    CHKERR(DMGetLabel(dm.dm, b"firedrake_is_ghost", &clabel))

    # The label initially contains just zeros, indicating that a point is owned.
    # We therefore do not need to tweak anything in serial.
    if dm.comm.size > 1:
        # Mark ghost points using the point SF
        point_sf = dm.getPointSF()
        CHKERR(PetscSFGetGraph(point_sf.sf, NULL, &nleaves, &ilocal, NULL))
        for p in range(nleaves):
            # If `ilocal` is `NULL` then it means the leaves are contiguous
            if ilocal:
                CHKERR(DMLabelSetValue(clabel, ilocal[p], 1))
            else:
                CHKERR(DMLabelSetValue(clabel, p, 1))


@cython.boundscheck(False)
@cython.wraparound(False)
def get_facet_ordering(PETSc.DM plex, PETSc.Section facet_numbering):
    """Build a list of all facets ordered according to the given numbering.

    Parameters
    ----------
    plex : petsc4py.PETSc.DMPlex
        The DMPlex object encapsulating the mesh topology.
    facet_numbering : petsc4py.PETSc.Section
        A Section describing the global facet numbering.
    """
    cdef:
        PetscInt fi, fStart, fEnd, offset
        np.ndarray facets

    size = facet_numbering.getStorageSize()
    facets = np.empty(size, dtype=IntType)
    get_height_stratum(plex.dm, 1, &fStart, &fEnd)
    for fi in range(fStart, fEnd):
        CHKERR(PetscSectionGetOffset(facet_numbering.sec, fi, &offset))
        facets[offset] = fi
    return facets


def facets_with_label(mesh, label_name):
    """Return facets with the given label.

    TODO, similar to get_facets_by_class.

    Note that the facet indices returned by this function are *not*
    renumbered.
    """
    cdef:
        PETSc.DM plex
        np.ndarray[PetscInt, ndim=1, mode="c"] facets

        DMLabel label
        PetscBool has_point
        PetscInt pStart, pEnd, fStart, fEnd
        PetscInt nfacets, pi, fi

    plex = mesh.topology_dm
    CHKERR(DMGetLabel(plex.dm, label_name.encode(), &label))

    # Create a temporary index for the facet label, this enables membership testing
    pStart, pEnd = plex.getChart()
    fStart, fEnd = plex.getHeightStratum(1)
    CHKERR(DMLabelCreateIndex(label, pStart, pEnd))

    # Count the number of facets with the right label (and omit vertices etc)
    nfacets = 0
    for pi in range(pStart, pEnd):
        CHKERR(DMLabelHasPoint(label, pi, &has_point))
        if has_point and fStart <= pi < fEnd:
            nfacets += 1

    # Store the facet numbers
    facets = np.empty(nfacets, dtype=IntType)
    fi = 0
    for pi in range(pStart, pEnd):
        CHKERR(DMLabelHasPoint(label, pi, &has_point))
        if has_point and fStart <= pi < fEnd:
            facets[fi] = pi
            fi += 1

    CHKERR(DMLabelDestroyIndex(label))
    return facets


@cython.boundscheck(False)
@cython.wraparound(False)
def validate_mesh(PETSc.DM dm):
    """Perform some validation of the input mesh.

    Parameters
    ----------
    dm : petsc4py.PETSc.DM
        The DM object encapsulating the mesh topology.
    """
    cdef:
        PetscInt  pStart, pEnd, cStart, cEnd, p, c, ci
        PetscInt  nclosure, nseen
        PetscInt *closure = NULL
        PetscBT   seen = NULL

    from mpi4py import MPI

    get_chart(dm.dm, &pStart, &pEnd)
    get_height_stratum(dm.dm, 0, &cStart, &cEnd)

    CHKERR(PetscBTCreate(pEnd - pStart, &seen))
    nseen = 0
    # Walk the cells, counting the number of points we can traverse in
    # the closure.
    for c in range(cStart, cEnd):
        get_transitive_closure(dm.dm, c, PETSC_TRUE, &nclosure, &closure)
        for ci in range(nclosure):
            p = closure[2*ci]
            if not PetscBTLookup(seen, p):
                nseen += 1
                PetscBTSet(seen, p)

    if closure != NULL:
        restore_transitive_closure(dm.dm, 0, PETSC_TRUE, &nclosure, &closure)
    CHKERR(PetscBTDestroy(&seen))

    # Check validity on all processes
    valid = dm.comm.tompi4py().allreduce(nseen == pEnd - pStart, op=MPI.LAND)
    if not valid:
        raise ValueError("Provided mesh has some entities not reachable by traversing cells (maybe rogue vertices?)")


# NOTE: RCM reordering could happen inside this function
@cython.boundscheck(False)
@cython.wraparound(False)
def compute_dm_renumbering(
    PETSc.DM dm,
    new_to_old_cell_numbering: np.ndarray | None = None,
) -> np.ndarray:
    """Return a renumbering of DM points that maximises locality.

    Parameters
    ----------
    dm : petsc4py.PETSc.DMPlex
        The mesh topology.
    new_to_old_cell_numbering : numpy.ndarray | None
        A traversal order for cells that favours locality. If `None` then cells
        are traversed in DM point order.

    Returns
    -------
    numpy.ndarray
        The point permutation describing an optimal ordering for DM points.

    """
    cdef:
        PetscInt[::1] ordering_view
        PetscInt pStart_c, pEnd_c, nPoints_c, ptr
        PetscInt cStart, cEnd, nclosure
        PetscInt *closure = NULL
        PetscBT seen_points = NULL
        bint reorder

    reorder = new_to_old_cell_numbering is not None

    pStart_c, pEnd_c = dm.getChart()
    nPoints_c = pEnd_c - pStart_c
    get_height_stratum(dm.dm, 0, &cStart, &cEnd)

    ordering = np.empty(nPoints_c, dtype=IntType)
    ordering_view = ordering
    CHKERR(PetscBTCreate(nPoints_c, &seen_points))
    ptr = 0
    for cell in range(cStart, cEnd):
        if reorder:
            cell = new_to_old_cell_numbering[cell]

        get_transitive_closure(dm.dm, cell, PETSC_TRUE, &nclosure, &closure)
        for i in range(nclosure):
            point = closure[2*i]
            if PetscBTLookup(seen_points, point):
                # We have already encountered this point, do nothing
                continue
            else:
                PetscBTSet(seen_points, point)
                ordering_view[ptr] = point
                ptr += 1

    assert ptr == nPoints_c

    if closure != NULL:
        restore_transitive_closure(dm.dm, 0, PETSC_TRUE, &nclosure, &closure)

    CHKERR(PetscBTDestroy(&seen_points))

    return ordering


def partition_renumbering(PETSc.DM dm, PetscInt[::1] serial_new_to_old_numbering) -> np.ndarray:
    """Partition a serial point renumbering into owned and ghost points."""
    cdef:
        PetscInt[::1] parallel_view
        DMLabel ghost_label_c
        PetscInt n_owned_c, n_ghost_c, is_ghost_c
        PetscInt owned_ptr_c, ghost_ptr_c, i_c, pt_c

    parallel_new_to_old_numbering = np.empty_like(serial_new_to_old_numbering)
    parallel_view = parallel_new_to_old_numbering

    CHKERR(DMGetLabel(dm.dm, b"firedrake_is_ghost", &ghost_label_c))
    CHKERR(DMLabelGetStratumSize(ghost_label_c, 1, &n_ghost_c))
    n_owned_c = serial_new_to_old_numbering.size - n_ghost_c

    owned_ptr_c = 0
    ghost_ptr_c = n_owned_c
    for i_c in range(serial_new_to_old_numbering.size):
        pt_c = serial_new_to_old_numbering[i_c]
        CHKERR(DMLabelGetValue(ghost_label_c, pt_c, &is_ghost_c))
        if is_ghost_c == 1:
            parallel_view[ghost_ptr_c] = pt_c
            ghost_ptr_c += 1
        else:
            parallel_view[owned_ptr_c] = pt_c
            owned_ptr_c += 1

    assert owned_ptr_c == n_owned_c
    assert ghost_ptr_c == serial_new_to_old_numbering.size

    return parallel_new_to_old_numbering


@cython.boundscheck(False)
@cython.wraparound(False)
def get_cell_remote_ranks(PETSc.DM plex):
    """Return an array assigning the rank of the owner to each
    locally visible cell. Locally owned cells have -1 assigned to them.

    Parameters
    ----------
    plex : petsc4py.PETSc.DMPlex
        The DMPlex object encapsulating the mesh topology.
    """
    cdef:
        PetscInt cStart, cEnd, ncells, i, p
        PETSc.SF sf
        PetscInt nroots, nleaves
        const PetscInt *ilocal = NULL
        const PetscSFNode *iremote = NULL
        np.ndarray result

    get_height_stratum(plex.dm, 0, &cStart, &cEnd)
    ncells = cEnd - cStart

    result = np.full(ncells, -1, dtype=IntType)
    if plex.comm.size > 1:
        sf = plex.getPointSF()
        CHKERR(PetscSFGetGraph(sf.sf, &nroots, &nleaves, &ilocal, &iremote))

        for i in range(nleaves):
            p = ilocal[i] if ilocal else i
            if cStart <= p < cEnd:
                result[p - cStart] = iremote[i].rank

    return result


cdef inline PetscInt cneg(PetscInt i):
    """Return the complementary inverse."""
    return -(i + 1)

cdef inline PetscInt cabs(PetscInt i):
    """Return the complementary absolute value."""
    if i >= 0:
        return i
    else:
        return cneg(i)

cdef inline void get_edge_global_vertices(PETSc.DM plex,
                                          PETSc.Section vertex_numbering,
                                          PetscInt facet,
                                          PetscInt *global_v):
    """Return the global numbers of the vertices of an edge.

    Parameters
    ----------
    plex : petsc4py.PETSc.DMPlex
        The DMPlex object encapsulating the mesh topology.
    vertex_numbering : petsc4py.PETSc.Section
        Section describing the global vertex numbering.
    facet : int
        The edge.
    global_v : ``PetscInt *``
        Return buffer, must have capacity for 2 values.
    """
    cdef:
        PetscInt nvertices, ndofs
        const PetscInt *vs = NULL

    CHKERR(DMPlexGetConeSize(plex.dm, facet, &nvertices))
    assert nvertices == 2

    CHKERR(DMPlexGetCone(plex.dm, facet, &vs))

    CHKERR(PetscSectionGetDof(vertex_numbering.sec, vs[0], &ndofs))
    assert cabs(ndofs) == 1
    CHKERR(PetscSectionGetDof(vertex_numbering.sec, vs[1], &ndofs))
    assert cabs(ndofs) == 1

    CHKERR(PetscSectionGetOffset(vertex_numbering.sec, vs[0], &global_v[0]))
    CHKERR(PetscSectionGetOffset(vertex_numbering.sec, vs[1], &global_v[1]))

    global_v[0] = cabs(global_v[0])
    global_v[1] = cabs(global_v[1])


cdef inline np.int8_t get_global_edge_orientation(PETSc.DM plex,
                                                  PETSc.Section vertex_numbering,
                                                  PetscInt facet):
    """Return the local plex direction (ordering in plex cone) relative to
    the global edge direction (from smaller to greater global vertex number).

    Parameters
    ----------
    plex : petsc4py.PETSc.DMPlex
        The DMPlex object encapsulating the mesh topology.
    vertex_numbering : petsc4py.PETSc.Section
        Section describing the global vertex numbering.
    facet : int
        The edge.
    """
    cdef PetscInt v[2]
    get_edge_global_vertices(plex, vertex_numbering, facet, v)
    return v[0] > v[1]


cdef struct CommFacet:
    PetscInt remote_rank
    PetscInt global_u, global_v
    PetscInt local_facet


cdef int CommFacet_cmp(const void *x_, const void *y_) noexcept nogil:
    """Compare two CommFacet structs using a three-way comparison."""
    cdef:
        CommFacet *x = <CommFacet *>x_
        CommFacet *y = <CommFacet *>y_

    if x.remote_rank < y.remote_rank:
        return -1
    elif x.remote_rank > y.remote_rank:
        return 1

    if x.global_u < y.global_u:
        return -1
    elif x.global_u > y.global_u:
        return 1

    if x.global_v < y.global_v:
        return -1
    elif x.global_v > y.global_v:
        return 1

    return 0


@cython.boundscheck(False)
@cython.wraparound(False)
cdef inline void get_communication_lists(
    PETSc.DM plex, PETSc.Section vertex_numbering,
    np.ndarray cell_ranks,
    # Output parameters:
    PetscInt *nranks, PetscInt **ranks, PetscInt **offsets,
    PetscInt **facets, PetscInt **facet2index
):
    """Create communication lists for shared facet information exchange.

    Parameters
    ----------
    plex : petsc4py.PETSc.DMPlex
        The DMPlex object encapsulating the mesh topology.
    vertex_numbering : petsc4py.PETSc.Section
        Section describing the universal vertex numbering.
    cell_ranks : numpy.ndarray
        MPI rank of the owner of each (visible) non-owned cell,
        or -1 for (locally) owned cell.
    nranks : ``PetscInt *``
        Number of neighbouring MPI nodes (return value).
    ranks : ``PetscInt **``
        MPI ranks of neighbours (return value).
    offsets : ``PetscInt **``
        Offset for each neighbour in the data buffer (return value).
    facets : ``PetscInt **``
        Array of local plex facet numbers of shared facets
        (return value).
    facet2index : ``PetscInt **``
        Maps local facet numbers to indices in the communication
        buffer, inverse of 'facets' (return value).
    """
    cdef:
        int comm_size = plex.comm.size
        PetscInt cStart, cEnd
        PetscInt nfacets, fStart, fEnd, f
        PetscInt i, k, support_size
        const PetscInt *support = NULL
        PetscInt local_count, remote
        PetscInt v[2]
        PetscInt *facet_ranks = NULL
        PetscInt *nfacets_per_rank = NULL

        CommFacet *cfacets = NULL

    get_height_stratum(plex.dm, 0, &cStart, &cEnd)
    get_height_stratum(plex.dm, 1, &fStart, &fEnd)
    nfacets = fEnd - fStart

    CHKERR(PetscMalloc1(nfacets, &facet_ranks))
    memset(facet_ranks, -1, nfacets * sizeof(PetscInt))

    # Determines which facets are shared, and which MPI process
    # they are shared with.
    for f in range(fStart, fEnd):
        CHKERR(DMPlexGetSupportSize(plex.dm, f, &support_size))
        CHKERR(DMPlexGetSupport(plex.dm, f, &support))

        local_count = 0
        remote = -1
        for i in range(support_size):
            if cell_ranks[support[i] - cStart] >= 0:
                remote = cell_ranks[support[i] - cStart]
            else:
                local_count += 1

        if local_count == 1:
            facet_ranks[f - fStart] = remote

    # Counts how many facets are shared with each MPI node
    CHKERR(PetscMalloc1(comm_size, &nfacets_per_rank))
    memset(nfacets_per_rank, 0, comm_size * sizeof(PetscInt))

    for i in range(nfacets):
        if facet_ranks[i] != -1:
            nfacets_per_rank[facet_ranks[i]] += 1

    # Counts how many MPI nodes shall this node communicate with
    nranks[0] = 0
    for i in range(comm_size):
        if nfacets_per_rank[i] != 0:
            nranks[0] += 1

    # Creates list of neighbours, and their offsets
    # in the communication buffer.
    #
    # Information about facets shared with rank 'i'
    # should be between offsets[i] (inclusive) and
    # offset[i+1] (exclusive) in the buffer.
    CHKERR(PetscMalloc1(nranks[0], ranks))
    CHKERR(PetscMalloc1(nranks[0]+1, offsets))

    offsets[0][0] = 0
    k = 0
    for i in range(comm_size):
        if nfacets_per_rank[i] != 0:
            ranks[0][k] = i
            offsets[0][k+1] = offsets[0][k] + nfacets_per_rank[i]
            k += 1

    CHKERR(PetscFree(nfacets_per_rank))

    # Sort the facets based on
    # 1. Remote rank - so they occupy the right section of the buffer.
    # 2. Global vertex numbers - so the same order is used on both sides.
    CHKERR(PetscMalloc1(offsets[0][nranks[0]], &cfacets))

    k = 0
    for f in range(fStart, fEnd):
        if facet_ranks[f - fStart] != -1:
            cfacets[k].remote_rank = facet_ranks[f - fStart]
            get_edge_global_vertices(plex, vertex_numbering, f, v)
            if v[0] < v[1]:
                cfacets[k].global_u = v[0]
                cfacets[k].global_v = v[1]
            else:
                cfacets[k].global_u = v[1]
                cfacets[k].global_v = v[0]
            cfacets[k].local_facet = f
            k += 1
    CHKERR(PetscFree(facet_ranks))
    qsort(cfacets, offsets[0][nranks[0]], sizeof(CommFacet), &CommFacet_cmp)

    # For debugging purposes:
    #
    # for i in range(offsets[0][nranks[0]]):
    #     print "(%d/%d): %d = (%d, %d) -> %d" % (_MPI.comm.rank,
    #                                             _MPI.comm.size,
    #                                             cfacets[i].local_facet,
    #                                             cfacets[i].global_u,
    #                                             cfacets[i].global_v,
    #                                             cfacets[i].remote_rank)

    CHKERR(PetscMalloc1(offsets[0][nranks[0]], facets))
    CHKERR(PetscMalloc1(nfacets, facet2index))
    memset(facet2index[0], -1, nfacets * sizeof(PetscInt))

    for i in range(offsets[0][nranks[0]]):
        facets[0][i] = cfacets[i].local_facet
        facet2index[0][facets[0][i] - fStart] = i
    CHKERR(PetscFree(cfacets))

    # For debugging purposes:
    #
    # for i in range(nfacets):
    #     if facet2index[0][i] != -1:
    #         print "(%d/%d): [%d] = %d" % (_MPI.comm.rank,
    #                                       _MPI.comm.size,
    #                                       facet2index[0][i],
    #                                       fStart + i)


@cython.profile(False)
cdef inline void plex_get_restricted_support(PETSc.DM plex,
                                             PetscInt *cell_ranks,
                                             PetscInt f,
                                             # Output parameters:
                                             PetscInt *size,
                                             PetscInt *outbuf):
    """Return the owned cells incident to a given facet.

    Parameters
    ----------
    plex : petsc4py.PETSc.DMPlex
        The DMPlex object encapsulating the mesh topology.
    cell_ranks : ``PetscInt *``
        MPI rank of the owner of each (visible) non-owned cell,
        or -1 for (locally) owned cell.
    f : int
        Facet, whose owned support is the result.
    size : ``PetscInt *``
        Length of the result.
    outbuf : ``PetscInt *``
        Preallocated output buffer.
    """
    cdef:
        PetscInt cStart, cEnd
        PetscInt support_size
        const PetscInt *support = NULL
        PetscInt i, k

    get_height_stratum(plex.dm, 0, &cStart, &cEnd)

    CHKERR(DMPlexGetSupportSize(plex.dm, f, &support_size))
    CHKERR(DMPlexGetSupport(plex.dm, f, &support))

    k = 0
    for i in range(support_size):
        if cell_ranks[support[i] - cStart] < 0:
            outbuf[k] = support[i]
            k += 1
    size[0] = k


@cython.cdivision(True)
cdef inline PetscInt traverse_cell_string(PETSc.DM plex,
                                          PetscInt first_facet,
                                          PetscInt cell,
                                          PetscInt *cell_ranks,
                                          np.int8_t *orientations):
    """Traverse a string of cells and orient its facets.

    Takes a start facet, and a direction (which of the, possibly two, cells
    it is adjacent to) and propagates that facet's orientation as far as
    possible by orienting the "opposite" facet in the cell then moving to the
    next cell.

    Parameters
    ----------
    plex : petsc4py.PETSc.DMPlex
        The DMPlex object encapsulating the mesh topology.
    first_facet : int
        Facet to start traversal with.
    cell : int
        One of the cells incident to 'first_facet', determines
        the direction of traversal.
    cell_ranks : ``PetscInt *``
        MPI rank of the owner of each (visible) non-owned cell,
        or -1 for (locally) owned cell.
    orientations : ``np.int8_t *``
        Facet orientations relative to the plex.

        * -1: orientation not set.
        * 0: orientation is same as in (local) plex.
        * +1: orientation is the opposite of that in plex.

        THIS ARRAY IS UPDATED BY THIS FUNCTION.

    Returns
    -------
    int
        The plex number of the facet visited last, or -1 if
        ``first_facet`` is part of a closed loop.

    Notes
    -----
    Facets not incident to an owned cell are ignored.

    Facet orientations are aligned to match the orientation, which was
    assigned to orientations[first_facet - fStart].
    """
    cdef:
        PetscInt fStart, fEnd
        PetscInt from_facet = first_facet
        PetscInt to_facet
        PetscInt c = cell
        np.int8_t plex_orientation

        PetscInt local_from, local_to

        PetscInt cone_size, support_size
        const PetscInt *cone = NULL
        const PetscInt *cone_orient = NULL
        PetscInt support[2]
        PetscInt i, ncells_adj

    get_height_stratum(plex.dm, 1, &fStart, &fEnd)

    # Retrieve orientation of first facet
    plex_orientation = orientations[first_facet - fStart]

    while True:
        CHKERR(DMPlexGetConeSize(plex.dm, c, &cone_size))
        assert cone_size == 4

        CHKERR(DMPlexGetCone(plex.dm, c, &cone))
        local_from = 0
        while cone[local_from] != from_facet and local_from < cone_size:
            local_from += 1
        assert local_from < cone_size

        local_to = (local_from + 2) % 4
        to_facet = cone[local_to]

        CHKERR(DMPlexGetConeOrientation(plex.dm, c, &cone_orient))
        plex_orientation ^= (cone_orient[local_from] < 0) ^ True ^ (cone_orient[local_to] < 0)

        # Store orientation of next facet
        orientations[to_facet - fStart] = plex_orientation

        if to_facet == first_facet:
            # Closed loop
            return -1

        plex_get_restricted_support(plex, cell_ranks, to_facet, &support_size, support)

        ncells_adj = 0
        for i in range(support_size):
            if support[i] != c:
                ncells_adj += 1

        if ncells_adj == 0:
            # Reached boundary of local domain
            return to_facet
        elif ncells_adj == 1:
            # Continue with next cell
            for i in range(support_size):
                if support[i] != c:
                    from_facet = to_facet
                    c = support[i]
                    break
        else:
            assert ncells_adj > 1
            raise RuntimeError("Facet belongs to more than two quadrilaterals!")

    # We must not reach this point here.
    raise RuntimeError("This should never happen!")


@cython.boundscheck(False)
@cython.wraparound(False)
cdef locally_orient_quadrilateral_plex(PETSc.DM plex,
                                       PETSc.Section vertex_numbering,
                                       PetscInt *cell_ranks,
                                       PetscInt *facet2index,
                                       PetscInt nfacets_shared,
                                       np.int8_t *orientations):
    """Locally orient the facets (edges) of a quadrilateral plex, and
    derive the dependency information of shared facets.

    Parameters
    ----------
    plex : petsc4py.PETSc.DMPlex
        The DMPlex object encapsulating the mesh topology.
    vertex_numbering : petsc4py.PETSc.Section
        Array describing the global vertex numbering.
    cell_ranks : ``PetscInt *``
        MPI rank of the owner of each (visible) non-owned cell,
        or -1 for (locally) owned cell.
    facet2index : ``PetscInt *``
        Maps plex facet numbers to their index in the buffer
        of shared facets.
    nfacets_shared : int
        Number of facets shared with other MPI nodes.
    orientations : ``np.int8_t *``
        Facet orientations relative to the plex.

        * -1: orientation not set.
        * 0: orientation is same as in (local) plex.
        * +1: orientation is the opposite of that in plex.

        THIS ARRAY IS UPDATED BY THIS FUNCTION.

    Returns
    -------
    numpy.ndarray
        An array of size ``nfacets_shared``, which tells for each shared
        facet which other shared facet needs update, if any, when a shared facet
        is flipped.

        * Equal to ``nfacets_shared``: no other facet requires update.
        * Non-negative value: index of shared facet,
          which must have the same global orientation.
        * Negative value ``i``: ``cneg(i)`` is the index of the shared facet,
          which must have opposite global orientation.
    """
    cdef:
        PetscInt fStart, fEnd, f
        PetscInt size
        PetscInt support[2]
        PetscInt start_facet, end_facet
        np.int8_t twist
        PetscInt i, j
        np.ndarray result

    get_height_stratum(plex.dm, 1, &fStart, &fEnd)

    result = np.empty(nfacets_shared, dtype=IntType)

    # Here we walk over all the known facets, if it is not oriented already.
    for f in range(fStart, fEnd):
        if orientations[f - fStart] < 0:
            orientations[f - fStart] = 0

            plex_get_restricted_support(plex, cell_ranks, f, &size, support)
            assert 0 <= size <= 2
            if size == 0:
                # Facet is interior to some other MPI process, ignored
                continue

            # Propagate the orientation of this facet as far as possible
            end_facet = traverse_cell_string(plex, f, support[0],
                                             cell_ranks, orientations)
            if end_facet == -1:
                # Closed loop
                if orientations[f - fStart]:
                    # Moebius strip found
                    #
                    # So we came round a loop and found that the last cell we
                    # hit claims that the end_facet must be flipped then there
                    # must be a twist in the loop, because the first facet
                    # (which is the same) should have had no flip.
                    raise RuntimeError("Moebius strip found in the mesh.")
            else:
                if size == 1:
                    # 'f' is at local domain boundary
                    start_facet = f
                else:
                    # Here we potentially walk off in the other direction
                    start_facet = traverse_cell_string(plex, f, support[1],
                                                       cell_ranks, orientations)

                i = facet2index[start_facet - fStart]
                j = facet2index[end_facet - fStart]
                if i >= 0 or j >= 0:
                    # Either the start or the end facet is shared
                    # with remote processes
                    twist = 0
                    twist ^= get_global_edge_orientation(plex,
                                                         vertex_numbering,
                                                         start_facet)
                    twist ^= orientations[start_facet - fStart]
                    twist ^= orientations[end_facet - fStart]
                    twist ^= get_global_edge_orientation(plex,
                                                         vertex_numbering,
                                                         end_facet)

                    # If the other end of the string is local (not shared), then
                    # no propagation to remote ranks at the other end is needed.
                    if i == -1:
                        result[j] = nfacets_shared
                    elif j == -1:
                        result[i] = nfacets_shared
                    # If other end of the string is shared, then propagation
                    # must take place, the sign tells you whether an orientation
                    # flip is required and the value tells you which facet.
                    elif twist == 0:
                        result[i] = j
                        result[j] = i
                    else:
                        result[i] = cneg(j)
                        result[j] = cneg(i)

    # At the end of this function we have provided a consistent orientation
    # to the local plex, in O(nfacets) time, and we are returning, for all
    # shared facets, information about whether they will require a round of
    # communications when we try and provide a globally consistent orientation.
    return result


@cython.boundscheck(False)
@cython.wraparound(False)
cdef inline void exchange_edge_orientation_data(PetscInt nranks, PetscInt *ranks, PetscInt *offsets,
                                                np.ndarray ours,
                                                np.ndarray theirs,
                                                MPI.Comm comm):
    """Exchange edge orientation data between neighbouring MPI nodes.

    Parameters
    ----------
    nranks : int
        Number of neighbouring MPI nodes.
    ranks : ``PetscInt *``
        MPI ranks of neighbours.
    offsets : ``PetscInt *``
        Offset for each neighbour in the data buffer.
    ours : numpy.ndarray
        Local data, to be sent to neigbours.
    theirs : numpy.ndarray
        Remote data, to be received from neighbours (return value).
    comm : mpi4py.MPI.Comm
        MPI Communicator.
    """
    cdef PetscInt ri

    # Initiate receiving
    recv_reqs = []
    for ri in range(nranks):
        recv_reqs.append(comm.Irecv(theirs[offsets[ri] : offsets[ri+1]], ranks[ri]))

    # Initiate sending
    send_reqs = []
    for ri in range(nranks):
        send_reqs.append(comm.Isend(ours[offsets[ri] : offsets[ri+1]], ranks[ri]))

    # Wait for completion
    for req in recv_reqs:
        req.Wait()
    for req in send_reqs:
        req.Wait()


@cython.boundscheck(False)
@cython.wraparound(False)
def quadrilateral_facet_orientations(PETSc.DM plex, PETSc.Section vertex_numbering,
                                     np.ndarray cell_ranks):
    """Return globally synchronised facet orientations (edge directions)
    incident to locally owned quadrilateral cells.

    Parameters
    ----------
    plex : petsc4py.PETSc.DMPlex
        The DMPlex object encapsulating the mesh topology.
    vertex_numbering : petsc4py.PETSc.Section
        Section describing the universal vertex numbering.
    cell_ranks : numpy.ndarray
        MPI rank of the owner of each (visible) non-owned cell,
        or -1 for (locally) owned cell.
    """
    cdef:
        PetscInt nranks
        PetscInt *ranks = NULL
        PetscInt *offsets = NULL
        PetscInt *facets = NULL
        PetscInt *facet2index = NULL

        MPI.Comm comm = plex.comm.tompi4py()
        PetscInt nfacets, nfacets_shared, fStart, fEnd

        np.ndarray affects
        np.ndarray ours, theirs
        PetscInt conflict, value, f, i, j

        PetscInt ci, size
        PetscInt cells[2]

        np.ndarray[np.int8_t, ndim=1, mode="c"] result

    # Get communication lists
    get_communication_lists(plex, vertex_numbering, cell_ranks,
                            &nranks, &ranks, &offsets, &facets, &facet2index)
    nfacets_shared = offsets[nranks]

    # Discover edge direction dependencies in the mesh locally
    get_height_stratum(plex.dm, 1, &fStart, &fEnd)
    nfacets = fEnd - fStart

    result = np.full(nfacets, -1, dtype=np.int8)
    affects = locally_orient_quadrilateral_plex(plex,
                                                vertex_numbering,
                                                <PetscInt *>cell_ranks.data,
                                                facet2index,
                                                nfacets_shared,
                                                <np.int8_t *>result.data)
    CHKERR(PetscFree(facet2index))

    # Initialise shared edge directions and assign weights
    #
    # "cabs" of the values in 'ours' and 'theirs' is voting strength, and
    # the sign tells the edge direction. Positive sign implies that the edge
    # points from the vertex with the smaller global number to the vertex with
    # the greater global number, negative implies otherwise.
    ours = comm.size * np.arange(nfacets_shared, dtype=IntType) + comm.rank

    # We update these values based on the local connections
    # before we do any communication.
    for i in range(nfacets_shared):
        if affects[i] != nfacets_shared:
            j = cabs(affects[i])
            if cabs(ours[i]) < cabs(ours[j]):
                if affects[i] >= 0:
                    ours[i] = ours[j]
                else:
                    ours[i] = cneg(ours[j])

    # 'ours' is full of the local view of what the orientations are,
    # and 'theirs' will be filled by the remote orientation view.
    theirs = np.empty_like(ours)

    # Synchronise shared edge directions in parallel
    conflict = int(comm.size > 1)
    while conflict != 0:
        # Populate 'theirs' by communication from the 'ours' of others.
        exchange_edge_orientation_data(nranks, ranks, offsets, ours, theirs, comm)

        conflict = 0
        for i in range(nfacets_shared):
            if ours[i] != theirs[i] and cabs(ours[i]) == cabs(theirs[i]):
                # Moebius strip found
                raise RuntimeError("Moebius strip found in the mesh.")

            # If the remote value is stronger, ...
            if cabs(ours[i]) < cabs(theirs[i]):
                # ... we adopt it, ...
                ours[i] = theirs[i]

                # ... and propagate, if the other end is shared as well.
                if affects[i] != nfacets_shared:
                    j = cabs(affects[i])  # connected facet at the other end

                    # If the ribbon is twisted locally,
                    # we propagate the orientation accordingly.
                    if affects[i] >= 0:
                        value = ours[i]
                    else:
                        value = cneg(ours[i])

                    # If the other end does not have the same orientation as the
                    # orientation which propagates there, then the twist might
                    # need to travel further in that direction, therefore we
                    # require another round of orientation exchange.
                    if (ours[j] >= 0) ^ (value >= 0):
                        conflict = 1

                    # Please note that at this point cabs(value) is
                    # always greater than cabs(ours[j]).
                    ours[j] = value

        # If there was a conflict anywhere, do another round
        # of communication everywhere.
        conflict = comm.allreduce(conflict)

    CHKERR(PetscFree(ranks))
    CHKERR(PetscFree(offsets))

    # Reorient the strings of all the shared facets, so that
    # they will match the globally agreed orientations.
    for i in range(nfacets_shared):
        result[facets[i] - fStart] = -1

    for i in range(nfacets_shared):
        f = facets[i]
        if result[f - fStart] == -1:
            if get_global_edge_orientation(plex, vertex_numbering, f) ^ (ours[i] >= 0):
                orientation = 0
            else:
                orientation = 1

            plex_get_restricted_support(plex, <PetscInt *>cell_ranks.data, f,
                                        &size, cells)

            result[f - fStart] = orientation
            for ci in range(size):
                traverse_cell_string(plex, f, cells[ci],
                                     <PetscInt *>cell_ranks.data,
                                     <np.int8_t *>result.data)

    CHKERR(PetscFree(facets))
    return result


@cython.boundscheck(False)
@cython.wraparound(False)
def orientations_facet2cell(
    mesh,
    const PetscInt[::1] cell_ranks,
    const np.int8_t[::1] facet_orientations,
):
    """Convert local quadrilateral facet orientations into
    global quadrilateral cell orientations.

    Parameters
    ----------
    mesh : firedrake.mesh.topology.MeshTopology
        The mesh topology.
    cell_ranks : numpy.ndarray
        The MPI rank of the owner of each locally visible cell.
    facet_orientations : numpy.ndarray
        Facet orientations (edge directions) relative
        to the local DMPlex ordering.
    """
    cdef:
        PETSc.DM plex,

        PetscInt c, cStart, cEnd, ncells, cell
        PetscInt fStart, fEnd
        const PetscInt *cone = NULL
        const PetscInt *cone_orient = NULL
        np.int8_t dst_orient[4]
        int i, off
        PetscInt facet, v, g_vertex
        PETSc.Section cell_numbering, vertex_numbering
        PetscInt[::1] cell_orientations

    plex = mesh.topology_dm
    cell_numbering = mesh._dm_to_entity_numbering_sec("cell")
    vertex_numbering = mesh._global_old_to_new_vertex_numbering

    get_height_stratum(plex.dm, 0, &cStart, &cEnd)
    get_height_stratum(plex.dm, 1, &fStart, &fEnd)
    ncells = cEnd - cStart

    cell_orientations = np.zeros(ncells, dtype=IntType)

    for c in range(cStart, cEnd):
        if cell_ranks[c - cStart] < 0:
            CHKERR(PetscSectionGetOffset(cell_numbering.sec, c, &cell))

            CHKERR(DMPlexGetCone(plex.dm, c, &cone))
            CHKERR(DMPlexGetConeOrientation(plex.dm, c, &cone_orient))

            # Cone orientations describe which edges to flip (relative to
            # plex edge directions) to get circularly directed edges.
            #
            #   o--<--o
            #   |     |
            #   v     ^
            #   |     |
            #   o-->--o
            #
            # "facet_orientations" describe which edge to flip (relative
            # to plex edge directions) to get edge directions like below
            # for each quadrilateral:
            #
            #   o-->--o
            #   |     |
            #   ^     ^
            #   |     |
            #   X-->--o
            #
            # Their XOR describes the desired edge directions relative to
            # the traversal direction of the cone. This is always a
            # circular permutation of:
            #
            #   straight -- straight -- reverse -- reverse
            #
            for i in range(4):
                dst_orient[i] = (cone_orient[i] < 0) ^ facet_orientations[cone[i] - fStart]

            # We select vertex X (figure above) as starting vertex.
            # We only calculate starting vertices for the locally owned
            # cells, and later exchange these values on the halo cells.
            if dst_orient[2] and dst_orient[3]:
                off = 0
            elif dst_orient[3] and dst_orient[0]:
                off = 1
            elif dst_orient[0] and dst_orient[1]:
                off = 2
            elif dst_orient[1] and dst_orient[2]:
                off = 3
            else:
                raise RuntimeError("Please get the facet orientation right first!")

            # Cell orientation values are defined to be
            # the global number of the starting vertex.
            facet = cone[off]

            CHKERR(DMPlexGetCone(plex.dm, facet, &cone))
            if cone_orient[off] >= 0:
                v = cone[0]
            else:
                v = cone[1]
            CHKERR(PetscSectionGetOffset(vertex_numbering.sec, v, &g_vertex))
            cell_orientations[cell] = cabs(g_vertex)

    return np.asarray(cell_orientations)


@cython.boundscheck(False)
@cython.wraparound(False)
def exchange_cell_orientations(mesh, PETSc.Section section, np.ndarray orientations):
    """Exchange cell orientations over the halo.

    Parameters
    ----------
    mesh : firedrake.mesh.topology.MeshTopology
        The mesh topology.
    section : petsc4py.PETSc.Section
        Section describing the cell numbering.
    orientations : numpy.ndarray
        Cell orientations to exchange,
        values in the halo will be overwritten.
    """
    cdef:
        PETSc.DM plex
        PETSc.SF sf
        PetscInt nroots, nleaves
        const PetscInt *ilocal = NULL
        const PetscSFNode *iremote = NULL
        MPI.Datatype dtype
        PETSc.Section new_section
        PetscInt *new_values = NULL
        PetscInt i, c, cStart, cEnd, l, r

    plex = mesh.topology_dm

    try:
        try:
            dtype = MPI.__TypeDict__[np.dtype(IntType).char]
        except AttributeError:
            dtype = MPI._typedict[np.dtype(IntType).char]
    except KeyError:
        raise ValueError("Don't know how to create datatype for %r", PETSc.IntType)
    # Halo exchange of cell orientations, i.e. receive orientations
    # from the owners in the halo region.
    if plex.comm.size > 1 and plex.isDistributed():
        sf = plex.getPointSF()
        CHKERR(PetscSFGetGraph(sf.sf, &nroots, &nleaves, &ilocal, &iremote))

        new_section = PETSc.Section().create(comm=plex.comm)
        CHKERR(DMPlexDistributeData(plex.dm, sf.sf, section.sec,
                                    dtype.ob_mpi, <void *>orientations.data,
                                    new_section.sec, <void **>&new_values))

        # Overwrite values in the halo region with remote values
        get_height_stratum(plex.dm, 0, &cStart, &cEnd)
        for i in range(nleaves):
            c = ilocal[i] if ilocal else i
            if cStart <= c < cEnd:
                CHKERR(PetscSectionGetOffset(section.sec, c, &l))
                CHKERR(PetscSectionGetOffset(new_section.sec, c, &r))

                orientations[l] = new_values[r]

    if new_values != NULL:
        CHKERR(PetscFree(new_values))


cdef int DMPlexGetAdjacency_Facet_Support(PETSc.PetscDM dm,
                                          PetscInt p,
                                          PetscInt *adjSize,
                                          PetscInt adj[],
                                          void *ctx) noexcept nogil:
    """Compute facet adjacency for halo growth.

    Parameters
    ----------
    dm : ``PetscDM``
        The DMPlex object.
    p : int
        The mesh point to compute the adjacency of.
    adjSize : ``PetscInt *``
        Output parameter, the size of the computed adjacency.
    adj : ``PetscInt *``
        Output parameter, the adjacent mesh points.
    ctx : ``void *``
        User context.

    Notes
    -----
    The halo we need for owner-computes is everything in the stencil
    of the owned mesh points.  For cells, we already have everything,
    for facets, if we own the facet, we need the mesh points in
    closure(support(facet)).  This function returns non-zero adjacency
    only for facets, which then means that everything else falls
    through right.
    """
    cdef:
        const PetscInt *support = NULL
        PetscInt numAdj = 0
        PetscInt maxAdjSize = adjSize[0]
        PetscInt supportSize
        PetscInt s
        PetscInt fStart, fEnd
        PetscInt point, closureSize, ci, q
        PetscInt *closure = NULL
        DMLabel label = <DMLabel>ctx
        PetscBool flg = PETSC_TRUE

    CHKERR(DMPlexGetHeightStratum(dm, 1, &fStart, &fEnd))
    if not (fStart <= p < fEnd):
        # Not a facet, no adjacent points
        adjSize[0] = 0
        return 0
    if label != NULL:
        # If a label is provided to filter out points, use it.
        # Requires that the label has already had an index created.
        # The label should mark those points that are not owned.
        # If the point is owned, then we would like to grow the halo.
        # So we need the remote process to donate those points.
        # Hence, if we own the point, we return an empty adjacency (we
        # don't want to donate those points to the remote process),
        # and vice versa.
        CHKERR(DMLabelHasPoint(label, p, &flg))
        if not flg:
            # This point is owned, no adjacency.
            adjSize[0] = 0
            return 0
    # OK, it's a remote point, let's gather the adjacency
    CHKERR(DMPlexGetSupportSize(dm, p, &supportSize))
    CHKERR(DMPlexGetSupport(dm, p, &support))
    for s in range(supportSize):
        point = support[s]
        CHKERR(DMPlexGetTransitiveClosure(dm, point, PETSC_TRUE, &closureSize, &closure))
        for ci in range(closureSize):
            # This is just ensuring that the adjacency is unique.
            for q in range(numAdj):
                if closure[2*ci] == adj[q]:
                    break
            else:
                adj[numAdj] = closure[2*ci]
                numAdj += 1
            # Too many adjacent points for the provided output array.
            if numAdj > maxAdjSize:
                CHKERR(PETSC_ERR_LIB)
    CHKERR(DMPlexRestoreTransitiveClosure(dm, point, PETSC_TRUE, &closureSize, &closure))
    adjSize[0] = numAdj
    return 0


cdef int DMPlexGetAdjacency_Closure_Star_Ridge(
    PETSc.PetscDM dm,
    PetscInt p,
    PetscInt *adjSize,
    PetscInt adj[],
    void *ctx
) noexcept nogil:
    """Compute adjacency for the closure(star(ridge)) halo.

    Parameters
    ----------
    dm : ``PetscDM``
        The DMPlex object.
    p : int
        The mesh point to compute the adjacency of.
    adjSize : ``PetscInt *``
        Output parameter, the size of the computed adjacency.
    adj : ``PetscInt *``
        Output parameter, the adjacent mesh points.
    ctx : ``void *``
        User context.

    Notes
    -----
    The halo we need for owner-computes is everything in the stencil
    of the owned mesh points.  For cells, we already have everything,
    for edges, if we own the edge, we need the mesh points in
    closure(star(edge)).  This function returns non-zero adjacency
    only for edges, which then means that everything else falls
    through right.
    """
    cdef:
        PetscInt *star = NULL
        PetscInt numAdj = 0
        PetscInt maxAdjSize = adjSize[0]
        PetscInt starSize
        PetscInt s
        PetscInt pStart, pEnd
        PetscInt point, closureSize, ci, q
        PetscInt *closure = NULL
        DMLabel label = <DMLabel>ctx
        PetscBool flg = PETSC_TRUE

    # This function is general, and should also be able to replace
    # `DMPlexGetAdjacency_Facet_Support()` just by replacing
    # 2 with 1 in the line below.
    CHKERR(DMPlexGetHeightStratum(dm, 2, &pStart, &pEnd))
    if not (pStart <= p < pEnd):
        # Not a point of interest, no adjacent points
        adjSize[0] = 0
        return 0
    if label != NULL:
        # If a label is provided to filter out points, use it.
        # Requires that the label has already had an index created.
        # The label should mark those points that are not owned.
        # If the point is owned, then we would like to grow the halo.
        # So we need the remote process to donate those points.
        # Hence, if we own the point, we return an empty adjacency (we
        # don't want to donate those points to the remote process),
        # and vice versa.
        CHKERR(DMLabelHasPoint(label, p, &flg))
        if not flg:
            # This point is owned, no adjacency.
            adjSize[0] = 0
            return 0
    # A remote point, gather the adjacency
    CHKERR(DMPlexGetTransitiveClosure(dm, p, PETSC_FALSE, &starSize, &star))
    for s in range(starSize):
        point = star[2*s]
        CHKERR(DMPlexGetTransitiveClosure(dm, point, PETSC_TRUE, &closureSize, &closure))
        for ci in range(closureSize):
            # This is just ensuring that the adjacency is unique.
            for q in range(numAdj):
                if closure[2*ci] == adj[q]:
                    break
            else:
                adj[numAdj] = closure[2*ci]
                numAdj += 1
            # Too many adjacent points for the provided output array.
            if numAdj > maxAdjSize:
                CHKERR(PETSC_ERR_LIB)
    CHKERR(DMPlexRestoreTransitiveClosure(dm, point, PETSC_TRUE, &closureSize, &closure))
    CHKERR(DMPlexRestoreTransitiveClosure(dm, p, PETSC_FALSE, &starSize, &star))
    adjSize[0] = numAdj
    return 0


def set_adjacency_callback(
    PETSc.DM dm not None,
    overlap_type,
):
    """Set the callback for DMPlexGetAdjacency.

    Parameters
    ----------
    dm : petsc4py.PETSc.DM
        The DMPlex object.
    overlap_type : firedrake.cython.dmcommon.DistributedMeshOverlapType
        `DistributedMeshOverlapType.FACET` or `DistributedMeshOverlapType.RIDGE`.

    Notes
    -----
    This is used during DMPlexDistributeOverlap to determine where to
    grow the halos.
    """
    cdef:
        PetscInt pStart, pEnd, p
        DMLabel label = NULL
        PETSc.SF sf
        PetscInt nleaves
        const PetscInt *ilocal

    if False:
        # In theory we can grow halos asymmetrically, but in practice
        # the implementation of parallel quad orientation relies on
        # the halo being symmetric.

        # Mark remote points from point overlap SF
        sf = dm.getPointSF()
        CHKERR(PetscSFGetGraph(sf.sf, NULL, &nleaves, &ilocal, NULL))
        dm.createLabel("ghost_region")
        CHKERR(DMGetLabel(dm.dm, "ghost_region", &label))
        get_chart(dm.dm, &pStart, &pEnd)
        for p in range(nleaves):
            CHKERR(DMLabelSetValue(label, ilocal[p] if ilocal else p, 1))
        CHKERR(DMLabelCreateIndex(label, pStart, pEnd))
    if overlap_type == DistributedMeshOverlapType.FACET:
        CHKERR(DMPlexSetAdjacencyUser(dm.dm, DMPlexGetAdjacency_Facet_Support, NULL))
    elif overlap_type == DistributedMeshOverlapType.RIDGE:
        CHKERR(DMPlexSetAdjacencyUser(dm.dm, DMPlexGetAdjacency_Closure_Star_Ridge, NULL))
    else:
        raise NotImplementedError(f"Unknown overlap type: {overlap_type}")


def clear_adjacency_callback(PETSc.DM dm not None):
    """Clear the callback for DMPlexGetAdjacency.

    Parameters
    ----------
    dm : petsc4py.PETSc.DM
        The DMPlex object.
    """
    cdef:
        DMLabel label = NULL

    if False:
        CHKERR(DMGetLabel(dm.dm, "ghost_region", &label))
        CHKERR(DMLabelDestroyIndex(label))
        dm.removeLabel("ghost_region")
        CHKERR(DMLabelDestroy(&label))
    CHKERR(DMPlexSetAdjacencyUser(dm.dm, NULL, NULL))


@cython.boundscheck(False)
@cython.wraparound(False)
def compute_point_cone_global_sizes(PETSc.DM dm):
    """Compute the total number of DMPlex points and the global sum of cone sizes for dm.

    Parameters
    ----------
    dm : petsc4py.PETSc.DM
        The dm.

    Returns
    -------
    numpy.ndarray
        An array of the global number of points and global sum of cone sizes.
    """
    cdef:
        PETSc.SF sf
        PetscInt nleaves
        const PetscInt *ilocal = NULL
        PetscInt i, p, pStart, pEnd, coneSize
        np.ndarray arraySizes
        np.ndarray out

    sf = dm.getPointSF()
    CHKERR(PetscSFGetGraph(sf.sf, NULL, &nleaves, &ilocal, NULL))
    if nleaves < 0:
        # comm.size == 1
        nleaves = 0
    CHKERR(DMPlexGetChart(dm.dm, &pStart, &pEnd))
    arraySizes = np.zeros((2, ), dtype=IntType)
    arraySizes[0] = (pEnd - pStart) - nleaves
    for p in range(pStart, pEnd):
        CHKERR(DMPlexGetConeSize(dm.dm, p, &coneSize))
        arraySizes[1] += coneSize
    for i in range(nleaves):
        CHKERR(DMPlexGetConeSize(dm.dm, ilocal[i] if ilocal else i, &coneSize))
        arraySizes[1] -= coneSize
    out = np.zeros((2, ), dtype=IntType)
    dm.comm.tompi4py().Allreduce(arraySizes, out, op=MPI.SUM)
    return out


@cython.boundscheck(False)
@cython.wraparound(False)
def mark_points_with_function_array(PETSc.DM plex,
                                    PETSc.Section section,
                                    PetscInt height,
                                    np.ndarray array,
                                    PETSc.DMLabel dmlabel,
                                    PetscInt label_value):

    """Mark points in a DMLabel using an indicator function array.

    Parameters
    ----------
    plex : petsc4py.PETSc.DMPlex
        DMPlex representing the mesh topology.
    section : petsc4py.PETSc.Section
        Section describing the function space DoF layout and order.
    height : int
        Height of marked points (0 for cells, 1 for facets).
    array : numpy.ndarray
        Array representing the indicator function whose layout is
        defined by plex, section, and height.
    dmlabel : petsc4py.PETSc.DMLabel
        DMLabel that records marked entities.
    label_value : int
        Value used in dmlabel.
    """
    cdef:
        PetscInt pStart, pEnd, p, offset

    get_height_stratum(plex.dm, height, &pStart, &pEnd)
    for p in range(pStart, pEnd):
        CHKERR(PetscSectionGetOffset(section.sec, p, &offset))
        if array[offset] == 1:
            CHKERR(DMLabelSetValue(<DMLabel>dmlabel.dmlabel, p, label_value))


def create_halo_exchange_sf(PETSc.DM dm):
    """Create the halo exchange sf.

    Parameters
    ----------
    dm : petsc4py.PETSc.DM
        The section dm.

    Returns
    -------
    petsc4py.PETSc.SF
        The halo exchange sf.

    Notes
    -----
    The output sf is to update all ghost DoFs including constrained ones if any.
    """
    cdef:
        PETSc.SF halo_exchange_sf
        PetscInt *dof_ilocal = NULL
        PetscSFNode *dof_iremote = NULL
        PETSc.SF point_sf
        PetscInt nroots, nleaves
        const PetscInt *ilocal = NULL
        const PetscSFNode *iremote = NULL
        PETSc.Section local_sec
        PetscInt pStart, pEnd, p, dof, off, m, n, i, j
        np.ndarray local_offsets
        np.ndarray remote_offsets

    point_sf = dm.getPointSF()
    local_sec = dm.getLocalSection()
    CHKERR(PetscSFGetGraph(point_sf.sf, &nroots, &nleaves, &ilocal, &iremote))
    pStart, pEnd = local_sec.getChart()
    assert pEnd - pStart == nroots, f"pEnd - pStart ({pEnd - pStart}) != nroots ({nroots})"
    assert pStart == 0
    m = 0
    local_offsets = np.empty(pEnd - pStart, dtype=IntType)
    remote_offsets = np.full(pEnd - pStart, -1, dtype=IntType)
    for p in range(pStart, pEnd):
        CHKERR(PetscSectionGetDof(local_sec.sec, p, &dof))
        CHKERR(PetscSectionGetOffset(local_sec.sec, p, &off))
        local_offsets[p] = off
        m += dof
    unit = MPI._typedict[np.dtype(IntType).char]
    point_sf.bcastBegin(unit, local_offsets, remote_offsets, MPI.REPLACE)
    point_sf.bcastEnd(unit, local_offsets, remote_offsets, MPI.REPLACE)
    n = 0
    # ilocal == NULL if local leaf points are [0, 1, 2, ...).
    for i in range(nleaves):
        p = ilocal[i] if ilocal else i
        CHKERR(PetscSectionGetDof(local_sec.sec, p, &dof))
        n += dof
    CHKERR(PetscMalloc1(n, &dof_ilocal))
    CHKERR(PetscMalloc1(n, &dof_iremote))
    n = 0
    for i in range(nleaves):
        # ilocal == NULL if local leaf points are [0, 1, 2, ...).
        p = ilocal[i] if ilocal else i
        assert remote_offsets[p] >= 0
        CHKERR(PetscSectionGetDof(local_sec.sec, p, &dof))
        CHKERR(PetscSectionGetOffset(local_sec.sec, p, &off))
        for j in range(dof):
            dof_ilocal[n] = off + j
            dof_iremote[n].rank = iremote[i].rank
            dof_iremote[n].index = remote_offsets[p] + j
            n += 1
    halo_exchange_sf = PETSc.SF().create(comm=point_sf.comm)
    CHKERR(PetscSFSetGraph(halo_exchange_sf.sf, m, n, dof_ilocal, PETSC_OWN_POINTER, dof_iremote, PETSC_OWN_POINTER))
    return halo_exchange_sf


# -- submesh --


@contextmanager
@cython.boundscheck(False)
@cython.wraparound(False)
def orient_cohesive_surfaces(PETSc.DM dm, str label_name, surfaces: Sequence[Sequence[int]],
                             names: Sequence[str], PetscBool unsplit_junctions) -> Iterator[None]:
    """Orient the surfaces and complete their cohesive labels for the transform.

    Parameters
    ----------
    dm : PETSc.DM
        The parent DMPlex.
    label_name : str
        The name of the parent label that marks the surface facets.
    surfaces : collections.abc.Sequence
        For each surface, the values in ``label_name`` that mark its facets.
    names : collections.abc.Sequence of str
        Names for the cohesive labels, which the caller must remove.
    unsplit_junctions : bool
        Whether every surface leaves its junctions unsplit. A junction is a
        ridge where more than two facets of the surfaces meet. Otherwise, a
        junction is split by each surface that passes through it.

    Yields
    -------
    None
        The DMPlex has oriented surfaces and completed cohesive labels while
        the context is active. Restore its cones on exit.
    """
    cdef:
        PETSc.DMLabel source_label
        PETSc.DMLabel cohesive_label
        PETSc.DMLabel junction_label
        PETSc.IS facets, closure_points
        PETSc.PetscSection cone_section = NULL
        DMLabel cohesive = NULL
        DMLabel junction = NULL
        PetscInt nfacets, nselected, i, k, facet, depth, closure_index, ridge_index
        PetscInt closure_size, chart_start, chart_end, dim, nridges
        const PetscInt *ridges = NULL
        const PetscInt *facet_indices = NULL
        const PetscInt *closure_indices = NULL
        PetscInt *closure = NULL
        PetscInt cone_size
        PetscInt *cones = NULL
        PetscInt *orientations = NULL
        PetscInt[:, ::1] saved_cones
        PetscInt[:, ::1] ridge_counts
        PetscInt[::1] ghost, junctions
        object subdomain

    source_label = dm.getLabel(label_name)
    with temp_internal_comm(dm.comm.tompi4py()) as comm:
        has_label = comm.allreduce(source_label.dmlabel != NULL, op=MPI.LAND)
    if not has_label:
        raise ValueError(f"Mesh has no label named {label_name!r}")

    dim = dm.getDimension()
    chart_start, chart_end = dm.getChart()
    point_sf = dm.getPointSF()
    _, leaves, _ = point_sf.getGraph()
    ghost = np.zeros(chart_end - chart_start, dtype=IntType)
    np.asarray(ghost)[leaves - chart_start] = 1
    # Each rank counts the surface facets that it owns around each ridge.
    ridge_counts = np.zeros((chart_end - chart_start, len(surfaces)), dtype=IntType)

    nselected = 0
    for k, subdomain_ids in enumerate(surfaces):
        dm.createLabel(names[k])
        cohesive_label = dm.getLabel(names[k])
        cohesive = <DMLabel>cohesive_label.dmlabel
        for subdomain in subdomain_ids:
            facets = source_label.getStratumIS(subdomain)
            nfacets = 0
            if facets.iset != NULL:
                CHKERR(ISGetSize(facets.iset, &nfacets))
                CHKERR(ISGetIndices(facets.iset, &facet_indices))
            for i in range(nfacets):
                facet = facet_indices[i]
                CHKERR(DMPlexGetPointDepth(dm.dm, facet, &depth))
                if depth != dim - 1:
                    continue
                nselected += 1
                CHKERR(DMLabelSetValue(cohesive, facet, depth))
                if ghost[facet - chart_start]:
                    continue
                # The DMPlex is interpolated, so the cone of a facet holds its ridges.
                CHKERR(DMPlexGetConeSize(dm.dm, facet, &nridges))
                CHKERR(DMPlexGetCone(dm.dm, facet, &ridges))
                for ridge_index in range(nridges):
                    ridge_counts[ridges[ridge_index] - chart_start, k] += 1
            if facets.iset != NULL:
                CHKERR(ISRestoreIndices(facets.iset, &facet_indices))
        # Add the closure of the surface, also on the ranks that see a point
        # of the closure but none of its facets. Then move each point to the
        # stratum of its depth, as DMPlexLabelCohesiveComplete expects.
        dm.labelComplete(cohesive_label)
        closure_points = cohesive_label.getStratumIS(dim - 1)
        if closure_points.iset == NULL:
            continue
        CHKERR(ISGetSize(closure_points.iset, &closure_size))
        CHKERR(ISGetIndices(closure_points.iset, &closure_indices))
        for i in range(closure_size):
            CHKERR(DMPlexGetPointDepth(dm.dm, closure_indices[i], &depth))
            if depth != dim - 1:
                CHKERR(DMLabelClearValue(cohesive, closure_indices[i], dim - 1))
                CHKERR(DMLabelSetValue(cohesive, closure_indices[i], depth))
        CHKERR(ISRestoreIndices(closure_points.iset, &closure_indices))

    # Sum the counts on the owner of each ridge, and send the sums back.
    # One unit holds the counts of all surfaces at a point.
    unit = MPI._typedict[np.dtype(IntType).char].Create_contiguous(len(surfaces))
    unit.Commit()
    local_counts = np.asarray(ridge_counts)
    owner_counts = local_counts.copy()
    try:
        point_sf.reduceBegin(unit, local_counts, owner_counts, MPI.SUM)
        point_sf.reduceEnd(unit, local_counts, owner_counts, MPI.SUM)
        local_counts[:] = owner_counts
        point_sf.bcastBegin(unit, owner_counts, local_counts, MPI.REPLACE)
        point_sf.bcastEnd(unit, owner_counts, local_counts, MPI.REPLACE)
    finally:
        unit.Free()

    with temp_internal_comm(dm.comm.tompi4py()) as comm:
        if comm.allreduce(nselected, op=MPI.SUM) == 0:
            raise ValueError(f"Label {label_name!r} has no facets for the requested subdomain IDs")
        if comm.allreduce(bool(np.any(np.asarray(ridge_counts) > 2)), op=MPI.LOR):
            raise ValueError("A surface has a junction, where more than two of its facets meet. "
                             "Mark each branch with its own subdomain_id, and set junctions.")

    junctions = (np.flatnonzero(np.sum(ridge_counts, axis=1) > 2) + chart_start).astype(IntType)
    # Save the cone entries and orientations because DMPlexOrientLabel changes
    # them in place. Restore them to keep the cached parent data valid.
    CHKERR(DMPlexGetConeSection(dm.dm, &cone_section))
    CHKERR(PetscSectionGetStorageSize(cone_section, &cone_size))
    CHKERR(DMPlexGetCones(dm.dm, &cones))
    CHKERR(DMPlexGetConeOrientations(dm.dm, &orientations))
    saved_cones = np.empty((2, cone_size), dtype=IntType)
    if cone_size:
        memcpy(&saved_cones[0, 0], cones, cone_size * sizeof(PetscInt))
        memcpy(&saved_cones[1, 0], orientations, cone_size * sizeof(PetscInt))
    try:
        for name in names:
            cohesive_label = dm.getLabel(name)
            cohesive = <DMLabel>cohesive_label.dmlabel
            # Orient the facets consistently so that the surface has a positive side.
            CHKERR(DMPlexOrientLabel(dm.dm, cohesive))
            # Build a label for each surface because PETSc removes junction
            # points that are outside that surface. Use NULL for an empty label.
            junction = NULL
            if unsplit_junctions and junctions.shape[0] > 0:
                junction_label = PETSc.DMLabel().create("junctions", comm=PETSc.COMM_SELF)
                junction = <DMLabel>junction_label.dmlabel
                for i in range(junctions.shape[0]):
                    CHKERR(DMPlexGetTransitiveClosure(dm.dm, junctions[i], PETSC_TRUE, &closure_size, &closure))
                    for closure_index in range(closure_size):
                        CHKERR(DMLabelSetValue(junction, closure[2 * closure_index], 1))
                    CHKERR(DMPlexRestoreTransitiveClosure(dm.dm, junctions[i], PETSC_TRUE, &closure_size, &closure))
            with petsctools.inserted_options(
                parameters={"dm_plex_cohesive_allow_split_boundary": True},
                options_prefix=dm.getOptionsPrefix() or "",
            ):
                CHKERR(DMPlexLabelCohesiveComplete(dm.dm, cohesive, junction, 1, PETSC_FALSE, NULL))
        yield
    finally:
        if cone_size:
            memcpy(cones, &saved_cones[0, 0], cone_size * sizeof(PetscInt))
            memcpy(orientations, &saved_cones[1, 0], cone_size * sizeof(PetscInt))


@cython.boundscheck(False)
@cython.wraparound(False)
def submesh_create(PETSc.DM dm,
                   subdim,
                   label_name,
                   subdomain_id,
                   PetscBool ignore_label_halo,
                   comm=None):
    """Create submesh.

    Parameters
    ----------
    dm : petsc4py.PETSc.DM
        DMPlex representing the mesh topology.
    subdim : int | None
        Topological dimension of the submesh, or None to be inferred from other kwargs.
        See :func:`~firedrake.mesh.submesh.Submesh`.
    label_name : str | None
        Name of the label, or `None` to select every cell.
    subdomain_id : int | collections.abc.Sequence[int] | None
        Values in the label, unused if ``label_name`` is `None`.
    ignore_label_halo : bool
        If labeled points in the halo are ignored.
    comm : mpi4py.MPI.Comm | petsc4py.PETSc.Comm | None
        An optional sub-communicator to define the submesh.
    """
    cdef:
        PETSc.IS points, subpoints
        PETSc.DMLabel label, temp_label
        char *temp_label_name = <char *>"firedrake_submesh_temp_label"
        PetscInt pStart, pEnd, p, i, stratum_size = 0, label_value = 1
        const PetscInt *stratum_indices = NULL

    # Parse default subdim, label_name, and subdomain_id
    dim = dm.getDimension()
    if subdomain_id == "on_boundary":
        if subdim is None:
            subdim = dim - 1
        elif subdim != dim - 1:
            raise ValueError('subdomain_id="on_boundary" requires subdim=dim-1')
        if label_name is None:
            label_name = "exterior_facets"
        elif label_name != "exterior_facets":
            raise ValueError('subdomain_id="on_boundary" requires label_name="exterior_facets"')
        subdomain_id = 1

    if subdim is None:
        subdim = dim
    if subdim not in {dim, dim - 1}:
        raise NotImplementedError("Submesh construction is only implemented for codimension 0 or 1. "
                                  f"Found submesh dim ({subdim}) and parent dim ({dim})")
    if subdomain_id is None:
        if label_name is not None:
            raise ValueError("subdomain_id=None requires label_name=None.")
        # Select all entities
        label_name = "depth"
        subdomain_id = subdim
    elif label_name is None:
        if subdim == dim:
            label_name = CELL_SETS_LABEL
        elif subdim == dim - 1:
            label_name = FACE_SETS_LABEL

    # Cast subdomain_id into an iterable
    if isinstance(subdomain_id, str) or not isinstance(subdomain_id, Sequence):
        subdomain_id = (subdomain_id,)
    # Take the union of the all the label values
    label = dm.getLabel(label_name)
    points = PETSc.IS()
    for sub in subdomain_id:
        if isinstance(sub, Integral):
            subpoints = label.getStratumIS(sub)
        elif sub == "on_boundary":
            subpoints = dm.getStratumIS("exterior_facets", 1)
        else:
            raise ValueError(f"Submesh construction got invalid subdomain_id {sub}.")
        if not subpoints:
            # The stratum is empty on this rank, and PETSc then returns a
            # NULL IS, which IS.union cannot take.
            continue
        if points:
            points = points.union(subpoints)
        else:
            points = subpoints
    # Create temp_label that contains no lower-dimensional points.
    dm.createLabel(temp_label_name)
    temp_label = dm.getLabel(temp_label_name)
    if points:
        CHKERR(ISGetSize(points.iset, &stratum_size))
    if stratum_size > 0:
        CHKERR(ISGetIndices(points.iset, &stratum_indices))
        CHKERR(DMPlexGetDepthStratum(dm.dm, subdim, &pStart, &pEnd))
        for i in range(stratum_size):
            p = stratum_indices[i]
            # Only include points on the submesh topological dimension,
            # culling all lower-dimensional points.
            if pStart <= p < pEnd:
                CHKERR(DMLabelSetValue(<DMLabel>temp_label.dmlabel, p, label_value))
        CHKERR(ISRestoreIndices(points.iset, &stratum_indices))
    # Make submesh using temp_label.
    subdm, ownership_transfer_sf = dm.filter(label=temp_label,
                                             value=label_value,
                                             ignoreHalo=ignore_label_halo,
                                             sanitizeSubMesh=PETSC_TRUE,
                                             comm=comm)

    # Destroy temp_label.
    dm.removeLabel(temp_label_name)
    subdm.removeLabel(temp_label_name)
    submesh_update_facet_labels(dm, subdm)
    submesh_correct_entity_classes(dm, subdm, ownership_transfer_sf)

    return subdm


@cython.boundscheck(False)
@cython.wraparound(False)
def submesh_correct_entity_classes(PETSc.DM dm,
                                   PETSc.DM subdm,
                                   PETSc.SF ownership_transfer_sf):
    """Correct pyop2 entity classes.

    Parameters
    ----------
    dm : petsc4py.PETSc.DM
        The original DM.
    subdm : petsc4py.PETSc.DM
        The subdm.
    ownership_transfer_sf : petsc4py.PETSc.SF
        The ownership transfer sf.
    """
    cdef:
        PetscInt pStart, pEnd, p, subpStart, subpEnd, subp, nsubpoints
        PetscInt nroots, nleaves, i
        const PetscInt *ilocal = NULL
        const PetscSFNode *iremote = NULL
        PETSc.IS subpoint_is
        PETSc.IS all_points
        const PetscInt *subpoint_indices = NULL
        np.ndarray ownership_loss
        np.ndarray ownership_gain
        DMLabel is_ghost
        PetscBool has

    if dm.comm.size == 1:
        return

    CHKERR(DMPlexGetChart(dm.dm, &pStart, &pEnd))
    CHKERR(DMPlexGetChart(subdm.dm, &subpStart, &subpEnd))
    assert pStart == 0
    assert subpStart == 0

    CHKERR(DMGetLabel(subdm.dm, b"firedrake_is_ghost", &is_ghost))
    CHKERR(DMLabelCreateIndex(is_ghost, subpStart, subpEnd))

    if subdm.comm.size == 1:
        # Undistributed case: relabel every point as core
        all_points = PETSc.IS().createStride(subpEnd - subpStart,
                                             first=subpStart, step=1,
                                             comm=PETSc.COMM_SELF)
        CHKERR(DMLabelClearStratum(is_ghost, 1))
        all_points.destroy()
    else:
        ownership_loss = np.zeros(pEnd - pStart, dtype=IntType)
        ownership_gain = np.zeros(pEnd - pStart, dtype=IntType)
        CHKERR(PetscSFGetGraph(ownership_transfer_sf.sf, &nroots, &nleaves, &ilocal, &iremote))
        assert nroots == pEnd - pStart
        for i in range(nleaves):
            p = ilocal[i] if ilocal else i
            ownership_loss[p] = 1
        unit = MPI._typedict[np.dtype(IntType).char]
        ownership_transfer_sf.reduceBegin(unit, ownership_loss, ownership_gain, MPI.REPLACE)
        ownership_transfer_sf.reduceEnd(unit, ownership_loss, ownership_gain, MPI.REPLACE)

        subpoint_is = subdm.getSubpointIS()
        CHKERR(ISGetSize(subpoint_is.iset, &nsubpoints))
        assert nsubpoints == subpEnd - subpStart
        CHKERR(ISGetIndices(subpoint_is.iset, &subpoint_indices))

        for subp in range(subpStart, subpEnd):
            p = subpoint_indices[subp]
            if ownership_loss[p] == 1:
                CHKERR(DMLabelHasPoint(is_ghost, subp, &has))
                assert not has
                CHKERR(DMLabelSetValue(is_ghost, subp, 1))
            if ownership_gain[p] == 1:
                CHKERR(DMLabelHasPoint(is_ghost, subp, &has))
                assert has
                CHKERR(DMLabelClearValue(is_ghost, subp, 1))

        CHKERR(ISRestoreIndices(subpoint_is.iset, &subpoint_indices))
    CHKERR(DMLabelDestroyIndex(is_ghost))


@cython.boundscheck(False)
@cython.wraparound(False)
def submesh_update_facet_labels(PETSc.DM dm, PETSc.DM subdm):
    """Update facet labels of subdm taking the new exterior facet points into account.

    Parameters
    ----------
    dm : petsc4py.PETSc.DM
        The parent dm.
    subdm : petsc4py.PETSc.DM
        The subdm.

    Notes
    -----
    This function marks the new exterior facets with current max label value + 1 in "Face Sets".
    """
    cdef:
        PetscInt dim, subdim, pStart, pEnd, f, subfStart, subfEnd, subf, sub_ext_facet_size, next_label_val, i
        PETSc.IS subpoint_is
        PETSc.IS sub_ext_facet_is
        const PetscInt *subpoint_indices = NULL
        const PetscInt *sub_ext_facet_indices = NULL
        char *int_facet_label_name = <char *>"interior_facets"
        char *ext_facet_label_name = <char *>"exterior_facets"
        char *face_sets_label_name = <char *>"Face Sets"
        DMLabel ext_facet_label
        PETSc.DMLabel _sub_int_facet_label, _sub_ext_facet_label
        PetscBool has_point

    dim = dm.getDimension()
    subdim = subdm.getDimension()
    if subdim != dim:
        # What labels the submesh should have by default is not trivial.
        # Think harder and do something useful here if necessary.
        return
    # Mark interior and exterior facets
    label_facets(subdm)
    _sub_int_facet_label = subdm.getLabel(int_facet_label_name)
    _sub_ext_facet_label = subdm.getLabel(ext_facet_label_name)
    # Mark new exterior facets with current max label value + 1 in "Face Sets"
    subpoint_is = subdm.getSubpointIS()
    CHKERR(ISGetIndices(subpoint_is.iset, &subpoint_indices))
    if subdim == dim:
        with dm.getLabelIdIS(FACE_SETS_LABEL) as label_value_indices:
            next_label_val = label_value_indices.max() + 1 if len(label_value_indices) > 0 else 0
        next_label_val = dm.comm.tompi4py().allreduce(next_label_val, op=MPI.MAX)
        subdm.createLabel(FACE_SETS_LABEL)
        sub_ext_facet_size = subdm.getStratumSize(ext_facet_label_name, 1)
        sub_ext_facet_is = subdm.getStratumIS(ext_facet_label_name, 1)
        if sub_ext_facet_is.iset:
            CHKERR(ISGetIndices(sub_ext_facet_is.iset, &sub_ext_facet_indices))
        CHKERR(DMGetLabel(dm.dm, ext_facet_label_name, &ext_facet_label))
        pStart, pEnd = dm.getChart()
        CHKERR(DMLabelCreateIndex(ext_facet_label, pStart, pEnd))
        subfStart, subfEnd = subdm.getHeightStratum(1)
        for i in range(sub_ext_facet_size):
            subf = sub_ext_facet_indices[i]
            if subf < subfStart or subf >= subfEnd:
                continue
            f = subpoint_indices[subf]
            CHKERR(DMLabelHasPoint(ext_facet_label, f, &has_point))
            if not has_point:
                # Found a new exterior facet
                CHKERR(DMSetLabelValue(subdm.dm, face_sets_label_name, subf, next_label_val))
        CHKERR(DMLabelDestroyIndex(ext_facet_label))
        if sub_ext_facet_is.iset:
            CHKERR(ISRestoreIndices(sub_ext_facet_is.iset, &sub_ext_facet_indices))
    else:
        raise NotImplementedError("Currently, only implemented for cell submesh")
    CHKERR(ISRestoreIndices(subpoint_is.iset, &subpoint_indices))
    subdm.removeLabel(int_facet_label_name)
    subdm.removeLabel(ext_facet_label_name)


@cython.boundscheck(False)
@cython.wraparound(False)
def cell_closures_oriented_submesh(
    PETSc.DM subdm,
    PETSc.DM dm,
    const PetscInt[::1] subpoints,
    const PetscInt[:, ::1] cell_closure,
    np.ndarray entity_per_subcell,
) -> np.ndarray:
    """Return the oriented cell closures inherited from the submesh parent.

    Parameters
    ----------
    subdm : petsc4py.PETSc.DM
        The sub DM.
    dm : petsc4py.PETSc.DM
        The parent DM.
    subpoints : numpy.ndarray
        The parent point of each sub DM point. A parent point can appear more
        than once, but only once in the closure of each subcell.
    cell_closure : numpy.ndarray
        The cell_closure of the parent mesh.
    entity_per_subcell : numpy.ndarray
        List of the number of entity points in each dimension on subcell.

    Returns
    -------
    numpy.ndarray
        Oriented cell closures for the submesh.
    """
    cdef:
        PetscInt *subpoint_indices_inv = NULL
        PetscInt dim, subdim
        PetscInt subpStart, subpEnd, subp, subcStart, subcEnd, subc
        PetscInt pStart, pEnd, p, cStart, cEnd, c
        PetscInt nclosure, cl, nsubclosure, subcl, nsupport
        PetscInt *subclosure = NULL
        const PetscInt *support
        PetscInt[:, ::1] subcell_closure

    dim = get_topological_dimension(dm)
    subdim = get_topological_dimension(subdm)
    if subdim != dim and subdim != dim - 1:
        raise NotImplementedError(f"subdim = {subdim} and dim = {dim}")
    get_chart(subdm.dm, &subpStart, &subpEnd)
    get_height_stratum(subdm.dm, 0, &subcStart, &subcEnd)
    get_chart(dm.dm, &pStart, &pEnd)
    get_height_stratum(dm.dm, 0, &cStart, &cEnd)

    CHKERR(PetscMalloc1(pEnd - pStart, &subpoint_indices_inv))
    for p in range(pStart, pEnd):
        subpoint_indices_inv[p - pStart] = -1

    subcell_closure = np.empty((subcEnd - subcStart, sum(entity_per_subcell)), dtype=IntType)
    nclosure = cell_closure.shape[1]
    nsubclosure = subcell_closure.shape[1]
    for subc in range(subcStart, subcEnd):
        c = subpoints[subc]
        if subdim == dim:
            pass
        elif subdim == dim - 1:
            CHKERR(DMPlexGetSupportSize(dm.dm, c, &nsupport))
            CHKERR(DMPlexGetSupport(dm.dm, c, &support))
            if nsupport <= 0:
                raise RuntimeError(f"Num. support = {nsupport} (<= 0) for parent facet {c}")
            # Assume single cell type mesh and pick arbitrary side.
            c = support[0]
        get_transitive_closure(subdm.dm, subc, PETSC_TRUE, &nsubclosure, &subclosure)
        for subcl in range(nsubclosure):
            subp = subclosure[2*subcl]
            p = subpoints[subp]
            subpoint_indices_inv[p - pStart] = subp  # set to non-negative subp.

        subcl = 0
        for cl in range(nclosure):
            p = cell_closure[c, cl]
            subp = subpoint_indices_inv[p]
            if subp >= 0:
                subcell_closure[subc, subcl] = subp
                subcl += 1
        if subcl != nsubclosure:
            raise RuntimeError(f"subcl {(subcl)} != nsubclosure {(nsubclosure)}")

        for subcl in range(nsubclosure):
            subp = subclosure[2*subcl]
            p = subpoints[subp]
            subpoint_indices_inv[p - pStart] = -1  # set back to -1.
        restore_transitive_closure(subdm.dm, subc, PETSC_TRUE, &nsubclosure, &subclosure)
    CHKERR(PetscFree(subpoint_indices_inv))
    return np.asarray(subcell_closure)


@cython.boundscheck(False)
@cython.wraparound(False)
def get_dm_cell_types(PETSc.DM dm):
    """Return all cell types in the mesh.

    Parameters
    ----------
    dm : petsc4py.PETSc.DM
        The parent dm.

    Returns
    -------
    tuple
        Tuple of all cell types in the mesh.
    """
    cdef:
        PetscInt cStart, cEnd, c
        np.ndarray found, found_all
        PetscDMPolytopeType celltype

    cStart, cEnd = dm.getHeightStratum(0)
    found = np.zeros((DM_NUM_POLYTOPES, ), dtype=IntType)
    found_all = np.zeros((DM_NUM_POLYTOPES, ), dtype=IntType)
    for c in range(cStart, cEnd):
        CHKERR(DMPlexGetCellType(dm.dm, c, &celltype))
        found[celltype] = 1
    dm.comm.tompi4py().Allreduce(found, found_all, op=MPI.MAX)
    return tuple(
        polytope_type_enum for polytope_type_enum, found in enumerate(found_all) if found
    )


def extrude_mesh(base_dm: PETSc.DM, nlayers, thickness, PetscBool periodic) -> tuple[PETSc.DM, np.ndarray]:
    cdef:
        PETSc.DM extruded_dm

        PetscBool tensor_c = PETSC_TRUE
        PetscBool symmetric_c = PETSC_FALSE
        PetscBool periodic_c = periodic
        PetscReal *normal_c = NULL
        PetscReal *thicknesses_c = NULL
        DMLabel active_label_c = NULL

    # Label the points in the base mesh with their dimension so we can determine
    # the different facet types in the extruded mesh.
    # Also label with the base entity
    base_dm.createLabel("base_dim")
    base_dim_label = base_dm.getLabel("base_dim")
    for dim in range(base_dm.getDimension()+1):
        for pt in range(*base_dm.getDepthStratum(dim)):
            base_dim_label.setValue(pt, dim)

    extruded_dm = PETSc.DMPlex().create(comm=base_dm.comm)
    PETSc.CHKERR(DMPlexExtrude(
        base_dm.dm,
        nlayers,
        thickness,
        tensor_c,
        symmetric_c,
        periodic_c,
        normal_c,
        thicknesses_c,
        active_label_c,
        &extruded_dm.dm,
    ))

    extruded_dm.getLabel("exterior_facets").setName("base_exterior_facets")
    extruded_dm.getLabel("interior_facets").setName("base_interior_facets")

    extr_to_base_pt, extr_to_off = get_extruded_base_point_map(base_dm, extruded_dm, nlayers, periodic)

    return extruded_dm, extr_to_base_pt, extr_to_off


def extruded_plex_strata_order(dimension):
    # found by marking points before extruding and backing out the order
    if dimension == 2:
        return (
            (1, 1),
            (0, 0),
            (1, 0),
            (0, 1),
        )
    else:
        assert dimension == 3
        return (
            (2, 1),
            (0, 0),
            (2, 0),
            (1, 1),
            (1, 0),
            (0, 1),
        )


def get_extruded_base_point_map(base_dm, dm, nlayers, periodic):
    """Return the base point and layer offset of each extruded point.

    Examples
    --------
    ::

        #     2--0--3--1--4
        #
        # to
        #
        #     6-15--9-18-12
        #     |     |     |
        #    20  1 22  3 24
        #     |     |     |
        #     5-14--8-17-11
        #     |     |     |
        #    19  0 21  2 23
        #     |     |     |
        #     4-13--7-16-10
    """
    start, end = dm.getChart()
    extr_to_base_pt = np.full(end-start, -1, dtype=IntType)
    extr_to_off = np.full(end-start, -1, dtype=IntType)
    for base_dim in range(base_dm.getDimension()+1):
        for extr_dim in [0, 1]:
            if extr_dim == 0:
                stratum_self = base_dim
                stratum_other = base_dim + 1
                dim_self = (base_dim, 0)
                dim_other = (base_dim-1, 1)
                base_dim_other = base_dim - 1  # the other base points producing these
                num_cols_self = nlayers if periodic else nlayers + 1
                num_cols_other = nlayers
            else:
                stratum_self = base_dim + 1
                stratum_other = base_dim
                dim_self = (base_dim, 1)
                dim_other = (base_dim+1, 0)
                base_dim_other = base_dim + 1
                num_cols_self = nlayers
                num_cols_other = nlayers if periodic else nlayers + 1

            stratum_off, _ = dm.getDepthStratum(stratum_self)

            strata_order = extruded_plex_strata_order(dm.getDimension())
            if dim_other not in strata_order:
                # No other base points produce this stratum (e.g. vertices are only ever
                # produced by base vertices)
                per_stratum_off = 0
            elif strata_order.index(dim_self) < strata_order.index(dim_other):
                per_stratum_off = 0
            else:
                # How many base points from another base dimension also produce points matching
                # this dimension?
                start_other, end_other = base_dm.getDepthStratum(base_dim_other)
                num_base_pts_other = end_other - start_other
                per_stratum_off = num_base_pts_other * num_cols_other

            for ib, base_pt in enumerate(range(*base_dm.getDepthStratum(base_dim))):
                for ie in range(num_cols_self):
                    extr_pt = ib*num_cols_self + ie + stratum_off + per_stratum_off
                    extr_to_base_pt[extr_pt] = base_pt
                    if extr_dim == 0:
                        extr_to_off[extr_pt] = 2*ie
                    else:
                        extr_to_off[extr_pt] = 2*ie+1

    return extr_to_base_pt, extr_to_off


def extrude_point_numbering(dm, base_dm, base_renumbering, nlayers, periodic, extr2base, extr2off):
    """Compute the renumbering of extruded points.

    Examples
    --------
    Consider

    .. code-block:: text

        x-----x-----x
        2  0  3  1  4
       (1  0  2  3  4)   going to

    When we extrude it will have the following numbering:

    .. code-block:: text

       5--2--8-11-14
       |     |     |
       4  1  7 10 13
       |     |     |
       3--0--6--9-12

    whilst the DMPlex will think it is:

    .. code-block:: text

       3--9--5-11--7
       |     |     |
       12  0 13  1 14
       |     |     |
       2--8--4-10--6

    (To see this recall that points are numbered cells then vertices then edges.)
    """
    column_height = 2*nlayers+1
    if periodic:
        column_height -= 1

    start, end = dm.getChart()
    assert start == 0
    extr_renumbering = np.full(end-start, -1, dtype=IntType)
    for ep in range(start, end):
        extr_renumbering[ep] = base_renumbering[extr2base[ep]] * column_height + extr2off[ep]
    return extr_renumbering


# TODO: petsc4py
# NOTE: copy=False doesnt appear to work
def is_on_comm(is_: PETSc.IS, comm: MPI.Comm, *, copy=True) -> PETSc.IS:
    new_is: PETSc.IS = PETSc.IS()
    copy_mode: PetscCopyMode = PETSC_COPY_VALUES if copy else PETSC_USE_POINTER
    CHKERR(ISOnComm(is_.iset, comm.ob_mpi, copy_mode, &new_is.iset))
    return new_is


cdef extern from "petsc/private/matimpl.h":
    struct _p_Mat:
        void *data


ctypedef struct Mat_Preallocator:
    void *ht
    PetscInt *dnz
    PetscInt *onz


def get_preallocation(PETSc.Mat preallocator, PetscInt nrow):
    cdef:
        _p_Mat *A = <_p_Mat *>(preallocator.mat)
        Mat_Preallocator *p = <Mat_Preallocator *>(A.data)

    if p.dnz != NULL:
        dnz = <PetscInt[:nrow]>p.dnz
        dnz = np.asarray(dnz).copy()
    else:
        dnz = np.zeros(0, dtype=IntType)
    if p.onz != NULL:
        onz = <PetscInt[:nrow]>p.onz
        onz = np.asarray(onz).copy()
    else:
        onz = np.zeros(0, dtype=IntType)
    return dnz, onz
