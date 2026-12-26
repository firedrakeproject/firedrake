# cython: language_level=3

# Low-level numbering for multigrid support
import cython
import numpy as np
from firedrake.petsc import PETSc
from firedrake.utils import IntType
from mpi4py import MPI

cimport numpy as np
cimport petsc4py.PETSc as PETSc
np.import_array()

include "petschdr.pxi"


@cython.boundscheck(False)
@cython.wraparound(False)
def get_entity_renumbering(PETSc.DM plex, PETSc.Section numbering, entity_type):
    """Return the renumberings from original plex numbers to new Firedrake numbers
    (and vice versa), given a section numbering a type of topological entity.

    Parameters
    ----------
    plex : petsc4py.PETSc.DMPlex
        The DMPlex object.
    numbering : petsc4py.PETSc.Section
        The renumbering.
    entity_type : str
        The type of entity (either ``"cell"`` or
        ``"vertex"``).
    """
    cdef:
        PetscInt start, end, p, entity
        PetscInt[::1] old_to_new, new_to_old

    if entity_type == "cell":
        start, end = plex.getHeightStratum(0)
    elif entity_type == "vertex":
        start, end = plex.getDepthStratum(0)
    else:
        raise RuntimeError("Entity renumbering for entities of type %s not implemented",
                           entity_type)

    old_to_new = np.empty(end - start, dtype=PETSc.IntType)
    new_to_old = np.empty(end - start, dtype=PETSc.IntType)

    for p in range(start, end):
        CHKERR(PetscSectionGetOffset(numbering.sec, p, &entity))
        new_to_old[entity] = p - start
        old_to_new[p - start] = entity

    return np.asarray(old_to_new), np.asarray(new_to_old)


@cython.boundscheck(False)
@cython.wraparound(False)
def coarse_to_fine_nodes(Vc, Vf, const PetscInt[:, ::1] coarse_to_fine_cells):
    cdef:
        const PetscInt[:, ::1] fine_map, coarse_map
        PetscInt[:, ::1] coarse_to_fine_map
        PetscInt i, j, k, ll, m, node, fine
        PetscInt coarse_per_cell, fine_per_cell, fine_cell_per_coarse_cell, coarse_cells

    fine_map = Vf.cell_node_map_dat.data_ro
    coarse_map = Vc.cell_node_map_dat.data_ro

    fine_cell_per_coarse_cell = coarse_to_fine_cells.shape[1]
    coarse_cells = Vc.mesh().cells.owned.local_size
    coarse_per_cell = coarse_map.shape[1]
    fine_per_cell = fine_map.shape[1]

    ndof = fine_per_cell * fine_cell_per_coarse_cell
    coarse_to_fine_map = np.full(
        (Vc.axes.local_size//Vc.block_size, ndof),
        -1,
        dtype=IntType,
    )
    for i in range(coarse_cells):
        for j in range(coarse_per_cell):
            node = coarse_map[i, j]
            k = 0
            for ll in range(fine_cell_per_coarse_cell):
                fine = coarse_to_fine_cells[i, ll]
                if fine < 0:
                    k += fine_per_cell
                    continue
                for m in range(fine_per_cell):
                    coarse_to_fine_map[node, k] = fine_map[fine, m]
                    k += 1

    return np.asarray(coarse_to_fine_map)


@cython.boundscheck(False)
@cython.wraparound(False)
def fine_to_coarse_nodes(Vf, Vc, const PetscInt[:, ::1] fine_to_coarse_cells):
    cdef:
        const PetscInt[:, ::1] fine_map, coarse_map
        PetscInt[:, ::1] fine_to_coarse_map
        PetscInt i, j, k, ll, node
        PetscInt coarse_per_cell, fine_per_cell, coarse_per_fine, coarse_cell, fine_cells

    fine_map = Vf.cell_node_map_dat.data_ro
    coarse_map = Vc.cell_node_map_dat.data_ro

    fine_cells = Vf.mesh().cells.owned.local_size
    coarse_per_fine = fine_to_coarse_cells.shape[1]
    coarse_per_cell = coarse_map.shape[1]
    fine_per_cell = fine_map.shape[1]
    fine_to_coarse_map = np.full((Vf.axes.local_size // Vf.block_size,
                                  coarse_per_fine*coarse_per_cell),
                                 -1,
                                 dtype=IntType)

    for i in range(fine_cells):
        for ll in range(coarse_per_fine):
            coarse_cell = fine_to_coarse_cells[i, ll]
            if coarse_cell < 0:
                continue
            for j in range(fine_per_cell):
                node = fine_map[i, j]
                for k in range(coarse_per_cell):
                    fine_to_coarse_map[node, coarse_per_cell*ll + k] = coarse_map[coarse_cell, k]

    return np.asarray(fine_to_coarse_map)


def create_lgmap(PETSc.DM dm):
    """Create a local to global map for all points in the given DM.

    Parameters
    ----------
    dm : petsc4py.PETSc.DM
        The DM to create the map for.

    Returns
    -------
    petsc4py.PETSc.LGMap | None
        A petsc4py LGMap.
    """
    cdef:
        PETSc.IS iset = PETSc.IS()
        PETSc.LGMap lgmap = PETSc.LGMap()
        PetscInt *indices
        PetscInt i, size

    # Not necessary on one process
    if dm.comm.size == 1:
        return None
    CHKERR(DMPlexCreatePointNumbering(dm.dm, &iset.iset))
    CHKERR(ISLocalToGlobalMappingCreateIS(iset.iset, &lgmap.lgm))
    CHKERR(ISLocalToGlobalMappingGetSize(lgmap.lgm, &size))
    CHKERR(ISLocalToGlobalMappingGetBlockIndices(lgmap.lgm, <const PetscInt**>&indices))
    for i in range(size):
        if indices[i] < 0:
            indices[i] = -(indices[i]+1)

    CHKERR(ISLocalToGlobalMappingRestoreBlockIndices(lgmap.lgm, <const PetscInt**>&indices))

    return lgmap


@cython.boundscheck(False)
@cython.wraparound(False)
def transform_source_points(PETSc.DM dm):
    """Find the point that produced each point of a transformed DMPlex.

    Parameters
    ----------
    dm : petsc4py.PETSc.DM
        A DMPlex made by a transform, such as a refinement, of a DMPlex on
        which ``setSaveTransform`` was called first.

    Returns
    -------
    numpy.ndarray
        For each point of ``dm``, the point of the original DMPlex that
        produced it.
    """
    cdef:
        PETSc.PetscDMPlexTransform transform = NULL
        PetscInt pStart, pEnd, p, source
        PetscInt[::1] points

    CHKERR(DMPlexGetTransform(dm.dm, &transform))
    if transform == NULL:
        raise ValueError(
            "The DMPlex did not save its transform; call setSaveTransform "
            "before creating it so hierarchy point maps can be built"
        )
    pStart, pEnd = dm.getChart()
    points = np.empty(pEnd - pStart, dtype=IntType)
    for p in range(pStart, pEnd):
        CHKERR(DMPlexTransformGetSourcePoint(transform, p, NULL, NULL, &source, NULL))
        points[p - pStart] = source
    return np.asarray(points)


def compose_points(outer, inner):
    """Compose two point maps.

    Parameters
    ----------
    outer : numpy.ndarray
        The map to apply second.
    inner : numpy.ndarray
        The map to apply first. Negative or out-of-range entries mean that
        the corresponding point has no parent.

    Returns
    -------
    numpy.ndarray
        ``outer[inner]``, with -1 where the input or composed map has no
        corresponding point.

    """
    points = np.full(inner.shape, -1, dtype=IntType)
    found = (inner >= 0) & (inner < outer.size)
    points[found] = outer[inner[found]]
    return points


def overlapped_fine_to_coarse_points(coarse_mesh, fine_mesh, fine_to_coarse_points,
                                     coarse_lgmap, fine_lgmap):
    """Renumber a refinement of unoverlapped DMPlexes onto the DMPlexes of two meshes.

    A hierarchy refines unoverlapped DMPlexes and adds overlap only when it
    builds each mesh. The saved transform relates the points of the
    unoverlapped DMPlexes, so this function carries both ends of the relation
    over to the meshes through the global point numbers.

    Parameters
    ----------
    coarse_mesh, fine_mesh : firedrake.mesh.geometry.MeshGeometry
        The coarse mesh, and the mesh built from the refinement of its
        unoverlapped DMPlex.
    fine_to_coarse_points : numpy.ndarray
        For each point of the unoverlapped fine DMPlex, the point of the
        unoverlapped coarse DMPlex that produced it, as given by
        `transform_source_points`. This is a DMPlex point map; it does not use
        Firedrake cell numbering.
    coarse_lgmap, fine_lgmap : petsc4py.PETSc.LGMap | None
        The point local-to-global maps of the unoverlapped coarse and fine
        DMPlexes, as given by `create_lgmap`. These maps are ``None`` when
        the hierarchy has no overlap or when it is serial.

    Returns
    -------
    numpy.ndarray
        For each point of ``fine_mesh.topology_dm``, the point of
        ``coarse_mesh.topology_dm`` that it was refined from, or -1 when the
        corresponding parent point is not present in the coarse local DMPlex.
        The result remains in DMPlex point numbering; `coarse_to_fine_cells`
        composes it with the Firedrake cell numberings when it builds cell
        maps.
    """
    if coarse_lgmap is None and fine_lgmap is None:
        # Without overlap, the refined and final DMPlexes retain the same
        # local point numbering, so no local-to-global translation is needed.
        return fine_to_coarse_points
    pStart, pEnd = fine_mesh.topology_dm.getChart()
    fine_points = np.arange(pStart, pEnd, dtype=IntType)
    create_lgmap(fine_mesh.topology_dm).apply(fine_points, result=fine_points)
    fine_points = fine_lgmap.applyInverse(fine_points, PETSc.LGMap.MapMode.MASK)
    coarse_points = compose_points(fine_to_coarse_points, fine_points)
    coarse_lgmap.apply(coarse_points, result=coarse_points)
    return create_lgmap(coarse_mesh.topology_dm).applyInverse(coarse_points, PETSc.LGMap.MapMode.MASK)


def coarse_to_fine_cells(coarse_mesh, fine_mesh, fine_to_coarse_points):
    """Build the cell maps between two meshes from the refinement of their points.

    Parameters
    ----------
    coarse_mesh, fine_mesh : firedrake.mesh.geometry.MeshGeometry
        The coarse and fine meshes.
    fine_to_coarse_points : numpy.ndarray
        For each point of ``fine_mesh.topology_dm``, the point of
        ``coarse_mesh.topology_dm`` that it was refined from, or -1 when no
        corresponding coarse point exists. This map uses DMPlex point
        numbering.

    Returns
    -------
    coarse_to_fine_cells : numpy.ndarray
        For each owned coarse cell, the owned fine cells obtained from it, in
        increasing order, using Firedrake cell numbering. Every row is as
        wide as the busiest coarse cell on any process. After adaptive
        refinement, a coarse cell that was not refined has fewer children,
        so its row is right-padded with -1. Here -1 is only padding.
    fine_to_coarse_cells : numpy.ndarray
        For each owned fine cell, the owned coarse cell from which it was
        obtained, using Firedrake cell numbering. Here -1 marks a fine cell
        that has no parent in the coarse mesh. This happens in a
        `SubmeshHierarchy` that contains interior facets. A fine facet inside
        a coarse cell comes from that volume cell, which is not a cell of the
        coarse submesh.
    """
    ncoarse = coarse_mesh.cells.owned.local_size
    nfine = fine_mesh.cells.owned.local_size
    cStart, cEnd = coarse_mesh.topology_dm.getHeightStratum(0)
    fStart, _ = fine_mesh.topology_dm.getHeightStratum(0)
    coarse_cells, _ = get_entity_renumbering(coarse_mesh.topology_dm, coarse_mesh._cell_numbering, "cell")
    _, fine_points = get_entity_renumbering(fine_mesh.topology_dm, fine_mesh._cell_numbering, "cell")

    parents = fine_to_coarse_points[fine_points[:nfine] + fStart]
    # The point map uses DMPlex numbering, but cell kernels consume maps in
    # Firedrake cell numbering. Reindex only parents in the coarse cell stratum.
    is_cell = (cStart <= parents) & (parents < cEnd)
    parents[is_cell] = coarse_cells[parents[is_cell] - cStart]

    # A facet submesh that includes interior facets can contain a fine facet
    # inside a coarse volume cell. Its source is a coarse volume cell, which
    # is not a cell in the coarse facet submesh, so keep its parent as -1.
    parents[~is_cell | (parents >= ncoarse)] = -1

    fine = np.flatnonzero(parents >= 0).astype(IntType)
    coarse = parents[fine]
    order = np.argsort(coarse, kind="stable")
    counts = np.bincount(coarse, minlength=ncoarse)
    width = coarse_mesh.comm.allreduce(int(counts.max(initial=0)), op=MPI.MAX)
    coarse_to_fine_cells = np.full((ncoarse, width), -1, dtype=IntType)
    columns = np.arange(len(order)) - np.repeat(np.cumsum(counts) - counts, counts)
    coarse_to_fine_cells[coarse[order], columns] = fine[order]
    return coarse_to_fine_cells, parents.reshape(-1, 1)


@cython.boundscheck(False)
@cython.wraparound(False)
def filter_labels(PETSc.DM dm, keep, *label_names):
    """Remove labels from points that are not in keep.

    Parameters
    ----------
    dm : petsc4py.PETSc.DM
        DM object with labels.
    keep : tuple[int, int]
        Subsection of the DMs chart on which to retain label values.
    *label_names : str
        Names of labels (strings) to clear.

    Notes
    -----
    When refining, every point "underneath" the refined entity
    receives its label. But we typically have labels applied only to
    entities of a given stratum height (and rely on that elsewhere),
    so clear the labels from everything else.
    """
    cdef:
        PetscInt pStart, pEnd, kStart, kEnd, p, value
        DMLabel dmlabel = NULL

    pStart, pEnd = dm.getChart()
    kStart, kEnd = keep

    for label in label_names:
        if not dm.hasLabel(label):
            # Nothing to clear here.
            continue
        label = label.encode()
        CHKERR(DMGetLabel(dm.dm, <const char*>label, &dmlabel))
        for p in range(pStart, pEnd):
            if p < kStart or p >= kEnd:
                CHKERR(DMLabelGetValue(dmlabel, p, &value))
                if value >= 0:
                    CHKERR(DMLabelClearValue(dmlabel, p, value))
