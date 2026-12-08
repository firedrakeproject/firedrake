from __future__ import annotations

import types
import numpy
from immutabledict import immutabledict as idict
from fractions import Fraction
import pyop3 as op3
from mpi4py import MPI

from firedrake.utils import IntType
from firedrake.functionspaceimpl import entity_dofs_key, entity_permutations_key
import finat.ufl
import firedrake
from firedrake.cython import dmcommon, mgimpl as impl


def fine_node_to_coarse_node_map(Vf, Vc):
    assert len(Vf) == len(Vc) == 1
    mesh = Vf.mesh()
    assert hasattr(mesh, "_shared_data_cache")
    hierarchyf, levelf = get_level(Vf.mesh())
    hierarchyc, levelc = get_level(Vc.mesh())

    if hierarchyc != hierarchyf:
        raise ValueError("Can't map across hierarchies")

    hierarchy = hierarchyf
    increment = Fraction(1, hierarchyf.refinements_per_level)
    if levelc + increment != levelf:
        raise ValueError(f"Can't map between level {levelc} and level {levelf}")

    key = _node_map_key(Vc, Vf)
    cache = mesh._shared_data_cache["hierarchy_fine_node_to_coarse_node_map"]
    try:
        return cache[key]
    except KeyError:
        assert Vc.extruded == Vf.extruded
        if Vc.extruded and not ((Vf.mesh().layers - 1)/(Vc.mesh().layers - 1)).is_integer():
            raise ValueError("Coarse and fine meshes must have an integer ratio of layers")

        fine_to_coarse = hierarchy.fine_to_coarse_cells[levelf]
        fine_to_coarse_nodes = impl.fine_to_coarse_nodes(Vf, Vc, fine_to_coarse)

        # Detect fine nodes that only touch orphaned fine cells with no coarse parent
        orphaned = (fine_to_coarse_nodes[:Vf.nodal_axes.sf.num_owned // Vf.block_size] < 0).all(axis=1).any()
        with op3.mpi.temp_internal_comm(Vf.comm) as icomm:
            orphaned = icomm.allreduce(bool(orphaned), op=MPI.LOR)
        if orphaned:
            raise NotImplementedError("Transfer is not implemented for fine nodes that only touch "
                                      "orphaned fine cells with no coarse parent, as in a "
                                      "SubmeshHierarchy of interior facets")

        src_axis = Vf.nodal_axes.root
        target_axis = op3.Axis(fine_to_coarse_nodes.shape[1])
        node_map_axes = op3.AxisTree.from_iterable([src_axis, target_axis])
        node_map_dat = op3.Dat(node_map_axes, data=fine_to_coarse_nodes.flatten())
        node_map = op3.Map(
            {
                idict({"nodes": None}): [[op3.TabulatedMapComponent("nodes", None, node_map_dat)]],
            },
        )
        return cache.setdefault(key, node_map)


def coarse_node_to_fine_node_map(Vc, Vf):
    assert len(Vf) == len(Vc) == 1
    mesh = Vc.mesh()
    assert hasattr(mesh, "_shared_data_cache")
    hierarchyf, levelf = get_level(Vf.mesh())
    hierarchyc, levelc = get_level(Vc.mesh())

    if hierarchyc != hierarchyf:
        raise ValueError("Can't map across hierarchies")

    hierarchy = hierarchyf
    increment = Fraction(1, hierarchyf.refinements_per_level)
    if levelc + increment != levelf:
        raise ValueError(f"Can't map between level {levelc} and level {levelf}")

    key = _node_map_key(Vc, Vf)
    cache = mesh._shared_data_cache["hierarchy_coarse_node_to_fine_node_map"]
    try:
        return cache[key]
    except KeyError:
        assert Vc.extruded == Vf.extruded
        if Vc.extruded and not ((Vf.mesh().layers - 1)/(Vc.mesh().layers - 1)).is_integer():
            raise ValueError("Coarse and fine meshes must have an integer ratio of layers")

        coarse_to_fine = hierarchy.coarse_to_fine_cells[levelc]
        coarse_to_fine_nodes = impl.coarse_to_fine_nodes(Vc, Vf, coarse_to_fine)
        # op2.Map cannot hold the -1 that pads a short row, so fill each
        # padded slot with a real entry from its own row. The injection
        # kernel picks the candidate that matches the coarse node's physical
        # location, so a repeated entry changes nothing.
        valid = coarse_to_fine_nodes >= 0
        nonempty = valid.any(axis=1)
        owned_nonempty = nonempty[:Vc.nodal_axes.sf.num_owned // Vc.block_size].all()
        with op3.mpi.temp_internal_comm(Vc.comm) as icomm:
            owned_nonempty = icomm.allreduce(bool(owned_nonempty), op=MPI.LAND)
        if not owned_nonempty:
            raise RuntimeError("Adaptive coarse-to-fine map has empty node candidates")
        replacement = numpy.zeros(coarse_to_fine_nodes.shape[0],
                                  dtype=coarse_to_fine_nodes.dtype)
        rows = numpy.nonzero(nonempty)[0]
        replacement[rows] = coarse_to_fine_nodes[rows, valid[rows].argmax(axis=1)]
        coarse_to_fine_nodes = numpy.where(valid, coarse_to_fine_nodes,
                                           replacement[:, None])

        src_axis = Vc.nodal_axes.root
        target_axis = op3.Axis(coarse_to_fine_nodes.shape[1])
        node_map_axes = op3.AxisTree.from_iterable([src_axis, target_axis])
        node_map_dat = op3.Dat(node_map_axes, data=coarse_to_fine_nodes.flatten())
        node_map = op3.Map(
            {
                idict({"nodes": None}): [[op3.TabulatedMapComponent("nodes", None, node_map_dat)]],
            },
        )
        return cache.setdefault(key, node_map)


def coarse_cell_to_fine_node_map(Vc, Vf):
    assert len(Vf) == len(Vc) == 1
    mesh = Vc.mesh()
    assert hasattr(mesh, "_shared_data_cache")
    hierarchyf, levelf = get_level(Vf.mesh())
    hierarchyc, levelc = get_level(Vc.mesh())

    if hierarchyc != hierarchyf:
        raise ValueError("Can't map across hierarchies")

    hierarchy = hierarchyf
    increment = Fraction(1, hierarchyf.refinements_per_level)
    if levelc + increment != levelf:
        raise ValueError(f"Can't map between level {levelc} and level {levelf}")

    key = _node_map_key(Vc, Vf, needs_coarse_cell_node_map=False)
    cache = mesh._shared_data_cache["hierarchy_coarse_cell_to_fine_node_map"]
    try:
        return cache[key]
    except KeyError:
        assert Vc.extruded == Vf.extruded
        coarse_to_fine = hierarchy.coarse_to_fine_cells[levelc]
        _, ncell = coarse_to_fine.shape
        iterset = Vc.mesh().cells.owned
        fine_per_cell = Vf.finat_element.space_dimension()
        arity = fine_per_cell * ncell
        coarse_to_fine_nodes = numpy.full((Vc.mesh().cells.local_size, arity), -1, dtype=IntType)
        # The DG injection kernel skips the padded slots of a row, but pyop3
        # still reads through them. Fill each one with the row's first child.
        children = coarse_to_fine[:iterset.local_size, :]
        children = numpy.where(children >= 0, children, children[:, :1])
        values = Vf.cell_node_list[children]
        coarse_to_fine_nodes[:iterset.local_size, :] = values.reshape(iterset.local_size, -1)

        src_axis = iterset.root
        target_axis = op3.Axis(coarse_to_fine_nodes.shape[1])
        node_map_axes = op3.AxisTree.from_iterable([src_axis, target_axis])
        node_map_dat = op3.Dat(node_map_axes, data=coarse_to_fine_nodes.flatten())
        node_map = op3.Map(
            {
                idict({src_axis.label: src_axis.component.label}): [[op3.TabulatedMapComponent("nodes", None, node_map_dat)]],
            },
        )
        return cache.setdefault(key, node_map)


def split_unrefined_nodes(
    Vc: firedrake.functionspaceimpl.WithGeometry,
    Vf: firedrake.functionspaceimpl.WithGeometry,
) -> tuple[op3.Slice | types.EllipsisType, op3.Slice | None, op3.ScalarMap | None]:
    """Split the owned fine nodes into refined nodes and unrefined nodes.

    Unrefined nodes are chosen as the fine nodes on points that were not split
    by adaptive refinement. All fine nodes are treated as refined if the spaces
    have different elements, or if every coarse cell was split.

    The values at unrefined nodes will be copied from their coarse nodes. Only
    the refined nodes will be evaluated by the transfer kernels.

    Parameters
    ----------
    Vc : firedrake.functionspaceimpl.WithGeometry
        The coarse function space.
    Vf : firedrake.functionspaceimpl.WithGeometry
        The fine function space, on the next level of the same hierarchy.

    Returns
    -------
    refined : pyop3.Slice or Ellipsis
        The owned fine nodes on points that were split by refinement.
    unrefined : pyop3.Slice or None
        The owned fine nodes on points that were not split by refinement.
    coarse_node : pyop3.ScalarMap or None
        The map from the unrefined fine nodes to their coarse nodes.

    """
    all_refined = (Ellipsis, None, None)
    if Vc.ufl_element() != Vf.ufl_element() or Vc.boundary_set != Vf.boundary_set:
        return all_refined
    hierarchy, levelc = get_level(Vc.mesh())
    _, levelf = get_level(Vf.mesh())
    fine_to_coarse_points = hierarchy.fine_to_coarse_points.get(levelf)
    if fine_to_coarse_points is None:
        return all_refined

    key = _node_map_key(Vc, Vf)
    cache = Vf.mesh()._shared_data_cache["hierarchy_split_unrefined_nodes"]
    try:
        return cache[key]
    except KeyError:
        has_unrefined_cells = ((hierarchy.coarse_to_fine_cells[levelc] >= 0).sum(axis=1) == 1).any()
        with op3.mpi.temp_internal_comm(Vf.comm) as icomm:
            has_unrefined_cells = icomm.allreduce(bool(has_unrefined_cells), op=MPI.LOR)
        if not has_unrefined_cells:
            return cache.setdefault(key, all_refined)

        # Find the coarse points that were not split. Split coarse points were
        # refined into several fine points.
        sources, counts = numpy.unique(fine_to_coarse_points[fine_to_coarse_points >= 0],
                                       return_counts=True)
        unrefined_points = numpy.where(numpy.isin(fine_to_coarse_points, sources[counts == 1]),
                                       fine_to_coarse_points, -1)
        # The section of a restricted space skips the constrained DoFs, but
        # the nodal axis keeps them. The restricted section numbers every DoF
        # in the same order as the nodal axis.
        coarse_nodes = dmcommon.make_node_to_node_map(unrefined_points, Vf._restricted_section,
                                                      Vc._restricted_section, Vf.block_size)

        # Visit only the owned fine nodes. Otherwise restriction would add the
        # values at ghost fine nodes to their coarse nodes twice.
        owned = coarse_nodes[:Vf.nodal_axes.sf.num_owned // Vf.block_size]
        refined = firedrake.assign.parse_subset(numpy.flatnonzero(owned < 0))
        unrefined = firedrake.assign.parse_subset(numpy.flatnonzero(owned >= 0))
        coarse_node = op3.ScalarMap({
            idict({"nodes": None}): [
                op3.TabulatedMapComponent("nodes", None, op3.Dat(Vf.nodes, data=coarse_nodes), label=None)
            ]
        })
        return cache.setdefault(key, (refined, unrefined, coarse_node))


# NOTE: doesn't need spaces, just meshes
def coarse_cell_child_count(
    Vc: firedrake.functionspaceimpl.WithGeometry,
    Vf: firedrake.functionspaceimpl.WithGeometry,
) -> op3.Dat:
    """Count the fine cells that each coarse cell was refined into.

    A row of `HierarchyBase.coarse_to_fine_cells` is as wide as the busiest
    coarse cell's count, so its width overstates how many children most cells
    have. The DG injection kernel reads this count to stop at a coarse cell's
    own children, and so leaves the padding alone.

    Parameters
    ----------
    Vc : firedrake.functionspaceimpl.WithGeometry
        The coarse function space.
    Vf : firedrake.functionspaceimpl.WithGeometry
        The fine function space, on the next level of the same hierarchy.

    Returns
    -------
    pyop3.Dat
        One count per cell of ``Vc``'s mesh, over that mesh's cell set. Halo
        cells are left at zero: a par_loop visits the core and owned parts
        only, so the kernel never reads them.

    """
    mesh = Vc.mesh()
    assert hasattr(mesh, "_shared_data_cache")
    hierarchyf, levelf = get_level(Vf.mesh())
    hierarchyc, levelc = get_level(Vc.mesh())

    if hierarchyc != hierarchyf:
        raise ValueError("Can't map across hierarchies")

    hierarchy = hierarchyf
    increment = Fraction(1, hierarchyf.refinements_per_level)
    if levelc + increment != levelf:
        raise ValueError(f"Can't map between level {levelc} and level {levelf}")

    key = (levelc, Vc.extruded and (Vf.mesh().layers, Vc.mesh().layers))
    cache = mesh._shared_data_cache["hierarchy_coarse_cell_child_count"]
    try:
        return cache[key]
    except KeyError:
        coarse_to_fine = hierarchy.coarse_to_fine_cells[levelc]
        counts = numpy.zeros(mesh.cells.local_size, dtype=IntType)
        # Each child of a coarse cell becomes level_ratio cells once extruded.
        counts[:mesh.cells.owned.local_size] = (coarse_to_fine[:mesh.cells.owned.local_size] >= 0).sum(axis=1)
        # A count belongs to a base cell, and every layer of that cell shares
        # it. An ExtrudedSet holds no data of its own, so hang the counts off
        # the base set that it was built on.
        return cache.setdefault(key, op3.Dat(mesh.cells.materialize(), data=counts))


def physical_node_locations(V):
    element = V.ufl_element()
    if V.value_shape:
        assert isinstance(element, (finat.ufl.VectorElement, finat.ufl.TensorElement))
        element = element.sub_elements[0]
    mesh = V.mesh()
    # This is a defaultdict, so the first time we access the key we
    # get a fresh dict for the cache.
    cache = mesh.geometric_shared_data_cache["hierarchy_physical_node_locations"]
    key = (element, V.boundary_set)
    try:
        return cache[key]
    except KeyError:
        Vc = V.collapse().reconstruct(element=finat.ufl.VectorElement(element, dim=mesh.geometric_dimension))

        # FIXME: This is unsafe for DG coordinates and CG target spaces.
        locations = firedrake.assemble(
            firedrake.interpolate(firedrake.SpatialCoordinate(mesh), Vc)
        )
        return cache.setdefault(key, locations)


def set_level(obj, hierarchy, level):
    """Attach hierarchy and level info to an object."""
    setattr(obj.topological, "__level_info__", (hierarchy, level))
    return obj


def get_level(obj):
    """Try and obtain hierarchy and level info from an object.

    If no level info is available, return ``None, None``."""
    try:
        return getattr(obj.topological, "__level_info__")
    except AttributeError:
        return None, None


def has_level(obj):
    """Does the provided object have level info?"""
    return hasattr(obj.topological, "__level_info__")


def _cell_node_map_key(V):
    """Return a cache key for the cell-node map of V."""
    element = V.finat_element
    # Include the entity permutations. Elements with the same entity DoFs can
    # still have different cell-node maps if their entity permutations differ.
    try:
        eperms_key = entity_permutations_key(element.entity_permutations)
    except NotImplementedError:
        eperms_key = None
    return (entity_dofs_key(element.entity_dofs()), eperms_key)


def _node_map_key(Vc, Vf, needs_coarse_cell_node_map=True):
    """Return a cache key for a node map between Vc and Vf."""
    _, levelf = get_level(Vf.mesh())
    _, levelc = get_level(Vc.mesh())

    if needs_coarse_cell_node_map:
        key = _cell_node_map_key(Vc)
    else:
        key = ()
    key += _cell_node_map_key(Vf)
    key += (levelc, levelf)
    key += (Vc.boundary_set, Vf.boundary_set)
    return key
