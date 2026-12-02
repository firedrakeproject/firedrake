import collections
import contextlib
import functools
import itertools
import warnings
from typing import Any

import loopy as lp
import numpy as np
import pyop3 as op3
import finat
import ufl
from immutabledict import immutabledict as idict

import firedrake.constant
import firedrake.mesh
from firedrake import utils
from firedrake.cofunction import Cofunction
from firedrake.function import CoordinatelessFunction, Function
from firedrake.functionspaceimpl import RestrictedFunctionSpace, WithGeometry, is_mixed
from firedrake.matrix import Matrix
from firedrake.mesh import MeshLoopIndex


@op3.cache.with_heavy_caches(lambda t, li, *a, **kw: [li.mesh.topology])
def pack(tensor: Any, loop_info: MeshLoopIndex, *args, **kwargs) -> op3.Tensor:
    """Prepare a tensor for use inside a pyop3 expression."""
    return _pack(tensor, loop_info, *args, **kwargs)


@functools.singledispatch
def _pack(tensor: Any, loop_info: MeshLoopIndex, **kwargs) -> op3.Tensor:
    """Prepare a tensor for use inside a pyop3 expression."""
    raise TypeError(f"No handler defined for {utils.pretty_type(tensor)}")


@_pack.register
def _(const: firedrake.constant.Constant, loop_info: MeshLoopIndex, **kwargs) -> op3.Dat:
    return const.dat


@_pack.register(Function)
@_pack.register(Cofunction)
@_pack.register(CoordinatelessFunction)
def _(func, loop_index: MeshLoopIndex, **kwargs):
    return pack(func.dat, loop_index, func.function_space(), **kwargs)


@_pack.register(Matrix)
def _(matrix: Matrix, loop_index, **kwargs):
    return pack(matrix.M, loop_index, *matrix.ufl_function_spaces(), **kwargs)


def _pack_map(loop_index: MeshLoopIndex, mesh) -> op3.Index:
    """Return the map packing mesh entities according to the iteration spec."""
    iter_mesh = loop_index.mesh
    mesh = mesh.topology
    if iter_mesh.topology is mesh:
        composed_map = None
        target_integral_type = loop_index.integral_type
    elif (
        isinstance(iter_mesh.topology, firedrake.mesh.ExtrudedMeshTopology)
        and iter_mesh.topology._base_mesh is mesh
    ):
        composed_map = iter_mesh.extr_cell_to_base_cell_map(loop_index)
        target_integral_type = "cell"
    elif mesh.submesh_youngest_common_ancestor(loop_index.mesh):
        composed_map, target_integral_type = mesh.trans_mesh_entity_map(loop_index)
    else:
        # No shared topology, must be using a vertex-only mesh
        composed_map = loop_index.mesh.cell_parent_cell_map(loop_index)
        target_integral_type = "cell"

    if target_integral_type == "cell":
        def self_map(index):
            return mesh.closure(index)
    elif "facet" in target_integral_type:
        def self_map(index):
            return mesh.closure(mesh.support(index))
    else:
        raise ValueError(f"Unknown integral_type: {target_integral_type}")

    if not composed_map:
        return self_map(loop_index)
    else:
        return self_map(composed_map)


@_pack.register(op3.Dat)
def _(
    dat: op3.Dat,
    loop_index: MeshLoopIndex,
    space: WithGeometry,
    **kwargs,
):
    # This is tricky. Consider the case where you have a mixed space with hexes and
    # each space needs a different (non-permutation) transform. That means that we
    # have to generate code like:
    #
    # t0 = dat[:, closure(cell)]
    # t1 = transform0(t0[0])  # (field 0)
    # t2 = transform1(t0[1])  # (field 1)
    # t3[0] = t1
    # t3[1] = t2
    packed_dats = np.empty(len(space), dtype=object)
    for i, (index, subspace) in enumerate(iter_space(space)):
        packed_dats[i] = _pack_dat_nonmixed(dat[index], loop_index, subspace, **kwargs)

    if packed_dats.size == 1:
        return packed_dats.item()
    else:
        return op3.AggregateDat(packed_dats, space.field_axis)


def _pack_dat_nonmixed(
    dat: op3.Dat,
    loop_index: MeshLoopIndex,
    space: WithGeometry,
    *,
    permutation: collections.abc.Iterable | None = None,
    dual: bool = False,
) -> op3.Dat:
    if isinstance(space.topological, RestrictedFunctionSpace):
        space = space.function_space

    map_ = _pack_map(loop_index, space.mesh())
    cell_index = map_.index
    packed_dat = dat[map_]

    # bit of a hack, find the depth of the axis labelled 'closure', this relies
    # on the fact that the tree is always linear at the top
    if isinstance(packed_dat.axes, op3.AxisForest):
        depth = utils.single_valued(
            [axis.label for axis in axes.axes].index("closure")
            for axes in packed_dat.axes.trees
        )
    else:
        depth = [axis.label for axis in packed_dat.axes.axes].index("closure")

    return transform_packed_cell_closure_dat(packed_dat, space, cell_index, depth=depth, permutation=permutation, dual=dual)


@_pack.register(op3.Mat)
def _(
    mat: op3.Mat,
    loop_info: MeshLoopIndex,
    row_space: WithGeometry,
    column_space: WithGeometry,
    *,
    dual_rows: bool = False,
):
    if isinstance(row_space.topological, RestrictedFunctionSpace):
        row_space = row_space.function_space
    if isinstance(column_space.topological, RestrictedFunctionSpace):
        column_space = column_space.function_space

    packed_mats = np.empty((len(row_space), len(column_space)), dtype=object)
    for ir, (row_index, row_subspace) in enumerate(iter_space(row_space)):
        for ic, (column_index, column_subspace) in enumerate(iter_space(column_space)):
            packed_mats[ir, ic] = _pack_mat_nonmixed(
                mat[row_index, column_index], loop_info, row_subspace, column_subspace,
                dual_rows=dual_rows,
            )

    if packed_mats.size == 1:
        return packed_mats.item()
    else:
        return op3.AggregateMat(packed_mats, row_space.field_axis, column_space.field_axis)


def _pack_mat_nonmixed(
    mat: op3.Mat,
    loop_info: MeshLoopIndex,
    row_space: WithGeometry,
    column_space: WithGeometry,
    *,
    dual_rows: bool = False,
):
    row_map = _pack_map(loop_info, row_space.mesh())
    column_map = _pack_map(loop_info, column_space.mesh())
    packed_mat = mat[row_map, column_map]

    depths = []
    for axes in [packed_mat.row_axes, packed_mat.column_axes]:
        if isinstance(axes, op3.AxisForest):
            depth = utils.single_valued(
                [axis.label for axis in tree.axes].index("closure")
                for tree in axes.trees
            )
        else:
            depth = [axis.label for axis in axes.axes].index("closure")
        depths.append(depth)
    row_depth, column_depth = depths

    return transform_packed_cell_closure_mat(
        packed_mat,
        row_space,
        column_space,
        row_map.index,
        column_map.index,
        row_depth=row_depth,
        column_depth=column_depth,
        dual_rows=dual_rows,
    )


def transform_packed_cell_closure_dat(
    packed_dat: op3.Dat,
    space,
    cell_index: op3.LoopIndex,
    *,
    depth: int = 0,
    permutation=None,
    dual: bool = False,
) -> op3.Dat:
    # Do this before the DoF transformations because this occurs at the level of entities, not nodes
    # TODO: In current Firedrake we apply this universally when 'entity_permutations' is
    # defined. This makes no sense for simplex and quad meshes because they are already
    # oriented. In effect we just arbitrarily permute the DoFs in the cell-node map for
    # no reason. This orientation work should really only be necessary for hexes but I'm
    # leaving as is for now because we otherwise get small inconsistencies between the
    # old and new 'cell_node_list's which I want to avoid.

    transform_in_kernel, transform_out_kernel = fuse_orientations([space], (dual,))

    if transform_in_kernel and transform_out_kernel and packed_dat.dtype == utils.IntType:
        warnings.warn("Int Type dats cannot be transformed using fuse transforms, using old rules")
        packed_dat = _orient_dofs(packed_dat, space, cell_index, depth=depth)
    elif transform_in_kernel and transform_out_kernel:
        orientations = space.mesh().entity_orientations_dat

        mat_work_array = op3.Dat.null(op3.AxisTree.from_iterable([packed_dat.size, packed_dat.size]), dtype=utils.ScalarType, prefix="trans")

        def transform_in(untransformed, transformed):
            return _transform_per_cell(
                transform_in_kernel, [orientations[cell_index]], [mat_work_array], untransformed, transformed,
                [_cell_loop(packed_dat.axes, depth)], gather=True,
            )

        def transform_out(transformed, untransformed):
            return _transform_per_cell(
                transform_out_kernel, [orientations[cell_index]], [mat_work_array], transformed, untransformed,
                [_cell_loop(packed_dat.axes, depth)], gather=False,
            )

        transform = op3.OutOfPlaceCallableTensorTransform(transform_in, transform_out, packed_dat.transform)
        packed_dat = packed_dat.record_new(_transform=transform)
    else:
        # FUSE transforms not defined - orient using old Firedrake rules
        packed_dat = _orient_dofs(packed_dat, space, cell_index, depth=depth)

    # FIXME: This is awful!
    if _needs_static_permutation(space.finat_element) or permutation is not None:
        nodal_axis_tree, nodal_axis = _packed_nodal_axes(packed_dat.axes, space, depth)
        packed_dat = packed_dat.reshape(nodal_axis_tree)

        if _needs_static_permutation(space.finat_element):
            dof_perm_slice = _static_node_permutation_slice(nodal_axis, space, depth)
            packed_dat = packed_dat[dof_perm_slice]

        if permutation is not None:
            # needed because we relabel here... else the labels dont match
            nodal_axis = packed_dat.axes.axes[depth]
            perm_dat = op3.Dat(nodal_axis, data=permutation, prefix="perm", buffer_kwargs={"constant": True})
            perm_slice = op3.Slice(
                nodal_axis.label,
                [op3.SubsetSliceComponent(None, perm_dat)],
            )
            packed_dat = packed_dat[perm_slice]

    return packed_dat


def transform_packed_cell_closure_mat(
    packed_mat: op3.Mat,
    row_space: WithGeometry,
    column_space: WithGeometry,
    row_cell_index: op3.Index,
    column_cell_index: op3.Index,
    *,
    row_depth: int = 0,
    column_depth: int = 0,
    dual_rows: bool = False,
) -> op3.Mat:
    row_element = row_space.finat_element
    column_element = column_space.finat_element

    transform_in_kernel, transform_out_kernel = fuse_orientations([row_space, column_space], (dual_rows, False))
    if transform_in_kernel and transform_out_kernel and packed_mat.dtype == utils.IntType:
        warnings.warn("Int Type mats cannot be transformed using fuse transforms, using old rules")
        packed_mat = _orient_dofs(
            packed_mat,
            row_space,
            column_space,
            row_cell_index,
            column_cell_index,
            row_depth=row_depth,
            column_depth=column_depth,
        )
    elif transform_in_kernel and transform_out_kernel:
        orientations = row_space.mesh().entity_orientations_dat
        orientations_c = column_space.mesh().entity_orientations_dat

        mat_work_array_row = op3.Dat.null(op3.AxisTree.from_iterable([packed_mat.nrows, packed_mat.nrows]), dtype=utils.ScalarType, prefix="trans")
        mat_work_array_col = op3.Dat.null(op3.AxisTree.from_iterable([packed_mat.ncols, packed_mat.ncols]), dtype=utils.ScalarType, prefix="trans")

        cell_orientations = [orientations[row_cell_index], orientations_c[column_cell_index]]
        work_arrays = [mat_work_array_row, mat_work_array_col]

        def cell_loops():
            return [_cell_loop(packed_mat.row_axes, row_depth), _cell_loop(packed_mat.column_axes, column_depth)]

        def transform_in(untransformed, transformed):
            return _transform_per_cell(
                transform_in_kernel, cell_orientations, work_arrays, untransformed, transformed, cell_loops(), gather=True,
            )

        def transform_out(transformed, untransformed):
            return _transform_per_cell(
                transform_out_kernel, cell_orientations, work_arrays, transformed, untransformed, cell_loops(), gather=False,
            )

        transform = op3.OutOfPlaceCallableTensorTransform(transform_in, transform_out, packed_mat.transform)
        packed_mat = packed_mat.record_new(_transform=transform)
    else:
        # Do this before the DoF transformations because this occurs at the level of entities, not nodes
        # FUSE transforms not defined - orient using old Firedrake rules
        packed_mat = _orient_dofs(
            packed_mat,
            row_space,
            column_space,
            row_cell_index,
            column_cell_index,
            row_depth=row_depth,
            column_depth=column_depth,
        )

    if _needs_static_permutation(row_space.finat_element) or _needs_static_permutation(column_space.finat_element):
        rnodal_axis_tree, rnodal_axis = _packed_nodal_axes(packed_mat.row_axes, row_space, row_depth)
        cnodal_axis_tree, cnodal_axis = _packed_nodal_axes(packed_mat.column_axes, column_space, column_depth)
        packed_mat = packed_mat.reshape(rnodal_axis_tree, cnodal_axis_tree)

        row_dof_perm_slice = _static_node_permutation_slice(rnodal_axis, row_space, row_depth)
        column_dof_perm_slice = _static_node_permutation_slice(cnodal_axis, column_space, column_depth)
        packed_mat = packed_mat[row_dof_perm_slice, column_dof_perm_slice]

    return packed_mat


def _cell_loop(axes, depth: int) -> op3.LoopIndex | None:
    """A loop over the cells packed in ``axes``, i.e. over the axes above the
    closure, or ``None`` if ``axes`` hold the closure of a single cell."""
    if depth == 0:
        return None
    if isinstance(axes, op3.AxisForest):
        axes = axes.trees[0]
    return op3.AxisTree.from_iterable(axes.axes[:depth]).iter()


def _transform_per_cell(kernel, orientations, work_arrays, source, target, cell_loops, *, gather: bool) -> tuple:
    """Instructions applying ``kernel``, which transforms the closure of one
    cell, from ``source`` to ``target``.

    ``orientations`` and ``cell_loops`` have one entry per tensor dimension,
    the latter from `_cell_loop`. Where several cells are packed, as for
    interior facets, the kernel is applied to each cell (or pair of cells)
    in turn. The packed global tensor cannot be indexed by cell, so it is
    copied through a temporary: before the loop if it is ``source``
    (``gather``), after it if it is ``target``.
    """
    if all(loop is None for loop in cell_loops):
        return (kernel(*orientations, *work_arrays, source, target),)

    local = (target if gather else source).materialize()
    if gather:
        copy, source = local.assign(source), local
    else:
        copy, target = target.assign(local), local

    index = tuple(slice(None) if loop is None else loop for loop in cell_loops)
    cell_orientations = (o if loop is None else o[loop] for o, loop in zip(orientations, cell_loops))
    insn = kernel(*cell_orientations, *work_arrays, source[index], target[index])
    for loop in reversed(cell_loops):
        if loop is not None:
            insn = op3.loop(loop, insn)
    return (copy, insn) if gather else (insn, copy)


@functools.singledispatch
def _orient_dofs(packed_tensor: op3.Tensor, *args, **kwargs) -> op3.Tensor:
    raise TypeError(f"No handler defined for '{utils.pretty_type(packed_tensor)}'")


@_orient_dofs.register(op3.Dat)
def _(packed_dat: op3.Dat, space: WithGeometry, cell_index: op3.Index, *, depth: int) -> op3.Dat:
    """

    As an example, consider the edge DoFs of a Q3 function space in 2D. The
    DoFs have two possible permutations depending on the cell orientation.

    We realise this by taking the initial indexing:

        t0[i_edge, i_dof] = dat[map[i_cell, i_edge], i_dof]

    where 'i_cell' is the current cell (outer loop), 'i_edge' (<4) is the edge index,
    and 'i_dof' (<2) is the DoF index.

    To permute the DoFs we have to transform this expression to:

        t0[i_edge, i_dof] = dat[map[i_cell, i_edge], perm[ort[i_cell, i_edge], i_dof]]

    This can be achieved using indexing, but it is much easier to apply the
    transformation

        i_dof -> perm[ort[i_cell, i_edge], i_dof]

    """
    try:
        space.finat_element.entity_permutations  # noqa: F401
    except NotImplementedError:
        return packed_dat
    else:
        if space.mesh().dimension > 0:  # i.e. not a VoM
            permuted_axis_tree = _orient_axis_tree(packed_dat.axes, space, cell_index, depth=depth)
        else:
            permuted_axis_tree = packed_dat.axes
        return packed_dat.with_axes(permuted_axis_tree)


@_orient_dofs.register(op3.Mat)
def _(packed_mat: op3.Mat, row_space: WithGeometry, column_space: WithGeometry, row_cell_index: op3.Index, column_cell_index: op3.Index, *, row_depth: int, column_depth: int) -> op3.Mat:
    try:
        row_space.finat_element.entity_permutations  # noqa: F401
    except NotImplementedError:
        permuted_row_axes = packed_mat.row_axes
    else:
        if row_space.mesh().dimension > 0:  # i.e. not a VoM
            permuted_row_axes = _orient_axis_tree(packed_mat.row_axes, row_space, row_cell_index, depth=row_depth)
        else:
            permuted_row_axes = packed_mat.row_axes
    try:
        column_space.finat_element.entity_permutations  # noqa: F401
    except NotImplementedError:
        permuted_column_axes = packed_mat.column_axes
    else:
        if column_space.mesh().dimension > 0:  # i.e. not a VoM
            permuted_column_axes = _orient_axis_tree(packed_mat.column_axes, column_space, column_cell_index, depth=column_depth)
        else:
            permuted_column_axes  = packed_mat.column_axes
    return packed_mat.with_axes(permuted_row_axes, permuted_column_axes)


def _orient_axis_tree(axes, space: WithGeometry, cell_index: op3.Index, *, depth: int) -> op3.IndexedAxisTree:
    # If we have an axis forest then we have different interpretations of the data.
    # We only want the most natural one here and want to drop the others. This is
    # complicated by the fact that we can have maps from both all points and only
    # owned points. We can also get maps from the nodal axes that we probably want
    # to discard.
    # For the moment we restrict ourself to selecting the first available choice.
    # This seems to work for most things.
    # TODO: this is fairly gross and should be rethought - perhaps we need to
    # propagate axis forest information further in.
    if isinstance(axes, op3.AxisForest):
        axes = axes.trees[0]

    outer_axes = []
    outer_path = idict()
    for _ in range(depth):
        outer_axis = axes.node_map[outer_path]
        assert len(outer_axis.components) == 1
        outer_axes.append(outer_axis)
        outer_path = outer_path | {outer_axis.label: outer_axis.component.label}

    new_targets = {
        path: [list(targets) for targets in targetss]
        for (path, targetss) in axes.targets.items()
    }
    point_axis = axes.node_map[outer_path]
    for dim_axis_component in point_axis.components:
        dim_label = dim_axis_component.label

        dof_axis_label = f"dof{dim_label}"
        # dof_axis = utils.single_valued(axis for axis in space.plex_axes.axes if axis.label == dof_axis_label)
        dof_axis = utils.single_valued(axis for axis in axes.axes if axis.label == f"dof{dim_label}")
        if dof_axis.size == 0:
            continue

        # First create an buffer expression for the permutations that looks like:
        #
        #     'perm[i_which, i_dof]'
        # TODO: For some cases can avoid this permutation as it's just identity
        perm_expr = _entity_permutation_buffer_expr(space, dim_axis_component.label)

        # Now replace 'i_which' with 'ort[i0, i1]'
        orientation_expr = op3.as_linear_buffer_expression(space.mesh().entity_orientations_dat[cell_index][(slice(None),)*depth+(op3.atom(dim_label),)])
        selector_axis_var = utils.just_one(axis_var for axis_var in op3.collect_axis_vars(perm_expr) if axis_var.axis.label == "which")
        perm_expr = op3.replace(perm_expr, {selector_axis_var: orientation_expr}, assert_modified=True)

        # This gives us the expression 'perm[ort[i0, i1], i2]' that we can
        # now plug into 'packed_dat'

        path = outer_path | idict({point_axis.label: dim_axis_component.label}) | {dof_axis_label: None}
        before = utils.just_one(new_targets[path][0])  # hack to get the right one...
        assert before.axis == "dof"
        new_targets[path] = [[before.record_new(
            # expr=op3.replace_terminals(before.expr, {dof_axis.label: perm_expr}, assert_modified=True)
            expr=op3.replace_terminals(before.expr, {dof_axis.label: perm_expr})
        )]]

    new_targets = utils.freeze(new_targets)

    return axes.record_new(_targets=new_targets)


@op3.cache.serial_cache(hashkey=lambda space, dim: (space.finat_element, dim))
def _entity_permutation_buffer_expr(space: WithGeometry, dim_label) -> tuple[op3.LinearDatBufferExpression, ...]:
    perms = _prepare_entity_permutations(space.finat_element, dim_label)
    perms_array = np.concatenate(perms, dtype=utils.IntType)
    perms_buffer = op3.ArrayBuffer(perms_array, constant=True, rank_equal=True)

    # Create an buffer expression for the permutations that looks like: 'perm[i_which, i_dof]'
    perm_selector_axis = op3.Axis(len(perms), "which")
    ndofs = utils.single_valued(len(v) for v in space.finat_element.entity_dofs()[dim_label].values())
    dof_axis = op3.Axis(ndofs, f"dof{dim_label}")
    perm_dat_axis_tree = op3.AxisTree.from_iterable([perm_selector_axis, dof_axis])
    perm_dat = op3.Dat(perm_dat_axis_tree, buffer=perms_buffer, prefix="perm")
    return op3.as_linear_buffer_expression(perm_dat)


@op3.cache.serial_cache()
def _prepare_entity_permutations(element, dim_label):
    if not isinstance(element, finat.TensorProductElement):
        myvar = element.entity_permutations[dim_label]
        return list(utils.single_valued(myvar.values()).values())

    finat_element = element
    base_dim_label = dim_label
    nrepeats = 1
    while isinstance(finat_element, finat.TensorProductElement):
        finat_element, interval_element = finat_element.factors
        base_dim_label, vert_or_edge = base_dim_label[:-1], base_dim_label[-1]

        if vert_or_edge == 1:
            # the extruded edge, can have repeats (not so for vertices)
            ndofs_on_edge = len(interval_element.entity_dofs()[1][0])
            nrepeats *= ndofs_on_edge
    base_dim_label = utils.just_one(base_dim_label)
    perms = utils.single_valued(finat_element.entity_permutations[base_dim_label].values())

    # turn something like [0, 1], [1, 0] into [0, 1, 2, 3, 4, 5], [3, 4, 5, 0, 1, 2]
    new_perms = []
    for perm in map(np.asarray, perms.values()):
        new_perm = []
        for p in perm:
            for i in range(nrepeats):
                new_perm.append(p*nrepeats+i)
        new_perms.append(new_perm)

    return new_perms



@op3.cache.serial_cache()
def _flatten_entity_dofs(element) -> np.ndarray:
    """Flatten FInAT element ``entity_dofs`` into an array."""
    entity_dofs = element.entity_dofs()

    # now flatten
    flat_entity_dofs = []
    for dim in sorted(entity_dofs.keys()):
        num_entities = len(entity_dofs[dim])
        for entity_num in range(num_entities):
            dofs = entity_dofs[dim][entity_num]
            flat_entity_dofs.extend(dofs)
    flat_entity_dofs = np.asarray(flat_entity_dofs, dtype=utils.IntType)
    assert utils.has_unique_entries(flat_entity_dofs)
    return utils.readonly(flat_entity_dofs)


def _static_node_permutation_slice(nodal_axis, space: WithGeometry, depth) -> tuple[op3.AxisTree, tuple]:
    permutation = _node_permutation_from_element(space.finat_element)
    dof_perm_dat = op3.Dat(nodal_axis, data=permutation, prefix="perm", buffer_kwargs={"constant": True})
    dof_perm_slice = op3.Slice(
        nodal_axis.label,
        [op3.SubsetSliceComponent(None, dof_perm_dat)],
    )
    return (*[slice(None)]*depth, dof_perm_slice)


def _packed_nodal_axes(packed_axes: op3.AxisTree, space, depth):
    # involved way to get num_nodes
    permutation = _node_permutation_from_element(space.finat_element)

    # TODO: Could be 'AxisTree.linear_to_depth()' or similar
    outer_axes = []
    outer_path = idict()
    for _ in range(depth):
        outer_axis = packed_axes.node_map[outer_path]
        assert len(outer_axis.components) == 1
        outer_axes.append(outer_axis)
        outer_path = outer_path | {outer_axis.label: outer_axis.component.label}

    nodal_axis = op3.Axis(permutation.size)
    nodal_axis_tree = op3.AxisTree.from_iterable([*outer_axes, nodal_axis, *space.shape])
    return nodal_axis_tree, nodal_axis


@op3.cache.serial_cache()
def _node_permutation_from_element(element) -> np.ndarray:
    return utils.readonly(utils.invert(_flatten_entity_dofs(element)))


@op3.cache.serial_cache()
def _needs_static_permutation(element) -> bool:
    perm = _node_permutation_from_element(element)
    return any(perm != np.arange(perm.size, dtype=perm.dtype))


def _requires_orientation(space: WithGeometry) -> bool:
    return space.finat_element.fiat_equivalent.dual.entity_permutations is not None


def iter_space(space: WithGeometry):
    """Index-friendly iterator for function spaces."""
    if is_mixed(space):
        yield from (
            (label, subspace)
            for label, subspace in zip(space._labels, space, strict=True)
        )
    else:
        yield (Ellipsis, space)


@contextlib.contextmanager
def modified_lgmaps(mat: op3.Mat, indices, lgmaps):
    if lgmaps is None:
        yield
        return

    # print(lgmaps[0].indices)
    petscmat = mat.handle
    assert mat.buffer.mat is petscmat
    if petscmat.type == "nest":
        petscmat = petscmat.getNestSubMatrix(*indices)

    # One cannot set the lgmaps for a MATIS as the mat is defined by the
    # lgmaps and hence changing them will destroy the matrix. Boundary
    # conditions are instead applied as a post-processing step.
    if petscmat.type == "is":
        yield
        return

    orig_lgmaps = petscmat.getLGMap()
    petscmat.setLGMap(*lgmaps)
    yield
    petscmat.setLGMap(*orig_lgmaps)



def _static_array(name: str, mat) -> str:
    """C declaration of ``mat``, flattened, as a static array called ``name``."""
    ctype = "double complex" if np.dtype(utils.ScalarType).kind == "c" else "double"
    values = ", ".join(repr(float(np.real(x))) for x in np.ravel(mat))
    return f"static {ctype} {name}[{np.size(mat)}] = {{{values}}};\n"


class FuseMatrixApplyBuilder(object):

    build_id = itertools.count()

    def __init__(self, spaces, ns: tuple[int], closures: np.ndarray):
        self.ns = ns 
        self.spaces = spaces
        self.id = next(self.build_id)
        self.closures = closures
        self.args = [lp.ValueArg("d", dtype=utils.IntType),
                     lp.ValueArg("closure_size_acc", dtype=utils.IntType),
                     lp.ValueArg("o_val", dtype=utils.IntType)]
        self.args += [lp.GlobalArg(f"o{i}", dtype=utils.IntType, shape=(sum(self.closures)), is_input=True) for i in range(len(self.ns))]
        self.args += [lp.GlobalArg(f"a{i}", dtype=utils.ScalarType, shape=(self.ns[i], self.ns[i]), is_input=True, is_output=False) for i in range(len(self.ns))]
        self.args += [lp.GlobalArg("b", dtype=utils.ScalarType, shape=self.ns, is_input=True, is_output=True),
                      lp.GlobalArg("res", dtype=utils.ScalarType, shape=self.ns, is_input=True, is_output=True)]

        self.a_list = ",".join([f"a{i}[:,:]" for i in range(len(self.ns))])
        self.o_list = ",".join([f"o{i}[:]" for i in range(len(self.ns))])
        self.var_list = [f"o{i}" for i in range(len(self.ns))] + ["d", "i", "o_val", "dim"]

    def get_utility_kernels(self) -> tuple:
        if len(self.ns) == 1:
            row_idx, col_idx, iter_idx, all_elems = "j", "", "i", ":"
            all_idxs = f"{{[{row_idx}]:0 <= j < {self.ns[0]}}}",
        elif len(self.ns) == 2:
            row_idx, col_idx, iter_idx, all_elems = "i", "j", "k", ":,:"
            all_idxs = f"{{[i,j]:0 <= i < {self.ns[0]} and 0 <= j < {self.ns[1]}}}",
        else:
            raise NotImplementedError("Fuse orientations cannot handle tensors")
        a_idx = ",".join([i for i in [row_idx, iter_idx] if i != ""])
        res_idx = ",".join([i for i in [row_idx, col_idx] if i != ""])
        b_idx = ",".join([i for i in [iter_idx, col_idx] if i != ""])
        all_idx = ",".join([i for i in [row_idx, iter_idx, col_idx] if i != ""])
        matmuls = []
        if len(self.ns) == 1:
            # computes res = Ab
            matmuls += [lp.make_function(
            f"{{[{all_idx}]:0 <= {all_idx} < {self.ns[0]}}}",
            f"""
                res[{res_idx}] =  res[{res_idx}] + a[{a_idx}]*b[{b_idx}]
            """, name=f"matmul{self.id}n0", lang_version=op3.lower.LOOPY_LANG_VERSION, target=lp.CWithGNULibcTarget())]
        else:
            # computes res = A B
            matmuls += [lp.make_function(
            f"{{[i,j,k]:0 <= i,k < {self.ns[0]} and 0 <= j < {self.ns[1]}}}",
            f"""
                res[i,j] =  res[i,j] + a[i, k]*b[k,j]
            """, name=f"matmul{self.id}n0", lang_version=op3.lower.LOOPY_LANG_VERSION, target=lp.CWithGNULibcTarget())]
            # computes res = B revA
            matmuls += [lp.make_function(
            f"{{[i,j,k]:0 <= i < {self.ns[0]} and 0 <= j,k < {self.ns[1]}}}",
            f"""
                res[i,j] =  res[i,j] + b[i, k]*a[k, j]
            """, name=f"matmul{self.id}n1", lang_version=op3.lower.LOOPY_LANG_VERSION, target=lp.CWithGNULibcTarget())]

        set_args = [lp.GlobalArg("b", dtype=utils.ScalarType, shape=self.ns, is_input=True, is_output=True),
                    lp.GlobalArg("res", dtype=utils.ScalarType, shape=self.ns, is_input=True)]
        set_knl = lp.make_function(
            all_idxs,
            [f"b[{res_idx}] = res[{res_idx}]"],
            kernel_data=set_args,
            name=f"set{self.id}",
            lang_version=op3.lower.LOOPY_LANG_VERSION, 
            target=lp.CWithGNULibcTarget()
        )
        zero_knl = lp.make_function(
            all_idxs,
            [f"res[{res_idx}] = 0"],
            [lp.GlobalArg("res", shape=self.ns, dtype=int, is_input=True, is_output=True)],
            lang_version=op3.lower.LOOPY_LANG_VERSION, 
            target=lp.CWithGNULibcTarget(),
            name=f"zero{self.id}",
        )
        self.all_elems = all_elems
        return matmuls + [set_knl, zero_knl]
    

    def construct_switch_statement(self, mats: dict, idx: int) -> str:
        # The matrices are declared ``static`` inside the C code itself, so
        # they live in the data segment, initialised once, not on the stack:
        # a degree 4 hex needs ~16MB of them per switch. Loopy temporaries
        # can't do this here: LOCAL/PRIVATE ones are stack arrays, and loopy
        # only emits file-scope GLOBAL ones in entrypoint kernels.
        var_list = []
        args = []
        string = []
        pre_string = []
        string += _static_array("iden", np.identity(self.ns[idx]))
        string += f"a{idx} = iden; \n "
        string += "\nswitch (dim) { \n"

        closure_sizes = self.spaces[idx]._mesh._closure_sizes[self.spaces[idx]._mesh.cell_dimension()]
        closure_size_acc = 0
        indent = 0
        for dim_i, dim in enumerate(list(closure_sizes.keys())[:-1]):
            string += f"case {dim_i}:\n "
            indent += 1
            string += indent*"\t" + f"o_val = o{idx}[i + closure_size_acc]; \n "
            string += [indent*"\t" + "switch (i) { \n"]
            if isinstance(dim, tuple):
                dim_str = "_".join([str(d) for d in dim])
            else:
                dim_str = str(dim)
            indent += 1
            for i in range(closure_sizes[dim]):
                string += indent*"\t" + f"case {i}:\n "
                indent += 1
                string += indent*"\t" + "switch (o_val) { \n"
                indent += 1
                for val in sorted(mats[dim][i].keys()):
                    string += indent*"\t" + f"case {val}:\n "
                    indent += 1
                    matname = f"mat{dim_str}_{i}_{val}"
                    string += indent*"\t" + "{\n"
                    string += indent*"\t" + _static_array(matname, mats[dim][i][val])
                    string += indent*"\t" + f"a{idx} = {matname};\n"
                    string += indent*"\t" + "}\n"
                    string += indent*"\t" + "break;\n"
                    indent -= 1
                indent -= 1
                string += indent*"\t" + "default: break;}break;\n"
                indent -= 1
            string += indent*"\t" + "default: break; }break;\n"
            closure_size_acc += closure_sizes[dim]
            indent -= 1

        string += "default: break; }\n"
        return string, args, var_list

    def debug(self) -> tuple[lp.CInstruction]:
        if (self.ns[0] == 30) and len(self.ns) == 1:
            if self.ns[0] == 84:
                print_range = range(37,43)
            elif self.ns[0] == 35:
                print_range = range(22,25)
            elif self.ns[0] == 30:
                print_range = range(18, self.ns[0])
            elif self.ns[0] == 45:
                print_range = range(18,32)
            elif self.ns[0] == 20:
                print_range = [2,3,8,9,16]
            elif self.ns[0] == 60:
                print_range = list(np.concat([[i*3, i*3 + 1, i*3 +2] for i in [2,3,8,9,16]]))
            else:
                print_range = range(0, self.ns[0])
            print_insn = lp.CInstruction(tuple(),
                        f"""printf(\"initial b: {" ".join('%f' for i in print_range)}\\n\", {', '.join(f"b[{j}]" for j in print_range)});
                            printf(\"o: {" ".join('%d' for i in range(sum(self.closures)))}\\n\", {', '.join(f"o0[{j}]" for j in range(sum(self.closures)))});
                            """, assignees=(), read_variables=frozenset([]), id="print")
            print_insn1 = lp.CInstruction(tuple(),
                        f"""printf(\"final res: {" ".join('%f' for i in print_range)}\\n\", {', '.join(f"res[{j}]" for j in print_range)});
                        """, assignees=(), read_variables=frozenset(["res"]), depends_on="replace")
        else:
            print_insn = lp.CInstruction(tuple(), "", assignees=(), read_variables=frozenset([]), id="print")
            print_insn1 = lp.CInstruction(tuple(),"", assignees=(), read_variables=frozenset(["res"]), depends_on="replace")    
        return print_insn, print_insn1

    def switch(self, mats, i, name):
        dim_arg = [lp.ValueArg("dim", dtype=utils.IntType)]
        switch_string, extra_args, extra_vars = self.construct_switch_statement(mats, i)
        transform_insn = lp.CInstruction(tuple(), "".join(switch_string), assignees=(f"a{i}", "o_val"), read_variables=frozenset(self.var_list + extra_vars), within_inames=frozenset(["i"]), id="assign", depends_on="zero")
        matmul_insn = f"res[{self.all_elems}] = matmul{self.id}n{i}(a{i}, b, res) {{id=matmul, dep=*, dep=assign, inames=i}}"
        print_insn1 = lp.CInstruction(tuple(),
                    f"""""", assignees=(), read_variables=frozenset(["res"]), within_inames=frozenset(["i"]), depends_on="matmul", id="print")
        return lp.make_function(
            "{[i]:0<= i < d }",
            [f"res[{self.all_elems}] = zero{self.id}(res) {{id=zero, inames=i}}",
                transform_insn, matmul_insn, print_insn1, 
                f"b[{self.all_elems}] = set{self.id}(b[{self.all_elems}], res[{self.all_elems}]) {{id=set, dep=print, inames=i}}"
                ],
            name=f"{name}{i}_switch_on_o_{self.id}",
            kernel_data=dim_arg + self.args + extra_args,
            lang_version=op3.lower.LOOPY_LANG_VERSION, 
            target=lp.CWithGNULibcTarget())

    def loop_dims(self, direction):
        closure_arg = [lp.TemporaryVariable("closure_sizes", initializer=np.array(self.closures, dtype=np.int32), dtype=utils.IntType, read_only=True, address_space=lp.AddressSpace(1))]
        num_switch = len(self.all_elems.split(","))
        labelling = [ f"{{id=switch{chr(i+65)} " + (",dep=*}" if i == 0 else f",dep=switch{chr(i+64)},dep=*}}") for i in range(num_switch)]
        switches = [f"""
                        b[{self.all_elems}], res[{self.all_elems}] = {direction + str(i)}_switch_on_o_{self.id}(dim, d, closure_size_acc, o_val, {self.o_list}, {self.a_list}, b[{self.all_elems}], res[{self.all_elems}]) {labelling[i]}"""
                    for i in range(num_switch)]
        return lp.make_function(
            f"{{[dim]:{0} <= dim <= {len(self.closures) - 1}}}",
            ["d = closure_sizes[dim] {id=closure}"] + switches +
            [f"closure_size_acc = closure_size_acc + d {{id=replace, dep=switch{chr(65 + num_switch-1)}, inames=dim}}"],
            name=f"{direction}_loop_over_dims_{self.id}",
            kernel_data=closure_arg + self.args,
            lang_version=op3.lower.LOOPY_LANG_VERSION, 
            target=lp.CWithGNULibcTarget())
    
    def overall(self, direction):
        print_insn, print_insn1 = self.debug()
        return lp.make_kernel(
        "{:}",
        [print_insn, 
        f"b[{self.all_elems}], res[{self.all_elems}] = {direction}_loop_over_dims_{self.id}(0,0,0, {self.o_list}, {self.a_list}, b[{self.all_elems}], res[{self.all_elems}]) {{dep=print,id=loop}}",
            f"res[{self.all_elems}] = set{self.id}(res[{self.all_elems}], b[{self.all_elems}]) {{id=replace, dep=loop}}",
            f"b[{self.all_elems}] = zero{self.id}(b[{self.all_elems}]) {{dep=replace, id=zerob}}",
            print_insn1],
        name=f"{direction}_transform_{self.id}",
        kernel_data=self.args[3:],
        lang_version=op3.lower.LOOPY_LANG_VERSION, 
        target=lp.CWithGNULibcTarget())

def combine_matrices(matrices):
    """ Combine matrix dictionaries for Vector Matrices
        Assumes they all have the same dictionary structure."""
    n = len(matrices)
    new_matrices = {}
    if any([m is None for m in matrices]):
        raise NotImplementedError("Vector Functions must be either fully FUSE or fully FIAT.")
    assert all([matrices[0].keys() == matrices[i].keys() for i in range(n)])
    for dim in matrices[0].keys():
        new_matrices[dim] = {}
        assert all([matrices[0][dim].keys() == matrices[i][dim].keys() for i in range(n)])
        for ent in matrices[0][dim].keys():
            new_matrices[dim][ent] = {}
            assert all([matrices[0][dim][ent].keys() == matrices[i][dim][ent].keys() for i in range(n)])
            for o in matrices[0][dim][ent].keys():
                combined_n = sum(matrices[i][dim][ent][o].shape[0] for i in range(n))
                temp = np.zeros((combined_n, combined_n))
                for i in range(n):
                    temp[np.ix_(list(range(i, combined_n, n)), list(range(i, combined_n, n)))] = matrices[i][dim][ent][o]
                new_matrices[dim][ent][o] = temp
    return new_matrices

@functools.singledispatch
def check_fuse(element):
    """Handler for checking if UFL elements have an underlying FUSE definition
       Returns three bools and two dicts:
         - Defined by FUSE
         - FUSE elements has matrix definitions
         - FUSE element has apply_matrices attribute set
         - the transformation matrices
         - the reversed transformation matrices
         """
    raise ValueError("No handler provided %s" % type(element))


@check_fuse.register(finat.ufl.FiniteElement)
@check_fuse.register(finat.ufl.BrokenElement)
def check_fuse_nonfuse(element):
    return False, False, False, None, None


@check_fuse.register(finat.ufl.mixedelement.VectorElement)
def check_fuse_vector(element):
    fuse, matrix, apply, mats, reversed_mats = zip(*[check_fuse(component) for component in element.sub_elements])
    if all([element.sub_elements[0] == se for se in element.sub_elements]) and any(mat is not None for mat in mats):
        return any(fuse), any(matrix), any(apply), combine_matrices(mats), combine_matrices(reversed_mats)
    if any(mat is not None for mat in mats):
        raise NotImplementedError("FUSE matrix combination for Vector elements")
    return any(fuse), any(matrix), any(apply), None, None


@check_fuse.register(finat.ufl.hdivcurl.HDivElement)
@check_fuse.register(finat.ufl.hdivcurl.HCurlElement)
def check_fuse_hdivcurl(element):
    "Transformation of matrices is handled within FUSE"
    fuse, matrix, apply, mats, reversed_mats = zip(*[check_fuse(element._element)])
    return any(fuse), any(matrix), any(apply), mats[0], reversed_mats[0]


@check_fuse.register(finat.ufl.fuseelement.FuseElement)
def check_fuse_standard(element):
    if hasattr(element.triple, "matrices"):
        return True, True, element.triple.apply_matrices, element.triple.matrices, element.triple.reversed_matrices
    return True, False, False, None, None


@check_fuse.register(finat.ufl.tensorproductelement.TensorProductElement)
def check_fuse_tensor_prod(element):
    fuse, matrix, apply, mat, reversed_mat = zip(*[check_fuse(component) for component in element.factor_elements])
    if hasattr(element, "_triple") and hasattr(element._triple, "matrices"):
        return True, True, element._triple.apply_matrices, element._triple.matrices, element._triple.reversed_matrices
    elif any(matrix):
        raise NotImplementedError("Tensor element matrices should be combined at a fuse level")
    return any(fuse), any(matrix), any(apply), None, None

@check_fuse.register(finat.ufl.enrichedelement.EnrichedElement)
def check_fuse_enriched(element):
    fuse, matrix, apply, mat, reversed_mat = zip(*[check_fuse(component) for component in element._elements])
    if hasattr(element, "_triple") and hasattr(element._triple, "matrices"):
        return True, True, element._triple.apply_matrices, element._triple.matrices, element._triple.reversed_matrices
    elif any(matrix):
        raise NotImplementedError("Enriched element matrices should be combined at a fuse level")
    return any(fuse), any(matrix), any(apply), None, None

def _transposed(matrices):
    """``{dim: {entity: {key: M.T}}}`` for ``{dim: {entity: {key: M}}}``."""
    return {dim: {e: {o: np.ascontiguousarray(m.T) for o, m in by_key.items()} for e, by_key in by_entity.items()}
            for dim, by_entity in matrices.items()}


@op3.cache.memory_cache(heavy=True, get_comm=lambda ss, *_: ss[0].comm)
def fuse_orientations(spaces: list[WithGeometry], duals: tuple[bool, ...] | None = None):
    """Kernels moving packed cell data into and out of FUSE's reference basis.

    A FUSE element's orientation matrices ``M`` (``matrices``) and their
    inverses (``reversed_matrices``) describe how a cell's reference basis
    relates to the global basis: ``phi_global = M.T phi_reference``. What a
    packed tensor needs depends on whether it holds *primal* or *dual*
    quantities along each index:

    * primal (Function DOF values, interpolation results, matrix columns):
      ``c_ref = M c``, so ``in = M`` and ``out = M^-1``;
    * dual (assembled residuals, the rows of assembled bilinear forms):
      ``b = M.T b_ref``, so ``out = M.T`` and ``in = M^-T``.

    The two agree when ``M`` is a signed permutation. For non-orthogonal
    blocks (e.g. moment DOFs on tet faces at degree >= 2) using the primal
    rule for dual data assembles rows with inconsistent weights across cells.

    ``duals[i]`` says whether index ``i`` is dual; only the row index (0)
    may be. Matrix columns are right-multiplied, so their kernel already
    applies ``M`` on the way out.
    """
    if duals is None:
        duals = (False,) * len(spaces)
    duals = tuple(duals)
    if len(spaces) > 1 and duals[1]:
        raise NotImplementedError("Dual matrix columns are not supported")
    fuse_defined_spaces, fuse_matrix_spaces, fuse_needs_matrices, mat_list, reversed_mat_list = list(zip(*[check_fuse(space.ufl_element()) for space in spaces]))

    if not all(fuse_defined_spaces):
        return None, None

    if all(fuse_defined_spaces) and all(fuse_matrix_spaces) and any(fuse_needs_matrices):
        from loopy.version import LOOPY_USE_LANGUAGE_VERSION_2018_2
        mesh = spaces[0]._mesh
        mats = []
        reversed_mats = []
        ns = tuple()
        for i, space in enumerate(spaces):
            fs = space
            if i == 0 and duals[0]:
                # Dual rows: in with M^-T, out with M.T.
                mats += [_transposed(reversed_mat_list[i])]
                reversed_mats += [_transposed(mat_list[i])]
            elif i == 0:
                # Primal: in with M, out with M^-1.
                mats += [mat_list[i]]
                reversed_mats += [reversed_mat_list[i]]
            elif i == 1:
                # Columns (right-multiplied): in with M^-1, out with M.
                mats += [reversed_mat_list[i]]
                reversed_mats += [mat_list[i]]
            t_dim = space._mesh.cell_dimension()
            os = mats[-1][t_dim][0]
            ns += (os[next(iter(os.keys()))].shape[0],)
        
        closures_dict = mesh._closure_sizes[fs._mesh.cell_dimension()]
        closures = [closures_dict[c] for c in sorted(closures_dict.keys())]

        builder = FuseMatrixApplyBuilder(spaces, ns, closures)
        utilities = builder.get_utility_kernels()
        
        in_switches = [builder.switch(mats[i], i, name="in") for i in range(len(spaces))]
        out_switches = [builder.switch(reversed_mats[i], i, name="out") for i in range(len(spaces))]

        in_knl = lp.merge([builder.overall("in"), builder.loop_dims("in")] + in_switches + utilities)
        out_knl = lp.merge([builder.overall("out"), builder.loop_dims("out")] + out_switches + utilities)

        # b is modified in the transform functions but the result is written to res and therefore is not needed further.
        transform_in = op3.Function(in_knl, [op3.READ for n in ns] + [op3.WRITE for n in ns] + [op3.READ, op3.RW])
        transform_out = op3.Function(out_knl, [op3.READ for n in ns] + [op3.WRITE for n in ns] + [op3.READ, op3.RW])

        return transform_in, transform_out
    elif fuse_defined_spaces and sum(fuse_matrix_spaces) == 0:
        return None, None
    elif fuse_defined_spaces and sum(fuse_defined_spaces) != sum(fuse_matrix_spaces):
        raise ValueError("If a fuse space is used, all spaces must be fuse spaces")
    else:
        return None, None

