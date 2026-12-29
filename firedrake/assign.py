from __future__ import annotations

import enum
import functools
import types
import warnings
from functools import cached_property
from typing import TYPE_CHECKING, Any, Callable, Hashable

import numpy as np
from mpi4py import MPI

from pyadjoint.tape import annotate_tape
import pyop3 as op3
from pyop3.expr.visitors import evaluate_arraywise
from pyop3.mpi import temp_internal_comm
import ufl.classes
from ufl.constantvalue import as_ufl
from ufl.corealg.dag_traverser import DAGTraverser

from firedrake.cofunction import Cofunction
from firedrake.constant import Constant
from firedrake.function import Function
from firedrake.functionspaceimpl import WithGeometryBase, is_mixed
from firedrake.mesh import MeshLoopIndex
from firedrake.pack import pack
from firedrake.petsc import PETSc
from firedrake.ufl_expr import extract_domains
from firedrake.utils import IntType

if TYPE_CHECKING:
    from pyop3.types import *


def _same_layout(V: WithGeometryBase, W: WithGeometryBase) -> bool:
    """Check whether two spaces use the same ordering of nodes.

    Parameters
    ----------
    V, W : firedrake.functionspaceimpl.WithGeometryBase
        The spaces to compare.

    Returns
    -------
    bool
        Whether the assignment can use the source data directly.
    """
    return (V.mesh() == W.mesh() and V.ufl_element() == W.ufl_element()
            and all(v.boundary_set == w.boundary_set for v, w in zip(V, W, strict=True)))


class AssignExprBuilder(DAGTraverser):
    """Build a PyOP3 expression in the layout of the assignee.

    Parameters
    ----------
    function_space : firedrake.functionspaceimpl.WithGeometryBase
        The space of the assignee.
    """

    def __init__(self, function_space: WithGeometryBase) -> None:
        self.function_space = function_space
        self.transfers: list[tuple[PETSc.SF, op3.Dat, op3.Dat]] = []
        self.full_coverage = False
        self.array_assign_safe = True
        super().__init__()

    @functools.singledispatchmethod
    def process(self, *args, **kwargs):
        super().process(*args, **kwargs)

    @process.register
    def _(self, func: Function | Cofunction, /) -> tuple[op3.Dat | op3.Scalar, bool]:
        """Return the operand and record any transfer that it requires.

        Parameters
        ----------
        func : firedrake.function.Function | firedrake.cofunction.Cofunction
            The operand to represent in the space of the assignee.

        Returns
        -------
        pyop3.expr.tensor.dat.Dat | pyop3.expr.Scalar
            The operand in the PyOP3 expression.
        bool
            Whether the operand varies from node to node.
        """
        if func.ufl_element().family() == "Real":
            if not func.ufl_shape:
                return op3.Scalar(func.dat.global_data.item()), False
            axes = op3.AxisTree.from_iterable(func.function_space().shape or (1,))
            return op3.Dat(axes, data=func.dat.global_data), False

        V = self.function_space
        W = func.function_space()
        if _same_layout(V, W):
            self.full_coverage = True
            return func.dat, True

        if is_mixed(V) or is_mixed(W):
            # A mixed space has a separate section for each field. Let
            # PyOP3 match the fields and their boundary constraints.
            if V.mesh() != W.mesh() or V.ufl_element() != W.ufl_element():
                raise ValueError("Mixed assignment requires the same mesh and element")
            self.array_assign_safe = False
            return func.dat, True

        sf = V.topological._submesh_dof_sf(W.topological)
        # Each operand contributes zero at nodes that its restriction omits.
        mapped = V.make_dat(valuetype=func.dat.dtype)
        self.transfers.append((sf, func.dat, mapped))
        return mapped, True

    @process.register(Constant)
    def _(self, const) -> tuple[op3.Dat, bool, bool]:
        return const.dat, False

    @process.register(ufl.classes.ScalarValue)
    def _(self, num) -> NumberT:
        return num.value(), False

    @process.register(ufl.classes.Zero)
    def _(self, zero) -> NumberT:
        return 0, False

    @process.register
    @DAGTraverser.postorder
    def _(self, _: ufl.classes.Product, a, b):
        a_expr, a_is_vector = a
        b_expr, b_is_vector = b

        if a_is_vector and b_is_vector:
            raise ValueError("Expressions containing the product of two vector-valued "
                             "subexpressions cannot be used for assignment. Consider using "
                             "interpolate instead.")

        return a_expr * b_expr, a_is_vector or b_is_vector

    @process.register(ufl.classes.Division)
    @DAGTraverser.postorder
    def _(self, o, a, b):
        a_expr, a_is_vector = a
        b_expr, b_is_vector = b

        if b_is_vector:
            raise ValueError("Expressions involving division by a vector-valued subexpression "
                             "cannot be used for assignment. Consider using interpolate instead.")

        return a_expr / b_expr, a_is_vector

    @process.register
    @DAGTraverser.postorder
    def _(self, _: ufl.classes.Sum, a, b):
        a_expr, a_is_vector = a
        b_expr, b_is_vector = b

        return a_expr + b_expr, a_is_vector or b_is_vector

    @process.register
    @DAGTraverser.postorder
    def _(self, _: ufl.classes.Power, a, b):
        a_expr, a_is_vector = a
        b_expr, b_is_vector = b
        assert not a_is_vector and not b_is_vector, "Only valid if a and b are scalars"
        return a_expr ** b_expr, False

    @process.register
    @DAGTraverser.postorder
    def _(self, _: ufl.classes.Abs, a):
        a_expr, is_vector = a
        return abs(a_expr), is_vector

    @process.register
    def _(self, _: ufl.classes.MultiIndex):
        # never used by parent types
        pass

    @process.register
    @DAGTraverser.postorder
    def _(self, _: ufl.classes.Indexed, a, ii):
        return a

    @process.register
    @DAGTraverser.postorder
    def _(self, _: ufl.classes.ComponentTensor, a, ii):
        return a


class AssignmentMode(enum.Enum):
    STANDARD = enum.auto()
    IADD = enum.auto()
    ISUB = enum.auto()
    IMUL = enum.auto()
    IDIV = enum.auto()


class Assigner:
    """Class performing pointwise assignment of an expression to a function or a cofunction.

    Parameters
    ----------
    assignee : firedrake.function.Function | firedrake.cofunction.Cofunction
        Function or cofunction being assigned to.
    expression : ufl.core.expr.Expr | ufl.form.BaseForm
        Expression to be assigned.
    subset : pyop3.index_tree.tree.Slice | firedrake.mesh.topology.MeshLoopIndex | int | types.EllipsisType
        A node subset, a loop over cells, or a cell subdomain ID.
    mode : firedrake.assign.AssignmentMode
        The assignment mode (standard, iadd, isub, imul or idiv).
    allow_missing_dofs : bool
        Permit assignment between objects with mismatching nodes. If `True` then
        assignee nodes with no matching assigner nodes are ignored.
    """
    def __init__(
        self,
        assignee: Function | Cofunction,
        expression: ufl.core.expr.Expr | ufl.form.BaseForm,
        subset: op3.Slice | MeshLoopIndex | int | types.EllipsisType = Ellipsis,
        *,
        mode: AssignmentMode = AssignmentMode.STANDARD,
        allow_missing_dofs: bool = False,
    ):
        self.assignee = assignee
        self.expression = as_ufl(expression)
        self.subset = assignment_subset(subset, assignee.function_space())
        self.mode = mode
        self.allow_missing_dofs = allow_missing_dofs

    @PETSc.Log.EventDecorator()
    def assign(self, allow_missing_dofs: bool | None = None):
        """Perform the assignment.

        Parameters
        ----------
        allow_missing_dofs : bool | None
            Deprecated option. See the `Assigner` constructor instead.
        """
        if annotate_tape():
            raise NotImplementedError(
                "Taping with explicit Assigner objects is not supported yet. "
                "Use Function.assign instead."
            )
        if allow_missing_dofs is not None:
            warnings.warn(
                "The 'allow_missing_dofs' option should be passed to the "
                "Assigner constructor. It is ignored here."
            )
        self._assign_op()

    @cached_property
    def _assign_op(self) -> Callable[[], None]:
        # Write a bare number with the eager assignment, because generated code
        # contains the value of the number and every new value would need new
        # code.
        if self.mode == AssignmentMode.STANDARD and isinstance(self.expression, ufl.classes.ScalarValue):
            lhs = self.assignee.dat[self.subset]
            return functools.partial(lhs.assign, self.expression.value(), eager=True)

        # Reuse the assignment built for an earlier call with the same subset
        # and the same expression structure, and call it with the dats of this
        # call. Transfers need the original dats. Also skip distinct dats
        # that share a buffer because only one of their intents would apply.
        if self.subset is not Ellipsis:
            dats = {self.assignee.dat: 0}
            structure = _expression_structure(self.expression, dats, self.assignee.function_space())
            if structure is not None and len({dat.buffer for dat in dats}) == len(dats):
                key = (self.subset, self.mode, structure, tuple((dat.axes, dat.dtype) for dat in dats))
                assignment, names = self._cached_assignment(key, tuple(dats))
                return functools.partial(assignment, **dict(zip(names, dats)))

        return self._build_assign_op()

    # Hold the cache on the topological space of the assignee, so that all
    # functions and cofunctions of the space share it.
    @op3.cache.cached_on(
        lambda self, key, dats: self.assignee.function_space().topological,
        get_key=lambda self, key, dats: key,
        make_cache=lambda: op3.cache.LRUCache(16),
    )
    def _cached_assignment(self, key: tuple, dats: tuple[op3.Dat, ...]) -> tuple[op3.Assignment, tuple[str, ...]]:
        """Build the subset assignment with placeholder dats.

        The assignment uses placeholders in place of the dats of this call, so
        that the cache does not keep the functions alive.

        Parameters
        ----------
        key : tuple
            The cache key.
        dats : tuple[pyop3.expr.tensor.dat.Dat, ...]
            The dats of the assignee and of the expression.

        Returns
        -------
        tuple[pyop3.insn.base.Assignment, tuple[str, ...]]
            The assignment, and the name of the placeholder of each dat in
            ``dats`` for the keyword arguments of a call.
        """
        placeholders = {dat: op3.Dat.zeros_like(dat, prefix="placeholder") for dat in dats}
        assignment = self._build_assign_op(placeholders)
        return assignment, tuple(p.name for p in placeholders.values())

    def _assign_with_transfers(self, builder: AssignExprBuilder, expr: ExpressionT) -> Callable[[], None]:
        """Map each operand before evaluating the expression at shared nodes.

        Parameters
        ----------
        builder : firedrake.assign.AssignExprBuilder
            The transfers and coverage of the operands.
        expr : pyop3.types.ExpressionT
            The expression in the layout of the assignee.

        Returns
        -------
        collections.abc.Callable
            The operation that transfers and combines the operands.
        """
        V = self.assignee.function_space()
        if self.mode != AssignmentMode.STANDARD and any(mesh not in V.mesh() for mesh in extract_domains(self.expression)):
            raise NotImplementedError("Augmented assignment across submeshes is not supported")

        nowned = V.axes.owned.local_size // V.block_size
        # A node needs a value from at least one operand. Each star forest
        # has one leaf per shared degree of freedom, including all components.
        covered = np.full(nowned, builder.full_coverage)
        for sf, _, _ in builder.transfers:
            _, leaves, _ = sf.getGraph()
            covered[leaves // V.block_size] = True

        selected = np.zeros(V.nodes.local_size, dtype=bool)
        selected[V.nodes[self.subset].buffer_slice(include_ghosts=True)] = True
        selected = selected[:nowned]
        if not self.allow_missing_dofs:
            with temp_internal_comm(V.comm) as comm:
                if comm.allreduce(bool((selected & ~covered).any()), op=MPI.LOR):
                    raise ValueError("Unmatched assignee nodes require allow_missing_dofs=True")
        nodes = np.flatnonzero(selected & covered)

        def assign_op() -> None:
            for sf, source, mapped in builder.transfers:
                unit, _ = op3.dtypes.get_mpi_dtype(source.dtype)
                src = source.data_ro_with_halos
                dst = mapped.data_wo_with_halos
                sf.bcastBegin(unit, src, dst, MPI.REPLACE)
                sf.bcastEnd(unit, src, dst, MPI.REPLACE)
            values = evaluate_arraywise(expr)
            self.assignee.dat.data_rw_with_halos[nodes] = values[nodes]

        return assign_op

    def _build_assign_op(self, placeholders: dict[op3.Dat, op3.Dat] | None = None) -> Callable[[], None]:
        """Build the operation that performs the assignment.

        Parameters
        ----------
        placeholders : dict[pyop3.expr.tensor.dat.Dat, pyop3.expr.tensor.dat.Dat] | None
            Dats that replace the dats of the assignee and of the expression.
        """
        op3_assignee = self.assignee.dat[self.subset]
        expr_builder = AssignExprBuilder(self.assignee.function_space())
        op3_expr, _ = expr_builder(self.expression)

        if placeholders is not None:
            op3_assignee = placeholders[self.assignee.dat][self.subset]
            op3_expr = op3.replace(op3_expr, placeholders)

        match self.mode:
            case AssignmentMode.STANDARD:
                pass
            case AssignmentMode.IADD:
                op3_expr = op3_assignee + op3_expr
            case AssignmentMode.ISUB:
                op3_expr = op3_assignee - op3_expr
            case AssignmentMode.IMUL:
                op3_expr = op3_assignee * op3_expr
            case AssignmentMode.IDIV:
                op3_expr = op3_assignee / op3_expr
            case _:
                raise NotImplementedError

        if expr_builder.transfers:
            return self._assign_with_transfers(expr_builder, op3_expr)

        if self.subset is Ellipsis and expr_builder.array_assign_safe:
            # TODO: This is technically less efficient than the compile strategy
            # for repeated use. This should be exposed to the user.
            def assign_op() -> None:
                op3_assignee.assign(op3_expr, eager=True, eager_strategy="array")

        else:
            assign_op = op3_assignee.assign(op3_expr, _weakref=False)

        return assign_op


def _expression_structure(
    expr: ufl.core.expr.Expr, dats: dict[op3.Dat, int], target: WithGeometryBase,
) -> Hashable | None:
    """Return the structure of an expression for the cache key of `Assigner`.

    Parameters
    ----------
    expr : ufl.core.expr.Expr
        The expression.
    dats : dict[pyop3.expr.tensor.dat.Dat, int]
        The dats found so far, each mapped to its position. This function adds
        the dats of the functions and constants in ``expr``.
    target : firedrake.functionspaceimpl.WithGeometryBase
        The space of the assignee.

    Returns
    -------
    collections.abc.Hashable | None
        The expression with each function and constant replaced by the
        position of its dat, or `None` if the assignment cannot be cached.
    """
    if isinstance(expr, (Function, Cofunction)):
        if expr.ufl_element().family() == "Real" or not _same_layout(target, expr.function_space()):
            return None
    if isinstance(expr, (Function, Cofunction, Constant)):
        # Tag the position so that it cannot compare equal to a number
        return ("dat", dats.setdefault(expr.dat, len(dats)))
    elif isinstance(expr, ufl.classes.MultiIndex):
        # AssignExprBuilder does not use the indices
        return ()
    elif not expr.ufl_operands:
        return expr
    else:
        operands = tuple(_expression_structure(op, dats, target) for op in expr.ufl_operands)
        return None if None in operands else (type(expr), *operands)


def assignment_subset(subset: Any, V: WithGeometryBase) -> op3.Slice | types.EllipsisType:
    """Return the nodes to update on each rank.

    Parameters
    ----------
    subset : object
        A node subset, a loop over cells, or a cell subdomain ID.
    V : firedrake.functionspaceimpl.WithGeometryBase
        The space of the assignee.

    Returns
    -------
    pyop3.index_tree.tree.Slice | types.EllipsisType
        The nodes to update.
    """
    if isinstance(subset, int):
        subset = V.mesh().iter("cell", subset)
    if isinstance(subset, MeshLoopIndex):
        if subset.integral_type != "cell" or subset.mesh.topology is not V.mesh().topology:
            raise ValueError("The subset must select cells of the assignee mesh")
        return _shared_nodes(V, subset)
    subset = parse_subset(subset)
    if isinstance(subset, op3.Slice) and subset.axis == "nodes":
        return _shared_nodes(V, subset)
    return subset


@op3.cache.cached_on(
    lambda V, subset: V.topological,
    get_key=lambda V, subset: subset,
    make_cache=lambda: op3.cache.LRUCache(16),
)
def _shared_nodes(V: WithGeometryBase, subset: op3.Index) -> op3.Slice:
    """Include a node on all ranks if any rank selects it.

    Parameters
    ----------
    V : firedrake.functionspaceimpl.WithGeometryBase
        The space of the assignee.
    subset : pyop3.index_tree.tree.Index
        The local selection of nodes or cells.

    Returns
    -------
    pyop3.index_tree.tree.Slice
        The union of the selections on all ranks.
    """
    # Reduce the markers to the owners because a rank can select a node
    # that it holds only as a ghost.
    if isinstance(subset, MeshLoopIndex):
        marker = V.make_dat(valuetype=IntType)
        op3.loop(subset, pack(marker, subset, V).assign(1, mode="max"), eager=True)
    else:
        marker = op3.Dat.zeros(V.nodes, dtype=IntType)
        node = V.nodes[subset].iter()
        op3.loop(node, marker[node].assign(1, mode="max"), eager=True)
    marked = marker.data_ro_with_halos.reshape(-1, marker.axes.block_size)
    return parse_subset(np.flatnonzero(marked.any(axis=1)))


@functools.singledispatch
def parse_subset(obj: Any) -> op3.Slice | types.EllipsisType:
    raise TypeError


@parse_subset.register
def _(slice_: op3.Slice | op3.IndexTree) -> op3.Slice:
    return slice_


@parse_subset.register
def _(ellipsis: types.EllipsisType) -> types.EllipsisType:
    return ellipsis


@parse_subset.register
def _(none: None) -> types.EllipsisType:
    return Ellipsis


@parse_subset.register
def _(subset: op3.SubsetSliceComponent) -> op3.Slice:
    return op3.Slice("nodes", [subset])


@parse_subset.register(list)
@parse_subset.register(tuple)
@parse_subset.register(np.ndarray)
def _(subset: list | tuple | np.ndarray) -> op3.Slice:
    subset_dat = op3.Dat.from_sequence(subset, dtype=IntType)
    subset = op3.SubsetSliceComponent(None, subset_dat)
    return parse_subset(subset)
