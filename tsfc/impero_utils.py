"""Utilities for building an Impero AST from an ordered list of
terminal Impero operations, and for building any additional data
required for straightforward C code generation.

What this module does is independent of the generated code target.
"""

import collections
import contextlib
import numbers
from functools import singledispatch, singledispatchmethod
from itertools import chain, groupby

import numpy as np
import pytools

from gem import gem, optimise
from gem.flop_count import flops as gem_flops
from gem.node import Memoizer, traversal, collect_refcount

from tsfc import impero as imp, scheduling


# ImperoC is named tuple for C code generation.
#
# Attributes:
#     tree        - Impero AST describing the loop structure and operations
#     temporaries - List of GEM expressions which have assigned temporaries
#     indices     - Indices for declarations and referencing values
ImperoC = collections.namedtuple('ImperoC', ['tree'])


class NoopError(Exception):
    """No operations in the kernel."""
    pass


def preprocess_gem(expressions, replace_delta=True, remove_componenttensors=True):
    """Lower GEM nodes that cannot be translated to C directly."""
    if remove_componenttensors:
        expressions = optimise.remove_componenttensors(expressions)
    if replace_delta:
        expressions = optimise.replace_delta(expressions)
    return expressions


def compile_gem(assignments, prefix_ordering, scalar_type, remove_zeros=False,
                emit_return_accumulate=True):
    r"""
    Compile GEM to Impero.

    Parameters
    ----------
    assignments : collections.abc.Iterable[tuple[gem.node.Node, gem.node.Node]]
        List of (return variable, expression DAG root) pairs.
    prefix_ordering : collections.abc.Iterable[gem.gem.Index]
        Outermost loop indices.
    remove_zeros : bool
        Remove zero assignment to return variables.
    emit_return_accumulate : bool
        Emit ReturnAccumulate nodes (see :func:`~.scheduling.emit_operations`)? If False, split into Accumulate/Return pairs. Set to False if the output tensor of kernels is not guaranteed to be zero on entry.
    """
    # Remove zeros
    if remove_zeros:
        def nonzero(assignment):
            variable, expression = assignment
            return not isinstance(expression, gem.Zero)
        assignments = list(filter(nonzero, assignments))

    # Just the expressions
    expressions = [expression for variable, expression in assignments]

    # Collect indices in a deterministic order
    indices = list(collections.OrderedDict.fromkeys(chain.from_iterable(
        node.index_ordering()
        for node in traversal(expressions)
        if isinstance(node, (gem.Indexed, gem.FlexiblyIndexed))
    )))

    # Build ordered index map
    index_ordering = make_prefix_ordering(indices, prefix_ordering)
    apply_ordering = make_index_orderer(index_ordering)

    get_indices = lambda expr: apply_ordering(expr.free_indices)

    # Build operation ordering
    ops = scheduling.emit_operations(assignments, get_indices, emit_return_accumulate)

    # Empty kernel
    if len(ops) == 0:
        raise NoopError()

    # Drop unnecessary temporaries
    ops = inline_temporaries(expressions, ops)

    # Build Impero AST
    tree = make_loop_tree(ops, get_indices)

    # Collect temporaries
    temporaries = collect_temporaries(tree)

    # Determine declarations
    indices = place_declarations(tree, temporaries, get_indices)

    # I think? means more cleanup
    assert indices.keys() == set(temporaries)
    tree = materialise_temporaries(tree, indices, scalar_type)

    # Prepare ImperoC (Impero AST + other data for code generation)
    # TODO: temporaries no longer needed? indices too?
    return ImperoC(tree)
    return ImperoC(tree, temporaries, indices)


def make_prefix_ordering(indices, prefix_ordering):
    r"""
    Create an ordering of ``indices`` which starts with those
    indices in ``prefix_ordering``.
    """
    # Need to return deterministically ordered indices
    return tuple(prefix_ordering) + tuple(k for k in indices if k not in prefix_ordering)


def make_index_orderer(index_ordering):
    """Returns a function which given a set of indices returns those
    indices in the order as they appear in ``index_ordering``."""
    idx2pos = {idx: pos for pos, idx in enumerate(index_ordering)}

    def apply_ordering(indices):
        return tuple(sorted(indices, key=lambda i: idx2pos[i]))
    return apply_ordering


def inline_temporaries(expressions, ops):
    r"""
    Inline temporaries which could be inlined without blowing up
    the code.

    Parameters
    ----------
    expressions : collections.abc.Iterable[gem.node.Node]
        A multi-root GEM expression DAG, used for reference counting.
    ops : list[tsfc.impero.Terminal]
        Ordered list of Impero terminals.

    Returns
    -------
    list[tsfc.impero.Terminal]
        A filtered ``ops``, without the unnecessary :class:`tsfc.impero.Evaluate`.
    """
    refcount = collect_refcount(expressions)

    candidates = set()  # candidates for inlining
    for op in ops:
        if isinstance(op, imp.Evaluate):
            expr = op.expression
            if expr.shape == () and refcount[expr] == 1:
                candidates.add(expr)

    # Prevent inlining that pulls expressions into inner loops
    for node in traversal(expressions):
        for child in node.children:
            if child in candidates and set(child.free_indices) < set(node.free_indices):
                candidates.remove(child)

    # Filter out candidates
    return [op for op in ops if not (isinstance(op, imp.Evaluate) and op.expression in candidates)]


def collect_temporaries(tree):
    r"""
    Collect GEM expressions to assign to temporaries from a list
    of Impero terminals.
    """
    result = []
    for node in traversal((tree,)):
        # IndexSum temporaries should be added either at Initialise or
        # at Accumulate.  The difference is only in ordering
        # (numbering).  We chose Accumulate here.
        if isinstance(node, imp.Accumulate):
            result.append(node.indexsum)
        elif isinstance(node, imp.Evaluate):
            result.append(node.expression)
    return result


def make_loop_tree(ops, get_indices, level=0):
    r"""
    Create an Impero AST with loops from a list of operations and
    their respective free indices.

    Parameters
    ----------
    ops : list[tsfc.impero.Terminal]
        A list of Impero terminal nodes.
    get_indices : collections.abc.Callable
        Callable mapping from GEM nodes to an ordering of free indices.
    level : int
        Depth of loop nesting.

    Returns
    -------
    tsfc.impero.Node
        Impero AST with loops, without declarations.
    """
    keyfunc = lambda op: op.loop_shape(get_indices)[level:level+1]
    statements = []
    for first_index, op_group in groupby(ops, keyfunc):
        if first_index:
            inner_block = make_loop_tree(op_group, get_indices, level+1)
            statements.append(imp.For(first_index[0], inner_block))
        else:
            statements.extend(op_group)
    # Remove no-op terminals from the tree
    statements = [s for s in statements if not isinstance(s, imp.Noop)]
    return imp.Block(statements)


def place_declarations(tree, temporaries, get_indices):
    r"""
    Determine where and how to declare temporaries for an Impero AST.

    Parameters
    ----------
    tree : tsfc.impero.Node
        Impero AST to determine the declarations for.
    temporaries : collections.abc.Iterable[gem.node.Node]
        List of GEM expressions which are assigned to temporaries.
    get_indices : collections.abc.Callable
        Callable mapping from GEM nodes to an ordering of free indices.
    """
    numbering = {t: n for n, t in enumerate(temporaries)}
    assert len(numbering) == len(temporaries)

    # Collect the total number of temporary references
    total_refcount = collections.Counter()
    for node in traversal((tree,)):
        if isinstance(node, imp.Terminal):
            total_refcount.update(temp_refcount(numbering, node))
    assert set(total_refcount) == set(temporaries)

    # Result
    indices = {}

    @singledispatch
    def recurse(expr, loop_indices):
        r"""
        Visit an Impero AST to collect declarations.

        Parameters
        ----------
        expr : tsfc.impero.Node
            Impero tree node.
        loop_indices : tuple[gem.gem.Index, ...]
            Loop indices (in order) from the outer loops surrounding ``expr``.

        Returns
        -------
        collections.Counter
            :class:`collections.Counter` with the reference counts for each temporary in the subtree whose root is ``expr``.
        """
        return AssertionError("unsupported expression type %s" % type(expr))

    @recurse.register(imp.Terminal)
    def recurse_terminal(expr, loop_indices):
        return temp_refcount(numbering, expr)

    @recurse.register(imp.For)
    def recurse_for(expr, loop_indices):
        return recurse(expr.children[0], loop_indices + (expr.index,))

    @recurse.register(imp.Block)
    def recurse_block(expr, loop_indices):
        # Collect reference counts for the block
        refcount = collections.Counter()
        for statement in expr.children:
            refcount.update(recurse(statement, loop_indices))

        # Visit :class:`collections.Counter` in deterministic order
        for e in sorted(refcount.keys(), key=lambda t: numbering[t]):
            if refcount[e] == total_refcount[e]:
                # If all references are within this block, then this
                # block is the right place to declare the temporary.
                assert loop_indices == get_indices(e)[:len(loop_indices)]
                indices[e] = get_indices(e)[len(loop_indices):]
                # Remove expression from the ``refcount`` so it will
                # not be declared again.
                del refcount[e]
        return refcount

    # Populate result
    remainder = recurse(tree, ())
    assert not remainder

    return indices


def materialise_temporaries(insn, temp_indices, scalar_type):
    visitor = TemporaryMaterialiser(temp_indices, scalar_type)
    new_insn = visitor(insn)
    unused = set(visitor.temporaries.keys()).difference(visitor.used)
    assert not unused, (
        "All temporaries that we create must be used inside another expression, "
        f"found {unused} remaining"
    )
    return new_insn


class TemporaryMaterialiser:
    def __init__(self, temp_indices, scalar_type):
        self.temp_indices = temp_indices  # needed at all?
        self.scalar_type = scalar_type

        self.name_gen = pytools.UniqueNameGenerator()
        self.temporaries = {}
        self.used = set()
        super().__init__()

    @singledispatchmethod
    def __call__(self, insn):
        raise TypeError(f"dont know for {type(insn).__name__}")

    @__call__.register
    def _(self, block: imp.Block) -> imp.Block:
        return block.reconstruct((self(c) for c in block.children))

    @__call__.register
    def _(self, for_: imp.For) -> imp.For:
        return for_.reconstruct(self(for_.statement))

    @__call__.register
    def _(self, evaluate: imp.Evaluate) -> imp.For | imp.Assignment:
        orig_expr = evaluate.expression
        expr = self._replace(orig_expr)
        if isinstance(expr, gem.Temporary):
            # RHS is already a temporary. No value in emitting the redundant
            # assignment temp2 <- temp1.
            return imp.Block([])

        temp = self._make_temp_for_expr(orig_expr, "eval")
        if isinstance(expr, gem.ListTensor):
            assigns = []
            for ii, subexpr in np.ndenumerate(expr.array):
                assign = imp.Assignment(temp[ii], subexpr)
                assigns.append(assign)
            return imp.Block(assigns)
        else:
            if isinstance(expr, gem.Inverse | gem.Solve):
                try:
                    flop_count = gem_flops(expr, self.temporaries)
                except (ValueError, TypeError):
                    flop_count = None
                if isinstance(expr, gem.Inverse):
                    return imp.Call("inverse", temp, expr.tensor, flop_count=flop_count)
                else:
                    return imp.Call("solve", temp, expr.A, expr.B, flop_count=flop_count)
            elif isinstance(expr, gem.ComponentTensor):
                insn = imp.Assignment(temp[expr.multiindex], expr.expression)
                for idx in reversed(expr.multiindex):
                    insn = imp.For(idx, imp.Block([insn]))
                return insn
            else:
                return imp.Assignment(temp, expr)

    @__call__.register
    def _(self, init: imp.Initialise) -> imp.Initialise:
        temp = self._make_temp_for_expr(init.indexsum, "acc")
        return imp.Assignment(temp, gem.Literal(0))

    @__call__.register
    def _(self, ret: imp.Return) -> imp.Return:
        assert ret.variable not in self.temporaries, \
            "Cannot replace LHS with a temporary"
        var = self._replace(ret.variable)
        expr = self._replace(ret.expression)
        return type(ret)(var, expr)

    @__call__.register
    def _(self, acc: imp.Accumulate):
        rhs = self._replace(acc.indexsum.summand)
        lhs = self.temporaries[acc.indexsum]
        return imp.Assignment(lhs, lhs+rhs)

    @__call__.register
    def _(self, acc: imp.ReturnAccumulate) -> imp.Return:
        assert acc.variable not in self.temporaries, \
            "Cannot replace LHS with a temporary"
        var = self._replace(acc.variable)
        expr = self._replace(acc.indexsum.summand)
        return imp.Assignment(var, var+expr)

    def _replace(self, expr):
        new_expr, used = replace(expr, self.temporaries, return_used=True)
        self.used.update(used)
        return new_expr

    def _make_temp_for_expr(self, expr, prefix: str):
        (_, dtype), = assign_dtypes([expr], self.scalar_type)
        loop_idxs = self.temp_indices[expr]
        shape = tuple(i.extent for i in loop_idxs) + expr.shape
        temp = gem.Temporary(self.name_gen(prefix),
                             shape=shape,
                             dtype=dtype)
        indexed_temp = gem.partial_indexed(temp, loop_idxs)
        self.temporaries[expr] = indexed_temp
        return indexed_temp


def temp_refcount(temporaries, op):
    r"""
    Collect the number of times temporaries are referenced when
    generating code for an Impero terminal.

    Parameters
    ----------
    temporaries : collections.abc.Iterable[gem.node.Node]
        Set of temporaries.
    op : tsfc.impero.Terminal
        Impero terminal.

    Returns
    -------
    collections.Counter
        :class:`collections.Counter` object mapping some of elements from ``temporaries`` to the number of times they will be referenced from ``op``.
    """
    counter = collections.Counter()

    def recurse(o):
        """Traverses expression until reaching temporaries, counting
        temporary references."""
        if o in temporaries:
            counter[o] += 1
        else:
            for c in o.children:
                recurse(c)

    def recurse_top(o):
        """Traverses expression until reaching temporaries, counting
        temporary references. Always descends into children at least
        once, even when the root is a temporary."""
        if o in temporaries:
            counter[o] += 1
        for c in o.children:
            recurse(c)

    if isinstance(op, imp.Initialise):
        counter[op.indexsum] += 1
    elif isinstance(op, imp.Accumulate):
        recurse_top(op.indexsum)
    elif isinstance(op, imp.Evaluate):
        recurse_top(op.expression)
    elif isinstance(op, imp.Return):
        recurse(op.expression)
    elif isinstance(op, imp.ReturnAccumulate):
        recurse(op.indexsum.children[0])
    elif isinstance(op, imp.Noop):
        pass
    else:
        raise AssertionError("unhandled operation: %s" % type(op))

    return counter


def replace(insn, replace_map, *, return_used: bool = False):
    replacer = Replacer(replace_map)
    replaced = replacer(insn)
    return (replaced, replacer.used) if return_used else replaced


class Replacer:
    def __init__(self, replace_map):
        self.replace_map = replace_map
        self.used = set()

    def __call__(self, expr):
        try:
            replaced = self.replace_map[expr]
        except KeyError:
            return self.process(expr)
        else:
            self.used.add(expr)
            return replaced

    @singledispatchmethod
    def process(self, insn):
        raise TypeError("huh, ", type(insn).__name__)

    @process.register(numbers.Number)
    @process.register(gem.Terminal)
    @process.register(gem.Index)
    def _(self, obj, /):
        return obj

    @process.register
    def _(self, vi: gem.VariableIndex, /):
        return type(vi)(self(vi.expression))

    @process.register
    def _(self, node: gem.Node, /):
        if hasattr(node, "multiindex"):
            raise NotImplementedError(type(node).__name__)
        return node.reconstruct(*(self(c) for c in node.children))

    @process.register
    def _(self, ct: gem.ComponentTensor):
        new_expr = self(ct.expression)
        new_ii = tuple(self(i) for i in ct.multiindex)
        return type(ct)(new_expr, new_ii)

    @process.register
    def _(self, lt: gem.ListTensor):
        return lt.reconstruct([self(c) for c in lt.children])

    @process.register
    def _(self, indexed: gem.Indexed):
        new_agg = self(indexed.aggregate)
        new_ii = tuple(self(i) for i in indexed.multiindex)
        return type(indexed)(new_agg, new_ii)

    @process.register
    def _(self, indexed: gem.FlexiblyIndexed, /):
        new_var = self(indexed.variable)
        new_dim2idxs = []
        for per_axis in indexed.dim2idxs:
            new_per_axis = [per_axis[0]]  # first entry is an offset
            for entries in per_axis[1:]:
                new_per_axis.append(
                    tuple((self(idx), self(stride)) for idx, stride in entries)
                )
            new_dim2idxs.append(tuple(new_per_axis))
        return type(indexed)(new_var, new_dim2idxs)

    @process.register
    def _(self, indexsum: gem.IndexSum):
        new_ii = tuple(self(i) for i in indexed.multiindex)
        return type(indexsum)(self(indexsum.summand), new_ii)


@singledispatch
def _assign_dtype(expression, self):
    return set.union(*map(self, expression.children))


@_assign_dtype.register(gem.Terminal)
def _assign_dtype_terminal(expression, self):
    return {expression.dtype or self.scalar_type}


@_assign_dtype.register(gem.Variable)
def _assign_dtype_variable(expression, self):
    return {expression.dtype or self.scalar_type}


@_assign_dtype.register(gem.Zero)
@_assign_dtype.register(gem.Identity)
@_assign_dtype.register(gem.Delta)
def _assign_dtype_real(expression, self):
    return {expression.dtype or self.real_type}


@_assign_dtype.register(gem.Literal)
def _assign_dtype_identity(expression, self):
    return {expression.array.dtype}


@_assign_dtype.register(gem.Power)
def _assign_dtype_power(expression, self):
    # Conservative
    return {expression.dtype or self.scalar_type}


@_assign_dtype.register(gem.MathFunction)
def _assign_dtype_mathfunction(expression, self):
    if expression.name in {"abs", "real", "imag"}:
        return {expression.dtype or self.real_type}
    elif expression.name == "sqrt":
        return {expression.dtype or self.scalar_type}
    else:
        return set.union(*map(self, expression.children))


@_assign_dtype.register(gem.MinValue)
@_assign_dtype.register(gem.MaxValue)
def _assign_dtype_minmax(expression, self):
    # UFL did correctness checking
    return {expression.dtype or self.real_type}


@_assign_dtype.register(gem.Conditional)
def _assign_dtype_conditional(expression, self):
    return set.union(*map(self, expression.children[1:]))


@_assign_dtype.register(gem.Comparison)
@_assign_dtype.register(gem.LogicalNot)
@_assign_dtype.register(gem.LogicalAnd)
@_assign_dtype.register(gem.LogicalOr)
def _assign_dtype_logical(expression, self):
    return {expression.dtype or np.int8}


def assign_dtypes(expressions, scalar_type):
    """
    Assign numpy data types to expressions.

    Used for declaring temporaries when converting from Impero to lower level code.

    Parameters
    ----------
    expressions : collections.abc.Iterable[gem.node.Node]
        List of GEM expressions.
    scalar_type : :data:`numpy.typing.DTypeLike`
        Default scalar type.

    Returns
    -------
    list[tuple[gem.node.Node, numpy.dtype]]
        List of tuples (expression, dtype).
    """
    mapper = Memoizer(_assign_dtype)
    mapper.scalar_type = scalar_type
    mapper.real_type = np.finfo(scalar_type).dtype
    return [(e, np.result_type(*mapper(e))) for e in expressions]
