"""Utilities for building an Impero AST from an ordered list of
terminal Impero operations, and for building any additional data
required for straightforward C code generation.

What this module does is independent of the generated code target.
"""

import collections
from collections.abc import Mapping
from functools import singledispatch, singledispatchmethod
from itertools import chain, groupby

import numpy as np
import numpy.typing as npt
import pytools

import gem
from gem.flop_count import flops as gem_flops
from gem.node import Memoizer, collect_refcount, post_traversal, traversal, traversal_children

from tsfc import impero as imp, scheduling


class NoopError(Exception):
    """No operations in the kernel."""
    pass


def preprocess_gem(expressions, replace_delta=True, remove_componenttensors=True):
    """Lower GEM nodes that cannot be translated to C directly."""
    if remove_componenttensors:
        expressions = gem.optimise.remove_componenttensors(expressions)
    if replace_delta:
        expressions = gem.optimise.replace_delta(expressions)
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
    scalar_type : :data:`numpy.typing.DTypeLike`
        The scalar type. Used in cases where the type is not yet known.
    remove_zeros : bool
        Remove zero assignment to return variables.
    emit_return_accumulate : bool
        Emit ReturnAccumulate nodes (see :func:`~.scheduling.emit_operations`)? If False, split into Accumulate/Return pairs. Set to False if the output tensor of kernels is not guaranteed to be zero on entry.

    Returns
    -------
    tsfc.impero.Node
        The Impero operations.
    """
    if remove_zeros:
        def nonzero(assignment):
            variable, expression = assignment
            return not isinstance(expression, gem.Zero)
        assignments = list(filter(nonzero, assignments))

    # Include both sides of each assignment. An output can have indirect
    # indices or loops over which the right-hand side is constant.
    expressions = list(chain.from_iterable(assignments))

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
    output_indices = {i for variable, _ in assignments for i in variable.free_indices}

    def get_loop_indices(expr: gem.Node) -> tuple[gem.Index, ...]:
        r"""
        Return the indices of the loops that evaluate an expression.

        For a ``ComponentTensor``, also return the indices that it binds,
        unless an output uses them. The loop tree then holds the loops over
        those indices, and several tensors can share these loops and the
        scalar work in them. If an output used the same indices, the loops
        of the output would fuse with the loops of the tensor, and the output
        would read the tensor before all of its entries are set.

        Parameters
        ----------
        expr : gem.gem.Node
            The expression to evaluate.

        Returns
        -------
        tuple[gem.gem.Index, ...]
            The loop indices, outermost first.
        """
        indices = expr.free_indices
        if (isinstance(expr, gem.ComponentTensor)
                and output_indices.isdisjoint(expr.multiindex)):
            indices = (*indices, *expr.multiindex)
        return apply_ordering(indices)

    # Build operation ordering
    ops = scheduling.emit_operations(
        assignments, get_loop_indices, emit_return_accumulate)

    # Empty kernel
    if len(ops) == 0:
        raise NoopError()

    # Drop unnecessary temporaries
    ops = inline_temporaries(expressions, ops)

    # Build Impero AST
    tree = make_loop_tree(ops, get_loop_indices)

    # Collect temporary indices
    temporaries = collect_temporaries(tree)
    indices = place_declarations(tree, temporaries, get_indices)
    assert indices.keys() == set(temporaries)

    tree = materialise_temporaries(tree, indices, scalar_type)

    return tree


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


def inline_temporaries(expressions: list[gem.Node], ops: list[imp.Terminal]) -> list[imp.Terminal]:
    r"""
    Inline scalar expressions that are used once and views of sums.

    Parameters
    ----------
    expressions : list[gem.gem.Node]
        The expressions to evaluate.
    ops : list[tsfc.impero.Terminal]
        Ordered list of Impero terminals.

    Returns
    -------
    list[tsfc.impero.Terminal]
        A filtered ``ops``, without the unnecessary :class:`tsfc.impero.Evaluate`.
    """
    refcount = collect_refcount(expressions)

    candidates = set()
    views = set()
    for op in ops:
        if isinstance(op, imp.Evaluate):
            expr = op.expression
            if expr.shape == () and refcount[expr] == 1:
                candidates.add(expr)
            elif isinstance(expr, gem.ComponentTensor) and isinstance(expr.children[0], gem.IndexSum):
                views.add(expr)

    # Prevent inlining that pulls expressions into inner loops.
    for node in traversal(expressions):
        for child in traversal_children(node):
            if child in candidates and set(child.free_indices) < set(node.free_indices):
                candidates.remove(child)

    if views:
        # A component tensor of a sum can use the storage of the sum.
        # Follow each read through the inlined expressions to find the
        # loops in which it takes place.
        loops = collections.defaultdict(set)
        stored = set()
        for op in ops:
            if isinstance(op, imp.Return):
                loops[op.expression].update(op.variable.free_indices)
            elif isinstance(op, imp.Evaluate) and op.expression not in candidates:
                expr = op.expression
                stored.add(expr)
                loops[expr].update(expr.free_indices)
                if isinstance(expr, gem.ComponentTensor):
                    loops[expr].update(expr.multiindex)
            elif isinstance(op, (imp.Accumulate, imp.ReturnAccumulate)):
                stored.add(op.indexsum)
                loops[op.indexsum].update(op.indexsum.children[0].free_indices)

        for node in reversed(list(post_traversal(expressions))):
            for child in traversal_children(node):
                if child in views:
                    # In a loop over i, the sum for T[i] cannot supply
                    # T[j] or the whole tensor T.
                    if not isinstance(node, gem.Indexed):
                        views.remove(child)
                    elif node.multiindex != child.multiindex and not loops[node].isdisjoint(child.multiindex):
                        views.remove(child)
                if child not in stored:
                    loops[child].update(loops[node])
        candidates.update(views)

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

    # Count each occurrence of an Impero statement. The GEM traversal
    # would count equal subtrees only once.
    total_refcount = collections.Counter()
    pending = [tree]
    while pending:
        node = pending.pop()
        if isinstance(node, imp.Terminal):
            total_refcount.update(temp_refcount(numbering, node))
        else:
            pending.extend(reversed(node.children))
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


def materialise_temporaries(
    insn: imp.Node,
    temp_indices: Mapping,
    scalar_type: npt.DTypeLike,
) -> imp.Node:
    """Replace tricky Impero nodes with assignments.

    This function traverses the Impero and replaces nodes that are difficult
    to generate code for (e.g. :class:`tsfc.impero.Evaluate`) and replaces
    them with :class:`tsfc.impero.Assignment`. GEM temporaries are spawned
    to make everything work.

    Parameters
    ----------
    insn : tsfc.impero.Node
        The input Impero AST.
    temp_indices : Mapping
        Mapping between GEM expressions and the loops that they exist inside.
    scalar_type : :data:`numpy.typing.DTypeLike`
        The scalar type.

    Returns
    -------
    tsfc.impero.Node
        The processed Impero AST.

    """
    visitor = TemporaryMaterialiser(temp_indices, scalar_type)
    new_insn = visitor(insn)
    unused = set(visitor.temporaries.keys()).difference(visitor.used_temporaries)
    assert not unused, (
        "All temporaries that we create must be used inside another expression, "
        f"found {unused} remaining"
    )
    return new_insn


class TemporaryMaterialiser:
    def __init__(self, temp_indices, scalar_type):
        self.temp_indices = temp_indices
        self.scalar_type = scalar_type

        self.name_gen = pytools.UniqueNameGenerator()
        self.temporaries = {}
        self.used_temporaries = set()
        self.active_indices = []

    @singledispatchmethod
    def __call__(self, insn, /):
        raise TypeError(f"Do not know what to do for {type(insn).__name__}")

    @__call__.register
    def _(self, block: imp.Block, /) -> imp.Block:
        return block.reconstruct((self(c) for c in block.children))

    @__call__.register
    def _(self, for_: imp.For, /) -> imp.For:
        self.active_indices.append(for_.index)
        statement = self(for_.statement)
        self.active_indices.pop()
        return for_.reconstruct(statement)

    @__call__.register
    def _(self, evaluate: imp.Evaluate, /) -> imp.Node:
        orig_expr = evaluate.expression
        if (isinstance(orig_expr, gem.ComponentTensor)
                and not set(self.active_indices).isdisjoint(orig_expr.multiindex)):
            # A temporary in the body can be local to an enclosing loop over
            # the axes of this tensor. Replace only the body, because it might
            # no longer depend on these axes.
            body = self._replace(orig_expr.expression)
            temp = self._make_temp_for_expr(orig_expr, "eval")
            return self._assign_entries(temp, orig_expr.multiindex, body)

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
                # Impero treats function calls as black boxes with unknown
                # FLOP counts. Therefore the FLOP count must be passed in to
                # the constructor explicitly if known.
                # Since we only know how to compute the FLOP count for some
                # of the tensors that get passed to gem.Inverse/gem.Solve, we
                # use a try/except block. This is fine until a user directly
                # requests the FLOP count for an AST containing such an unknown
                # node, at which point they will see a useful error message.
                # TODO: Create and catch a more specific gem.UnknownFlopCountError
                # or similar.
                try:
                    flop_count = gem_flops(expr)
                except (ValueError, TypeError):
                    flop_count = None

                if isinstance(expr, gem.Inverse):
                    return imp.Call("inverse", temp, expr.tensor, flop_count=flop_count)
                else:
                    return imp.Call("solve", temp, expr.A, expr.B, flop_count=flop_count)
            elif isinstance(expr, gem.ComponentTensor):
                return self._assign_entries(temp, expr.multiindex, expr.expression)
            else:
                return imp.Assignment(temp, expr)

    @__call__.register
    def _(self, init: imp.Initialise, /) -> imp.Assignment:
        temp = self._make_temp_for_expr(init.indexsum, "acc")
        return imp.Assignment(temp, gem.Literal(0))

    @__call__.register
    def _(self, ret: imp.Return, /) -> imp.Return:
        assert ret.variable not in self.temporaries, \
            "Cannot replace LHS with a temporary"
        var = self._replace(ret.variable)
        expr = self._replace(ret.expression)
        return type(ret)(var, expr)

    @__call__.register
    def _(self, acc: imp.Accumulate, /) -> imp.Assignment:
        rhs = self._replace(acc.indexsum.summand)
        lhs = self.temporaries[acc.indexsum]
        return imp.Assignment(lhs, lhs+rhs)

    @__call__.register
    def _(self, acc: imp.ReturnAccumulate, /) -> imp.Assignment:
        assert acc.variable not in self.temporaries, \
            "Cannot replace LHS with a temporary"
        var = self._replace(acc.variable)
        expr = self._replace(acc.indexsum.summand)
        return imp.Assignment(var, var+expr)

    def _assign_entries(self, temp, multiindex, body):
        """Assign each entry of a tensor, with loops over the axes that no enclosing loop runs over."""
        insn = imp.Assignment(temp[multiindex], body)
        for idx in reversed(multiindex):
            if idx not in self.active_indices:
                insn = imp.For(idx, imp.Block([insn]))
        return insn

    def _replace(self, expr):
        new_expr, used_temps = gem.replace(expr, self.temporaries, return_used=True)
        self.used_temporaries.update(used_temps)
        # Read the remaining tensors, which are views of temporaries, in place.
        new_expr, = gem.optimise.remove_componenttensors([new_expr])
        return new_expr

    def _make_temp_for_expr(self, /, expr: gem.Node, prefix: str) -> gem.Node:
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
            for c in traversal_children(o):
                recurse(c)

    def recurse_top(o):
        """Traverses expression until reaching temporaries, counting
        temporary references. Always descends into children at least
        once, even when the root is a temporary."""
        if o in temporaries:
            counter[o] += 1
        for c in traversal_children(o):
            recurse(c)

    if isinstance(op, imp.Initialise):
        counter[op.indexsum] += 1
    elif isinstance(op, imp.Accumulate):
        recurse_top(op.indexsum)
    elif isinstance(op, imp.Evaluate):
        recurse_top(op.expression)
    elif isinstance(op, imp.Return):
        recurse(op.variable)
        recurse(op.expression)
    elif isinstance(op, imp.ReturnAccumulate):
        recurse(op.variable)
        recurse(op.indexsum.children[0])
    elif isinstance(op, imp.Noop):
        pass
    else:
        raise AssertionError(f"unhandled operation: {type(op).__name__}")

    return counter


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
