"""Utilities for building an Impero AST from an ordered list of
terminal Impero operations, and for building any additional data
required for straightforward C code generation.

What this module does is independent of the generated code target.
"""

import collections
from collections.abc import Iterable, Sequence
from functools import singledispatch
from itertools import chain, groupby
from math import prod
from typing import NamedTuple

from gem import gem, optimise
from gem.jagged import compact_index_layout
from gem.node import collect_refcount, post_traversal, traversal, traversal_children

from tsfc import impero as imp, scheduling


class ImperoC(NamedTuple):
    r"""
    An Impero loop tree and the storage for its temporaries.

    Attributes
    ----------
    tree : tsfc.impero.Block
        The outermost block of the loop tree.
    temporaries : list[gem.gem.Node]
        The expressions to store, in order of evaluation.
    indices : dict[gem.gem.Node, tuple[gem.gem.Index, ...]]
        The loop indices that distinguish the stored values of each expression.
    """

    tree: imp.Block
    temporaries: list[gem.Node]
    indices: dict[gem.Node, tuple[gem.Index, ...]]

    def temporary_layout(self, temporary: gem.Node) -> tuple[tuple[int, ...], tuple]:
        r"""
        Return the shape and indices for a temporary.

        Parameters
        ----------
        temporary : gem.gem.Node
            The expression to store.

        Returns
        -------
        tuple[int, ...]
            The shape of the array, including the value shape of the expression.
        tuple
            The loop indices for each axis before the value axes. A tuple of
            indices selects one entry on a compact simplex lattice.
        """
        shape, indices = compact_index_layout(self.indices[temporary])
        return shape + temporary.shape, indices

    @property
    def storage_cost(self) -> int:
        r"""
        The number of scalar entries in writable temporaries.
        """
        return sum(prod(self.temporary_layout(t)[0]) for t in self.temporaries
                   if not isinstance(t, gem.Constant))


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


def compile_gem(assignments, prefix_ordering, remove_zeros=False,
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

    has_lattice = any(isinstance(i, gem.JaggedIndex) for i in index_ordering)

    def get_loop_indices(expr: gem.Node, reduction: tuple[gem.Index, ...] = ()) -> tuple[gem.Index, ...]:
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
        reduction : tuple[gem.gem.Index, ...]
            The indices over which the expression is accumulated. On a lattice,
            put these loops inside the others, so that each entry of the result
            is a short sum that the code generator can unroll. An index whose
            parent is in the reduction must remain inside the loop of its parent.

        Returns
        -------
        tuple[gem.gem.Index, ...]
            The loop indices, outermost first.
        """
        indices = expr.free_indices
        if (isinstance(expr, gem.ComponentTensor)
                and output_indices.isdisjoint(expr.multiindex)):
            indices = (*indices, *expr.multiindex)
        indices = apply_ordering(indices)
        if has_lattice and reduction:
            outer = tuple(i for i in indices if i not in reduction)
            if not any(p in reduction for i in outer for p in i.parents):
                return outer + apply_ordering(reduction)
        return indices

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

    # Collect temporaries
    temporaries = collect_temporaries(tree)

    # Determine declarations
    indices = place_declarations(tree, temporaries, get_indices)

    # Prepare ImperoC (Impero AST + other data for code generation)
    return ImperoC(tree, temporaries, indices)


def compile_integrals(assignments: Sequence[tuple[gem.Node, gem.Node]],
                      quadrature_indices: Sequence[gem.Index], return_increments: bool) -> ImperoC:
    r"""
    Compile the integrals with the loop order that uses the least storage.

    Parameters
    ----------
    assignments : collections.abc.Sequence[tuple[gem.gem.Node, gem.gem.Node]]
        The output variables and their integrands.
    quadrature_indices : collections.abc.Sequence[gem.gem.Index]
        The indices of the quadrature points.
    return_increments : bool
        Whether the kernel will add to the output.

    Returns
    -------
    tsfc.impero_utils.ImperoC
        The loop tree and its temporaries.
    """
    orders = index_orderings(assignments, quadrature_indices)
    candidates = (compile_gem(assignments, order, remove_zeros=return_increments,
                              emit_return_accumulate=return_increments)
                  for order in orders)
    if len(orders) == 1:
        return next(candidates)
    return min(candidates, key=lambda program: program.storage_cost)


def index_orderings(assignments: Sequence[tuple[gem.Node, gem.Node]],
                    quadrature_indices: Sequence[gem.Index]) -> tuple[tuple[gem.Index, ...], ...]:
    r"""
    Return candidate loop orders for the integrals.

    Parameters
    ----------
    assignments : collections.abc.Sequence[tuple[gem.gem.Node, gem.gem.Node]]
        The output variables and their integrands.
    quadrature_indices : collections.abc.Sequence[gem.gem.Index]
        The indices of the quadrature points.

    Returns
    -------
    tuple[tuple[gem.gem.Index, ...], ...]
        The loop orders in order of preference for equal storage.
    """
    quadrature_indices = tuple(dict.fromkeys(quadrature_indices))
    expressions = [expr for _, expr in assignments]
    # An unrolled scatter stores the lattice in a tensor. Its indices no
    # longer appear in the output variable.
    outputs = (i for var, _ in assignments for i in var.index_ordering())
    tensors = gem.extract_type(expressions, gem.ComponentTensor)
    stored = (i for tensor in tensors for i in tensor.multiindex if isinstance(i, gem.JaggedIndex))
    arguments = tuple(dict.fromkeys(chain(outputs, stored)))
    modes = tuple(i for i in arguments if isinstance(i, gem.JaggedIndex))
    if modes and any(i.extent > 1 for i in quadrature_indices):
        # Put the lattice indices outside the quadrature loops so that
        # each inner loop reads a contiguous row of the basis table.
        sums = gem.extract_type(expressions, gem.IndexSum)
        summed = (i for node in sums for i in node.multiindex if isinstance(i, gem.JaggedIndex))
        lattice = tuple(dict.fromkeys(chain(modes, summed)))
        remaining = tuple(i for i in arguments if i not in modes)
        return (lattice + quadrature_indices + remaining,)

    # For T[i, q] = sum_r B[i, r] * f[q, r], the order q, i, r lets
    # the inner loop accumulate into a scalar. Also try the order of
    # nested reductions and the original order of the quadrature points.
    quadrature = set(quadrature_indices)
    orderings = {}
    for variable, expression in assignments:
        free = set(variable.free_indices)
        direct = isinstance(expression, gem.IndexSum) and set(expression.free_indices) == free
        available = free | quadrature
        reductions = {}
        for node in gem.extract_type((expression,), gem.IndexSum):
            if quadrature.isdisjoint(node.multiindex) or not available.issuperset(node.free_indices):
                continue
            reductions.update((i, None) for i in node.multiindex if i in quadrature)
            if not direct:
                outer = tuple(i for i in quadrature_indices if i in node.free_indices)
                inner = tuple(i for i in quadrature_indices if i not in node.free_indices)
                orderings[outer + arguments + inner] = None
        if len(reductions) == len(quadrature):
            orderings[tuple(reductions) + arguments] = None
    orderings[quadrature_indices + arguments] = None
    return tuple(orderings)


def make_prefix_ordering(indices: Iterable[gem.Index],
                         prefix_ordering: Iterable[gem.Index]) -> tuple[gem.Index, ...]:
    r"""
    Order the indices so that each loop encloses its dependent loops.

    Parameters
    ----------
    indices : collections.abc.Iterable[gem.gem.Index]
        The indices in the expressions.
    prefix_ordering : collections.abc.Iterable[gem.gem.Index]
        The preferred order of the outer loops.

    Returns
    -------
    tuple[gem.gem.Index, ...]
        The loop indices, outermost first.
    """
    ordering = dict.fromkeys(chain(prefix_ordering, indices))
    result = {}

    def visit(index: gem.Index) -> None:
        if index not in result:
            for parent in index.parents:
                if parent in ordering:
                    visit(parent)
            result[index] = None

    for index in ordering:
        visit(index)
    return tuple(result)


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
        raise AssertionError("unhandled operation: %s" % type(op))

    return counter
