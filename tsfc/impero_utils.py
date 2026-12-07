"""Utilities for building an Impero AST from an ordered list of
terminal Impero operations, and for building any additional data
required for straightforward C code generation.

What this module does is independent of the generated code target.
"""

import collections
from collections import OrderedDict
from collections.abc import Iterable
from functools import singledispatch
from itertools import chain, groupby

from gem.node import traversal, collect_refcount
from gem import gem, jagged, optimise
from gem.gem import Delta, FlattenedTensor, IndexSum, Indexed, Node
from gem.optimise import cancel_indirect_deltas, contraction
from gem.refactorise import ATOMIC, COMPOUND, OTHER, FactorisationError, collect_monomials

from tsfc import impero as imp, scheduling
from tsfc.coffee import optimise_monomial_sum


# ImperoC is named tuple for C code generation.
#
# Attributes:
#     tree        - Impero AST describing the loop structure and operations
#     temporaries - List of GEM expressions which have assigned temporaries
#     declare     - Where to declare temporaries to get correct C code
#     indices     - Indices for declarations and referencing values
ImperoC = collections.namedtuple('ImperoC', ['tree', 'temporaries', 'declare', 'indices'])


class NoopError(Exception):
    """No operations in the kernel."""
    pass


def preprocess_gem(expressions, replace_delta=True, remove_componenttensors=True):
    """Lower GEM nodes that cannot be translated to C directly."""
    expressions = jagged.replace_flattened(expressions)
    if remove_componenttensors:
        expressions = optimise.remove_componenttensors(expressions)
    if replace_delta:
        expressions = optimise.replace_delta(expressions)
    return expressions


def compile_gem(assignments, prefix_ordering, remove_zeros=False,
                emit_return_accumulate=True):
    """Compiles GEM to Impero.

    :arg assignments: list of (return variable, expression DAG root) pairs
    :arg prefix_ordering: outermost loop indices
    :arg remove_zeros: remove zero assignment to return variables
    :arg emit_return_accumulate: emit ReturnAccumulate nodes (see
         :func:`~.scheduling.emit_operations`)? If False,
         split into Accumulate/Return pairs. Set to False if the
         output tensor of kernels is not guaranteed to be zero on entry.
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
    output_indices = set(chain.from_iterable(e.free_indices for e in expressions))

    def get_loop_indices(expr: gem.Node) -> tuple[gem.Index, ...]:
        """Return every explicit loop axis used to evaluate an expression.

        Parameters
        ----------
        expr
            GEM expression being scheduled.

        Returns
        -------
        tuple of gem.Index
            Free indices followed by bound value indices in global loop
            order.

        Notes
        -----
        A ``ComponentTensor`` binds its multi-index in GEM, but evaluating
        the tensor still executes that index as a value loop.  Exposing the
        loop to Impero lets several tensor outputs share scalar work within
        one fused loop instead of materializing that work as arrays.  An
        output running over the same indices would fuse with that loop and
        read the tensor before it is complete, so the tensor then evaluates
        its entries in loops of its own.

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

    # Collect temporaries
    temporaries = collect_temporaries(tree)

    # Determine declarations
    declare, indices = place_declarations(tree, temporaries, get_indices)

    # Prepare ImperoC (Impero AST + other data for code generation)
    return ImperoC(tree, temporaries, declare, indices)


def make_prefix_ordering(indices, prefix_ordering):
    """Creates an ordering of ``indices`` which starts with those
    indices in ``prefix_ordering``.  A `gem.JaggedIndex` is placed after
    its parents, so that its loop nests inside theirs and the jagged
    bound can be tightened."""
    # Need to return deterministically ordered indices
    ordering = tuple(prefix_ordering) + tuple(k for k in indices if k not in prefix_ordering)
    result = []
    seen = set()

    def visit(k):
        if k not in seen:
            seen.add(k)
            for parent in k.parents:
                if parent in ordering:
                    visit(parent)
            result.append(k)

    for k in ordering:
        visit(k)
    return tuple(result)


def make_index_orderer(index_ordering):
    """Returns a function which given a set of indices returns those
    indices in the order as they appear in ``index_ordering``."""
    idx2pos = {idx: pos for pos, idx in enumerate(index_ordering)}

    def apply_ordering(indices):
        return tuple(sorted(indices, key=lambda i: idx2pos[i]))
    return apply_ordering


def _misread_views(expressions, ops):
    """Find the tensors that a statement cannot read through a view.

    A reduction view names no storage of its own, so a consumer of an
    inlined view reads the reduction at the running values of the view's
    bound indices.  A statement looping over one of those indices while
    indexing the view by other indices would read the wrong entries.
    Inverse, Solve and FlexiblyIndexed read a tensor whole.  Any other
    consumer may read the reduction directly, however many there are, as
    the reduction keeps its own temporary.

    :arg expressions: a multi-root GEM expression DAG
    :arg ops: ordered list of Impero terminals
    :returns: the set of ComponentTensors that need their own storage
    """
    misread = {child for node in traversal(expressions)
               for child in node.children
               if isinstance(child, gem.ComponentTensor)
               and not isinstance(node, gem.Indexed)}

    statements = {}
    for op in ops:
        if isinstance(op, imp.Evaluate):
            root = op.expression
            loops = set(root.free_indices)
            if isinstance(root, gem.ComponentTensor):
                loops.update(root.multiindex)
            statements[root] = loops
        elif isinstance(op, (imp.Accumulate, imp.ReturnAccumulate)):
            root = op.indexsum
            statements[root] = set(root.free_indices) | set(root.multiindex)
        elif isinstance(op, imp.Return):
            statements[op.expression] = set(op.expression.free_indices)

    for root, loops in statements.items():
        seen = set()
        stack = [root]
        while stack:
            node = stack.pop()
            if node in seen:
                continue
            seen.add(node)
            if isinstance(node, gem.Indexed):
                view, = node.children
                if (isinstance(view, gem.ComponentTensor)
                        and node.multiindex != view.multiindex
                        and not loops.isdisjoint(view.multiindex)):
                    misread.add(view)
            stack.extend(child for child in node.children
                         if child not in statements)
    return misread


def inline_temporaries(expressions, ops):
    """Inline temporaries which could be inlined without blowing up
    the code.

    :arg expressions: a multi-root GEM expression DAG, used for
                      reference counting
    :arg ops: ordered list of Impero terminals
    :returns: a filtered ``ops``, without the unnecessary
              :class:`impero.Evaluate`s
    """
    refcount = collect_refcount(expressions)

    candidates = set()  # candidates for inlining
    misread = _misread_views(expressions, ops)
    for op in ops:
        if isinstance(op, imp.Evaluate):
            expr = op.expression
            if isinstance(expr, gem.ComponentTensor):
                if (isinstance(expr.children[0], gem.IndexSum)
                        and expr not in misread):
                    candidates.add(expr)
            elif expr.shape == () and refcount[expr] == 1:
                candidates.add(expr)

    # Prevent inlining that pulls expressions into inner loops
    for node in traversal(expressions):
        for child in node.children:
            if child in candidates and set(child.free_indices) < set(node.free_indices):
                if not isinstance(child, gem.ComponentTensor):
                    candidates.remove(child)

    # Filter out candidates
    return [op for op in ops if not (isinstance(op, imp.Evaluate) and op.expression in candidates)]


def collect_temporaries(tree):
    """Collects GEM expressions to assign to temporaries from a list
    of Impero terminals."""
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
    """Creates an Impero AST with loops from a list of operations and
    their respective free indices.

    :arg ops: a list of Impero terminal nodes
    :arg get_indices: callable mapping from GEM nodes to an ordering
                      of free indices
    :arg level: depth of loop nesting
    :returns: Impero AST with loops, without declarations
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
    """Determines where and how to declare temporaries for an Impero AST.

    :arg tree: Impero AST to determine the declarations for
    :arg temporaries: list of GEM expressions which are assigned to
                      temporaries
    :arg get_indices: callable mapping from GEM nodes to an ordering
                      of free indices
    """
    numbering = {t: n for n, t in enumerate(temporaries)}
    assert len(numbering) == len(temporaries)

    # Collect the total number of temporary references.  Impero is a
    # tree, so structurally equal subtrees still represent distinct
    # executions and every occurrence must be visited.  The generic GEM
    # traversal is DAG-oriented and deliberately skips equal nodes.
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
    declare = {}
    indices = {}

    @singledispatch
    def recurse(expr, loop_indices):
        """Visit an Impero AST to collect declarations.

        :arg expr: Impero tree node
        :arg loop_indices: loop indices (in order) from the outer
                           loops surrounding ``expr``
        :returns: :class:`collections.Counter` with the reference
                  counts for each temporary in the subtree whose root
                  is ``expr``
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
        # Temporaries declared at the beginning of the block are
        # collected here
        declare[expr] = []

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
                if indices[e]:
                    # Scalar-valued temporaries are not declared until
                    # their value is assigned.  This does not really
                    # matter, but produces a more compact and nicer to
                    # read C code.
                    declare[expr].append(e)
                # Remove expression from the ``refcount`` so it will
                # not be declared again.
                del refcount[e]
        return refcount

    # Populate result
    remainder = recurse(tree, ())
    assert not remainder

    # Set in ``declare`` for Impero terminals whether they should
    # declare the temporary that they are writing to.
    for node in traversal((tree,)):
        if isinstance(node, imp.Terminal):
            declare[node] = False
            if isinstance(node, imp.Evaluate):
                e = node.expression
            elif isinstance(node, imp.Initialise):
                e = node.indexsum
            else:
                continue

            if len(indices[e]) == 0:
                declare[node] = True

    return declare, indices


def temp_refcount(temporaries, op):
    """Collects the number of times temporaries are referenced when
    generating code for an Impero terminal.

    :arg temporaries: set of temporaries
    :arg op: Impero terminal
    :returns: :class:`collections.Counter` object mapping some of
               elements from ``temporaries`` to the number of times
               they will referenced from ``op``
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


def _refactor_unflattened_outputs(
        outputs: list[tuple[Node, Node]]) -> list[tuple[Node, Node]] | None:
    r"""Recover sum factorisation after exposing every argument lattice.

    Consider a bilinear form whose argument tabulations are transformed by
    sparse matrices,

    .. math::

        A_{ij} = \sum_q (S B(q))_i\,G(q)\,(T C(q))_j.

    Sparse-delta cancellation moves rows of ``S`` and ``T`` into the return
    scatter.  Both flat argument indices must then be replaced by their
    jagged lattice multiindices *before* expanding derivative sums.  Expanding
    after only one replacement duplicates the second lattice once per
    summand, producing many equivalent loop nests.

    The refactorisation is valid when the non-tabulation part of every
    monomial is independent of the argument indices.  This condition says
    exactly that the sparse transforms have been absorbed by the scatter.
    Dense or otherwise residual transforms use the conservative legacy path.
    """
    candidates = []
    has_nontrivial_sum = False
    for variable, expression in outputs:
        argument_indices = frozenset(variable.free_indices)
        contraction_indices = frozenset(
            index
            for node in traversal((expression,))
            if isinstance(node, IndexSum)
            for index in node.multiindex)

        def classify(node):
            involved = argument_indices.intersection(node.free_indices)
            if not involved:
                return OTHER
            if isinstance(node, Indexed):
                return ATOMIC if contraction_indices.intersection(
                    node.free_indices) else OTHER
            return COMPOUND

        try:
            monomial_sum, = collect_monomials([expression], classify)
        except FactorisationError:
            return None

        monomials = tuple(monomial_sum)
        if any(argument_indices.intersection(monomial.rest.free_indices)
               for monomial in monomials):
            return None
        has_nontrivial_sum |= len(monomials) > 1
        sum_indices = tuple(OrderedDict.fromkeys(
            index
            for monomial in monomials
            for index in monomial.sum_indices))
        candidates.append((variable, monomial_sum, sum_indices))

    if not has_nontrivial_sum:
        return None
    return [
        (variable, optimise_monomial_sum(
            monomial_sum, variable.index_ordering(), sum_indices))
        for variable, monomial_sum, sum_indices in candidates
    ]


def unflatten_returns(
        pairs: Iterable[tuple[Node, Node]]) -> list[tuple[Node, Node]]:
    """Unflatten free argument indices in assignment pairs.

    Every compatible argument lattice is exposed jointly.  Bilinear
    expressions are then refactorised as monomial sums so that sparse
    argument transforms remain in the output scatter while quadrature
    contractions recover their one-dimensional factors.  Expressions with
    residual argument-dependent transforms retain the established local
    distribution strategy.
    """
    pairs = list(pairs)
    if not any(isinstance(node, FlattenedTensor)
               for _, expression in pairs
               for node in traversal((expression,))):
        return pairs

    result = []
    for variable, expression in pairs:
        expression = cancel_indirect_deltas(expression)
        joint_outputs, changed = jagged.unflatten_free_indices(
            variable, expression, split_separable_sums=False)
        if changed:
            refactored = _refactor_unflattened_outputs(joint_outputs)
            if refactored is not None:
                result.extend(refactored)
                continue
            outputs, changed = jagged.unflatten_free_indices(
                variable, expression, split_separable_sums=True)
        else:
            outputs = joint_outputs
        if changed or any(isinstance(node, Delta)
                          for _, output in outputs
                          for node in traversal((output,))):
            outputs = [(output_variable, contraction(output))
                       for output_variable, output in outputs]
        result.extend(outputs)
    return result
