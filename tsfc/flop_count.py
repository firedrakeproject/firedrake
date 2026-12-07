from contextvars import ContextVar
from functools import singledispatch

from gem.flop_count import expression_flops as gem_expression_flops
from gem.gem import Node

import tsfc.impero as imp


def count_flops(impero_c):
    """An approximation to flops required for a scheduled impero_c tree.

    :arg impero_c: a :class:`~.Impero_C` object.
    :returns: approximate flop count for the tree.
    """
    try:
        control_token = _control_indices.set(
            frozenset(_find_control_indices(impero_c.tree)))
        index_token = _index_values.set({})
        active_token = _active_indices.set(frozenset())
        try:
            return statement(impero_c.tree, set(impero_c.temporaries))
        finally:
            _active_indices.reset(active_token)
            _index_values.reset(index_token)
            _control_indices.reset(control_token)
    except (ValueError, NotImplementedError):
        return 0


_index_values = ContextVar("flop_count_index_values", default={})
_active_indices = ContextVar("flop_count_active_indices",
                             default=frozenset())
_control_indices = ContextVar("flop_count_control_indices",
                              default=frozenset())


def _find_control_indices(tree):
    """Find loop indices controlling dependent loop bounds."""
    result = set()
    if isinstance(tree, imp.For):
        if tree.index.parents:
            result.update(tree.index.parents)
        result.update(_find_control_indices(tree.children[0]))
    elif isinstance(tree, imp.Block):
        for child in tree.children:
            result.update(_find_control_indices(child))
    return result


def expression_flops(expression: Node, temporaries: set[Node], *, top: bool = False) -> int | float:
    """Estimate the cost of evaluating an expression inside the current loops.

    Parameters
    ----------
    expression
        The expression to evaluate.
    temporaries
        Expressions stored in temporaries.
    top
        Whether to evaluate the root expression even if it has a temporary.

    Returns
    -------
    int | float
        The estimated operation count.
    """
    return gem_expression_flops(expression, temporaries, top=top,
                                active_indices=_active_indices.get())


@singledispatch
def statement(tree, temporaries):
    raise NotImplementedError


@statement.register(imp.Block)
def statement_block(tree, temporaries):
    flops = sum(statement(child, temporaries) for child in tree.children)
    return flops


@statement.register(imp.For)
def statement_for(tree, temporaries):
    extent = tree.index.extent
    assert extent is not None
    active_token = _active_indices.set(
        _active_indices.get() | {tree.index})
    try:
        index_values = _index_values.get()
        if tree.index.parents and all(
                parent in index_values for parent in tree.index.parents):
            extent = tree.index.iteration_extent(index_values)
        child, = tree.children
        if tree.index in _control_indices.get():
            flops = 0
            for value in range(extent):
                token = _index_values.set(
                    index_values | {tree.index: value})
                try:
                    flops += statement(child, temporaries)
                finally:
                    _index_values.reset(token)
            return flops
        flops = statement(child, temporaries)
        return flops * extent
    finally:
        _active_indices.reset(active_token)


@statement.register(imp.Initialise)
def statement_initialise(tree, temporaries):
    return 0


@statement.register(imp.Accumulate)
def statement_accumulate(tree, temporaries):
    flops = expression_flops(tree.indexsum.children[0], temporaries)
    return flops + 1


@statement.register(imp.Return)
def statement_return(tree, temporaries):
    flops = expression_flops(tree.expression, temporaries)
    return flops + 1


@statement.register(imp.ReturnAccumulate)
def statement_returnaccumulate(tree, temporaries):
    flops = expression_flops(tree.indexsum.children[0], temporaries)
    return flops + 1


@statement.register(imp.Evaluate)
def statement_evaluate(tree: imp.Evaluate, temporaries: set[Node]) -> int | float:
    """Count the operations that evaluate a temporary.

    Parameters
    ----------
    tree
        The evaluation statement.
    temporaries
        Expressions stored in temporaries.

    Returns
    -------
    int | float
        The estimated operation count.
    """
    return expression_flops(tree.expression, temporaries, top=True)
