import functools
from contextvars import ContextVar

from gem.cost import iteration_count

from gem.flop_count import expression_flops
from gem.gem import ComponentTensor

import tsfc.impero as imp


_active_indices = ContextVar("flop_count_active_indices", default=frozenset())


def count_flops(impero_c):
    """An approximation to flops required for a scheduled impero_c tree.

    :arg impero_c: a :class:`~.Impero_C` object.
    :returns: approximate flop count for the tree.
    """
    try:
        return statement(impero_c.tree, set(impero_c.temporaries))
    except (ValueError, NotImplementedError):
        return 0


@functools.singledispatch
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
    child, = tree.children
    token = _active_indices.set(_active_indices.get() | {tree.index})
    try:
        return statement(child, temporaries) * extent
    finally:
        _active_indices.reset(token)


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
def statement_evaluate(tree, temporaries):
    expression = tree.expression
    if isinstance(expression, ComponentTensor):
        body, = expression.children
        implicit = (index for index in expression.multiindex
                    if index not in _active_indices.get())
        return iteration_count(implicit) * expression_flops(body, temporaries)
    return expression_flops(expression, temporaries, top=True)
