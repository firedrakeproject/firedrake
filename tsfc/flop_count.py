import functools
from collections.abc import Sequence

from gem.flop_count import expression_flops

import tsfc.impero as imp


def count_flops(impero_c: imp.Node) -> int:
    """
    Approximate the flops required for a scheduled impero_c tree.

    Parameters
    ----------
    impero_c : tsfc.impero.Node
        The Impero AST.

    Returns
    -------
    int
        Approximate flop count for the tree.
    """
    return statement(impero_c)


@functools.singledispatch
def statement(tree):
    raise NotImplementedError


@statement.register
def _(eval: imp.Evaluate, /):
    raise TypeError(
        "Cannot compute the FLOP count of an Impero AST containing evaluate nodes"
    )


@statement.register(imp.Block)
def statement_block(tree):
    flops = sum(statement(child) for child in tree.children)
    return flops


@statement.register(imp.For)
def statement_for(tree):
    extent = tree.index.extent
    assert extent is not None
    child, = tree.children
    flops = statement(child)
    return flops * extent


@statement.register(imp.Initialise)
def statement_initialise(tree):
    return 0


@statement.register(imp.Accumulate)
def statement_accumulate(tree):
    flops = expression_flops(tree.indexsum.children[0])
    return flops + 1


@statement.register(imp.Return)
def statement_return(tree):
    flops = expression_flops(tree.expression)
    return flops + 1


@statement.register(imp.ReturnAccumulate)
def statement_returnaccumulate(tree):
    flops = expression_flops(tree.indexsum.children[0])
    return flops + 1


@statement.register
def _(assign: imp.Assignment):
    return expression_flops(assign.expression)


@statement.register
def _(call: imp.Call, /):
    if call.flop_count is None:
        raise ValueError(
            "The FLOP count of an arbitrary function call is unknown, pass "
            "the count to the call directly"
        )
    return call.flop_count
