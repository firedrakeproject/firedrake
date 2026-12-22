import functools

from gem.cost import domain_size
from gem.flop_count import expression_flops
from gem.gem import Index

import tsfc.impero as imp


def count_flops(impero_c: imp.Node) -> int | float:
    """
    Approximate the flops required for a scheduled impero_c tree.

    Parameters
    ----------
    impero_c : tsfc.impero.Node
        The Impero AST.

    Returns
    -------
    int | float
        Approximate flop count for the tree.
    """
    return statement(impero_c)


@functools.singledispatch
def statement(tree: imp.Node, loops: tuple[Index, ...] = ()) -> int | float:
    r"""
    Count the operations in an Impero statement.

    Parameters
    ----------
    tree : tsfc.impero.Node
        The statement to evaluate.
    loops : tuple[gem.gem.Index, ...]
        Indices of the enclosing loops, outermost first.

    Returns
    -------
    int | float
        The estimated operation count.
    """
    raise NotImplementedError


@statement.register
def _(eval: imp.Evaluate, loops: tuple[Index, ...] = ()):
    raise TypeError(
        "Cannot compute the FLOP count of an Impero AST containing evaluate nodes"
    )


@statement.register(imp.Block)
def statement_block(tree: imp.Block, loops: tuple[Index, ...] = ()) -> int | float:
    flops = sum(statement(child, loops) for child in tree.children)
    return flops


@statement.register(imp.For)
def statement_for(tree: imp.For, loops: tuple[Index, ...] = ()) -> int | float:
    child, = tree.children
    return statement(child, (*loops, tree.index))


@statement.register(imp.Initialise)
def statement_initialise(tree: imp.Initialise, loops: tuple[Index, ...] = ()) -> int | float:
    return 0


@statement.register(imp.Accumulate)
def statement_accumulate(tree: imp.Accumulate, loops: tuple[Index, ...] = ()) -> int | float:
    flops = expression_flops(tree.indexsum.children[0], active_indices=frozenset(loops))
    return (flops + 1) * domain_size(loops)


@statement.register(imp.Return)
def statement_return(tree: imp.Return, loops: tuple[Index, ...] = ()) -> int | float:
    flops = expression_flops(tree.expression, active_indices=frozenset(loops))
    return (flops + 1) * domain_size(loops)


@statement.register(imp.ReturnAccumulate)
def statement_returnaccumulate(tree: imp.ReturnAccumulate, loops: tuple[Index, ...] = ()) -> int | float:
    flops = expression_flops(tree.indexsum.children[0], active_indices=frozenset(loops))
    return (flops + 1) * domain_size(loops)


@statement.register
def _(assign: imp.Assignment, loops: tuple[Index, ...] = ()) -> int | float:
    flops = expression_flops(assign.expression, active_indices=frozenset(loops))
    return flops * domain_size(loops)


@statement.register
def _(call: imp.Call, loops: tuple[Index, ...] = ()) -> int | float:
    if call.flop_count is None:
        raise ValueError(
            "The FLOP count of an arbitrary function call is unknown, pass "
            "the count to the call directly"
        )
    return call.flop_count * domain_size(loops)
