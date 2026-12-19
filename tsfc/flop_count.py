import functools

from gem.cost import domain_size
from gem.flop_count import expression_flops
from gem.gem import Index, Node

import tsfc.impero as imp


def count_flops(impero_c):
    r"""
    Approximate the flops required for a scheduled impero_c tree.

    Parameters
    ----------
    impero_c : tsfc.impero_utils.ImperoC
        A :class:`tsfc.impero_utils.ImperoC` object.

    Returns
    -------
    int
        Approximate flop count for the tree.
    """
    try:
        return statement(impero_c.tree, set(impero_c.temporaries))
    except (ValueError, NotImplementedError):
        return 0


@functools.singledispatch
def statement(tree: imp.Node, temporaries: set[Node], loops: tuple[Index, ...] = ()) -> int | float:
    r"""
    Count the operations in an Impero statement.

    Parameters
    ----------
    tree : tsfc.impero.Node
        The statement to evaluate.
    temporaries : set[gem.gem.Node]
        Expressions stored in temporaries.
    loops : tuple[gem.gem.Index, ...]
        Indices of the enclosing loops, outermost first.

    Returns
    -------
    int | float
        The estimated operation count.
    """
    raise NotImplementedError


@statement.register(imp.Block)
def statement_block(tree: imp.Block, temporaries: set[Node], loops: tuple[Index, ...] = ()) -> int | float:
    flops = sum(statement(child, temporaries, loops) for child in tree.children)
    return flops


@statement.register(imp.For)
def statement_for(tree: imp.For, temporaries: set[Node], loops: tuple[Index, ...] = ()) -> int | float:
    child, = tree.children
    return statement(child, temporaries, (*loops, tree.index))


@statement.register(imp.Initialise)
def statement_initialise(tree: imp.Initialise, temporaries: set[Node], loops: tuple[Index, ...] = ()) -> int | float:
    return 0


@statement.register(imp.Accumulate)
@statement.register(imp.ReturnAccumulate)
def statement_accumulate(tree: imp.Accumulate | imp.ReturnAccumulate,
                         temporaries: set[Node], loops: tuple[Index, ...] = ()) -> int | float:
    flops = expression_flops(tree.indexsum.children[0], temporaries, active_indices=frozenset(loops))
    return (flops + 1) * domain_size(loops)


@statement.register(imp.Return)
def statement_return(tree: imp.Return, temporaries: set[Node], loops: tuple[Index, ...] = ()) -> int | float:
    flops = expression_flops(tree.expression, temporaries, active_indices=frozenset(loops))
    return (flops + 1) * domain_size(loops)


@statement.register(imp.Evaluate)
def statement_evaluate(tree: imp.Evaluate, temporaries: set[Node], loops: tuple[Index, ...] = ()) -> int | float:
    flops = expression_flops(tree.expression, temporaries, top=True, active_indices=frozenset(loops))
    return flops * domain_size(loops)
