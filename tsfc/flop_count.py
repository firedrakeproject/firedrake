import functools

from gem.flop_count import expression_flops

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
    # return statement(impero_c.tree, set(impero_c.temporaries))
    return statement(impero_c.tree, set())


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
    flops = statement(child, temporaries)
    return flops * extent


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
    flops = expression_flops(tree.expression, temporaries, top=True)
    return flops


@statement.register
def _(assign: imp.Assignment, temporaries):
    return expression_flops(assign.expression, temporaries)


@statement.register
def _(call: imp.Call, temporaries):
    if call.flop_count is None:
        raise ValueError(
            "The FLOP count of an arbitrary function call is unknown, pass "
            "the count to the call directly"
        )
    return call.flop_count
