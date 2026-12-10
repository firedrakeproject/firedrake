import pytest

from gem import gem

from tsfc import impero as imp


def make_indexsum():
    index = gem.Index("i0")
    expression = gem.Variable("B", (3,))[index]
    return gem.IndexSum(expression, (index,))


def test_pprint_evaluate():
    expr = gem.Variable("C", (2, 2))[0, gem.Index("i0")]
    eval_ = imp.Evaluate(expr)
    assert str(eval_) == "evaluate(C[0,i0])"


def test_pprint_block():
    block = imp.Block((imp.Evaluate(gem.Variable("A", ())), imp.Evaluate(gem.Variable("B", (3,)))))
    expected = """\
evaluate(A)
evaluate(B)"""
    assert str(block) == expected


def test_pprint_for():
    index = gem.Index("i0")
    body = imp.Block((imp.Evaluate(gem.Variable("A", ())),))
    loop = imp.For(index, body)
    expected = """\
for (i0) {
  evaluate(A)
}"""
    assert str(loop) == expected


def test_pprint_initialise():
    init = imp.Initialise(make_indexsum())
    assert str(init) == "init(Sum_{i0} B[i0~1])"


def test_pprint_accumulate():
    acc = imp.Accumulate(make_indexsum())
    assert str(acc) == "acc(Sum_{i0} B[i0~1])"


def test_pprint_return():
    variable = gem.Variable("A", ())
    expression = gem.Literal(1)
    ret = imp.Return(variable, expression)
    assert str(ret) == "A = 1"


def test_pprint_return_accumulate():
    variable = gem.Variable("A", ())
    acc = imp.ReturnAccumulate(variable, make_indexsum())
    assert str(acc) == "A += Sum_{i0} B[i0~1]"


def test_pprint_noop():
    noop = imp.Noop(gem.Variable("C", (2, 2))[0, gem.Index("i0")])
    assert str(noop) == "noop(i0)"
