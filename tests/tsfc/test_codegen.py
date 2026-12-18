import loopy as lp
import numpy
import pytest

import gem
from gem.gem import Index, Indexed, IndexSum, Product, Variable
from tsfc import impero_utils, loopy


def test_loop_fusion():
    i = Index()
    j = Index()
    Ri = Indexed(Variable('R', (6,)), (i,))

    def make_expression(i, j):
        A = Variable('A', (6,))
        s = IndexSum(Indexed(A, (j,)), (j,))
        return Product(Indexed(A, (i,)), s)

    e1 = make_expression(i, j)
    e2 = make_expression(i, i)

    def gencode(expr):
        impero_c = impero_utils.compile_gem([(Ri, expr)], (i, j))
        return impero_c.tree

    assert len(gencode(e1).children) == len(gencode(e2).children)


def evaluate_kernel(output, expression, ordering):
    assignments = [(output, expression)]
    program = impero_utils.compile_gem(assignments, ordering)
    result = output.aggregate
    arg = lp.GlobalArg(result.name, dtype=numpy.float64, shape=result.shape)
    kernel, _ = loopy.generate(program, [arg], numpy.float64)
    run = kernel.copy(target=lp.ExecutableCTarget()).executor()
    values = numpy.zeros(result.shape)
    run(result=values)
    return values


def test_shared_component_tensor_entries():
    i, j = gem.indices(2)
    values = numpy.arange(3, dtype=float)
    x = gem.Literal(values)
    shared = 2 * x[i]
    positive = gem.ComponentTensor(shared + 1, (i,))
    negative = gem.ComponentTensor(shared - 1, (i,))
    result = Variable("result", values.shape)

    output = evaluate_kernel(result[j], positive[j] + negative[j], (j,))
    assert numpy.array_equal(output, 4 * values)


def test_broadcast_component_tensor():
    i, j = gem.indices(2)
    values = numpy.arange(3, dtype=float)
    x = gem.Literal(values)
    table = gem.ComponentTensor(2 * x[i], (i,))
    result = Variable("result", (3, 3))

    output = evaluate_kernel(result[i, j], table[j], (i, j))
    assert numpy.array_equal(output, numpy.broadcast_to(2 * values, result.shape))


def test_indirect_output_indices():
    i = Index()
    permutation = numpy.array([2, 0, 1], dtype=gem.uint_type)
    indices = gem.Literal(permutation, dtype=gem.uint_type)
    row = gem.VariableIndex(indices[i])
    values = numpy.arange(3, dtype=float)
    x = gem.Literal(values)
    result = Variable("result", values.shape)

    output = evaluate_kernel(result[row], x[i], (i,))
    assert numpy.array_equal(output[permutation], values)


if __name__ == "__main__":
    import os
    import sys
    pytest.main(args=[os.path.abspath(__file__)] + sys.argv[1:])
