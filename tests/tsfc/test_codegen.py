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


@pytest.fixture
def row_sums():
    i, j = gem.indices(2)
    values = numpy.arange(12, dtype=float).reshape(4, 3)
    A = gem.Literal(values)
    total = IndexSum(A[i, j], (j,))
    table = gem.ComponentTensor(total, (i,))
    return table, i, values.sum(axis=1)


def test_outer_product_of_row_sums(row_sums):
    table, _, sums = row_sums
    i, j = gem.indices(2)
    result = Variable("result", (4, 4))

    output = evaluate_kernel(result[i, j], table[i] * table[j], (i, j))
    assert numpy.array_equal(output, numpy.outer(sums, sums))


def test_row_sums_with_reused_index(row_sums):
    table, i, sums = row_sums
    j = Index()
    weights = numpy.array([2., 3., 4., 5.])
    w = gem.Literal(weights)
    result = Variable("result", (4, 4))

    output = evaluate_kernel(result[i, j], w[i] * table[j], (i, j))
    assert numpy.array_equal(output, numpy.outer(weights, sums))


def test_reshaped_row_sums(row_sums):
    table, _, sums = row_sums
    i, j = gem.indices(2)
    reshaped = gem.reshape(table, (2, 2))
    result = Variable("result", (2, 2))

    output = evaluate_kernel(result[i, j], reshaped[i, j], (i, j))
    assert numpy.array_equal(output, sums.reshape(2, 2))


def test_componenttensor_on_simplex_lattice():
    # Read a row of the contraction after summing over the last axis.
    p = gem.JaggedIndex(extent=3)
    q = gem.JaggedIndex(extent=3, parents=(p,))
    i, j, k = gem.indices(3)
    values = numpy.arange(3 * 3 * 2 * 2, dtype=float).reshape(3, 3, 2, 2)
    rows = numpy.array([1, 0], dtype=gem.uint_type)
    A = gem.Literal(values)
    permutation = gem.Literal(rows, dtype=gem.uint_type)
    total = IndexSum(A[p, q, i, j], (j,))
    table = gem.ComponentTensor(total, (i,))
    row = gem.VariableIndex(permutation[k])
    result = Variable("result", (2, 3, 3))

    output = evaluate_kernel(result[k, p, q], table[row], (k, p, q, i, j))
    expected = values.sum(axis=-1).transpose(2, 0, 1)[rows]
    a, b = numpy.indices((3, 3))
    assert numpy.array_equal(output, expected * (a + b < 3))


if __name__ == "__main__":
    import os
    import sys
    pytest.main(args=[os.path.abspath(__file__)] + sys.argv[1:])
