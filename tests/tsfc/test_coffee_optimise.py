from functools import partial, reduce

import numpy
import pytest

import gem
from gem import optimise

from gem.gem import Index, Indexed, Product, Variable, Division, Literal, Sum
from gem.interpreter import evaluate
from gem.node import traversal
from gem.optimise import replace_division
from gem.refactorise import ATOMIC, COMPOUND, OTHER, collect_monomials
from tsfc.coffee import optimise_monomial_sum
from tsfc.coffee_mode import optimise_expressions


def test_replace_div():
    i = Index()
    A = Variable('A', ())
    B = Variable('B', (6,))
    Bi = Indexed(B, (i,))
    d = Division(Bi, A)
    result, = replace_division([d])
    expected = Product(Bi, Division(Literal(1.0), A))

    assert result == expected


def test_loop_optimise():
    I = 20
    J = K = 10
    i = Index('i', I)
    j = Index('j', J)
    k = Index('k', K)

    A1 = Variable('a1', (I,))
    A2 = Variable('a2', (I,))
    A3 = Variable('a3', (I,))
    A1i = Indexed(A1, (i,))
    A2i = Indexed(A2, (i,))
    A3i = Indexed(A3, (i,))

    B = Variable('b', (J,))
    C = Variable('c', (J,))
    Bj = Indexed(B, (j,))
    Cj = Indexed(C, (j,))

    E = Variable('e', (K,))
    F = Variable('f', (K,))
    G = Variable('g', (K,))
    Ek = Indexed(E, (k,))
    Fk = Indexed(F, (k,))
    Gk = Indexed(G, (k,))

    Z = Variable('z', ())

    # Bj*Ek + Bj*Fk => (Ek + Fk)*Bj
    expr = Sum(Product(Bj, Ek), Product(Bj, Fk))
    result, = optimise_expressions([expr], (j, k))
    expected = Product(Sum(Ek, Fk), Bj)
    assert result == expected

    # Bj*Ek + Bj*Fk + Bj*Gk + Cj*Ek + Cj*Fk =>
    # (Ek + Fk + Gk)*Bj + (Ek+Fk)*Cj
    expr = Sum(Sum(Sum(Sum(Product(Bj, Ek), Product(Bj, Fk)), Product(Bj, Gk)),
                   Product(Cj, Ek)), Product(Cj, Fk))
    result, = optimise_expressions([expr], (j, k))
    expected = Sum(Product(Sum(Sum(Ek, Fk), Gk), Bj), Product(Sum(Ek, Fk), Cj))
    assert result == expected

    # Z*A1i*Bj*Ek + Z*A2i*Bj*Ek + A3i*Bj*Ek + Z*A1i*Bj*Fk =>
    # Bj*(Ek*(Z*A1i + Z*A2i) + A3i) + Z*A1i*Fk)

    expr = Sum(Sum(Sum(Product(Z, Product(A1i, Product(Bj, Ek))),
                       Product(Z, Product(A2i, Product(Bj, Ek)))),
                   Product(A3i, Product(Bj, Ek))),
               Product(Z, Product(A1i, Product(Bj, Fk))))
    result, = optimise_expressions([expr], (j, k))
    expected = Product(Sum(Product(Ek, Sum(Sum(Product(Z, A1i), Product(Z, A2i)), A3i)),
                           Product(Fk, Product(Z, A1i))), Bj)
    assert result == expected


if __name__ == "__main__":
    import os
    import sys
    pytest.main(args=[os.path.abspath(__file__)] + sys.argv[1:])


def laplacian(ndofs=4, ndims=2):
    """Build a Laplacian element tensor from a mapped gradient table.

    The physical gradient of each basis function is the reference gradient
    mapped by the inverse Jacobian.  Test and trial functions apply the same
    map, over their own argument index.
    """
    numpy.random.seed(0)
    i = gem.Index(extent=ndofs)
    j = gem.Index(extent=ndofs)
    k = gem.Index(extent=ndims)
    reference = gem.Literal(numpy.random.rand(ndofs, ndims))
    jacobian = gem.Literal(numpy.random.rand(ndims, ndims))

    def gradient(argument):
        # The pullback is a contraction over the topological dimension,
        # which reaches factorisation already unrolled into a sum.
        return reduce(gem.Sum, [
            gem.Product(gem.Indexed(reference, (argument, l)),
                        gem.Indexed(jacobian, (l, k)))
            for l in range(ndims)])

    expression = gem.IndexSum(
        gem.Product(gradient(i), gradient(j)), (k,))
    expected = numpy.einsum(
        "il,lk,jm,mk->ij", reference.array, jacobian.array,
        reference.array, jacobian.array)
    return (i, j), expression, expected


def monomial_sum(linear_indices):
    """Collect the Laplacian into monomials, with or without preservation."""
    arguments, expression, expected = laplacian()
    classifier = partial(_classify, frozenset(arguments))
    result, = collect_monomials(
        [expression], classifier,
        arguments if linear_indices else ())
    return arguments, result, expected


def _classify(arguments, expression):
    shared = arguments.intersection(expression.free_indices)
    if not shared:
        return OTHER
    if len(shared) == 1 and isinstance(expression, gem.Indexed):
        return ATOMIC
    return COMPOUND


def test_preserved_linear_map_is_shared():
    # Test and trial apply the same map over different indices.  COFFEE
    # materialises it once, so one tensor carries both.
    arguments, preserved, expected = monomial_sum(linear_indices=True)
    expression = optimise_monomial_sum(preserved, arguments)
    tensors = [node for node in traversal((expression,))
               if isinstance(node, gem.ComponentTensor)]
    assert len(tensors) == 1

    i, j = arguments
    result, = evaluate([gem.ComponentTensor(expression, (i, j))])
    assert numpy.allclose(result.arr, expected)


def test_expanded_and_preserved_agree():
    arguments, expanded, expected = monomial_sum(linear_indices=False)
    expression = optimise_monomial_sum(expanded, arguments)
    result, = evaluate([gem.ComponentTensor(expression, arguments)])
    assert numpy.allclose(result.arr, expected)


@pytest.mark.parametrize("extent", [2, 3, 5])
def test_distributed_linear_map_preserves_multiplicity(extent):
    i, j = gem.Index(extent=2), gem.Index(extent=2)
    k = gem.Index(extent=extent)
    a = gem.Indexed(gem.Literal(numpy.ones((2, extent))), (i, k))
    b = gem.Indexed(gem.Literal(numpy.ones(2)), (i,))
    c = gem.Indexed(gem.Literal(numpy.ones(2)), (j,))
    expression = gem.IndexSum((a + b) * c + b * c, (k,))
    arguments = (i, j)
    monomials, = collect_monomials(
        [expression], partial(_classify, frozenset(arguments)), arguments)
    optimized = optimise_monomial_sum(monomials, arguments)
    actual, = evaluate([gem.ComponentTensor(optimized, arguments)])
    assert numpy.array_equal(actual.arr, numpy.full((2, 2), 3 * extent))


def test_linear_maps_with_reused_bound_index():
    """Separate reductions may use the same bound index in their maps."""
    i, j, k = gem.indices(3)
    a = gem.Literal(numpy.arange(6.).reshape(2, 3))
    b = gem.Literal(numpy.ones((2, 3)))
    left = gem.IndexSum(a[i, k] + b[i, k], (k,))
    right = gem.IndexSum(a[j, k] + b[j, k], (k,))
    expression = left * right
    arguments = (i, j)
    monomials, = collect_monomials(
        [expression], partial(_classify, frozenset(arguments)), arguments)
    assert len(monomials) == 1
    result = optimise_monomial_sum(monomials, arguments)
    actual, expected = evaluate([gem.ComponentTensor(e, arguments)
                                for e in (result, expression)])
    assert numpy.array_equal(actual.arr, expected.arr)


def test_linear_map_sharing_normalises_order_and_scale():
    i, j = gem.Index(extent=3), gem.Index(extent=3)
    a_values = numpy.array([1.0, 2.0, 3.0])
    b_values = numpy.array([4.0, 5.0, 6.0])
    a = gem.Literal(a_values)
    b = gem.Literal(b_values)
    left_terms = (gem.Indexed(a, (i,)), gem.Indexed(b, (i,)))
    right_terms = (gem.Indexed(b, (j,)), gem.Indexed(a, (j,)))
    left_map = optimise.make_sum(left_terms * 2)
    right_map = optimise.make_sum(right_terms * 2)
    expression = gem.Product(left_map, right_map)

    arguments = (i, j)
    classifier = partial(_classify, frozenset(arguments))
    preserved, = collect_monomials(
        [expression], classifier, arguments)
    optimised = optimise_monomial_sum(preserved, arguments)
    tensors = [node for node in traversal((optimised,))
               if isinstance(node, gem.ComponentTensor)]
    assert len(tensors) == 1
    body, = tensors[0].children
    assert len(optimise.traverse_sum(body)) == 2

    result, = evaluate([gem.ComponentTensor(optimised, arguments)])
    expected = 4 * numpy.outer(a_values + b_values, a_values + b_values)
    assert numpy.allclose(result.arr, expected)
