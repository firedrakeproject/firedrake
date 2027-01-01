import numpy
import pytest

from gem.gem import (ComponentTensor, Delta, Division, Index, Indexed, IndexSum,
                     Literal, Product, Sum, Variable, indices, one)
from gem.interpreter import evaluate
from gem.optimise import replace_division
from gem.refactorise import MonomialSum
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


def evaluate_monomials(monomials, indices):
    expression = optimise_monomial_sum(monomials, indices)
    tensor = ComponentTensor(expression, indices)
    result, = evaluate([tensor])
    return result.arr


def test_collocated_coefficient():
    q = Index(extent=2)
    i = Index(extent=2)
    values = numpy.array([2., 3.])
    c = Literal(values)
    delta = Delta(q, i)
    terms = MonomialSum()
    terms.add((q,), (delta,), 1 / c[q])

    assert numpy.allclose(evaluate_monomials(terms, (i,)), 1 / values)


@pytest.mark.parametrize("extent", [2, 3, 5])
def test_sum_preserves_terms_independent_of_the_index(extent):
    i = Index(extent=2)
    j = Index(extent=2)
    k = Index(extent=extent)
    values = numpy.arange(2 * extent, dtype=float).reshape(2, extent)
    weights = numpy.array([1., 2.])
    A = Literal(values)
    b = Literal(weights)
    terms = MonomialSum()
    terms.add((k,), (A[i, k] + b[i], b[j]), one)
    terms.add((k,), (b[i], b[j]), one)

    expected = numpy.outer(values.sum(axis=1) + 2 * extent * weights, weights)
    assert numpy.array_equal(evaluate_monomials(terms, (i, j)), expected)


def test_linear_maps_with_reused_bound_index():
    i, j, k = indices(3)
    values = numpy.arange(6, dtype=float).reshape(2, 3)
    A = Literal(values)
    left = IndexSum(A[i, k], (k,))
    right = IndexSum(A[j, k], (k,))
    terms = MonomialSum()
    terms.add((), (left, right), one)

    sums = values.sum(axis=1)
    assert numpy.array_equal(evaluate_monomials(terms, (i, j)), numpy.outer(sums, sums))


def test_multiplicity_of_summands_in_linear_maps():
    i, j = indices(2)
    x = numpy.array([2., 3.])
    y = numpy.array([1., 4.])
    a = Literal(x)
    b = Literal(y)
    left = a[i] + b[i] + a[i]
    right = a[j] + b[j] + b[j]
    terms = MonomialSum()
    terms.add((), (left, right), one)

    expected = numpy.outer(2 * x + y, x + 2 * y)
    assert numpy.array_equal(evaluate_monomials(terms, (i, j)), expected)


if __name__ == "__main__":
    import os
    import sys
    pytest.main(args=[os.path.abspath(__file__)] + sys.argv[1:])
