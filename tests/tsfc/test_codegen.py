import pytest

from finat.ufl import FiniteElement, VectorElement
from gem import impero_utils
from gem.gem import Index, Indexed, IndexSum, Product, Variable
from ufl import (Coefficient, FunctionSpace, Mesh, bessel_I, bessel_J,
                 bessel_K, bessel_Y, dx, triangle)

from tsfc import compile_form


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


@pytest.mark.parametrize("bessel", [bessel_J, bessel_Y])
def test_bessel_function_of_non_integer_order_raises(bessel):
    # The C library has Bessel functions of integer order only, so
    # bessel_J(0.5, f) must not be computed as bessel_J(0, f).
    mesh = Mesh(VectorElement("Lagrange", triangle, 1))
    V = FunctionSpace(mesh, FiniteElement("Lagrange", triangle, 1))
    f = Coefficient(V)
    form = bessel(0.5, f) * dx
    with pytest.raises(NotImplementedError):
        compile_form(form)


@pytest.mark.parametrize("bessel", [bessel_I, bessel_K])
def test_modified_bessel_function_raises(bessel):
    # The C library has no modified Bessel functions.
    mesh = Mesh(VectorElement("Lagrange", triangle, 1))
    V = FunctionSpace(mesh, FiniteElement("Lagrange", triangle, 1))
    f = Coefficient(V)
    form = bessel(1, f) * dx
    with pytest.raises(NotImplementedError):
        compile_form(form)


if __name__ == "__main__":
    import os
    import sys
    pytest.main(args=[os.path.abspath(__file__)] + sys.argv[1:])
