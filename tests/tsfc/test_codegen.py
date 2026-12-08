import ctypes
import os
import subprocess
import sys

import loopy as lp
import numpy
import pytest
from scipy import special

from finat.ufl import FiniteElement, VectorElement
from gem import impero_utils
from gem.gem import (Index, Indexed, IndexSum, Literal, MathFunction, Product,
                     Variable)
from ufl import (Coefficient, FunctionSpace, Mesh, bessel_I, bessel_J,
                 bessel_K, bessel_Y, dx, triangle)

from tsfc import compile_form
from tsfc.loopy import generate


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


def compile_and_run_bessel(name, nu, x, tmp_path):
    """Generate C code for name(nu, x[i]), compile it and return the values."""
    n = len(x)
    i = Index(extent=n)
    expr = MathFunction(name, Literal(nu), Indexed(Variable("x", (n,)), (i,)))
    impero_c = impero_utils.compile_gem([(Indexed(Variable("R", (n,)), (i,)), expr)], (i,))
    args = [lp.GlobalArg("R", dtype=numpy.float64, shape=(n,)),
            lp.GlobalArg("x", dtype=numpy.float64, shape=(n,))]
    knl, _ = generate(impero_c, args, numpy.float64, kernel_name="bessel_kernel")
    code = lp.generate_code_v2(knl).device_code()

    src = tmp_path / "bessel_kernel.c"
    lib = tmp_path / "bessel_kernel.so"
    src.write_text(code)
    # Firedrake compiles kernels with -O3 -ffast-math by default
    compiler = os.environ.get("CC", "cc")
    subprocess.run([compiler, "-std=gnu11", "-O3", "-ffast-math", "-shared", "-fPIC",
                    "-o", str(lib), str(src), "-lm"],
                   check=True, capture_output=True)
    fn = ctypes.CDLL(str(lib)).bessel_kernel
    pointer = numpy.ctypeslib.ndpointer(numpy.float64, flags="C_CONTIGUOUS")
    fn.argtypes = [pointer, pointer]
    fn.restype = None

    result = numpy.zeros(n)
    fn(result, numpy.ascontiguousarray(x, dtype=numpy.float64))
    return result


@pytest.mark.parametrize(("name", "reference"), [
    ("cyl_bessel_j", special.jv),
    ("cyl_bessel_y", special.yv),
    ("cyl_bessel_i", special.iv),
    ("cyl_bessel_k", special.kv),
])
@pytest.mark.parametrize("nu", [0, 1, 2, -1, -3, 0.5, 1.5, -0.5, -2.25, 1/3, 7.3, 25.6])
def test_bessel_function_values(name, reference, nu, tmp_path):
    # The C library only has J and Y of integer order: the other cases are
    # computed by the code in tsfc/bessel.c.
    x = numpy.concatenate([[1e-3, 0.1, 0.5, 1, 2, 2.5, 5, 7.5, 10, 20, 25, 40, 75],
                           numpy.linspace(0.05, 30, 37)])
    result = compile_and_run_bessel(name, nu, x, tmp_path)
    expected = reference(nu, x)
    # Absolute error where the value is small, relative where it is large
    assert numpy.all(numpy.abs(result - expected) <= 1e-10 * numpy.maximum(numpy.abs(expected), 1))


@pytest.mark.parametrize("bessel", [bessel_J, bessel_Y, bessel_I, bessel_K])
def test_bessel_function_of_real_order_in_form(bessel):
    # bessel_J(0.5, f) must not be computed as bessel_J(0, f)
    mesh = Mesh(VectorElement("Lagrange", triangle, 1))
    V = FunctionSpace(mesh, FiniteElement("Lagrange", triangle, 1))
    f = Coefficient(V)
    kernel, = compile_form(bessel(0.5, f) * dx)
    code = lp.generate_code_v2(kernel.ast).device_code()
    name = f"tsfc_cyl_bessel_{bessel.__name__[-1].lower()}"
    assert f"{name}(0.5," in code
    assert f"double {name}(double " in code


if __name__ == "__main__":
    pytest.main(args=[os.path.abspath(__file__)] + sys.argv[1:])
