import ctypes
import subprocess

import loopy as lp
import numpy
import pytest
from scipy import special

import petsctools
import pyop3.cc
from finat.ufl import FiniteElement, VectorElement
from gem.gem import (Index, Indexed, IndexSum, Literal, MathFunction, Product,
                     Variable)
from ufl import (Coefficient, FunctionSpace, Mesh, bessel_I, bessel_J,
                 bessel_K, bessel_Y, dx, triangle)

from tsfc import compile_form, impero_utils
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


@pytest.fixture
def without_boost_math(monkeypatch):
    monkeypatch.setattr(pyop3.cc, "get_boost_math_tr1", lambda: None)


@pytest.fixture
def with_boost_math(monkeypatch):
    library = pyop3.cc.Library(include_dirs=("/boost/include",), lib_dirs=("/boost/lib",),
                               libs=("boost_math_tr1",))
    monkeypatch.setattr(pyop3.cc, "get_boost_math_tr1", lambda: library)


def compile_bessel_form(bessel, nu):
    mesh = Mesh(VectorElement("Lagrange", triangle, 1))
    V = FunctionSpace(mesh, FiniteElement("Lagrange", triangle, 1))
    f = Coefficient(V)
    kernel, = compile_form(bessel(nu, f) * dx)
    return kernel, lp.generate_code_v2(kernel.ast).device_code()


@pytest.mark.parametrize(("bessel", "name"), [(bessel_J, "jn"), (bessel_Y, "yn")])
@pytest.mark.parametrize("nu", [0, 1, 2, -3, 2.0])
def test_bessel_function_of_integer_order(bessel, name, nu, without_boost_math):
    # The C library computes J and Y of integer order without Boost.Math
    kernel, code = compile_bessel_form(bessel, nu)
    assert f"{name}({int(nu)}," in code
    assert "boost" not in code
    assert not kernel.needs_boost_math


@pytest.mark.parametrize(("bessel", "nu", "name"), [
    (bessel_J, 0.5, "boost_cyl_bessel_j"),
    (bessel_Y, 1/3, "boost_cyl_neumann"),
    (bessel_I, 0, "boost_cyl_bessel_i"),
    (bessel_I, 2.5, "boost_cyl_bessel_i"),
    (bessel_K, 1, "boost_cyl_bessel_k"),
    (bessel_K, -0.5, "boost_cyl_bessel_k"),
])
def test_bessel_function_with_boost_math(bessel, nu, name, with_boost_math):
    # bessel_J(0.5, f) must not be computed as bessel_J(0, f)
    kernel, code = compile_bessel_form(bessel, nu)
    assert f"{name}(" in code
    assert "#include <boost/math/tr1.hpp>" in code
    assert kernel.needs_boost_math


@pytest.mark.parametrize(("bessel", "nu"), [
    (bessel_J, 0.5), (bessel_Y, -1.5), (bessel_I, 0), (bessel_K, 2)])
def test_bessel_function_without_boost_math(bessel, nu, without_boost_math):
    with pytest.raises(RuntimeError, match="--with-boost-lib"):
        compile_bessel_form(bessel, nu)


@pytest.mark.parametrize(("boost_include", "boost_lib", "expected"), [
    ("", "", None),
    ("-I/boost/include", "", None),
    ("-I/boost/include", "-L/boost/lib -lboost_system", None),
    ("-I/boost/include", "-Wl,-rpath,/boost/lib -L/boost/lib -lboost_math_tr1",
     pyop3.cc.Library(include_dirs=("/boost/include",), lib_dirs=("/boost/lib",),
                      libs=("boost_math_tr1",))),
    ("-I/boost/include", "/boost/lib/libboost_math_tr1.so",
     pyop3.cc.Library(include_dirs=("/boost/include",), lib_dirs=("/boost/lib",),
                      libs=("boost_math_tr1",))),
])
def test_get_boost_math_tr1(boost_include, boost_lib, expected, monkeypatch):
    petscvariables = {"BOOST_INCLUDE": boost_include, "BOOST_LIB": boost_lib}
    monkeypatch.setattr(petsctools, "get_petscvariables", lambda: petscvariables)
    assert pyop3.cc.get_boost_math_tr1() == expected


def compile_and_run_bessel(name, nu, x, library, tmp_path):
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
    compiler = petsctools.get_petscvariables()["CC"]
    subprocess.run([compiler, "-std=gnu11", "-O2", "-shared", "-fPIC", "-o", str(lib), str(src),
                    *(f"-I{d}" for d in library.include_dirs),
                    *(f"-L{d}" for d in library.lib_dirs),
                    *(f"-Wl,-rpath,{d}" for d in library.lib_dirs),
                    *(f"-l{name}" for name in library.libs), "-lm"],
                   check=True, capture_output=True)
    fn = ctypes.CDLL(str(lib)).bessel_kernel
    pointer = numpy.ctypeslib.ndpointer(numpy.float64, flags="C_CONTIGUOUS")
    fn.argtypes = [pointer, pointer]
    fn.restype = None

    result = numpy.zeros(n)
    fn(result, numpy.ascontiguousarray(x, dtype=numpy.float64))
    return result


@pytest.mark.skipif(pyop3.cc.get_boost_math_tr1() is None,
                    reason="PETSc is not configured with Boost.Math")
@pytest.mark.parametrize(("name", "reference"), [
    ("cyl_bessel_j", special.jv),
    ("cyl_bessel_y", special.yv),
    ("cyl_bessel_i", special.iv),
    ("cyl_bessel_k", special.kv),
])
@pytest.mark.parametrize("nu", [0, 1, 2, -1, -3, 0.5, 1.5, -0.5, -2.25, 1/3, 7.3, 25.6])
def test_bessel_function_values(name, reference, nu, tmp_path):
    x = numpy.concatenate([[1e-3, 0.1, 0.5, 1, 2, 2.5, 5, 7.5, 10, 20, 25, 40, 75],
                           numpy.linspace(0.05, 30, 37)])
    result = compile_and_run_bessel(name, nu, x, pyop3.cc.get_boost_math_tr1(), tmp_path)
    expected = reference(nu, x)
    # Absolute error where the value is small, relative where it is large
    assert numpy.all(numpy.abs(result - expected) <= 1e-10 * numpy.maximum(numpy.abs(expected), 1))


if __name__ == "__main__":
    import os
    import sys
    pytest.main(args=[os.path.abspath(__file__)] + sys.argv[1:])
