from firedrake import *
from scipy.special import iv, jn, jv, kv, yn, yv
import numpy as np
import pytest
import pyop3 as op3

no_boost_math = op3.cc.get_boost_math_tr1() is None


@pytest.mark.skipif(utils.complex_mode, reason="Complex bessel functions are not implemented.")
def test_bessel_functions():

    mesh = UnitDiskMesh(3)
    V = FunctionSpace(mesh, "CG", 1)

    x, y = SpatialCoordinate(mesh)

    expr = sqrt(x**2+y**2)
    uexact = bessel_J(1, expr)
    assert np.allclose(assemble(Function(V).interpolate(uexact)).dat.data,
                       jn(1, assemble(Function(V).interpolate(expr)).dat.data))

    expr = sqrt(x*x + y*y)
    uexact = bessel_J(1, expr)
    assert np.allclose(assemble(Function(V).interpolate(uexact)).dat.data,
                       jn(1, assemble(Function(V).interpolate(expr)).dat.data))

    expr = x
    uexact = bessel_J(1, expr)
    assert np.allclose(assemble(Function(V).interpolate(uexact)).dat.data,
                       jn(1, assemble(Function(V).interpolate(expr)).dat.data))


@pytest.mark.skipif(utils.complex_mode, reason="Complex bessel functions are not implemented.")
@pytest.mark.parametrize(("bessel", "reference"), [(bessel_J, jn), (bessel_Y, yn)])
@pytest.mark.parametrize("nu", [0, 2, -3])
def test_bessel_functions_of_integer_order(bessel, reference, nu):
    # These do not need Boost.Math
    mesh = UnitDiskMesh(3)
    V = FunctionSpace(mesh, "CG", 1)

    x, y = SpatialCoordinate(mesh)

    expr = 1 + 4*sqrt(x**2 + y**2)
    u = assemble(Function(V).interpolate(bessel(nu, expr)))
    r = assemble(Function(V).interpolate(expr))
    assert np.allclose(u.dat.data_ro, reference(nu, r.dat.data_ro))


@pytest.mark.skipif(utils.complex_mode, reason="Complex bessel functions are not implemented.")
@pytest.mark.skipif(no_boost_math, reason="PETSc is not configured with Boost.Math")
@pytest.mark.parametrize(("bessel", "reference"), [
    (bessel_J, jv), (bessel_Y, yv), (bessel_I, iv), (bessel_K, kv)])
@pytest.mark.parametrize("nu", [0.5, -1.5, 1/3, 2])
def test_bessel_functions_of_real_order(bessel, reference, nu):
    mesh = UnitDiskMesh(3)
    V = FunctionSpace(mesh, "CG", 1)

    x, y = SpatialCoordinate(mesh)

    expr = 1 + 4*sqrt(x**2 + y**2)
    u = assemble(Function(V).interpolate(bessel(nu, expr)))
    r = assemble(Function(V).interpolate(expr))
    assert np.allclose(u.dat.data_ro, reference(nu, r.dat.data_ro))


@pytest.mark.skipif(utils.complex_mode, reason="Complex bessel functions are not implemented.")
@pytest.mark.skipif(not no_boost_math, reason="PETSc is configured with Boost.Math")
@pytest.mark.parametrize(("bessel", "nu"), [(bessel_J, 0.5), (bessel_I, 1)])
def test_bessel_functions_without_boost_math(bessel, nu):
    mesh = UnitDiskMesh(3)
    V = FunctionSpace(mesh, "CG", 1)

    x, y = SpatialCoordinate(mesh)

    with pytest.raises(RuntimeError, match="--with-boost-lib"):
        assemble(Function(V).interpolate(bessel(nu, 1 + x**2 + y**2)))
