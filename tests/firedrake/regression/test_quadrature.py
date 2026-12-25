from math import sqrt

from firedrake import *
import pytest
import numpy as np
import pyop3 as op3


@pytest.fixture(params=[False, True], ids=["triangle", "quadrilateral"])
def mesh(request):
    return UnitSquareMesh(5, 5, quadrilateral=request.param)


def test_hand_specified_quadrature(mesh):
    V = FunctionSpace(mesh, 'CG', 2)
    v = TestFunction(V)

    a = conj(v) * dx

    a_q0 = assemble(a, form_compiler_parameters={'quadrature_degree': 0})
    a_q2 = assemble(a, form_compiler_parameters={'quadrature_degree': 2})

    assert not np.allclose(a_q0.dat.data, a_q2.dat.data)


def test_hand_specified_max_quadrature():
    mesh = UnitIntervalMesh(1)

    x, = SpatialCoordinate(mesh)
    a = (x**4)*dx

    # These should be the same because we only need degree=4 for exact integration.
    x4 = assemble(a)
    x4_maxquad5 = assemble(a, form_compiler_parameters={"max_quadrature_degree": 5})

    assert np.isclose(x4, x4_maxquad5)

    # These should be the same because degree=2 will limit the quadrature
    x4_quad2 = assemble(a, form_compiler_parameters={"quadrature_degree": 2})
    x4_maxquad2 = assemble(a, form_compiler_parameters={"max_quadrature_degree": 2})

    assert np.isclose(x4_quad2, x4_maxquad2)


@pytest.mark.parametrize("diagonal", [False, True])
@pytest.mark.parametrize("mat_type", ["matfree", "aij"])
@pytest.mark.parametrize("family", ["Quadrature", "Boundary Quadrature"])
def test_quadrature_element(mesh, family, mat_type, diagonal):
    V = FunctionSpace(mesh, family, 2)
    v = TestFunction(V)
    u = TrialFunction(V)
    if family == "Boundary Quadrature":
        a = inner(u, v) * ds + inner(u('+'), v('+')) * dS
    else:
        a = inner(u, v) * dx

    assemble(a, mat_type=mat_type, diagonal=diagonal)


@pytest.fixture(params=[UnitTriangleMesh, UnitTetrahedronMesh])
def simplex_mesh(request):
    mesh = request.param()
    # Shear the cell so that the stiffness matrix includes cross derivatives.
    x, y, *rest = SpatialCoordinate(mesh)
    mesh.coordinates.interpolate(as_vector([x + y, y, *rest]))
    return mesh


@pytest.fixture(params=[("CG", "integral"), ("DG", "integral"), ("Bernstein", None)],
                ids=["CG", "DG", "Bernstein"])
def simplex_space(simplex_mesh, request):
    family, variant = request.param
    return FunctionSpace(simplex_mesh, family, 3, variant=variant)


@pytest.mark.parametrize("degree", [1, 2, 3])
def test_piola_map_on_simplex(simplex_mesh, degree):
    V = FunctionSpace(simplex_mesh, "RT", degree)
    u = TrialFunction(V)
    v = TestFunction(V)
    a = (inner(u, v) + inner(div(u), div(v))) * dx

    expected = assemble(a, form_compiler_parameters={"mode": "vanilla"})
    result = assemble(a, form_compiler_parameters={"mode": "spectral"})
    np.testing.assert_allclose(result.M.values, expected.M.values, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("integrand", [
    inner,
    pytest.param(lambda u, v: inner(grad(u), grad(v)), id="laplacian"),
])
def test_collapsed_quadrature_matrix(simplex_space, integrand):
    u = TrialFunction(simplex_space)
    v = TestFunction(simplex_space)
    a = integrand(u, v)

    expected = assemble(a * dx(scheme="canonical"))
    result = assemble(a * dx(scheme="collapsed"))
    np.testing.assert_allclose(result.M.values, expected.M.values, rtol=1e-12, atol=1e-12)


def test_collapsed_mass_diagonal(simplex_space):
    u = TrialFunction(simplex_space)
    v = TestFunction(simplex_space)
    a = inner(u, v)

    matrix = assemble(a * dx(scheme="canonical"))
    diagonal = assemble(a * dx(scheme="collapsed"), diagonal=True)
    np.testing.assert_allclose(diagonal.dat.data_ro, matrix.M.values.diagonal(), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("make_space", [FunctionSpace, VectorFunctionSpace])
@pytest.mark.parametrize("degree", [2, 3])
def test_collapsed_helmholtz_action(simplex_mesh, make_space, degree):
    V = make_space(simplex_mesh, "CG", degree, variant="integral")
    u = TrialFunction(V)
    v = TestFunction(V)
    pcg = PCG64(seed=0)
    rng = RandomGenerator(pcg)
    w = rng.uniform(V, 0, 1)
    integrand = inner(u, v) + inner(grad(u), grad(v))

    A = assemble(integrand * dx(scheme="canonical"), form_compiler_parameters={"mode": "vanilla"})
    form = action(integrand * dx(scheme="collapsed"), w)
    b = assemble(form)
    expected = A.M.values @ w.dat.data_ro.ravel()
    np.testing.assert_allclose(b.dat.data_ro.ravel(), expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("mode", ["spectral", "coffee"])
def test_collapsed_laplacian_assignment(simplex_space, mode):
    V = simplex_space
    v = TestFunction(V)
    coefficients = np.arange(V.dim(), dtype=float)
    w = Function(V, val=coefficients)
    integrand = inner(grad(w), grad(v))

    expected = assemble(integrand * dx(scheme="canonical"))
    Vdual = V.dual()
    result = Cofunction(Vdual).assign(2)
    assemble(integrand * dx(scheme="collapsed"), tensor=result, access=op3.WRITE,
             needs_zeroing=False, form_compiler_parameters={"mode": mode})
    np.testing.assert_allclose(result.dat.data_ro, expected.dat.data_ro, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("family", ["CG", "DG"])
@pytest.mark.parametrize("mode", ["spectral", "coffee"])
def test_collapsed_laplacian_single_point(simplex_mesh, family, mode):
    V = FunctionSpace(simplex_mesh, family, 1, variant="integral")
    v = TestFunction(V)
    x = SpatialCoordinate(simplex_mesh)
    u = Function(V).interpolate(sum(x))
    integrand = inner(grad(u), grad(v))

    expected = assemble(integrand * dx(scheme="canonical"))
    result = assemble(integrand * dx(scheme="collapsed"), form_compiler_parameters={"mode": mode})
    np.testing.assert_allclose(result.dat.data_ro, expected.dat.data_ro, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("mode", ["spectral", "coffee"])
def test_collapsed_quadrature_weighted_derivative(mode):
    mesh = UnitTriangleMesh()
    V = FunctionSpace(mesh, "Bernstein", 1)
    Q = FunctionSpace(mesh, "Quadrature", 2, quad_scheme="collapsed")
    u = TrialFunction(V)
    v = TestFunction(Q)
    x, _ = SpatialCoordinate(mesh)
    c = Function(V).interpolate(1 + x)

    A = assemble(inner(u.dx(0) / c, v) * dx, form_compiler_parameters={"mode": mode})
    # The derivative of c with respect to x is one.
    expected = assemble(inner(1 / c, v) * dx)
    np.testing.assert_allclose(A.M.values @ c.dat.data_ro, expected.dat.data_ro)


def test_bernstein_laplacian_invariant_under_constant_shift():
    mesh = UnitTriangleMesh()
    V = FunctionSpace(mesh, "Bernstein", 3)
    v = TestFunction(V)
    # Use integers so that the shift preserves every coefficient difference exactly.
    coefficients = np.arange(V.dim(), dtype=float)
    u = Function(V, val=coefficients)
    shifted = Function(V, val=coefficients + 2**40)

    expected = assemble(inner(grad(u), grad(v)) * dx(scheme="canonical"))
    result = assemble(inner(grad(shifted), grad(v)) * dx)
    np.testing.assert_allclose(result.dat.data_ro, expected.dat.data_ro, atol=1e-12, rtol=1e-12)


def test_collapsed_quadrature_lowest_degree_mass_matrix(simplex_mesh):
    V = FunctionSpace(simplex_mesh, "DG", 0, variant="integral")
    u = TrialFunction(V)
    v = TestFunction(V)
    a = inner(u, v) * dx(scheme="collapsed")
    A = assemble(a).M.values

    volume = assemble(1 * dx(domain=simplex_mesh))
    np.testing.assert_allclose(A, [[volume]])


def test_collapsed_quadrature_rectangular_matrix():
    # Combine two quadrature rules in a form with a rectangular matrix.
    mesh = UnitTetrahedronMesh()
    V = FunctionSpace(mesh, "Bernstein", 2)
    W = FunctionSpace(mesh, "CG", 3, variant="integral")
    u = TrialFunction(V)
    w = TestFunction(W)
    integrand = inner(grad(u), grad(w))
    canonical = integrand * dx(scheme="canonical")
    collapsed = integrand * dx(scheme="collapsed")

    A = assemble(canonical + 2 * collapsed).M.values
    expected = assemble(3 * canonical).M.values
    np.testing.assert_allclose(A, expected, rtol=1e-12, atol=1e-12)


@pytest.fixture(params=[FunctionSpace, VectorFunctionSpace, TensorFunctionSpace],
                ids=lambda space: space.__name__)
def boundary_quadrature_data(mesh, request):
    V = request.param(mesh, "Boundary Quadrature", 2)
    x = SpatialCoordinate(mesh)
    if V.value_shape == ():
        expr = x[0]**2 + x[1]
    elif len(V.value_shape) == 1:
        expr = as_vector([x[0]**2, x[1]])
    else:
        expr = as_tensor([[x[0]**2, x[1]], [x[0]*x[1], 1 + x[0]]])
    return V, expr


@pytest.mark.parallel([1, 2])
def test_boundary_quadrature_interpolation(boundary_quadrature_data):
    V, expr = boundary_quadrature_data
    f = Function(V).interpolate(expr)
    error = f - expr

    # The functionals are point evaluations, so interpolation is exact there
    assert sqrt(abs(assemble(inner(error, error) * ds))) < 1e-12
    trace = error('+')
    assert sqrt(abs(assemble(inner(trace, trace) * dS))) < 1e-12


@pytest.mark.parallel([1, 2])
def test_boundary_quadrature_interpolation_in_form(boundary_quadrature_data):
    V, expr = boundary_quadrature_data
    error = interpolate(expr, V) - expr
    assert sqrt(abs(assemble(inner(error, error) * ds))) < 1e-12
    trace = error('+')
    assert sqrt(abs(assemble(inner(trace, trace) * dS))) < 1e-12
