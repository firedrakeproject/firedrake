import numpy
import pytest
import ufl
from firedrake import *


@pytest.fixture(scope="module")
def mesh():
    return UnitSquareMesh(10, 10)


@pytest.fixture(params=[("Argyris", 5), ("Bell", 5), ("HCT", 3),
                        ("Morley", 2), ("Hermite", 3),
                        ("PS6", 2), ("PS12", 2)],
                scope="module",
                ids=lambda x: x[0])
def element(request):
    return request.param


@pytest.fixture(scope="module")
def V(element, mesh):
    return FunctionSpace(mesh, *element)


@pytest.fixture(params=["coefficient", "grad"])
def which(request):
    return request.param


@pytest.fixture
def tolerance(element, which):
    name, _ = element
    if name == "Bell":
        # Not sure why this is worse
        if which == "coefficient":
            return 1e-6
        elif which == "grad":
            return 1e-4
    else:
        return 1e-6


@pytest.fixture
def expect(V, which):
    x, y = SpatialCoordinate(V.mesh())
    expr = (x + y)**(V.ufl_element().degree())
    if which == "coefficient":
        return expr
    elif which == "grad":
        a, b = grad(expr)
        return a + b


def test_interpolate_zany_into_cg(V, mesh, which, expect, tolerance):
    degree = V.ufl_element().degree()
    Vcg = FunctionSpace(mesh, "P", degree)

    x, y = SpatialCoordinate(mesh)

    f = Function(V)
    g = Function(Vcg)

    expr = (x + y)**degree
    f.project(expr, solver_parameters={"ksp_type": "preonly",
                                       "pc_type": "lu"})

    if which == "coefficient":
        g.interpolate(f)
    elif which == "grad":
        a, b = grad(f)
        g.interpolate(a + b)

    assert numpy.allclose(norm(g - expect), 0, atol=tolerance)


@pytest.fixture
def vom(mesh):
    return VertexOnlyMesh(mesh, [(0.5, 0.5), (0.31, 0.72)])


@pytest.fixture
def expr_at_vom(V, which, vom):
    mesh = V.mesh()
    degree = V.ufl_element().degree()
    x, y = SpatialCoordinate(mesh)
    expr = (x + y)**degree

    if which == "coefficient":
        P0 = FunctionSpace(vom, "DG", 0)
    elif which == "grad":
        expr = ufl.algorithms.expand_derivatives(grad(expr))
        P0 = VectorFunctionSpace(vom, "DG", 0)

    fvom = Function(P0)
    point = Constant([0] * mesh.geometric_dimension)
    expr_at_pt = ufl.replace(expr, {SpatialCoordinate(mesh): point})
    for i, pt in enumerate(vom.coordinates.dat.data_ro):
        point.assign(pt)
        fvom.dat.data[i] = numpy.asarray(expr_at_pt, dtype=float)
    return fvom


def test_interpolate_zany_into_vom(V, mesh, which, expr_at_vom):
    degree = V.ufl_element().degree()
    x, y = SpatialCoordinate(mesh)
    expr = (x + y)**degree

    f = Function(V)
    f.project(expr, solver_parameters={"ksp_type": "preonly",
                                       "pc_type": "lu"})
    fexpr = f
    vexpr = TestFunction(V)
    if which == "grad":
        fexpr = grad(fexpr)
        vexpr = grad(vexpr)

    P0 = expr_at_vom.function_space()

    # Interpolate a Function into P0(vom)
    f_at_vom = assemble(interpolate(fexpr, P0))
    assert numpy.allclose(f_at_vom.dat.data_ro, expr_at_vom.dat.data_ro)

    # Construct a Cofunction on P0(vom)*
    Fvom = Cofunction(P0.dual()).assign(1)
    expected_action = assemble(action(Fvom, expr_at_vom))

    # Interpolate a Function into Fvom
    f_at_vom = assemble(interpolate(fexpr, Fvom))
    assert numpy.allclose(f_at_vom, expected_action)

    # Interpolate a TestFunction into Fvom
    expr_vom = assemble(interpolate(vexpr, Fvom))
    f_at_vom = assemble(action(expr_vom, f))
    assert numpy.allclose(f_at_vom, expected_action)


@pytest.mark.parametrize("family,degree", [("Bernardi-Raugel", 1)])
def test_interpolate_into_zany_piola_mapped(mesh, family, degree):
    V = FunctionSpace(mesh, family, degree)

    CG = VectorFunctionSpace(mesh, "CG", 1)
    RT = FunctionSpace(mesh, "RT", 1)

    x = SpatialCoordinate(mesh)
    u1 = Function(CG).interpolate(x)
    u2 = Function(RT).interpolate(x)

    for source in (x, u1, u2):
        u = assemble(interpolate(source, V))
        assert errornorm(source, u) < 1E-12


@pytest.mark.parallel(nprocs=[1, 2])
@pytest.mark.parametrize("family", ("Bernardi-Raugel", "Rotated-Bernardi-Raugel"))
def test_interpolate_into_vector_zany(mesh, family):
    base = FunctionSpace(mesh, family, 1)
    target = VectorFunctionSpace(mesh, family, 1, dim=2)
    x, y = SpatialCoordinate(mesh)
    rows = (as_vector((x, y**2)), as_vector((x*y, y)))
    source = Function(TensorFunctionSpace(mesh, "CG", 2)).interpolate(as_tensor(rows))
    expected = as_tensor([Function(base).interpolate(row) for row in rows])

    result = Function(target).interpolate(source)
    assert errornorm(expected, result) < 1e-12

    error = interpolate(source, target) - expected
    assert abs(assemble(inner(error, error) * dx)) < 1e-24


def test_interpolate_vector_zany_argument(element, mesh, which):
    V = VectorFunctionSpace(mesh, *element)
    v = TestFunction(V)
    operand = v if which == "coefficient" else grad(v)
    T = TensorFunctionSpace(mesh, "DG", 1, shape=operand.ufl_shape)
    c = Constant(numpy.arange(1, T.value_size + 1).reshape(operand.ufl_shape))
    L = inner(c, interpolate(operand, T)) * dx

    spectral = assemble(L)
    vanilla = assemble(L, form_compiler_parameters={"mode": "vanilla"})
    assert numpy.allclose(spectral.dat.data_ro, vanilla.dat.data_ro, rtol=1e-12, atol=1e-14)
