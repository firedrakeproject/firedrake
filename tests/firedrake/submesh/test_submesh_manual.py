from firedrake import *
import pytest


@pytest.fixture(scope="module")
def mesh():
    # [mesh 1]
    square = UnitSquareMesh(2, 2)
    x, y = SpatialCoordinate(square)
    DG0 = FunctionSpace(square, "DG", 0)
    DGT0 = FunctionSpace(square, "DGT", 0)
    left_cells = Function(DG0).interpolate(conditional(x < 0.5, 1, 0))
    right_cells = Function(DG0).interpolate(1 - left_cells)
    facets = Function(DGT0).interpolate(conditional(abs(x - 0.5) < 1e-12, 1, 0))
    mesh = RelabeledMesh(square, [left_cells, right_cells, facets], [1, 2, 10])
    # [mesh 2]
    return mesh


@pytest.fixture(scope="module")
def mesh_left(mesh):
    # [mesh_left 1]
    mesh_left = Submesh(mesh, subdomain_id=1)
    # [mesh_left 2]
    return mesh_left


@pytest.fixture(scope="module")
def mesh_interface(mesh):
    # [mesh_interface 1]
    mesh_interface = Submesh(
        mesh, subdim=mesh.topological_dimension - 1, subdomain_id=10
    )
    # [mesh_interface 2]
    return mesh_interface


def test_interface_length(mesh, mesh_left, mesh_interface):
    # [test_interface_length 1]
    length_on_parent = assemble(1 * dS(10, domain=mesh))
    length_on_left = assemble(1 * ds(10, domain=mesh_left))
    length_on_interface = assemble(1 * dx(mesh_interface))
    # [test_interface_length 2]
    assert (length_on_parent, length_on_left, length_on_interface) == pytest.approx((1, 1, 1))


@pytest.fixture(scope="module")
def fields(mesh, mesh_left):
    # [fields 1]
    x, y = SpatialCoordinate(mesh)
    V = FunctionSpace(mesh, "CG", 1)
    V_left = FunctionSpace(mesh_left, "CG", 1)
    f = Function(V).interpolate(x + y)
    f_left = Function(V_left).assign(f)
    # [fields 2]
    return f, f_left


def test_assign_missing_dofs(mesh, fields):
    f, f_left = fields
    V = f.function_space()
    # [test_assign_missing_dofs 1]
    extended = Function(V).assign(-1)
    extended.assign(f_left, allow_missing_dofs=True)
    # [test_assign_missing_dofs 2]
    x, y = SpatialCoordinate(mesh)
    expected = Function(V).interpolate(conditional(x <= 0.5, x + y, -1))
    assert errornorm(expected, extended) < 1e-12


def test_interpolate_quadratic(mesh_left, fields):
    f, _ = fields
    # [test_interpolate_quadratic 1]
    P2 = FunctionSpace(mesh_left, "CG", 2)
    g = assemble(interpolate(f**2, P2))
    # [test_interpolate_quadratic 2]
    x, y = SpatialCoordinate(mesh_left)
    assert errornorm((x + y)**2, g) < 1e-12


def test_cell_integral(mesh, mesh_left, fields):
    f, f_left = fields
    # [test_cell_integral 1]
    dx_left = dx(mesh_left, intersect_measures=(dx(mesh),))
    dx_parent = dx(mesh, intersect_measures=(dx(mesh_left),))
    on_left = assemble(f * f_left * dx_left)
    on_parent = assemble(f * f_left * dx_parent(1))
    # [test_cell_integral 2]
    assert (on_left, on_parent) == pytest.approx((1/3, 1/3))


def test_boundary_flux(mesh):
    # [test_boundary_flux 1]
    mesh_boundary = Submesh(mesh, subdomain_id="on_boundary")
    dx_boundary = dx(mesh_boundary, intersect_measures=(ds(mesh),))
    X = SpatialCoordinate(mesh)
    n = FacetNormal(mesh)
    flux = assemble(dot(X, n) * dx_boundary)
    # [test_boundary_flux 2]
    assert flux == pytest.approx(2)


def test_average_trace(mesh, mesh_interface, fields):
    f, _ = fields
    # [test_average_trace 1]
    Q = FunctionSpace(mesh_interface, "CG", 1)
    f_interface = Function(Q).interpolate(f)
    x, y = SpatialCoordinate(mesh)
    P0 = FunctionSpace(mesh, "DG", 0)
    k = Function(P0).interpolate(conditional(x < 0.5, 2, 4))
    dS_parent = dS(mesh, intersect_measures=(dx(mesh_interface),))
    integral = assemble(avg(k) * f_interface * dS_parent(10))
    # [test_average_trace 2]
    assert integral == pytest.approx(3)


def test_opposite_normals(mesh, mesh_left):
    # [test_opposite_normals 1]
    mesh_right = Submesh(mesh, subdomain_id=2)
    ds_left = ds(mesh_left, intersect_measures=(ds(mesh_right),))
    n_left = FacetNormal(mesh_left)
    n_right = FacetNormal(mesh_right)
    normal_product = assemble(dot(n_left, n_right) * ds_left(10))
    # [test_opposite_normals 2]
    assert normal_product == pytest.approx(-1)


@pytest.mark.parallel([1, 2])
def test_mixed_solution(mesh, mesh_interface):
    # [test_mixed_solution 1]
    V = FunctionSpace(mesh, "CG", 1)
    Q = FunctionSpace(mesh_interface, "CG", 1)
    W = V * Q
    u, p = TrialFunctions(W)
    v, q = TestFunctions(W)
    # [test_mixed_solution 2]
    dx_interface = dx(mesh_interface, intersect_measures=(dS(mesh),))
    a = (inner(grad(u), grad(v)) * dx(mesh)
         + inner(p, q) * dx(mesh_interface)
         + inner(avg(u) - p, avg(v) - q) * dx_interface)
    L = inner(Constant(1), q) * dx(mesh_interface)
    # [test_mixed_solution 3]
    bc = DirichletBC(W.sub(0), 0, (1, 2))
    solution = Function(W)
    solve(a == L, solution, bcs=bc)
    u_h, p_h = solution.subfunctions
    # [test_mixed_solution 4]
    x, y = SpatialCoordinate(mesh)
    exact = (1 - abs(2*x - 1)) / 9
    assert errornorm(exact, u_h) + errornorm(Constant(5/9), p_h) < 1e-10
