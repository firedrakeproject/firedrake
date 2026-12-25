from os.path import abspath, dirname, join
import numpy as np
import pytest
import pyop3 as op3
from pytest_mpi.parallel_assert import parallel_assert
from firedrake import *
from firedrake.utils import complex_mode
import ufl

cwd = abspath(dirname(__file__))


def mat_equals(a, b):
    """Check that two Matrices are equal."""
    a = a.petscmat.copy()
    a.axpy(-1.0, b.petscmat)
    return a.norm(norm_type=PETSc.NormType.NORM_FROBENIUS) < 1e-14


def test_constant():
    mesh = UnitSquareMesh(5, 5)
    cg1 = FunctionSpace(mesh, "CG", 1)
    f = assemble(interpolate(Constant(1.0), cg1))
    assert np.allclose(1.0, f.dat.data_ro)


def test_domainless_constant():
    mesh = UnitSquareMesh(5, 5)
    cg1 = FunctionSpace(mesh, "CG", 1)
    f = assemble(interpolate(1.0, cg1))
    assert np.allclose(1.0, f.dat.data_ro)


def test_zero_expression():
    mesh = UnitSquareMesh(2, 2)
    V = FunctionSpace(mesh, "CG", 1)
    x, y = SpatialCoordinate(mesh)
    c = Constant(2.0)

    f = Function(V).assign(1)
    f.interpolate((c * y).dx(0))

    assert np.allclose(f.dat.data_ro, 0.0)


def test_function():
    m = UnitTriangleMesh()
    x = SpatialCoordinate(m)
    V1 = FunctionSpace(m, 'P', 1)
    V2 = FunctionSpace(m, 'P', 2)

    f = assemble(interpolate(x[0]*x[0], V1))
    g = assemble(interpolate(f, V2))

    # g shall be equivalent to:
    h = assemble(interpolate(x[0], V2))

    assert np.allclose(g.dat.data_ro, h.dat.data_ro)


@pytest.mark.parallel([1, 2])
@pytest.mark.parametrize(
    ("access", "initial", "expected"),
    [
        pytest.param(op3.INC, 2.0, 2.0, id="inc"),
        pytest.param(op3.MIN_WRITE, 3.0, 3.0, id="min", marks=pytest.mark.skipcomplex),
        pytest.param(op3.MAX_WRITE, -3.0, -3.0, id="max", marks=pytest.mark.skipcomplex),
    ],
)
def test_in_place_interpolation_preserves_reduction(access, initial, expected):
    mesh = UnitSquareMesh(1, 1)
    V = FunctionSpace(mesh, "DG", 0)
    f = Function(V).assign(initial)

    assert f.interpolate(f, access=access) is f
    assert np.allclose(f.dat.data_ro, expected)


@pytest.mark.parallel([1, 2])
def test_interpolate_on_named_cells():
    mesh = UnitIntervalMesh(2)
    x, = SpatialCoordinate(mesh)
    V = FunctionSpace(mesh, "DG", 0)
    left = Function(V).interpolate(conditional(x < 0.5, 1, 0))
    mesh.mark_entities(left, 1, label_name="left")

    result = Function(V).interpolate(Constant(1), subdomain_id="left")
    parallel_assert(np.allclose(result.dat.data_ro, left.dat.data_ro))


@pytest.mark.skipcomplex
@pytest.mark.parallel([1, 2])
@pytest.mark.parametrize("access", [op3.MIN_WRITE, op3.MAX_WRITE], ids=["min", "max"])
def test_subset_interpolation_reduction(access):
    mesh = UnitSquareMesh(1, 1)
    x, y = SpatialCoordinate(mesh)
    DG0 = FunctionSpace(mesh, "DG", 0)
    indicator = Function(DG0).interpolate(conditional(x < 0.5, 1, 0))
    complement = Function(DG0).interpolate(1 - indicator)
    mesh = RelabeledMesh(mesh, [indicator, complement], [100, 200])
    x, y = SpatialCoordinate(mesh)
    V = FunctionSpace(mesh, "CG", 1)
    expr = x + y if access is op3.MIN_WRITE else -x - y

    # Check both sides so that shared nodes can be reached from either rank.
    exact = assemble(interpolate(expr, V))
    for subdomain_id in [100, 200]:
        # The DoFs outside the cells of the subset receive no value, so they stay zero.
        reached = assemble(interpolate(Constant(1.0), V, subdomain_id=subdomain_id, access=op3.INC))
        expected = np.where(reached.dat.data_ro > 0, exact.dat.data_ro, 0)
        reduced = assemble(interpolate(expr, V, subdomain_id=subdomain_id, access=access))
        parallel_assert(np.allclose(reduced.dat.data_ro, expected))


@pytest.mark.parallel([1, 2])
def test_subset_adjoint_interpolation():
    mesh = UnitSquareMesh(2, 2)
    x, y = SpatialCoordinate(mesh)
    DG0 = FunctionSpace(mesh, "DG", 0)
    indicator = Function(DG0).interpolate(conditional(x < 0.5, 1, 0))
    mesh = RelabeledMesh(mesh, [indicator], [100])
    V = FunctionSpace(mesh, "CG", 1)
    u = Cofunction(V.dual()).assign(1)

    # The weights of the matrix-free adjoint depend on the cells of the subset.
    for subdomain_id in ["everywhere", 100]:
        A = assemble(interpolate(TrialFunction(V), V, subdomain_id=subdomain_id), mat_type="aij")
        expected = Cofunction(V.dual())
        with u.dat.vec_ro as x, expected.dat.vec_wo as y:
            A.petscmat.multTranspose(x, y)
        result = assemble(interpolate(TestFunction(V), u, subdomain_id=subdomain_id))
        assert np.allclose(result.dat.data_ro, expected.dat.data_ro)


@pytest.mark.skipcomplex
@pytest.mark.parametrize(
    ("access", "value"),
    [(op3.MIN_WRITE, 2.0), (op3.MAX_WRITE, -2.0)],
    ids=["min", "max"],
)
def test_form_interpolation_reduction_writes_candidate(access, value):
    mesh = UnitSquareMesh(1, 1)
    V = FunctionSpace(mesh, "DG", 0)

    result = assemble(interpolate(Constant(value), V, access=access))

    assert np.allclose(result.dat.data_ro, value)


@pytest.mark.parametrize("access", [op3.MIN_WRITE, op3.MAX_WRITE], ids=["min", "max"])
def test_cross_mesh_interpolation_reduction(access):
    source_mesh = UnitSquareMesh(4, 4)
    target_mesh = UnitSquareMesh(2, 2)
    x_source, y_source = SpatialCoordinate(source_mesh)
    x_target, y_target = SpatialCoordinate(target_mesh)
    source_space = FunctionSpace(source_mesh, "CG", 1)
    target_space = FunctionSpace(target_mesh, "CG", 1)

    source = Function(source_space).interpolate(x_source + y_source)
    exact = Function(target_space).interpolate(x_target + y_target)
    initial = 0.75 if access == op3.MIN_WRITE else -0.25
    expected = (
        np.minimum(initial, exact.dat.data_ro)
        if access == op3.MIN_WRITE
        else np.maximum(initial, exact.dat.data_ro)
    )

    result = Function(target_space).assign(initial)
    assert result.interpolate(source, access=access) is result
    assert np.allclose(result.dat.data_ro, expected)

    allocated = assemble(interpolate(source, target_space, access=access))
    assert np.allclose(allocated.dat.data_ro, exact.dat.data_ro)

    # DoFs outside the source mesh receive no value, as they do with WRITE.
    larger_mesh = RectangleMesh(2, 2, 2.0, 2.0)
    larger_space = FunctionSpace(larger_mesh, "CG", 1)
    written = assemble(interpolate(source, larger_space, allow_missing_dofs=True))
    allocated = assemble(interpolate(source, larger_space, access=access, allow_missing_dofs=True))
    assert np.allclose(allocated.dat.data_ro, written.dat.data_ro)


def test_mixed_expression():
    m = UnitTriangleMesh()
    x = SpatialCoordinate(m)
    V1 = FunctionSpace(m, 'P', 1)
    V2 = FunctionSpace(m, 'P', 2)

    V = V1 * V2
    expressions = [x[0], x[0]*x[1]]
    expr = as_vector(expressions)
    fg = assemble(interpolate(expr, V))
    f, g = fg.subfunctions

    f1 = Function(V1).interpolate(expressions[0])
    g1 = Function(V2).interpolate(expressions[1])
    f1_data = f1.dat.data_ro
    g1_data = g1.dat.data_ro

    assert np.allclose(fg.dat.data_ro, np.concatenate([f1_data, g1_data]))
    assert np.allclose(f.dat.data_ro, f1_data)
    assert np.allclose(g.dat.data_ro, g1_data)


def test_mixed_function():
    m = UnitTriangleMesh()
    x = SpatialCoordinate(m)
    V1 = FunctionSpace(m, 'RT', 1)
    V2 = FunctionSpace(m, 'DG', 0)
    V = V1 * V2

    expressions = [x[0], x[1], Constant(0.444)]
    expr = as_vector(expressions)
    v = assemble(interpolate(expr, V))

    W1 = FunctionSpace(m, 'RT', 2)
    W2 = FunctionSpace(m, 'DG', 1)
    W = W1 * W2
    w = assemble(interpolate(v, W))

    f, g = w.subfunctions
    f1 = Function(W1).interpolate(x)
    g1 = Function(W2).interpolate(expressions[-1])
    assert np.allclose(f.dat.data_ro, f1.dat.data_ro)
    assert np.allclose(g.dat.data_ro, g1.dat.data_ro)


def test_inner():
    m = UnitTriangleMesh()
    V1 = FunctionSpace(m, 'P', 1)
    V2 = FunctionSpace(m, 'P', 2)

    x, y = SpatialCoordinate(m)
    f = assemble(interpolate(inner(x, x), V1))
    g = assemble(interpolate(f, V2))

    # g shall be equivalent to:
    h = assemble(interpolate(x, V2))

    assert np.allclose(g.dat.data_ro, h.dat.data_ro)


def test_coordinates():
    cg2 = FunctionSpace(UnitSquareMesh(5, 5), "CG", 2)
    x = SpatialCoordinate(cg2.mesh())
    f = assemble(interpolate(x[0]*x[0], cg2))

    x = SpatialCoordinate(cg2.mesh())
    g = assemble(interpolate(x[0]*x[0], cg2))

    assert np.allclose(f.dat.data_ro, g.dat.data_ro)


def test_piola():
    m = UnitTriangleMesh()
    x = SpatialCoordinate(m)
    U = FunctionSpace(m, 'RT', 1)
    V = FunctionSpace(m, 'P', 2)

    f = project(as_vector((x[0], Constant(0.0))), U)
    g = assemble(interpolate(f[0], V))

    # g shall be equivalent to:
    h = project(f[0], V)

    assert np.allclose(g.dat.data_ro, h.dat.data_ro)


def test_vector():
    m = UnitTriangleMesh()
    x = SpatialCoordinate(m)
    U = FunctionSpace(m, 'RT', 1)
    V = VectorFunctionSpace(m, 'P', 2)

    f = project(as_vector((x[0], Constant(0.0))), U)
    g = assemble(interpolate(f, V))

    # g shall be equivalent to:
    h = project(f, V)

    assert np.allclose(g.dat.data_ro, h.dat.data_ro)


def test_tensor():
    mesh = UnitSquareMesh(2, 2)
    x = SpatialCoordinate(mesh)
    U = TensorFunctionSpace(mesh, 'P', 1)
    V = TensorFunctionSpace(mesh, 'CG', 2)

    c = as_tensor(((Constant(2.0), x[1]), (x[0], x[0] * x[1])))

    f = project(c, U)
    g = assemble(interpolate(f, V))

    # g shall be equivalent to:
    h = project(f, V)

    assert np.allclose(g.dat.data_ro, h.dat.data_ro)


def test_constant_expression():
    m = UnitTriangleMesh()
    x = SpatialCoordinate(m)
    U = FunctionSpace(m, 'RT', 1)
    V = FunctionSpace(m, 'P', 2)

    f = project(as_vector((x[0], x[1])), U)
    g = assemble(interpolate(div(f), V))

    assert np.allclose(2.0, g.dat.data_ro)


def test_compound_expression():
    m = UnitTriangleMesh()
    x = SpatialCoordinate(m)
    U = FunctionSpace(m, 'RT', 2)
    V = FunctionSpace(m, 'P', 2)

    f = project(as_vector((x[0], x[1])), U)
    g = assemble(interpolate(Constant(1.5)*div(f) + sin(x[0] * np.pi), V))

    # g shall be equivalent to:
    h = assemble(interpolate(3.0 + sin(pi * x[0]), V))

    assert np.allclose(g.dat.data_ro, h.dat.data_ro)


def test_restricted_extruded_interval():
    mesh = ExtrudedMesh(UnitIntervalMesh(1), 1)
    element = FiniteElement("Q", degree=4)
    VF = FunctionSpace(mesh, element["facet"])
    VI = FunctionSpace(mesh, element["interior"])
    uf = Function(VF)
    ui = Function(VI)

    x = SpatialCoordinate(mesh)
    exprs = [Constant(1), x[0], x[1], x[0]*x[1]]

    for expr in exprs:
        uf.interpolate(expr)
        ui.interpolate(expr)
        assert norm(expr - (uf + ui)) < 1E-12


def test_hdiv_extruded_interval():
    mesh = ExtrudedMesh(UnitIntervalMesh(10), 10, 0.1)
    x = SpatialCoordinate(mesh)
    U = FunctionSpace(mesh, HDiv(TensorProductElement(FiniteElement("P", interval, 1), FiniteElement("DP", interval, 0))))
    expr = as_vector([x[0], x[1]])
    u = assemble(interpolate(expr, U))
    u_proj = project(expr, U)

    assert np.allclose(u.dat.data_ro, u_proj.dat.data_ro)


def test_hcurl_extruded_interval():
    mesh = ExtrudedMesh(UnitIntervalMesh(10), 10, 0.1)
    x = SpatialCoordinate(mesh)
    U = FunctionSpace(mesh, HCurl(TensorProductElement(FiniteElement("P", interval, 1), FiniteElement("DP", interval, 0))))
    expr = as_vector([x[0], x[1]])
    u = assemble(interpolate(expr, U))
    u_proj = project(expr, U)

    assert np.allclose(u.dat.data_ro, u_proj.dat.data_ro)


def test_dpc_into_dq_extruded_interval():
    mesh = ExtrudedMesh(UnitIntervalMesh(10), 10, 0.1)
    DPC = FunctionSpace(mesh, "DPC", 1)
    DQ = FunctionSpace(mesh, "DQ", 1)
    u1 = Function(DPC)
    u2 = Function(DQ)

    u1.assign(1)
    u2.interpolate(u1)
    assert errornorm(u2, u1) < 1E-12


def test_hdiv_2d():
    mesh = UnitCubedSphereMesh(2)
    x = SpatialCoordinate(mesh)
    mesh.init_cell_orientations(x)
    x = mesh.coordinates

    U = FunctionSpace(mesh, 'RTCF', 1)
    V = FunctionSpace(mesh, 'RTCF', 2)
    c = as_vector([x[1], -x[0], 0.0])

    f = project(c, U)
    g = assemble(interpolate(f, V))

    # g shall be equivalent to:
    h = project(f, V)

    assert np.allclose(g.dat.data_ro, h.dat.data_ro)


def test_hcurl_2d():
    mesh = UnitCubedSphereMesh(2)
    x = SpatialCoordinate(mesh)
    mesh.init_cell_orientations(x)
    x = mesh.coordinates

    U = FunctionSpace(mesh, 'RTCE', 1)
    V = FunctionSpace(mesh, 'RTCE', 2)
    c = as_vector([-x[1], x[0], 0.0])

    f = project(c, U)
    g = assemble(interpolate(f, V))

    # g shall be equivalent to:
    h = project(f, V)

    assert np.allclose(g.dat.data_ro, h.dat.data_ro)


def test_cell_orientation():
    m = UnitCubedSphereMesh(2)
    x = SpatialCoordinate(m)
    m.init_cell_orientations(x)
    x = m.coordinates
    U = FunctionSpace(m, 'RTCF', 1)
    V = VectorFunctionSpace(m, 'DQ', 1)

    f = project(as_tensor([x[1], -x[0], 0.0]), U)
    g = assemble(interpolate(f, V))

    # g shall be close to:
    h = project(f, V)

    assert abs(g.dat.data_ro - h.dat.data_ro).max() < 1e-2


def test_cell_orientation_curve():
    m = CircleManifoldMesh(3)
    x = SpatialCoordinate(m)
    m.init_cell_orientations(x)

    V = VectorFunctionSpace(m, 'DG', 0)
    f = assemble(interpolate(CellNormal(m), V))

    expected = np.asarray([[1/2, sqrt(3)/2], [-1, 0], [1/2, -sqrt(3)/2]])
    assert np.allclose(f.dat.data_ro, expected)


def test_cellvolume():
    m = UnitSquareMesh(2, 2)
    V = FunctionSpace(m, 'DG', 0)

    f = assemble(interpolate(CellVolume(m), V))

    assert np.allclose(f.dat.data_ro, 0.125)


def test_cellvolume_higher_order_coords():
    m = UnitTriangleMesh()
    V = VectorFunctionSpace(m, 'P', 3)
    f = Function(V)
    f.interpolate(m.coordinates)

    # Warp mesh so that the bottom triangle line is:
    # x(x - 1)(x + a) with a = 19/12.0
    def warp(x):
        return x * (x - 1)*(x + 19/12.0)

    f_data = f.dat.data_rw
    f_data[1:3, 1] = warp(f_data[1:3, 0])

    mesh = Mesh(f)
    g = assemble(interpolate(CellVolume(mesh), FunctionSpace(mesh, 'DG', 0)))

    assert np.allclose(g.dat.data_ro, 0.5 - (1.0/4.0 - (1 - 19.0/12.0)/3.0 - 19/24.0))


def test_mixed():
    m = UnitTriangleMesh()
    x = m.coordinates
    V1 = FunctionSpace(m, 'BDFM', 2)
    V2 = VectorFunctionSpace(m, 'P', 2)
    f = Function(V1 * V2)
    f.sub(0).project(as_tensor([x[1], -x[0]]))
    f.sub(1).interpolate(as_tensor([x[0], x[1]]))

    V = FunctionSpace(m, 'P', 1)
    g = assemble(interpolate(dot(grad(f[0]), grad(f[3])), V))

    assert np.allclose(1.0, g.dat.data_ro)


def test_lvalue_rvalue():
    mesh = UnitSquareMesh(10, 10)
    V = FunctionSpace(mesh, "CG", 1)
    u = Function(V)
    u.assign(1.0)
    u.interpolate(u + 1.0)
    assert np.allclose(u.dat.data_ro, 2.0)


def test_trace():
    mesh = UnitSquareMesh(10, 10)
    x = SpatialCoordinate(mesh)
    cg = FunctionSpace(mesh, "CG", 1)
    tr = FunctionSpace(mesh, "HDiv Trace", 1)

    expr = x[0] + x[1]
    x_cg = assemble(interpolate(expr, cg))
    x_tr_dir = assemble(interpolate(expr, tr))
    x_tr_cg = assemble(interpolate(x_cg, tr))

    assert np.allclose(x_tr_cg.dat.data_ro, x_tr_dir.dat.data_ro)


@pytest.mark.parallel([1, 3])
@pytest.mark.parametrize("rank", (0, 1))
@pytest.mark.parametrize("mat_type", ("matfree", "aij"))
@pytest.mark.parametrize("degree", (1, 3))
@pytest.mark.parametrize("cell", ["triangle", "quadrilateral"])
@pytest.mark.parametrize("shape", ("scalar", "vector", "tensor"))
def test_adjoint_Pk(rank, mat_type, degree, cell, shape):
    quad = (cell == "quadrilateral")
    mesh = UnitSquareMesh(5, 5, quadrilateral=quad)

    x = SpatialCoordinate(mesh)
    expr = {"scalar": x[0], "vector": x, "tensor": outer(x, x)}[shape]
    fs = {"scalar": FunctionSpace, "vector": VectorFunctionSpace, "tensor": TensorFunctionSpace}[shape]
    Pk = fs(mesh, "CG", degree)
    Pkp1 = fs(mesh, "CG", degree+1)

    v = assemble(inner(expr, TestFunction(Pkp1)) * dx)

    if rank == 0:
        operand = Function(Pk).interpolate(expr)
        dual_arg = TestFunction(Pkp1.dual())
    else:
        operand = TestFunction(Pk)
        dual_arg = TrialFunction(Pkp1.dual())

    if mat_type == "matfree":
        interp = interpolate(operand, v)
    else:
        adj_interp = assemble(interpolate(operand, dual_arg))
        if rank == 0:
            interp = action(v, adj_interp)
        else:
            interp = action(adj_interp, v)

    result = assemble(interp)
    expect = assemble(inner(expr, operand) * dx)
    if rank == 0:
        assert np.allclose(result, expect)
    else:
        assert expect.function_space() == result.function_space()
        for x, y in zip(result.subfunctions, expect.subfunctions):
            assert np.allclose(x.dat.data_ro, y.dat.data_ro)


def test_adjoint_dg():
    mesh = UnitSquareMesh(10, 10)
    cg1 = FunctionSpace(mesh, "CG", 1)
    dg1 = FunctionSpace(mesh, "DG", 1)

    L = conj(TestFunction(dg1)) * dx
    u_cg = assemble(conj(TestFunction(cg1)) * dx)
    v_adj = assemble(interpolate(TestFunction(cg1), L))

    assert np.allclose(u_cg.dat.data_ro, v_adj.dat.data_ro)


@pytest.mark.parametrize("degree", range(1, 4))
@pytest.mark.parametrize("cofunc", [True, False])
def test_zeroform(degree, cofunc):
    mesh = UnitSquareMesh(10, 10)
    Pkp1 = FunctionSpace(mesh, "CG", degree+1)
    Pk = FunctionSpace(mesh, "CG", degree)

    v1 = conj(TestFunction(Pkp1))
    x = SpatialCoordinate(mesh)
    f = assemble(interpolate(sin(2*pi*x[0])*sin(2*pi*x[1]), Pk))

    fhat = f * v1 * dx
    if cofunc:
        fhat = assemble(fhat)
    norm_i = assemble(interpolate(f, fhat))
    norm = assemble(f*f*dx)

    assert np.allclose(norm_i, norm)


@pytest.mark.skipcomplex  # complex numbers are not orderable
@pytest.mark.parallel([1, 3])
@pytest.mark.parametrize("access,seam", [(MAX, 1), (MIN, 0), (op3.MAX_WRITE, 1), (op3.MIN_WRITE, 0)])
def test_interpolate_periodic_coords_reduction(access, seam):
    mesh = PeriodicUnitSquareMesh(4, 4)
    V = VectorFunctionSpace(mesh, "P", 1)

    continuous = assemble(interpolate(SpatialCoordinate(mesh), V, access=access))

    # Each rank holds only part of the nodes, so the values are collected from all ranks.
    local_values = np.unique(continuous.dat.data_ro.round(decimals=16))
    values = np.unique(np.concatenate(mesh.comm.allgather(local_values)))

    # The nodes on the "seam" take the value that the reduction selects from 0 and 1.
    assert np.allclose(values, sorted({0.25, 0.5, 0.75, seam}))


def test_basic_dual_eval_cg3():
    mesh = UnitIntervalMesh(1)
    V = FunctionSpace(mesh, "CG", 3)
    x = SpatialCoordinate(mesh)
    expr = Constant(1.)
    f = assemble(interpolate(expr, V))
    assert np.allclose(f.dat.data_ro[V.cell_node_list], [node(expr) for node in f.function_space().finat_element.fiat_equivalent.dual_basis()])
    expr = x[0]**3
    # Account for cell and corresponding expression being flipped onto
    # reference cell before reaching FIAT
    expr_fiat = (1-x[0])**3
    f = assemble(interpolate(expr, V))
    assert np.allclose(f.dat.data_ro[V.cell_node_list], [node(expr_fiat) for node in f.function_space().finat_element.fiat_equivalent.dual_basis()])


def test_basic_dual_eval_bdm():
    mesh = UnitTriangleMesh()
    V = FunctionSpace(mesh, "BDM", 2)
    x = SpatialCoordinate(mesh)
    expr = as_vector([x[0], x[1]])
    f = assemble(interpolate(expr, V))
    dual_basis = f.function_space().finat_element.fiat_equivalent.dual_basis()
    # Can't do nodal evaluation of the FIAT dual basis yet so just check the
    # dat is the correct length
    assert len(f.dat.data_ro) == len(dual_basis)


def test_quadrature():
    from ufl.geometry import QuadratureWeight
    mesh = UnitIntervalMesh(1)
    Qse = FiniteElement("Quadrature", mesh.ufl_cell(), degree=2, quad_scheme="default")
    Qs = FunctionSpace(mesh, Qse)

    fiat_rule = Qs.finat_element.fiat_equivalent
    # For spatial coordinate we should get 2 points per cell
    x, = SpatialCoordinate(mesh)
    # Account for cell and corresponding expression being flipped onto
    # reference cell before reaching FIAT
    expr_fiat = 1-x
    xq = assemble(interpolate(expr_fiat, Qs))
    assert np.allclose(xq.dat.data_ro.reshape((2, 1)), fiat_rule._points)

    # For quadrature weight we should 2 equal weights for each cell
    w = QuadratureWeight(mesh)
    wq = assemble(interpolate(w, Qs))
    assert np.allclose(wq.dat.data_ro, fiat_rule._weights)


def test_interpolation_tensor_convergence():
    errors = []
    for n in range(2, 9):
        mesh = UnitSquareMesh(2**n, 2**n)
        # ||expr - I(expr)||_L2 = c h^k for degree k
        V = TensorFunctionSpace(mesh, "RT", 1)
        x, y = SpatialCoordinate(mesh)

        vs = V.value_shape
        expr = as_tensor(np.asarray([
            sin(2*pi*x*(i+1))*cos(4*pi*y*i)
            for i in range(np.prod(vs, dtype=int))
        ], dtype=object).reshape(vs))

        f = assemble(interpolate(expr, V))

        errors.append(norm(expr - f))

    errors = np.asarray(errors)

    rate = np.log2(errors[:-1] / errors[1:])
    assert (rate[-2:] > 0.98).all()


def test_interpolation_tensor_symmetric():
    mesh = UnitSquareMesh(8, 7)
    # Interpolation of a symmetric tensor should be the same whether
    # we have symmetry or not.
    V = TensorFunctionSpace(mesh, "RT", 1, symmetry=True)
    Vexp = TensorFunctionSpace(mesh, "RT", 1)
    J = Jacobian(mesh)
    K = JacobianInverse(mesh)
    # Make a symmetric tensor-valued expression
    expr = as_tensor([J*J.T, K*K.T])
    expr = as_tensor(expr[i, j, k], (j, k, i))
    f = assemble(interpolate(expr, V))
    fexp = assemble(interpolate(expr, Vexp))
    assert np.isclose(norm(fexp - f), 0)


@pytest.mark.parallel
def test_interpolation_on_hex():
    # "cube_hex.msh" contains all possible facet orientations.
    meshfile = join(cwd, "..", "meshes", "cube_hex.msh")
    mesh = Mesh(meshfile)
    p = 4
    V = FunctionSpace(mesh, "Q", p)
    x, y, z = SpatialCoordinate(mesh)
    expr = x**p * y**p * z**p
    f = Function(V).interpolate(expr)
    assert assemble((f - expr)**2 * dx) < 1e-13
    assert abs(assemble(f * dx) - 1./(p + 1)**3) < 1e-11


def test_interpolation_matrix_curl_nce_into_ncf():
    # The curl maps NCE into NCF, so interpolation reproduces the curl exactly.
    base = UnitSquareMesh(1, 1, quadrilateral=True)
    mesh = ExtrudedMesh(base, 1)
    x, y, z = SpatialCoordinate(mesh)
    NCE = FunctionSpace(mesh, "NCE", 1)
    NCF = FunctionSpace(mesh, "NCF", 1)
    w = Function(NCE).interpolate(as_vector([y * z, 2 * x * z, 3 * x * y]))
    u = TrialFunction(NCE)
    C = assemble(interpolate(curl(u), NCF))
    f = assemble(action(C, w))
    assert errornorm(curl(w), f) < 1e-12


def test_interpolate_logical_not():
    mesh = UnitSquareMesh(2, 2)
    V = FunctionSpace(mesh, "P", 1)
    x, y = SpatialCoordinate(mesh)

    a = assemble(interpolate(conditional(Not(x < .2), 1, 0), V))
    b = assemble(interpolate(conditional(x >= .2, 1, 0), V))
    assert np.allclose(a.dat.data, b.dat.data)


@pytest.mark.parametrize("mode", ("forward", "adjoint"))
@pytest.mark.parametrize("mat_type", (None, "nest"))
def test_mixed_matrix(mode, mat_type):
    nx = 3
    mesh = UnitSquareMesh(nx, nx)

    V1 = VectorFunctionSpace(mesh, "CG", 2)
    V2 = FunctionSpace(mesh, "CG", 1)
    V3 = FunctionSpace(mesh, "CG", 1)
    V4 = FunctionSpace(mesh, "DG", 1)

    Z = V1 * V2
    W = V3 * V3 * V4

    if mode == "forward":
        I = Interpolate(TrialFunction(Z), TestFunction(W.dual()))
        a = assemble(I, mat_type=mat_type)
        assert a.arguments()[0].function_space() == W.dual()
        assert a.arguments()[1].function_space() == Z
        assert a.petscmat.getSize() == (W.dim(), Z.dim())
        assert a.petscmat.getType() == (mat_type if mat_type else "seqaij")

        u = Function(Z)
        u.subfunctions[0].sub(0).assign(1)
        u.subfunctions[0].sub(1).assign(2)
        u.subfunctions[1].assign(3)
        result_matfree = assemble(Interpolate(u, TestFunction(W.dual())))
    elif mode == "adjoint":
        I = Interpolate(TestFunction(Z), TrialFunction(W.dual()))
        a = assemble(I, mat_type=mat_type)
        assert a.arguments()[1].function_space() == W.dual()
        assert a.arguments()[0].function_space() == Z
        assert a.petscmat.getSize() == (Z.dim(), W.dim())
        assert a.petscmat.getType() == (mat_type if mat_type else "seqaij")

        u = Function(W.dual())
        u.subfunctions[0].assign(1)
        u.subfunctions[1].assign(2)
        u.subfunctions[2].assign(3)
        result_matfree = assemble(Interpolate(TestFunction(Z), u))
    else:
        raise ValueError(f"Unrecognized mode {mode}")

    result_explicit = assemble(action(a, u))
    assert np.allclose(result_explicit.dat.data_ro, result_matfree.dat.data_ro)


@pytest.mark.parallel([1, 2])
@pytest.mark.parametrize("mode", ["forward", "adjoint"])
def test_mixed_matrix_q_rtce(mode):
    mesh = UnitSquareMesh(1, 1, quadrilateral=True)
    Q1 = FunctionSpace(mesh, "Q", 1)
    RTCE1 = FunctionSpace(mesh, "RTCE", 1)
    Q2 = FunctionSpace(mesh, "Q", 2)
    RTCE2 = FunctionSpace(mesh, "RTCE", 2)
    source = Q1 * RTCE1
    target = Q2 * RTCE2

    if mode == "forward":
        I = Interpolate(TrialFunction(source), TestFunction(target.dual()))
        a = assemble(I)
        u = Function(source)
        u.subfunctions[0].assign(1)
        u.subfunctions[1].assign(2)
        result_matfree = assemble(Interpolate(u, TestFunction(target.dual())))
    else:
        I = Interpolate(TestFunction(source), TrialFunction(target.dual()))
        a = assemble(I)
        u = Cofunction(target.dual())
        u.subfunctions[0].assign(1)
        u.subfunctions[1].assign(2)
        result_matfree = assemble(Interpolate(TestFunction(source), u))

    result_explicit = assemble(action(a, u))
    assert np.allclose(result_explicit.dat.data_ro, result_matfree.dat.data_ro)


def test_mixed_matrix_direct_sum():
    mesh = UnitSquareMesh(3, 3, quadrilateral=True)
    V1 = VectorFunctionSpace(mesh, "CG", 2)
    V2 = FunctionSpace(mesh, "CG", 1)
    # RTCF is a direct sum, so it tabulates into a Concatenate that only its
    # own block of the dual argument can split.
    V3 = FunctionSpace(mesh, "RTCF", 1)
    V4 = FunctionSpace(mesh, "DG", 0)

    Z = V1 * V2
    W = V3 * V4

    a = assemble(Interpolate(TestFunction(Z), TrialFunction(W.dual())))

    u = Function(W.dual())
    u.subfunctions[0].assign(1)
    u.subfunctions[1].assign(2)

    result_explicit = assemble(action(a, u))
    result_matfree = assemble(Interpolate(TestFunction(Z), u))
    assert np.allclose(result_explicit.dat.data_ro, result_matfree.dat.data_ro)


@pytest.mark.parallel(2)
@pytest.mark.parametrize("mode", ["forward", "adjoint"])
@pytest.mark.parametrize("family,degree", [("CG", 1), ("DG", 0)])
def test_interpolator_reuse(family, degree, mode):
    mesh = UnitSquareMesh(1, 1)
    V = FunctionSpace(mesh, family, degree)
    rg = RandomGenerator(PCG64(seed=123456789))
    if mode == "forward":
        u = Function(V)
        expr = interpolate(u, V)

    elif mode == "adjoint":
        u = Function(V.dual())
        expr = interpolate(TestFunction(V), u)

    Iorig = get_interpolator(expr)

    for k in range(3):
        I = get_interpolator(expr)
        assert I is Iorig

        u.assign(rg.uniform(u.function_space()))
        expected = u.dat.data.copy()

        tensor = Function(expr.function_space())
        result = I.assemble(tensor=tensor)
        assert result is tensor

        # Test that the input was not modified
        assert np.allclose(u.dat.data, expected)

        # Test for correctness
        assert np.allclose(result.dat.data, expected)


def test_mixed_space_bcs():
    mesh = UnitSquareMesh(2, 2)
    V = FunctionSpace(mesh, "CG", 1)
    W = V * V
    rg = RandomGenerator(PCG64(seed=123456789))
    w = rg.uniform(W)

    bcs = [DirichletBC(W.sub(0), 0, 1),
           DirichletBC(W.sub(1), 0, 2),
           DirichletBC(V, 0, (3, 4))]

    I = assemble(interpolate(sum(TrialFunction(W)), V), bcs=bcs)
    result = assemble(action(I, w))

    for bc in bcs[:-1]:
        bc.zero(w)
    expected = assemble(interpolate(sum(w), V), bcs=bcs[-1:])

    assert np.allclose(result.dat.data, expected.dat.data)


@pytest.mark.parallel([1, 3])
def test_interpolation_matrix_into_tensor():
    mesh = UnitSquareMesh(2, 2)
    V1 = FunctionSpace(mesh, "CG", 1)
    V2 = FunctionSpace(mesh, "CG", 2)
    c = Constant(1.0)
    expr = interpolate(c * TrialFunction(V1), V2)

    tensor = assemble(expr)
    expected = tensor.petscmat.copy()
    expected.scale(2.0)

    c.assign(2.0)
    assert assemble(expr, tensor=tensor) is tensor
    expected.axpy(-1.0, tensor.petscmat)
    assert np.isclose(expected.norm(), 0.0)


@pytest.mark.parallel([1, 3])
def test_same_space_interp_bcs():
    mesh = UnitSquareMesh(2, 2)
    V = FunctionSpace(mesh, "CG", 1)
    rg = RandomGenerator(PCG64(seed=123456789))
    w = rg.uniform(V)

    # Source and target agree, so the interpolation has a diagonal to carry
    # the boundary rows, just as a Form on the same spaces does.
    I = assemble(interpolate(2 * TrialFunction(V), V), bcs=[DirichletBC(V, 0, 1)])
    result = assemble(action(I, w))

    expected = Function(V).assign(2 * w)
    DirichletBC(V, w, 1).apply(expected)

    assert np.allclose(result.dat.data, expected.dat.data)


@pytest.mark.parallel([1, 3])
@pytest.mark.parametrize("mode", ["forward", "adjoint"])
def test_interpolate_composition(mode):
    mesh = UnitSquareMesh(4, 4)
    x, y = SpatialCoordinate(mesh)

    V5 = FunctionSpace(mesh, "CG", 5)
    V4 = FunctionSpace(mesh, "CG", 4)
    V3 = FunctionSpace(mesh, "CG", 3)
    V2 = FunctionSpace(mesh, "CG", 2)
    V1 = FunctionSpace(mesh, "CG", 1)

    if mode == "forward":
        u5 = Function(V5).interpolate(sin(x + y))
        u4 = interpolate(u5, V4)
        u3 = interpolate(u4, V3)
        u2 = interpolate(u3, V2)
        u1 = interpolate(u2, V1)

        assert u1.function_space() == V1

        res = assemble(u1)
        res2 = assemble(interpolate(sin(x + y), V1))
        assert np.allclose(res.dat.data_ro, res2.dat.data_ro)

    if mode == "adjoint":
        u1 = conj(TestFunction(V1)) * dx
        u2 = interpolate(TestFunction(V2), u1)
        u3 = interpolate(TestFunction(V3), u2)
        u4 = interpolate(TestFunction(V4), u3)
        u5 = interpolate(TestFunction(V5), u4)

        assert u5.function_space() == V5.dual()

        res_adj = assemble(u5)
        res_adj2 = assemble(interpolate(TestFunction(V5), conj(TestFunction(V1)) * dx))
        assert np.allclose(res_adj.dat.data_ro, res_adj2.dat.data_ro)


@pytest.mark.parallel(nprocs=[1, 2])
@pytest.mark.parametrize("kind", ["operator", "action", "matrix"])
@pytest.mark.parametrize("input_shape, output_shape", [
    ("scalar", "scalar"), ("scalar", "vector"), ("vector", "scalar"),
    ("scalar", "tensor"), ("tensor", "scalar"),
], ids=["scalar_scalar", "scalar_vector", "vector_scalar", "scalar_tensor", "tensor_scalar"])
def test_interpolate_base_form_output(kind: str, input_shape: str, output_shape: str) -> None:
    """Interpolate the output of a linear map and check its adjoint action."""
    mesh = UnitSquareMesh(2, 2)
    space_types = {"scalar": FunctionSpace, "vector": VectorFunctionSpace,
                   "tensor": TensorFunctionSpace}
    V = space_types[input_shape](mesh, "CG", 1)
    W = space_types[output_shape](mesh, "CG", 1)
    weights = Constant(np.ones(V.value_shape))
    factor = Constant((1 + 2j if complex_mode else 2) * np.ones(W.value_shape))
    operator = interpolate(factor * inner(TrialFunction(V), weights), W)
    source = operator
    if kind == "action":
        source = ufl.Action(interpolate(TrialFunction(W), W), operator)
    elif kind == "matrix":
        source = assemble(operator)
    composed = interpolate(source, W)
    assert composed.target_space == W

    x, y = SpatialCoordinate(mesh)
    f = Function(V).interpolate(weights * (1 + x + 2*y))
    expected = Function(W).interpolate(factor * inner(f, weights))
    result = assemble(action(composed, f))
    with assemble(result - expected).dat.vec_ro as error:
        assert error.norm() < 1e-12

    dual = assemble(inner(expected, TestFunction(W))*dx)
    expected_adjoint = assemble(action(adjoint(operator), dual))
    actual_adjoint = assemble(action(adjoint(composed), dual))
    with assemble(actual_adjoint - expected_adjoint).dat.vec_ro as error:
        assert error.norm() < 1e-12

    invalid_shape = "vector" if output_shape == "scalar" else "scalar"
    invalid_target = space_types[invalid_shape](mesh, "CG", 1)
    with pytest.raises(ValueError, match="Shape mismatch"):
        interpolate(source, invalid_target)


@pytest.mark.parallel([1, 3])
def test_interpolate_form():
    mesh = UnitSquareMesh(5, 5)
    V3 = FunctionSpace(mesh, "CG", 3)
    V2 = FunctionSpace(mesh, "CG", 2)
    V1 = FunctionSpace(mesh, "CG", 1)

    V3_trial = TrialFunction(V3)
    V2_test = TestFunction(V2)
    V1_test = TestFunction(V1)
    V2_dual_trial = TrialFunction(V2.dual())

    two_form = inner(V3_trial, V2_test) * dx  # V3 x V2 -> R, equiv V3 -> V2^*
    # Argument 0 of the expression replaces Argument 0 of the form, which is on V2,
    # so the target is V2: V3 x V1 -> R, equiv V3 -> V1^*
    interp = interpolate(V1_test, two_form)
    assert interp.target_space == V2
    assert interp.arguments() == (V1_test, V3_trial)
    res1 = assemble(interp)

    I = interpolate(V1_test, V2_dual_trial)  # V2^* x V1 -> R, equiv V2^* -> V1^*
    interp2 = action(I, two_form)  # V3 -> V1^*
    assert interp2.arguments() == (V1_test, V3_trial)
    res2 = assemble(interp2)
    assert mat_equals(res1, res2)

    res3 = assemble(inner(V3_trial, V1_test) * dx)  # V3 x V1 -> R
    assert mat_equals(res1, res3)


@pytest.mark.parallel([1, 3])
def test_interpolate_form_different_shapes():
    mesh = UnitSquareMesh(3, 3)
    V1 = VectorFunctionSpace(mesh, "CG", 1)
    V2 = VectorFunctionSpace(mesh, "CG", 2)
    V3 = FunctionSpace(mesh, "CG", 3)

    q = TestFunction(V1)
    u = TrialFunction(V3)
    form = inner(as_vector([u, u]), TestFunction(V2)) * dx  # V3 x V2 -> R

    interp = interpolate(q, form)  # V3 x V1 -> R
    assert interp.arguments() == (q, u)
    res1 = assemble(interp)

    res2 = assemble(action(interpolate(q, TrialFunction(V2.dual())), form))
    assert mat_equals(res1, res2)


@pytest.mark.parallel([1, 3])
def test_interpolate_form_mixed():
    mesh = UnitSquareMesh(3, 3)
    V1 = FunctionSpace(mesh, "CG", 1)
    V2 = FunctionSpace(mesh, "CG", 2)
    V3 = FunctionSpace(mesh, "CG", 3)
    V4 = FunctionSpace(mesh, "CG", 4)
    V = V3 * V4
    W = V1 * V2

    u = TrialFunction(V)
    v = TestFunction(V)
    q = TestFunction(W)

    form = inner(u, v) * dx  # V x V -> R, equiv V -> V^*
    interp = interpolate(q, form)  # V -> W^*, equiv V x W -> R
    assert interp.arguments() == (q, u)
    res1 = assemble(interp)

    I = interpolate(q, TrialFunction(V.dual()))  # V^* x W -> R, equiv V^* -> W^*
    interp2 = action(I, form)  # V -> W^*
    assert interp2.arguments() == (q, u)
    res2 = assemble(interp2)
    assert mat_equals(res1, res2)

    res3 = assemble(inner(u, q) * dx)  # V x W -> R
    assert mat_equals(res1, res3)


def test_interpolation_cell_subset():
    mesh = UnitIntervalMesh(2)
    x = SpatialCoordinate(mesh)

    DG0 = FunctionSpace(mesh, "DG", 0)
    ind = Function(DG0).interpolate(conditional(x[0] > 0.5, 1, 0))

    mesh = RelabeledMesh(mesh, [ind], [100])

    a = Constant(1)
    u = Function(FunctionSpace(mesh, "DG", 0)).interpolate(-a*-a, subdomain_id=100)

    assert assemble((u-a/2)*dx) < 1e-14


def test_in_place_interpolation_cell_subset():
    mesh = UnitIntervalMesh(2)
    x = SpatialCoordinate(mesh)

    DG0 = FunctionSpace(mesh, "DG", 0)
    ind = Function(DG0).interpolate(conditional(x[0] > 0.5, 1, 0))

    mesh = RelabeledMesh(mesh, [ind], [100])

    # The cells outside the subdomain keep their values.
    V = FunctionSpace(mesh, "DG", 0)
    u = Function(V).assign(1)
    u.interpolate(2*u, subdomain_id=100)

    assert np.allclose(assemble(u*dx), 1.5)


@pytest.fixture
def interpolation_space():
    return FunctionSpace(UnitIntervalMesh(2), "DG", 0)


@pytest.mark.parametrize("subdomain_id", [100, np.int64(100), (100, 200), "everywhere", "otherwise"])
def test_interpolation_subdomain_id_options(interpolation_space, subdomain_id):
    expr = interpolate(1, interpolation_space, subdomain_id=subdomain_id)
    assert expr.options.subdomain_id == subdomain_id


def test_interpolate_indexed():
    mesh = UnitSquareMesh(2, 2)
    V = FunctionSpace(mesh, "CG", 1)
    U = FunctionSpace(mesh, "CG", 2)
    W = V * U

    u1, u2 = TrialFunctions(W)
    I = assemble(interpolate(u1, U), mat_type="nest")
    I_block = assemble(interpolate(TrialFunction(V), U))
    assert np.allclose(I.petscmat.getNestSubMatrix(0, 0)[:, :], I_block.petscmat[:, :])

    I1 = assemble(interpolate(u2, U), mat_type="nest")
    I1_block = assemble(interpolate(TrialFunction(U), U))
    assert np.allclose(I1.petscmat.getNestSubMatrix(0, 1)[:, :], I1_block.petscmat[:, :])


@pytest.fixture
def hexmesh():
    return ExtrudedMesh(UnitSquareMesh(1, 1, quadrilateral=True), 1)


@pytest.mark.parametrize("source,target,expr,expected", [
    (FunctionSpace, FunctionSpace,
     lambda f: f * f * f,
     lambda f: f ** 3),
    (FunctionSpace, FunctionSpace,
     lambda f: f * f * f * f,
     lambda f: f ** 4),
    (VectorFunctionSpace, VectorFunctionSpace,
     lambda f: dot(f, f) * f,
     lambda f: np.einsum("...i,...i,...j->...j", f, f, f)),
    (TensorFunctionSpace, TensorFunctionSpace,
     lambda f: dot(f, f),
     lambda f: np.einsum("...ij,...jk->...ik", f, f)),
    (TensorFunctionSpace, FunctionSpace,
     lambda f: inner(f, f),
     lambda f: np.einsum("...ij,...ij->...", f, f)),
], ids=["cube", "quartic", "vector", "tensor", "inner"])
def test_interpolate_too_many_indices(hexmesh, source, target, expr, expected):
    """Test that products of several coefficient evaluations
    do not exceed the sum-factorisation index limit.

    Internally, sum_factorise breaks the contraction into
    independent subproblems to avoid a monolithic contraction
    with too many indices.

    Evaluations that a value index contracts together do not split
    into independent subproblems, and are instead kept whole.
    """
    V = source(hexmesh, "CG", 1)
    W = target(hexmesh, "CG", 1)

    w = Function(V)
    w.dat.data[...] = np.arange(1, w.dat.data.size + 1).reshape(w.dat.data.shape)
    u = Function(W).interpolate(expr(w))

    assert np.allclose(u.dat.data_ro, expected(w.dat.data_ro))
