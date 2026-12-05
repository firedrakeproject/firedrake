import pytest
import numpy as np
from firedrake import *
from ufl.duals import is_dual


def test_dual_restricted_function_space():
    mesh = UnitSquareMesh(1, 1)
    V = FunctionSpace(mesh, "CG", 2)
    Vstar = V.dual()
    Vstar_res = RestrictedFunctionSpace(Vstar, [2])
    assert is_dual(Vstar_res)

    V_res = RestrictedFunctionSpace(V, [2])
    assert Vstar_res == V_res.dual()


def test_composite_restricted_function_space():
    mesh = UnitSquareMesh(1, 1)
    V = FunctionSpace(mesh, "CG", 2)
    V1 = RestrictedFunctionSpace(RestrictedFunctionSpace(V, [3]), [1])
    V2 = RestrictedFunctionSpace(V, [3, 1])
    assert V1 == V2


def compare_function_space_assembly(function_space, restricted_function_space,
                                    bcs, res_bcs=()):
    u = TrialFunction(function_space)
    v = TestFunction(function_space)
    original_form = inner(u, v) * dx

    u2 = TrialFunction(restricted_function_space)
    v2 = TestFunction(restricted_function_space)
    restricted_form = inner(u2, v2) * dx

    normal_fs_matrix = assemble(original_form, bcs=bcs)
    restricted_fs_matrix = assemble(restricted_form, bcs=res_bcs)

    identity = np.identity(normal_fs_matrix.M.nrows)
    delete_rows = []
    for i in range(normal_fs_matrix.M.nrows):
        row = normal_fs_matrix.M.values[i, :]
        comparison = row == identity[i, :]
        if comparison.all():
            delete_rows.append(i)

    # Remove all rows/columns associated with boundaries (i.e. identity)
    normal_fs_matrix_reduced = np.delete(normal_fs_matrix.M.values, delete_rows,
                                         axis=0)
    normal_fs_matrix_reduced = np.delete(normal_fs_matrix_reduced, delete_rows,
                                         axis=1)

    restricted_values = restricted_fs_matrix.M.values
    assert np.allclose(normal_fs_matrix_reduced, restricted_values)


@pytest.mark.parametrize("n,p", [(1, 1), (1, 2), (1, 5), (2, 1), (5, 1)])
@pytest.mark.parametrize("redundant_bc", [False, True])
def test_restricted_function_space_square(n, p, redundant_bc):
    mesh = UnitSquareMesh(n, n)
    V = FunctionSpace(mesh, "CG", p)
    bc = DirichletBC(V, 0, 2)
    V_res = RestrictedFunctionSpace(V, name="Restricted", boundary_set=[2])
    if redundant_bc:
        res_bcs = (DirichletBC(V_res, 0, 2),)
    else:
        res_bcs = ()
    compare_function_space_assembly(V, V_res, [bc], res_bcs)


@pytest.mark.parallel([1, 2])
@pytest.mark.parametrize("into_restricted", (True, False), ids=("into-restricted", "from-restricted"))
def test_restrict_assign(into_restricted):
    mesh = UnitSquareMesh(3, 3)

    V = VectorFunctionSpace(mesh, "RT", 1)
    Vres = RestrictedFunctionSpace(V, ("on_boundary",))

    u = Function(V)
    ures = Function(Vres)

    if into_restricted:
        source = u
        target = ures
    else:
        source = ures
        target = u

    size = source.dat.data_ro.size
    shape = source.dat.data_ro.shape
    source.dat.data_wo[...] = np.arange(size).reshape(shape)

    target.assign(source)
    assert errornorm(ures, u) < 1E-13


@pytest.mark.parallel([1, 3])
@pytest.mark.parametrize("op", ["bc.zero", "zero", "assign", "max", "min"])
def test_restricted_assign_writes_bc_nodes(op):
    mesh = UnitSquareMesh(4, 4)
    V = FunctionSpace(mesh, "CG", 2)
    V_res = RestrictedFunctionSpace(V, boundary_set=[1])
    bc = DirichletBC(V_res, 0, 1)

    u = Function(V_res)
    u.dat.data_wo_with_halos[...] = 1
    if op == "bc.zero":
        bc.zero(u)
        expected = 0
    elif op == "zero":
        u.zero()
        expected = 0
    elif op == "assign":
        g = Function(V_res)
        g.dat.data_wo_with_halos[...] = 2
        u.assign(g)
        expected = 2
    elif op == "max":
        u.dat.assign(3, mode="max", eager=True, eager_strategy="array")
        expected = 3
    else:
        u.dat.assign(-1, mode="min", eager=True, eager_strategy="array")
        expected = -1

    # The boundary condition nodes of a restricted space are the constrained DoFs
    assert np.allclose(u.dat.data_ro_with_halos[bc.nodes], expected)


@pytest.mark.parallel([1, 3])
def test_restricted_solve_corner_bc():
    mesh = UnitSquareMesh(2, 2)
    V = FunctionSpace(mesh, "CG", 1)
    u = TrialFunction(V)
    v = TestFunction(V)
    solution = Function(V)
    bc = DirichletBC(V, 1, ((1, 3),))

    a = inner(grad(u), grad(v)) * dx
    L = inner(Constant(0), v) * dx
    solver_parameters = {"ksp_type": "cg", "pc_type": "none", "ksp_rtol": 1e-12}
    solve(a == L, solution, bcs=bc, restrict=True, solver_parameters=solver_parameters)

    assert errornorm(Constant(1), solution) < 1e-12


@pytest.mark.parallel([1, 3])
def test_restricted_solve_homogeneous_bcs_nonzero_guess():
    mesh = UnitSquareMesh(8, 8)
    V = FunctionSpace(mesh, "CG", 2)
    v = TestFunction(V)
    bc = DirichletBC(V, 0, 1)

    solutions = []
    for restrict in [False, True]:
        u = Function(V)
        u.assign(1)
        F = inner(grad(u), grad(v)) * dx - inner(Constant(1), v) * dx
        solve(F == 0, u, bcs=bc, restrict=restrict)
        solutions.append(u)

    assert errornorm(*solutions) < 1.e-10


@pytest.mark.parallel([1, 3])
@pytest.mark.parametrize("dual, value", [
    (False, "scalar"),
    (True, "scalar"),
    (False, "function"),
    (True, "function"),
], ids=("primal-scalar", "dual-scalar", "primal-function", "dual-function"))
def test_restricted_subset_assign_writes_bc_nodes(dual, value):
    mesh = UnitSquareMesh(4, 4)
    V = FunctionSpace(mesh, "CG", 2)
    V_res = RestrictedFunctionSpace(V, boundary_set=[1])
    bc = DirichletBC(V_res, 0, 1)
    space = V_res.dual() if dual else V_res

    u = Function(space)
    if value == "scalar":
        expr = 2.0
    else:
        expr = Function(space)
        expr.dat.data_wo_with_halos[...] = 2
    u.assign(expr, subset=bc.node_set)

    # The boundary condition nodes of a restricted space are the constrained DoFs
    data = u.dat.data_ro_with_halos
    assert np.allclose(data[bc.nodes], 2)
    assert np.allclose(np.delete(data, bc.nodes), 0)


def test_poisson_homogeneous_bcs():
    mesh = UnitSquareMesh(1, 1)
    V = FunctionSpace(mesh, "CG", 2)
    f = Function(V)
    x, y = SpatialCoordinate(mesh)

    u = TrialFunction(V)
    v = TestFunction(V)

    f.interpolate(16 * pi**2 * (y-1)**2 * y**2 - 2 * (y-1)**2 - 8 * (y-1)*y
                  - 2*y**2)*sin(4*pi*x)

    original_form = inner(grad(u), grad(v)) * dx

    bc = DirichletBC(V, 0, 1)
    V_res = RestrictedFunctionSpace(V, name="Restricted", boundary_set=[1])
    f2 = Function(V_res)

    f2.interpolate(16 * pi**2 * (y-1)**2 * y**2 - 2 * (y-1)**2 - 8 * (y-1)*y
                   - 2*y**2)*sin(4*pi*x)

    u2 = TrialFunction(V_res)
    v2 = TestFunction(V_res)
    restricted_form = inner(grad(u2), grad(v2)) * dx

    L = inner(f, v) * dx
    L_res = inner(f2, v2) * dx

    u = Function(V)
    bc2 = DirichletBC(V_res, Constant(0), 1)
    u2 = Function(V_res)

    solve(original_form == L, u, bcs=[bc])
    solve(restricted_form == L_res, u2, bcs=[bc2])

    assert errornorm(u, u2) < 1.e-12


def test_poisson_inhomogeneous_bcs():
    mesh = UnitSquareMesh(1, 2)
    V = FunctionSpace(mesh, "CG", 2)
    V_res = RestrictedFunctionSpace(V, boundary_set=[1, 2])
    bc = DirichletBC(V_res, 0, 1)
    bc2 = DirichletBC(V_res, 1, 2)
    u2 = TrialFunction(V_res)
    v2 = TestFunction(V_res)
    restricted_form = inner(grad(u2), grad(v2)) * dx
    u = Function(V_res)
    rhs = inner(Constant(0), v2) * dx

    solve(restricted_form == rhs, u, bcs=[bc, bc2])

    assert errornorm(SpatialCoordinate(mesh)[0], u) < 1.e-12


@pytest.mark.parametrize("j", ["2", "sin(x) * y", "x**2"])
def test_poisson_inhomogeneous_bcs_2(j):
    mesh = UnitSquareMesh(1, 1)
    V = FunctionSpace(mesh, "CG", 2)

    x, y = SpatialCoordinate(mesh)

    bc3 = DirichletBC(V, 0, 1)
    bc4 = DirichletBC(V, Function(V).interpolate(eval(j)), 2)
    u = TrialFunction(V)
    v = TestFunction(V)

    V_res = RestrictedFunctionSpace(V, name="Restricted", boundary_set=[1, 2])

    bc = DirichletBC(V_res, 0, 1)
    bc2 = DirichletBC(V_res, Function(V_res).interpolate(eval(j)), 2)

    u2 = TrialFunction(V_res)
    v2 = TestFunction(V_res)

    original_form = inner(grad(u), grad(v)) * dx
    restricted_form = inner(grad(u2), grad(v2)) * dx

    u = Function(V)
    u2 = Function(V_res)

    rhs = inner(Constant(0), v) * dx
    rhs2 = inner(Constant(0), v2) * dx

    solve(original_form == rhs, u, bcs=[bc3, bc4])
    solve(restricted_form == rhs2, u2, bcs=[bc, bc2])

    assert errornorm(u, u2) < 1.e-12


@pytest.mark.parallel(3)
@pytest.mark.parametrize("assembled_rhs", [False, True], ids=("Form", "Cofunction"))
def test_poisson_inhomogeneous_bcs_high_level_interface(assembled_rhs):
    mesh = UnitSquareMesh(8, 8)
    V = FunctionSpace(mesh, "CG", 2)
    bc1 = DirichletBC(V, 0., 1)
    bc2 = DirichletBC(V, 1., 2)
    u = TrialFunction(V)
    v = TestFunction(V)
    a = inner(grad(u), grad(v)) * dx
    u = Function(V)
    L = inner(Constant(-2), v) * dx
    if assembled_rhs:
        L = assemble(L)
    solve(a == L, u, bcs=[bc1, bc2], restrict=True)
    assert errornorm(SpatialCoordinate(mesh)[0]**2, u) < 1.e-12


@pytest.mark.parametrize("preassembled", [False, True])
def test_restrict_action(preassembled):
    mesh = UnitSquareMesh(4, 4)
    V = FunctionSpace(mesh, "CG", 1)
    Q = FunctionSpace(mesh, "DG", 0)

    u, v = TrialFunction(V), TestFunction(V)
    q, _ = TrialFunction(Q), TestFunction(Q)

    M = inner(q, v) * dx  # Q x V -> R
    I = interpolate(u, Q)  # V x Q^* -> R
    if preassembled:
        M = assemble(M)
        I = assemble(I)
    A = action(M, I)  # V x V^* -> R

    solution = Function(V)
    bc = DirichletBC(V, 0, "on_boundary")
    L = inner(1, v) * dx

    problem = LinearVariationalProblem(A, L, solution, bcs=bc, restrict=True)

    V_res = problem.restricted_space
    assert problem.F.arguments()[0].function_space() == V_res
    assert all(arg.function_space() == V_res for arg in problem.J.arguments())

    matrix = assemble(A).petscmat[:, :]
    matrix = np.delete(matrix, bc.nodes, axis=0)
    matrix = np.delete(matrix, bc.nodes, axis=1)
    restricted_matrix = assemble(problem.J).petscmat[:, :]
    assert np.allclose(matrix, restricted_matrix)


@pytest.mark.parametrize("j", [1, 2, 5])
def test_restricted_function_space_coord_change(j):
    mesh = UnitSquareMesh(1, 2)
    x, y = SpatialCoordinate(mesh)
    V = VectorFunctionSpace(mesh, "CG", 2)
    new_mesh = Mesh(Function(V).interpolate(as_vector([x, y])))
    new_V = FunctionSpace(new_mesh, "CG", j)
    bc = DirichletBC(new_V, 0, 1)
    new_V_restricted = RestrictedFunctionSpace(new_V, boundary_set=[1], name="Restricted")

    compare_function_space_assembly(new_V, new_V_restricted, [bc])


@pytest.mark.parametrize("order", [(1, 2), (2, 1)])
def test_restricted_function_spaces_on_one_mesh(order):
    # Two restricted spaces with different boundary sets on one mesh must give
    # the same results as each space on a mesh of its own.
    def solve_on(V, b):
        R = RestrictedFunctionSpace(V, boundary_set=[b])
        u, v = TrialFunction(R), TestFunction(R)
        x = SpatialCoordinate(V.mesh())[0]
        uh = Function(R)
        solve(inner(grad(u), grad(v))*dx == inner(x, v)*dx, uh, bcs=DirichletBC(R, 0, b))
        return assemble(uh*dx)

    V = FunctionSpace(UnitSquareMesh(4, 4), "CG", 1)
    one_mesh = [solve_on(V, b) for b in order]
    separate = [solve_on(FunctionSpace(UnitSquareMesh(4, 4), "CG", 1), b) for b in order]
    assert np.allclose(one_mesh, separate)


@pytest.mark.parametrize("assembled_rhs", [False, True], ids=("Form", "Cofunction"))
def test_poisson_restricted_mixed_space(assembled_rhs):
    mesh = UnitSquareMesh(1, 1)
    V = FunctionSpace(mesh, "RT", 1)
    Q = FunctionSpace(mesh, "DG", 0)
    Z = V * Q

    u, p = TrialFunctions(Z)
    v, q = TestFunctions(Z)
    a = inner(u, v)*dx + inner(p, div(v))*dx + inner(div(u), q)*dx
    L = inner(1, q)*dx
    if assembled_rhs:
        L = assemble(L)

    bcs = [DirichletBC(Z.sub(0), 0, [1])]

    w = Function(Z)
    solve(a == L, w, bcs=bcs, restrict=False)

    w2 = Function(Z)
    solve(a == L, w2, bcs=bcs, restrict=True)

    assert errornorm(w.subfunctions[0], w2.subfunctions[0]) < 1.e-12
    assert errornorm(w.subfunctions[1], w2.subfunctions[1]) < 1.e-12


@pytest.mark.parametrize(["i", "j"], [(1, 0), (2, 0), (2, 1)])
def test_poisson_mixed_restricted_spaces(i, j):
    mesh = UnitSquareMesh(1, 1)
    DG = FunctionSpace(mesh, "DG", j)
    CG = VectorFunctionSpace(mesh, "CG", i)
    CG_res = RestrictedFunctionSpace(CG, boundary_set=[4], name="Restricted")
    W = CG * DG
    W_res = CG_res * DG
    bc = DirichletBC(W.sub(0), 0, 4)
    bc_res = DirichletBC(W_res.sub(0), 0, 4)

    sigma2, u2 = TrialFunctions(W_res)
    tau2, v2 = TestFunctions(W_res)

    sigma, u = TrialFunctions(W)
    tau, v = TestFunctions(W)

    a = (inner(sigma, tau) + inner(u, div(tau)) + inner(div(sigma), v)) * dx
    a2 = (inner(sigma2, tau2) + inner(u2, div(tau2)) + inner(div(sigma2), v2)) * dx

    w = Function(W)
    w2 = Function(W_res)

    f = Constant(1)
    L = - inner(f, v) * dx
    L2 = - inner(f, v2) * dx

    solve(a == L, w, bcs=[bc])
    solve(a2 == L2, w2, bcs=[bc_res])

    assert errornorm(w.subfunctions[0], w2.subfunctions[0]) < 1.e-12
    assert errornorm(w.subfunctions[1], w2.subfunctions[1]) < 1.e-12


@pytest.mark.parallel(2)
def test_restricted_function_space_extrusion_basics():
    mesh = UnitIntervalMesh(2)
    extm = ExtrudedMesh(mesh, 1)
    V = FunctionSpace(extm, "CG", 2)
    V_res = RestrictedFunctionSpace(V, boundary_set=["bottom"])
    # Solve Poisson problem.
    x, y = SpatialCoordinate(extm)
    normal = FacetNormal(extm)
    exact = Function(V_res).interpolate(x**2 * y**2)
    exact_grad = as_vector([2 * x * y**2, 2 * x**2 * y])
    u = TrialFunction(V_res)
    v = TestFunction(V_res)
    a = inner(grad(u), grad(v)) * dx
    L = inner(-2 * (x**2 + y**2), v) * dx + inner(dot(exact_grad, normal), v) * ds_v(2) + inner(dot(exact_grad, normal), v) * ds_t
    bc = DirichletBC(V_res, exact, "bottom")
    sol = Function(V_res)
    solve(a == L, sol, bcs=[bc])
    # The exact solution lies in the space, so the error is pure round-off.
    assert assemble(inner(sol - exact, sol - exact) * dx)**0.5 < 1.e-14


@pytest.mark.parallel(4)
@pytest.mark.parametrize("ncells", [2, 4])
def test_restricted_function_space_extrusion_poisson(ncells):
    mesh = UnitIntervalMesh(ncells)
    extm = ExtrudedMesh(mesh, ncells)
    subdomain_ids = ["bottom", "top", 1, 2]
    V = FunctionSpace(extm, "CG", 4)
    V_res = RestrictedFunctionSpace(V, boundary_set=subdomain_ids)
    x, y = SpatialCoordinate(extm)
    exact = Function(V_res).interpolate(x**2 * y**2)
    u = TrialFunction(V_res)
    v = TestFunction(V_res)
    a = inner(grad(u), grad(v)) * dx
    L = inner(-2 * (x**2 + y**2), v) * dx
    bc = DirichletBC(V_res, exact, subdomain_ids)
    sol = Function(V_res)
    solve(a == L, sol, bcs=[bc], solver_parameters={"ksp_monitor": None})
    assert assemble(inner(sol - exact, sol - exact) * dx)**0.5 < 1.e-15


@pytest.mark.parallel(4)
@pytest.mark.parametrize("ncells", [2, 16])
def test_restricted_function_space_extrusion_stokes(ncells):
    mesh = UnitIntervalMesh(ncells)
    extm = ExtrudedMesh(mesh, ncells)
    subdomain_ids = [1, 2, "bottom"]
    f_value_0 = as_vector([1., 1.])
    bc_value_0 = as_vector([0., 0.])
    # Solve reference problem.
    V = VectorFunctionSpace(extm, "CG", 2)
    Q = FunctionSpace(extm, "CG", 1)
    W = V * Q
    u, p = TrialFunctions(W)
    v, q = TestFunctions(W)
    a = inner(2 * sym(grad(u)), grad(v)) * dx - inner(p, div(v)) * dx + inner(div(u), q) * dx
    L = inner(f_value_0, v) * dx
    bc = DirichletBC(W.sub(0), bc_value_0, subdomain_ids)
    sol = Function(W)
    solve(a == L, sol, bcs=[bc])
    # Solve problem on restricted space.
    V_res = RestrictedFunctionSpace(V, boundary_set=subdomain_ids)
    W_res = V_res * Q
    u_res, p = TrialFunctions(W_res)
    v_res, q = TestFunctions(W_res)
    a_res = inner(2 * sym(grad(u_res)), grad(v_res)) * dx - inner(p, div(v_res)) * dx + inner(div(u_res), q) * dx
    L_res = inner(f_value_0, v_res) * dx
    bc_res = DirichletBC(W_res.sub(0), bc_value_0, subdomain_ids)
    sol_res = Function(W_res)
    solve(a_res == L_res, sol_res, bcs=[bc_res])
    # Compare.
    assert assemble(inner(sol_res - sol, sol_res - sol) * dx)**0.5 < 1.e-14


def test_reconstruct_mixed_restricted():
    mesh = UnitSquareMesh(2, 2)
    V = FunctionSpace(mesh, "CG", 1)
    Q = FunctionSpace(mesh, "CG", 2)
    Z = V * Q

    Vres = RestrictedFunctionSpace(V, ("on_boundary",))
    Qres = RestrictedFunctionSpace(Q, (2,))
    Zres = Vres * Qres

    new_mesh = UnitSquareMesh(3, 3)
    for i in range(len(Z)):
        # Test reconstruct for unrestricted component spaces
        Zsub = Z.sub(i)

        W = Zsub.reconstruct(mesh=new_mesh)
        assert W.mesh() is new_mesh
        assert W.parent is not None
        assert W.index == Zsub.index
        assert not W.boundary_set
        assert not W.collapse().boundary_set

        Zsub = Zres.sub(i)
        boundary_set = Zsub.boundary_set

        # Test reconstruct for restricted component spaces
        W = Zsub.reconstruct(mesh=new_mesh)
        assert W.mesh() is new_mesh
        assert W.parent is not None
        assert W.index == Zsub.index
        assert W.boundary_set == boundary_set
        assert W.collapse().boundary_set == boundary_set


@pytest.mark.parallel([1, 2])
def test_restricted_solve_equivalence_hdiv():
    mesh = UnitSquareMesh(4, 4)
    V = FunctionSpace(mesh, "RT", 2)

    u = TrialFunction(V)
    v = TestFunction(V)
    uh = Function(V)
    uh_restrict = Function(V)

    rg = RandomGenerator(PCG64(seed=0))
    u_exact = rg.uniform(V)

    a = inner(u, v) * dx + inner(div(u), div(v)) * dx
    L = replace(a, {u: u_exact})
    bc = DirichletBC(V, u_exact, "on_boundary")

    solve(a == L, uh, bcs=bc, restrict=False)
    solve(a == L, uh_restrict, bcs=bc, restrict=True)
    assert errornorm(u_exact, uh) < 1e-12
    assert errornorm(uh, uh_restrict) < 1e-12


@pytest.mark.parametrize("names", [(None, None), (None, "name1"), ("name0", "name1")])
def test_restrict_fieldsplit(names):
    mesh = UnitSquareMesh(2, 2)
    V = FunctionSpace(mesh, "CG", 1, name=names[0])
    Q = FunctionSpace(mesh, "CG", 2, name=names[1])
    Z = V * Q

    z = Function(Z)
    test = TestFunction(Z)
    z_exact = Constant([1, -1])

    F = inner(z - z_exact, test) * dx
    bcs = [DirichletBC(Z.sub(i), z_exact[i], (i+1, i+3)) for i in range(len(Z))]

    problem = NonlinearVariationalProblem(F, z, bcs=bcs, restrict=True)
    solver = NonlinearVariationalSolver(problem, solver_parameters={
        "snes_type": "ksponly",
        "ksp_type": "preonly",
        "pc_type": "fieldsplit",
        "pc_fieldsplit_type": "additive",
        f"fieldsplit_{names[0] or 0}_pc_type": "lu",
        f"fieldsplit_{names[1] or 1}_pc_type": "lu"},
        options_prefix="")
    solver.solve()

    # Test prefixes for the restricted spaces
    pc = solver.snes.ksp.pc
    for field, ksp in enumerate(pc.getFieldSplitSubKSP()):
        name = Z[field].name or field
        assert ksp.getOptionsPrefix() == f"fieldsplit_{name}_"

    assert errornorm(z_exact[0], z.subfunctions[0]) < 1E-10
    assert errornorm(z_exact[1], z.subfunctions[1]) < 1E-10


def test_restrict_python_pc():
    mesh = UnitSquareMesh(2, 2)
    V = FunctionSpace(mesh, "CG", 1)
    u = Function(V)
    test = TestFunction(V)

    x, y = SpatialCoordinate(mesh)
    u_exact = x + y
    g = Function(V).interpolate(u_exact)

    F = inner(u - u_exact, test) * dx
    bcs = [DirichletBC(V, g, 1), DirichletBC(V, u_exact, 2)]

    problem = NonlinearVariationalProblem(F, u, bcs=bcs, restrict=True)
    solver = NonlinearVariationalSolver(problem, solver_parameters={
        "snes_type": "ksponly",
        "mat_type": "matfree",
        "ksp_type": "preonly",
        "pc_type": "python",
        "pc_python_type": "firedrake.AssembledPC",
        "assembled_pc_type": "lu"})
    solver.solve()

    assert errornorm(u_exact, u) < 1E-10


@pytest.mark.parallel([1, 3])
def test_restrict_nullspace():
    mesh = UnitSquareMesh(4, 4)
    V = FunctionSpace(mesh, "CG", 1)
    Z = V * V
    u, p = TrialFunctions(Z)
    v, q = TestFunctions(Z)
    a = (inner(grad(u), grad(v)) + inner(grad(p), grad(q))) * dx
    L = inner(1, q) * ds(2) - inner(1, q) * ds(1)

    nullspace = MixedVectorSpaceBasis(Z, [Z.sub(0), VectorSpaceBasis(constant=True, comm=mesh.comm)])
    sol = Function(Z)
    bc = DirichletBC(Z.sub(0), 0, "on_boundary")
    prob = LinearVariationalProblem(a, L, sol, bcs=bc, restrict=True)
    sp = {"ksp_type": "cg", "pc_type": "none", "ksp_rtol": 1e-12}
    solver = LinearVariationalSolver(prob, nullspace=nullspace, solver_parameters=sp)
    solver.solve()
    A, _ = solver.snes.ksp.getOperators()
    space = A.getNullSpace()
    assert space
    assert space.test(A)
    x, _ = SpatialCoordinate(mesh)
    assert errornorm(x - 0.5, sol.subfunctions[1]) < 1e-10


@pytest.mark.parametrize("degree,relax", [(1, "jacobi"), (3, "asm")])
def test_restrict_multigrid(degree, relax):
    if relax == "asm":
        relax_params = {
            "pc_type": "python",
            "pc_python_type": "firedrake.ASMStarPC",
        }
    else:
        relax_params = {"pc_type": relax}

    base = UnitSquareMesh(2, 2)
    refine = 2
    mh = MeshHierarchy(base, refine)
    mesh = mh[-1]

    V = VectorFunctionSpace(mesh, "CG", degree)
    u = Function(V)
    test = TestFunction(V)

    x = SpatialCoordinate(mesh)
    u_exact = x
    g = Function(V).interpolate(u_exact)

    F = inner(grad(u - u_exact), grad(test)) * dx
    bcs = [DirichletBC(V, g, 1), DirichletBC(V, u_exact, 2)]

    problem = NonlinearVariationalProblem(F, u, bcs=bcs, restrict=True)
    solver = NonlinearVariationalSolver(problem, solver_parameters={
        "snes_type": "ksponly",
        "ksp_type": "cg",
        "ksp_rtol": 1E-10,
        "ksp_max_it": 10,
        "ksp_monitor": None,
        "pc_type": "mg",
        "mg_levels_ksp_type": "chebyshev",
        "mg_levels": relax_params,
        "mg_coarse_pc_type": "lu"})
    solver.solve()

    assert errornorm(u_exact, u) < 1E-10
