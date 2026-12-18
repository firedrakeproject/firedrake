import numpy as np
import pytest
from firedrake import *


def evals(n, degree=1, mesh=None, restrict=False):
    '''We base this test on the 1D Poisson problem with Dirichlet boundary
    conditions, outlined in part 1 of Daniele Boffi's
    'Finite element approximation of eigenvalue problems' Acta Numerica 2010'''
    # Create mesh and define function space
    if mesh is None:
        mesh = IntervalMesh(n, 0, pi)
    V = FunctionSpace(mesh, "CG", degree)
    # Define variational problem
    u = TrialFunction(V)
    v = TestFunction(V)
    a = (inner(grad(u), grad(v))) * dx

    # Create eigenproblem with boundary conditions
    bc = DirichletBC(V, 0.0, "on_boundary")
    eigenprob = LinearEigenproblem(a, bcs=bc, bc_shift=-6666., restrict=restrict)

    # Create corresponding eigensolver, looking for n eigenvalues close to 0
    # We use shift-and-invert as spectral transform (SLEPc's default is shift)
    solver_parameters = {
        "eps_target": 0,
        "st_type": "sinvert",
    }
    eigensolver = LinearEigensolver(eigenprob, n, solver_parameters=solver_parameters)
    ncov = eigensolver.solve()

    # boffi solns
    h = pi / n
    true_values = np.zeros(ncov-1)
    estimates = np.zeros(ncov-1)
    for k in range(ncov-1):
        true_val = 6 / h**2
        # k+1 because we skip the trivial 0 eigenvalue
        true_val *= (1-cos((k+1)*h))/(2+cos((k+1)*h))
        true_values[k] = true_val

        estimates[k] = eigensolver.eigenvalue(k).real

    if not restrict:
        true_values[-1] = eigenprob.bc_shift
    # sort in case order of numerical and analytic values differs.
    return sorted(true_values), sorted(estimates)


@pytest.mark.skipslepc
@pytest.mark.parametrize("restrict", [True, False])
@pytest.mark.parametrize(('n', 'degree', 'tolerance'),
                         [(5, 1, 1e-13),
                          (10, 1, 1e-13),
                          (20, 1, 1e-13),
                          (30, 1, 1e-13)])
def test_evals_1d(n, degree, tolerance, restrict):
    true_values, estimates = evals(n, degree=degree, restrict=restrict)
    assert np.allclose(true_values, estimates, rtol=tolerance)


def poisson_eigenvalue_2d(i):
    mesh = RectangleMesh(10*2**i, 10*2**i, pi, pi)
    V = FunctionSpace(mesh, "CG", 1)
    u = TrialFunction(V)
    v = TestFunction(V)

    bc = DirichletBC(V, 0.0, "on_boundary")

    ep = LinearEigenproblem(inner(grad(u), grad(v)) * dx,
                            bcs=bc, bc_shift=666.0)

    solver_parameters = {
        "eps_gen_hermitian": None,
        "eps_target": 0,
        "st_type": "sinvert",
    }
    es = LinearEigensolver(ep, 1, solver_parameters=solver_parameters)

    es.solve()
    return es.eigenvalue(0)-2.0


@pytest.mark.skipslepc
def test_evals_2d():
    """2D Eigenvalue convergence test. As with Boffi, we observe that the
    convergence rate converges to 2 from above."""
    errors = np.array([poisson_eigenvalue_2d(i) for i in range(5)])

    convergence = np.log(errors[:-1]/errors[1:])/np.log(2.0)

    assert all(convergence > 2.0)


@pytest.mark.skipslepc
def test_no_bcs():
    mesh = SquareMesh(4, 4, pi)
    V = FunctionSpace(mesh, "CG", 1)

    u = TrialFunction(V)
    v = TestFunction(V)

    ep = LinearEigenproblem(inner(grad(u), grad(v)) * dx,
                            inner(u, v)*dx)

    es = LinearEigensolver(ep, 1, solver_parameters={"eps_gen_non_hermitian": None,
                                                     "eps_smallest_magnitude": None})

    nconv = es.solve()
    assert nconv > 0
    eig = es.eigenvalue(0)
    assert np.isclose(eig, 0, atol=1e-12)

    re, im = es.eigenfunction(0)
    assert np.allclose(re.dat.data[:], re.dat.data[0])
    assert np.allclose(im.dat.data[:], im.dat.data[0])


class DGLaplacian(AuxiliaryOperatorPC):
    def form(self, pc, q, p):
        mesh = p.function_space().mesh()
        n = FacetNormal(mesh)
        h = CellSize(mesh)
        dp, dq = grad(p), grad(q)
        a_cells = inner(dp, dq) * dx
        a_fflux = (inner(avg(dp), jump(q, n)) + inner(avg(dq), jump(p, n))) * dS
        a_bflux = (q * inner(dp, n) + p * inner(dq, n)) * ds
        a_fpenalty = Constant(4.0) / avg(h) * inner(jump(p, n), jump(q, n)) * dS
        a_bpenalty = Constant(8.0) / h * inner(p, q) * ds
        return (a_cells - a_fflux - a_bflux + a_fpenalty + a_bpenalty, None)


@pytest.mark.skipslepc
@pytest.mark.parallel(nprocs=[1, 3])
@pytest.mark.parametrize("restrict", [True, False])
@pytest.mark.parametrize("pc", ["plain_cg", "dg_laplace"])
def test_mixed_fieldsplit(restrict, pc):
    """Solve the mixed Laplace eigenproblem with a fieldsplit PC.
    The BCs are `u . n = 0` on `x = 0` and `x = pi`, and `p = 0` on the other
    sides. The eigenfunctions are `p_mn = cos(m x) sin(n y)` with n >= 1."""
    mesh = RectangleMesh(16, 16, pi, pi, diagonal="crossed")
    V = FunctionSpace(mesh, "RT", 1)
    Q = FunctionSpace(mesh, "DG", 0)
    Z = V * Q
    u, p = TrialFunctions(Z)
    v, q = TestFunctions(Z)
    a = -(inner(u, v) + inner(p, div(v)) + inner(div(u), q)) * dx
    m = inner(p, q) * dx
    bc = DirichletBC(Z.sub(0), 0, (1, 2))
    ep = LinearEigenproblem(a, m, bcs=bc, bc_shift=666.0, restrict=restrict)

    opts = {
        "plain_cg": {"ksp_type": "cg", "ksp_rtol": 1e-12, "pc_type": "none"},
        "dg_laplace": {
            "ksp_type": "gmres",
            "pc_type": "python",
            "pc_python_type": __name__ + ".DGLaplacian",
            "aux_pc_type": "lu",
            "aux_pc_factor_mat_solver_type": "mumps",
        },
    }

    solver_parameters = {
        "eps_gen_hermitian": None,
        "eps_target": 0,
        "st_type": "sinvert",
        "st_ksp_type": "fgmres",
        "st_pc_type": "fieldsplit",
        "st_pc_fieldsplit_type": "schur",
        "st_pc_fieldsplit_schur_fact_type": "full",
        "st_fieldsplit_0": {
            "ksp_type": "preonly",
            "pc_type": "lu",
            "pc_factor_mat_solver_type": "mumps",
        },
        "st_fieldsplit_1": opts[pc],
    }
    es = LinearEigensolver(ep, 3, solver_parameters=solver_parameters)
    nconv = es.solve()
    assert nconv >= 3
    estimates = sorted(es.eigenvalue(i).real for i in range(3))
    assert np.allclose(estimates, [1, 2, 4], rtol=1e-2)


@pytest.mark.skipslepc
@pytest.mark.parallel(nprocs=[1, 3])
@pytest.mark.parametrize("restrict", [True, False])
def test_p_multigrid(restrict):
    """Rediscretise the shifted operator A - sigma M on the coarse levels of
    p-multigrid and of the geometric multigrid on its coarse level.

    The coarse levels have the diagonal value 1 on the boundary rows."""
    target = 0.5
    bc_shift = 666.0
    base_mesh = IntervalMesh(4, 0, pi)
    hierarchy = MeshHierarchy(base_mesh, 1)
    mesh = hierarchy[-1]
    V = FunctionSpace(mesh, "CG", 3)
    u = TrialFunction(V)
    v = TestFunction(V)
    bc = DirichletBC(V, 0, "on_boundary")
    problem = LinearEigenproblem(
        inner(grad(u), grad(v)) * dx, bcs=bc, bc_shift=bc_shift,
        restrict=restrict, form_compiler_parameters={"quadrature_degree": 8},
    )
    es = LinearEigensolver(problem, 1, solver_parameters={
        "eps_gen_hermitian": None,
        "eps_target": target,
        "st_type": "sinvert",
        "st_ksp_type": "cg",
        "st_pc_type": "python",
        "st_pc_python_type": "firedrake.PMGPC",
        "st_pmg_mg_coarse_pc_type": "mg",
        "st_pmg_mg_coarse_mg_coarse_ksp_type": "preonly",
        "st_pmg_mg_coarse_mg_coarse_pc_type": "lu",
        "st_pmg_mg_coarse_mg_coarse_pc_factor_mat_solver_type": "mumps",
    })

    es.solve()
    assert np.isclose(es.eigenvalue(0), 1)

    # p-multigrid coarsens to CG1 on the finest mesh, and the geometric
    # multigrid coarsens to CG1 on the base mesh.
    ppc = es.es.getST().getKSP().getPC().getPythonContext().ppc
    pmg_coarse_ksp = ppc.getMGCoarseSolve()
    gmg_coarse_ksp = pmg_coarse_ksp.getPC().getMGCoarseSolve()
    for coarse_ksp, coarse_mesh in [(pmg_coarse_ksp, mesh), (gmg_coarse_ksp, base_mesh)]:
        Vc = FunctionSpace(coarse_mesh, "CG", 1)
        uc = TrialFunction(Vc)
        vc = TestFunction(Vc)
        bc_c = DirichletBC(Vc, 0, "on_boundary")
        coarse_problem = LinearEigenproblem(
            inner(grad(uc), grad(vc)) * dx, bcs=bc_c, bc_shift=bc_shift, restrict=restrict,
        )
        coarse_problem.shift.assign(target)
        expected = assemble(coarse_problem.J, bcs=coarse_problem.bcs).petscmat
        coarse_operator, _ = coarse_ksp.getOperators()
        expected.axpy(-1, coarse_operator)
        assert expected.norm() < 1e-10


@pytest.mark.skipslepc
@pytest.mark.parallel(nprocs=[1, 3])
@pytest.mark.parametrize("restrict", [True, False])
def test_geometric_multigrid(restrict):
    """Rediscretise the shifted operator A - sigma M on the coarse level of
    geometric multigrid.

    The coarse level has the diagonal value 1 on the boundary rows."""
    target = 0.5
    bc_shift = 666.0
    base_mesh = IntervalMesh(4, 0, pi)
    hierarchy = MeshHierarchy(base_mesh, 1)
    mesh = hierarchy[-1]
    V = FunctionSpace(mesh, "CG", 1)
    u = TrialFunction(V)
    v = TestFunction(V)
    bc = DirichletBC(V, 0, "on_boundary")
    problem = LinearEigenproblem(
        inner(grad(u), grad(v)) * dx, bcs=bc, bc_shift=bc_shift, restrict=restrict,
    )
    es = LinearEigensolver(problem, 1, solver_parameters={
        "eps_gen_hermitian": None,
        "eps_target": target,
        "st_type": "sinvert",
        "st_ksp_type": "cg",
        "st_pc_type": "mg",
        "st_mg_coarse_ksp_type": "preonly",
        "st_mg_coarse_pc_type": "lu",
        "st_mg_coarse_pc_factor_mat_solver_type": "mumps",
    })
    es.solve()

    Vc = FunctionSpace(base_mesh, "CG", 1)
    uc = TrialFunction(Vc)
    vc = TestFunction(Vc)
    bc_c = DirichletBC(Vc, 0, "on_boundary")
    coarse_problem = LinearEigenproblem(
        inner(grad(uc), grad(vc)) * dx, bcs=bc_c, bc_shift=bc_shift, restrict=restrict,
    )
    coarse_problem.shift.assign(target)
    expected = assemble(coarse_problem.J, bcs=coarse_problem.bcs).petscmat
    coarse_ksp = es.es.getST().getKSP().getPC().getMGCoarseSolve()
    coarse_operator, _ = coarse_ksp.getOperators()
    expected.axpy(-1, coarse_operator)
    assert expected.norm() < 1e-10


def laplace_eigenvalue(mesh, restrict, solver_parameters, marking_callback=None):
    V = FunctionSpace(mesh, "CG", 1)
    u = TrialFunction(V)
    v = TestFunction(V)
    bc = DirichletBC(V, 0, "on_boundary")
    problem = LinearEigenproblem(inner(grad(u), grad(v)) * dx, bcs=bc,
                                 bc_shift=666.0, restrict=restrict)
    parameters = {
        "eps_gen_hermitian": None,
        "eps_target": 0,
        "st_type": "sinvert",
        **solver_parameters,
    }
    es = LinearEigensolver(problem, 1, solver_parameters=parameters,
                           marking_callback=marking_callback)
    es.solve()
    return es.eigenvalue(0)


def mark_left_half(ctx, eigenpairs):
    _, (u, _) = eigenpairs[0]
    mesh = u.function_space().mesh()
    x, _ = SpatialCoordinate(mesh)
    M = FunctionSpace(mesh, "DG", 0)
    return Function(M).interpolate(conditional(lt(x, 0.5), 1, 0))


@pytest.mark.skipslepc
@pytest.mark.parallel(nprocs=[1, 3])
@pytest.mark.parametrize("restrict", [True, False])
def test_grid_sequence_uniform_refinement(restrict):
    coarse_mesh = UnitSquareMesh(4, 4)
    MeshHierarchy(coarse_mesh)
    fine_mesh = UnitSquareMesh(16, 16)
    estimate = laplace_eigenvalue(coarse_mesh, restrict, {"eps_grid_sequence": 2})
    expected = laplace_eigenvalue(fine_mesh, restrict, {})
    assert np.isclose(estimate, expected)


@pytest.mark.skipslepc
@pytest.mark.parallel(nprocs=[1, 3])
def test_grid_sequence_preserves_eigenfunction_output_space():
    mesh = UnitSquareMesh(4, 4)
    MeshHierarchy(mesh)
    V = FunctionSpace(mesh, "CG", 1)
    u = TrialFunction(V)
    v = TestFunction(V)
    bc = DirichletBC(V, 0, "on_boundary")
    problem = LinearEigenproblem(inner(grad(u), grad(v)) * dx, bcs=bc)
    solver = LinearEigensolver(problem, 1, solver_parameters={
        "eps_target": 0,
        "st_type": "sinvert",
        "eps_grid_sequence": 1,
    })
    solver.solve()
    uh, _ = solver.eigenfunction(0)
    fine_mesh = uh.function_space().mesh()
    expected = V.reconstruct(mesh=fine_mesh)
    assert uh.function_space() == expected


@pytest.mark.skipslepc
@pytest.mark.parallel(nprocs=[1, 3])
def test_grid_sequence_marking_callback():
    coarse_mesh = UnitSquareMesh(4, 4)
    MeshHierarchy(coarse_mesh)
    estimate = laplace_eigenvalue(coarse_mesh, False, {"eps_grid_sequence": 2},
                                  marking_callback=mark_left_half)

    fine_mesh = UnitSquareMesh(4, 4)
    for _ in range(2):
        M = FunctionSpace(fine_mesh, "DG", 0)
        x, _ = SpatialCoordinate(fine_mesh)
        markers = Function(M).interpolate(conditional(lt(x, 0.5), 1, 0))
        fine_mesh = fine_mesh.refine_marked_elements(markers)
    expected = laplace_eigenvalue(fine_mesh, False, {})
    assert np.isclose(estimate, expected)


@pytest.mark.skipslepc
def test_grid_sequence_stops_when_marking_callback_returns_none():
    mesh = UnitSquareMesh(4, 4)
    MeshHierarchy(mesh)
    estimate = laplace_eigenvalue(mesh, False, {"eps_grid_sequence": 2},
                                  marking_callback=lambda ctx, eigenpairs: None)
    expected = laplace_eigenvalue(mesh, False, {})
    assert np.isclose(estimate, expected)


@pytest.mark.skipslepc
@pytest.mark.parallel(nprocs=[1, 3])
def test_eigenvalue_adaptive_marker_estimate():
    """The estimate equals the difference between the eigenvalue in the
    space of one degree higher and the discrete eigenvalue."""
    mesh = UnitSquareMesh(4, 4)
    MeshHierarchy(mesh)
    marker = EigenvalueAdaptiveMarker()
    laplace_eigenvalue(mesh, False, {"eps_grid_sequence": 1, "eps_tol": 1e-12},
                       marking_callback=marker)
    estimate, = marker.estimates

    V2 = FunctionSpace(mesh, "CG", 2)
    u = TrialFunction(V2)
    v = TestFunction(V2)
    bc = DirichletBC(V2, 0, "on_boundary")
    problem = LinearEigenproblem(inner(grad(u), grad(v)) * dx, bcs=bc,
                                 bc_shift=666.0, restrict=False)
    es = LinearEigensolver(problem, 1, solver_parameters={
        "eps_gen_hermitian": None,
        "eps_target": 0,
        "st_type": "sinvert",
        "eps_tol": 1e-12,
    })
    es.solve()
    expected = es.eigenvalue(0) - estimate.goal
    assert np.isclose(estimate.error_estimate, expected, rtol=1e-8)
