import numpy as np
import pytest

from firedrake import *
from firedrake.adjoint import *
from numpy.testing import assert_approx_equal


@pytest.fixture(autouse=True)
def autouse_set_test_tape(set_test_tape):
    pass


@pytest.fixture
def rg():
    return RandomGenerator(PCG64(seed=1234))


@pytest.mark.skipcomplex
def test_linear_problem(rg):
    assert len(get_working_tape()._blocks) == 0
    mesh = IntervalMesh(10, 0, 1)
    V = FunctionSpace(mesh, "Lagrange", 1)
    R = FunctionSpace(mesh, "R", 0)
    f = Function(V).assign(1.)

    u = TrialFunction(V)
    u_ = Function(V)
    v = TestFunction(V)
    bc = DirichletBC(V, Function(R, val=1), "on_boundary")

    def J(f):
        a = inner(grad(u), grad(v))*dx
        L = f*v*dx
        solve(a == L, u_, bcs=bc)
        return assemble(u_**2*dx)

    # this tests a bug in recompute() if bcs= keyword argument is provided in solve
    J0 = J(f)
    rf = ReducedFunctional(J0, Control(f))
    assert_approx_equal(rf(f), J0)
    assert rf.tape.recompute_count == 1
    _test_adjoint(J, f, rg)


@pytest.mark.skipcomplex
def test_assembled_problem(rg):
    assert len(get_working_tape()._blocks) == 0
    mesh = IntervalMesh(10, 0, 1)
    V = FunctionSpace(mesh, "Lagrange", 1)
    f = Function(V).assign(1.)

    u = TrialFunction(V)
    u_ = Function(V)
    v = TestFunction(V)

    def J(f):
        a = (inner(grad(u), grad(v)) + u*v)*dx
        L = f*v*dx

        A = assemble(a)
        b = assemble(L)

        solve(A, u_, b)
        return assemble(u_**2*dx)

    J0 = J(f)
    rf = ReducedFunctional(J0, Control(f))
    assert_approx_equal(rf(f), J0)
    assert rf.tape.recompute_count == 1
    _test_adjoint(J, f, rg)


@pytest.mark.skipcomplex
@pytest.mark.parametrize("dependency", ["coefficient", "constant", "bcs", "moving_mesh"])
def test_assembled_matrix_that_can_change_raises(dependency):
    """Check that the annotation of solve(A, x, b) raises if A can change on the tape.

    The tape keeps the assembled matrix as a constant. A matrix whose form
    contains a coefficient or a Constant, a matrix with boundary conditions
    and a matrix on a mesh that moves on the tape can change, and the replay
    and the derivatives would then be wrong.
    """
    mesh = UnitIntervalMesh(4)
    if dependency == "moving_mesh":
        S = mesh.coordinates.function_space()
        s = Function(S)
        mesh.coordinates.assign(mesh.coordinates + s)
    V = FunctionSpace(mesh, "CG", 1)
    k = Function(V).assign(1.0)
    c = Constant(1.0)
    w = TrialFunction(V)
    v = TestFunction(V)
    a = (inner(grad(w), grad(v)) + w*v)*dx
    if dependency == "coefficient":
        A = assemble((k*inner(grad(w), grad(v)) + w*v)*dx)
    elif dependency == "constant":
        A = assemble((c*inner(grad(w), grad(v)) + w*v)*dx)
    elif dependency == "bcs":
        A = assemble(a, bcs=DirichletBC(V, 0, "on_boundary"))
    else:
        A = assemble(a)
    b = assemble(v*dx)
    u = Function(V)
    with pytest.raises(NotImplementedError):
        solve(A, u, b)


@pytest.mark.skipcomplex
@pytest.mark.parametrize("solver_type", ("solve", "lvs"))
def test_linear_solve_with_solution_in_rhs_gradient(solver_type):
    """Check the gradient of a linear solve whose right-hand side contains the solution.

    Two steps u <- P(alpha u + c x) on CG1, where P is the L2 projection
    onto CG1 and c x is in CG1, give u = alpha^2 m + (alpha + 1) c x
    exactly for the initial value m of u. For J = int u^2 dx, the derivative
    in the direction h is 2 alpha^2 int u h dx.
    """
    mesh = UnitIntervalMesh(8)
    x, = SpatialCoordinate(mesh)
    V = FunctionSpace(mesh, "CG", 1)
    R = FunctionSpace(mesh, "R", 0)
    m = Function(V).interpolate(sin(pi*x))
    c = Function(R, val=0.7)
    h = Function(V).interpolate(cos(2*x))
    alpha = 0.5

    u = Function(V).assign(m)
    w = TrialFunction(V)
    v = TestFunction(V)
    a = w*v*dx
    L = (alpha*u + c*x)*v*dx
    if solver_type == "solve":
        for _ in range(2):
            solve(a == L, u)
    else:
        solver = LinearVariationalSolver(LinearVariationalProblem(a, L, u))
        for _ in range(2):
            solver.solve()
    rf = ReducedFunctional(assemble(u**2*dx), Control(m))

    with stop_annotating():
        u_exact = alpha**2*m + (alpha + 1)*c*x
        expected = assemble(2*alpha**2*u_exact*h*dx)
    assert assemble(action(rf.derivative(), h)) == pytest.approx(expected, rel=1e-10)


@pytest.mark.skipcomplex
def test_singular_linear_problem(rg):
    """This tests whether nullspace and solver_parameters are passed on in adjoint solves"""
    mesh = UnitSquareMesh(10, 10)
    V = FunctionSpace(mesh, "CG", 1)

    f = Function(V).assign(1.)

    u = TrialFunction(V)
    u_ = Function(V)
    v = TestFunction(V)
    nullspace = VectorSpaceBasis(constant=True)
    solver_parameters = {'ksp_type': 'cg', 'pc_type': 'sor'}

    def J(f):
        a = inner(grad(u), grad(v))*dx
        L = f*v*dx
        solve(a == L, u_, nullspace=nullspace, transpose_nullspace=nullspace,
              solver_parameters=solver_parameters)
        return assemble(u_**2*dx)

    _test_adjoint(J, f, rg)


def _singular_nonsymmetric_problem(solver_type):
    """Return a functional of the solution of a singular nonsymmetric problem.

    The pure Neumann form a(u, v) = (grad u, grad(v/g)) is nonsymmetric. Its
    kernel is the constants. Its left kernel is g, because
    sum_i g_i grad(phi_i/g) = grad(g/g) = 0. The adjoint operator is the
    transpose, so its null space is g and its transpose null space is the
    constants.

    Return the functional J of the control and two values f and f1 of the
    control.
    """
    mesh = UnitSquareMesh(8, 8)
    x, y = SpatialCoordinate(mesh)
    V = FunctionSpace(mesh, "CG", 1)
    g = Function(V).interpolate(1 + x + 2*y**2)
    u = TrialFunction(V)
    v = TestFunction(V)
    a = inner(grad(u), grad(v/g))*dx

    nullspace = VectorSpaceBasis(constant=True, comm=mesh.comm)
    # orthonormalize changes the basis vectors in place, so give it a copy of g.
    transpose_nullspace = VectorSpaceBasis([g.copy(deepcopy=True)], comm=mesh.comm)
    transpose_nullspace.orthonormalize()
    kwargs = {"nullspace": nullspace, "transpose_nullspace": transpose_nullspace,
              "solver_parameters": {"ksp_type": "gmres", "pc_type": "none",
                                    "ksp_gmres_restart": 200, "ksp_rtol": 1e-12}}

    def J(f):
        uh = Function(V)
        L = inner(f, v)*dx
        if solver_type == "solve":
            solve(a == L, uh, **kwargs)
        elif solver_type == "lvs":
            LinearVariationalSolver(LinearVariationalProblem(a, L, uh), **kwargs).solve()
        else:
            # The problem is linear, so the default Newton solver stops after one step.
            F = action(a, uh) - L
            NonlinearVariationalSolver(NonlinearVariationalProblem(F, uh), **kwargs).solve()
        return assemble(uh**4*dx)

    f = Function(V).interpolate(sin(3*x) + cos(2*y))
    f1 = Function(V).interpolate(cos(x) - y**2)
    return J, f, f1


@pytest.mark.skipcomplex
@pytest.mark.parallel([1, 2])
@pytest.mark.parametrize("solver_type", ("solve", "lvs", "nlvs"))
def test_singular_nonsymmetric_linear_problem(solver_type, rg):
    """Check that the adjoint solve swaps nullspace and transpose_nullspace.

    With the forward spaces given unswapped to the adjoint solve, the gradient
    is wrong and the Taylor rate drops to 1.
    """
    J, f, f1 = _singular_nonsymmetric_problem(solver_type)
    J0 = J(f)
    rf = ReducedFunctional(J0, Control(f))

    # Replay the tape at the recorded control and at a new control.
    assert np.isclose(rf(f), J0, rtol=1e-10)
    with stop_annotating():
        J1 = J(f1)
    assert np.isclose(rf(f1), J1, rtol=1e-10)

    h = rg.uniform(f.function_space())
    assert taylor_test(rf, f, h) > 1.95


@pytest.mark.skipcomplex
@pytest.mark.parallel([1, 2])
@pytest.mark.parametrize("solver_type", ("solve", "lvs", "nlvs"))
def test_singular_nonsymmetric_linear_problem_tlm(solver_type, rg):
    """Check that the tangent linear solve keeps nullspace and transpose_nullspace.

    The tangent linear operator is the forward operator. With the swapped null
    spaces of the adjoint solve, the tangent linear value is wrong and the
    Taylor rate drops to 1.
    """
    J, f, _ = _singular_nonsymmetric_problem(solver_type)
    rf = ReducedFunctional(J(f), Control(f))
    h = rg.uniform(f.function_space())
    assert taylor_test(rf, f, h, dJdm=rf.tlm(h)) > 1.95


@pytest.mark.skipcomplex
def test_tlm_solver_uses_preconditioner_form():
    """Check the tangent linear value of a Stokes solve whose preconditioner needs aP.

    The pressure block of the Stokes operator is zero, so its LU
    factorisation needs the pressure mass matrix of aP. J is quadratic in
    the control, so a central difference of the replay is exact.
    """
    mesh = UnitSquareMesh(4, 4)
    x, y = SpatialCoordinate(mesh)
    V = VectorFunctionSpace(mesh, "CG", 2)
    Q = FunctionSpace(mesh, "CG", 1)
    W = V * Q
    f = Function(Q).interpolate(1 + x*y)
    h = Function(Q).interpolate(sin(3*x)*y)
    z = Function(W)
    u, p = TrialFunctions(W)
    v, q = TestFunctions(W)
    a = inner(grad(u), grad(v))*dx - p*div(v)*dx - q*div(u)*dx
    aP = inner(grad(u), grad(v))*dx + p*q*dx
    L = f*v[1]*dx
    bc = DirichletBC(W.sub(0), 0, "on_boundary")
    nullspace = MixedVectorSpaceBasis(W, [W.sub(0), VectorSpaceBasis(constant=True, comm=mesh.comm)])
    parameters = {
        "ksp_type": "minres",
        "ksp_rtol": 1e-12,
        "pc_type": "fieldsplit",
        "pc_fieldsplit_type": "additive",
        "fieldsplit_ksp_type": "preonly",
        "fieldsplit_pc_type": "lu",
    }
    problem = LinearVariationalProblem(a, L, z, bcs=bc, aP=aP)
    solver = LinearVariationalSolver(problem, solver_parameters=parameters, nullspace=nullspace)
    solver.solve()
    u_z, _ = split(z)
    Jhat = ReducedFunctional(assemble(inner(u_z, u_z)*dx), Control(f))

    result = Jhat.tlm(h)
    f_plus = Function(Q).assign(f + h)
    f_minus = Function(Q).assign(f - h)
    expected = (Jhat(f_plus) - Jhat(f_minus))/2
    assert result == pytest.approx(expected, rel=1e-8)


class AppctxMassPC(AuxiliaryOperatorPC):
    """Precondition with a mass matrix scaled by the entry "scale" of the appctx."""

    def form(self, pc, test, trial):
        return self.get_appctx(pc)["scale"]*inner(trial, test)*dx, None


@pytest.mark.skipcomplex
def test_tlm_solver_uses_appctx():
    """Check the tangent linear value of a solve whose preconditioner needs the appctx.

    J is quadratic in the control, so a central difference of the replay is
    exact.
    """
    mesh = UnitSquareMesh(4, 4)
    x, y = SpatialCoordinate(mesh)
    V = FunctionSpace(mesh, "CG", 1)
    f = Function(V).interpolate(1 + x*y)
    h = Function(V).interpolate(sin(3*x)*y)
    uh = Function(V)
    u = TrialFunction(V)
    v = TestFunction(V)
    parameters = {
        "ksp_type": "cg",
        "ksp_rtol": 1e-12,
        "pc_type": "python",
        "pc_python_type": __name__ + ".AppctxMassPC",
        "aux_pc_type": "lu",
    }
    problem = LinearVariationalProblem((inner(grad(u), grad(v)) + u*v)*dx, f*v*dx, uh)
    solver = LinearVariationalSolver(problem, solver_parameters=parameters, appctx={"scale": 2.0})
    solver.solve()
    Jhat = ReducedFunctional(assemble(uh**2*dx), Control(f))

    result = Jhat.tlm(h)
    f_plus = Function(V).assign(f + h)
    f_minus = Function(V).assign(f - h)
    expected = (Jhat(f_plus) - Jhat(f_minus))/2
    assert result == pytest.approx(expected, rel=1e-8)


def _singular_symmetric_problem(solver_type, ksp, nullspaces="nullspace"):
    """Return a pure Neumann Poisson problem with a functional of its solution.

    The right-hand side (grad f, grad v) is orthogonal to the constants for
    every f, so the forward problem is consistent. The functional
    J = (u - g)^2 dx has g with a nonzero mean, so the adjoint right-hand side
    has a large component along the constants. The adjoint solve must remove
    this component with its transpose null space. With ``nullspaces="nullspace"``
    only ``nullspace`` is given, and the adjoint takes the transpose null space
    to be equal to it. With ``nullspaces="both"`` both are given.
    """
    mesh = UnitSquareMesh(8, 8)
    x, y = SpatialCoordinate(mesh)
    V = FunctionSpace(mesh, "CG", 1)
    k = Function(V).interpolate(1 + x**2)
    g = Function(V).interpolate(1 + x)
    u = TrialFunction(V)
    v = TestFunction(V)
    a = inner(k*grad(u), grad(v))*dx
    solver_parameters = {
        # ICNTL(24) makes MUMPS detect and fix the null pivot of the singular
        # matrix, so that the factorisation does not depend on a pivot of
        # round-off size. The threshold is CNTL(3) times the infinity norm of
        # the matrix.
        "direct": {"ksp_type": "preonly", "pc_type": "lu",
                   "pc_factor_mat_solver_type": "mumps",
                   "mat_mumps_icntl_24": 1, "mat_mumps_cntl_3": 1e-12},
        "cg": {"ksp_type": "cg", "pc_type": "sor", "ksp_rtol": 1e-12},
    }[ksp]
    nullspace = VectorSpaceBasis(constant=True, comm=mesh.comm)
    kwargs = {"nullspace": nullspace, "solver_parameters": solver_parameters}
    if nullspaces == "both":
        kwargs["transpose_nullspace"] = nullspace

    def forward(f):
        uh = Function(V)
        L = inner(grad(f), grad(v))*dx
        if solver_type == "solve":
            solve(a == L, uh, **kwargs)
        elif solver_type == "lvs":
            LinearVariationalSolver(LinearVariationalProblem(a, L, uh), **kwargs).solve()
        else:
            F = action(a, uh) - L
            NonlinearVariationalSolver(NonlinearVariationalProblem(F, uh), **kwargs).solve()
        return uh

    def J(f):
        return assemble((forward(f) - g)**2*dx)

    def adjoint_rhs(f):
        with stop_annotating():
            uh = forward(f)
            return assemble(derivative((uh - g)**2*dx, uh))

    f = Function(V).interpolate(sin(3*x) + cos(2*y))
    f1 = Function(V).interpolate(cos(x) - y**2)
    return J, adjoint_rhs, f, f1


@pytest.mark.skipcomplex
@pytest.mark.parallel([1, 2])
@pytest.mark.parametrize("solver_type", ("solve", "lvs", "nlvs"))
def test_singular_symmetric_linear_problem_replay(solver_type):
    """Check the replay of a singular solve that is given only a null space."""
    J, _, f, f1 = _singular_symmetric_problem(solver_type, "direct")
    J0 = J(f)
    rf = ReducedFunctional(J0, Control(f))
    assert np.isclose(rf(f), J0, rtol=1e-10)
    with stop_annotating():
        J1 = J(f1)
    assert np.isclose(rf(f1), J1, rtol=1e-10)


@pytest.mark.skipcomplex
@pytest.mark.parallel([1, 2])
@pytest.mark.parametrize("nullspaces", ("nullspace", "both"))
@pytest.mark.parametrize("ksp", ("direct", "cg"))
@pytest.mark.parametrize("solver_type", ("solve", "lvs", "nlvs"))
def test_singular_symmetric_linear_problem_gradient(solver_type, ksp, nullspaces, rg):
    """Check that the adjoint solve uses the null space as its transpose null space.

    Without a transpose null space, the adjoint right-hand side keeps its
    component along the constants. The gradient is then wrong with a direct
    solver, and the conjugate gradient solver does not converge. The "both"
    case gives the transpose null space explicitly, so it does not use the
    default that takes it to be equal to the null space.
    """
    J, adjoint_rhs, f, _ = _singular_symmetric_problem(solver_type, ksp, nullspaces)
    # The test is only meaningful if the adjoint right-hand side is far from
    # consistent, that is, if its component along the constants is large.
    with adjoint_rhs(f).dat.vec_ro as b:
        ones = b.duplicate()
        ones.set(1)
        assert abs(b.dot(ones)) > 0.5*b.norm()*ones.norm()

    rf = ReducedFunctional(J(f), Control(f))
    h = rg.uniform(f.function_space())
    assert taylor_test(rf, f, h) > 1.95


@pytest.mark.skipcomplex
@pytest.mark.parametrize("pre_apply_bcs", (True, False))
def test_nonlinear_problem(pre_apply_bcs, rg):
    """This tests whether nullspace and solver_parameters are passed on in adjoint solves"""
    mesh = IntervalMesh(10, 0, 1)
    V = FunctionSpace(mesh, "Lagrange", 1)
    R = FunctionSpace(mesh, "R", 0)
    f = Function(V).assign(1.)

    u = Function(V)
    v = TestFunction(V)
    bc = DirichletBC(V, Function(R, val=1), "on_boundary")

    def J(f):
        a = f*inner(grad(u), grad(v))*dx + u**2*v*dx - f*v*dx
        L = 0
        solve(a == L, u, bc, pre_apply_bcs=pre_apply_bcs)
        return assemble(u**2*dx)

    _test_adjoint(J, f, rg)


@pytest.mark.skipcomplex
def test_mixed_boundary(rg):
    mesh = UnitSquareMesh(10, 10)

    V = FunctionSpace(mesh, "CG", 1)
    u = TrialFunction(V)
    u_ = Function(V)
    v = TestFunction(V)

    x, y = SpatialCoordinate(mesh)
    bc1 = DirichletBC(V, y*y, 1)
    bc2 = DirichletBC(V, 2, 2)
    bc = [bc1, bc2]

    g1 = Constant(2)
    g2 = Constant(1)
    f = Function(V).assign(10.)

    def J(f):
        a = f*inner(grad(u), grad(v))*dx
        L = inner(f, v)*dx + inner(g1, v)*ds(4) + inner(g2, v)*ds(3)

        solve(a == L, u_, bc)

        return assemble(u_**2*dx)

    _test_adjoint(J, f, rg)


def xtest_wrt_constant_dirichlet_boundary():
    mesh = UnitSquareMesh(10, 10)
    V = FunctionSpace(mesh, "Lagrange", 1)

    c = Constant(1)

    u = TrialFunction(V)
    u_ = Function(V)
    v = TestFunction(V)
    bc = DirichletBC(V, Constant(1), "on_boundary")

    def J(bc):
        a = inner(grad(u), grad(v))*dx
        L = c*v*dx
        solve(a == L, u_, bc)
        return assemble(u_**2*dx)

    _test_adjoint_constant_boundary(J, bc)


def xtest_wrt_function_dirichlet_boundary():
    mesh = UnitSquareMesh(10, 10)

    V = FunctionSpace(mesh, "CG", 1)
    u = TrialFunction(V)
    u_ = Function(V)
    v = TestFunction(V)

    x, y = SpatialCoordinate(mesh)
    bc_func = project(sin(y), V)
    bc1 = DirichletBC(V, bc_func, 1)
    bc2 = DirichletBC(V, 2, 2)
    bc = [bc1, bc2]

    g1 = Constant(2)
    g2 = Constant(1)
    f = Function(V).assign(10.)

    def J(bc):
        a = inner(grad(u), grad(v))*dx
        L = inner(f, v)*dx + inner(g1, v)*ds(4) + inner(g2, v)*ds(3)

        solve(a == L, u_, [bc, bc2])

        return assemble(u_**2*dx)

    _test_adjoint_function_boundary(J(bc), bc1, bc_func)


@pytest.mark.skipcomplex
def test_wrt_function_neumann_boundary():
    mesh = UnitSquareMesh(10, 10)

    V = FunctionSpace(mesh, "CG", 1)
    R = FunctionSpace(mesh, "R", 0)
    u = TrialFunction(V)
    u_ = Function(V)
    v = TestFunction(V)

    x, y = SpatialCoordinate(mesh)
    bc1 = DirichletBC(V, y*y, 1)
    bc2 = DirichletBC(V, 2, 2)
    bc = [bc1, bc2]

    g1 = Function(R, val=2)
    g2 = Function(R, val=1)
    f = Function(V).assign(10.)

    def J(g1):
        a = inner(grad(u), grad(v))*dx
        L = inner(f, v)*dx + inner(g1, v)*ds(4) + inner(g2, v)*ds(3)

        solve(a == L, u_, bc)

        return assemble(u_**2*dx)

    _test_adjoint_constant(J, g1)


@pytest.mark.skipcomplex
def test_wrt_constant():
    mesh = IntervalMesh(10, 0, 1)
    V = FunctionSpace(mesh, "Lagrange", 1)
    R = FunctionSpace(mesh, "R", 0)

    c = Function(R, val=1)

    u = TrialFunction(V)
    u_ = Function(V)
    v = TestFunction(V)
    bc = DirichletBC(V, Function(R, val=1), "on_boundary")

    def J(c):
        a = inner(grad(u), grad(v))*dx
        L = c*v*dx
        solve(a == L, u_, bc)
        return assemble(u_**2*dx)

    _test_adjoint_constant(J, c)


@pytest.mark.skipcomplex
def test_wrt_constant_neumann_boundary():
    mesh = UnitSquareMesh(10, 10)

    V = FunctionSpace(mesh, "CG", 1)
    R = FunctionSpace(mesh, "R", 0)
    u = TrialFunction(V)
    u_ = Function(V)
    v = TestFunction(V)

    x, y = SpatialCoordinate(mesh)
    bc1 = DirichletBC(V, y*y, 1)
    bc2 = DirichletBC(V, 2, 2)
    bc = [bc1, bc2]

    g1 = Function(R, val=2)
    g2 = Function(R, val=1)
    f = Function(V).assign(10.)

    def J(g1):
        a = inner(grad(u), grad(v))*dx
        L = inner(f, v)*dx + inner(g1, v)*ds(4) + inner(g2, v)*ds(3)

        solve(a == L, u_, bc)

        return assemble(u_**2*dx)

    _test_adjoint_constant(J, g1)


@pytest.mark.skipcomplex
def test_time_dependent():
    # Defining the domain, 100 points from 0 to 1
    mesh = IntervalMesh(100, 0, 1)

    # Defining function space, test and trial functions
    V = FunctionSpace(mesh, "CG", 1)
    R = FunctionSpace(mesh, "R", 0)
    u = TrialFunction(V)
    u_ = Function(V)
    v = TestFunction(V)

    # Dirichlet boundary conditions
    bc_left = DirichletBC(V, 1, 1)
    bc_right = DirichletBC(V, 2, 2)
    bc = [bc_left, bc_right]

    # Some variables
    T = 0.2
    dt = 0.1
    f = Function(R, val=1)

    def J(f):
        u_1 = Function(V).assign(1.)

        a = u_1*u*v*dx + dt*f*inner(grad(u), grad(v))*dx
        L = u_1*v*dx

        # Time loop
        t = dt
        while t <= T:
            solve(a == L, u_, bc)
            u_1.assign(u_)
            t += dt

        return assemble(u_1**2*dx)

    _test_adjoint_constant(J, f)


@pytest.mark.skipcomplex
@pytest.mark.parametrize("solver_form", ["Jp", "objective"])
@pytest.mark.parametrize("c_in_residual", [True, False])
def test_nlvs_replay_with_solver_form(solver_form, c_in_residual):
    mesh = UnitSquareMesh(4, 4)
    V = FunctionSpace(mesh, "CG", 1)
    R = FunctionSpace(mesh, "R", 0)
    x, y = SpatialCoordinate(mesh)

    def J(c):
        u = Function(V)
        v = TestFunction(V)
        w = TrialFunction(V)
        # Without c in the residual, only the solver form depends on c.
        f = c*x if c_in_residual else x
        F = inner(grad(u), grad(v))*dx + inner(u, v)*dx - f*v*dx
        if solver_form == "Jp":
            # A single LU solve with Jp makes the solution depend on Jp.
            problem = NonlinearVariationalProblem(
                F, u, Jp=inner(w, v)*dx + c*inner(grad(w), grad(v))*dx)
            sp = {"snes_type": "ksponly", "ksp_type": "preonly", "pc_type": "lu"}
        else:
            # A single line search step that minimizes the objective makes the
            # solution depend on the objective.
            problem = NonlinearVariationalProblem(
                F, u, objective=inner(u, u)*dx - c**2*x*u/2*dx)
            sp = {"snes_max_it": 1, "snes_convergence_test": "skip",
                  "snes_linesearch_type": "secant"}
        NonlinearVariationalSolver(problem, solver_parameters=sp).solve()
        return assemble(inner(u, u)*dx)

    c = Function(R, val=1.0)
    rf = ReducedFunctional(J(c), Control(c))
    # For c >= 2, the line search step for the objective without c in the
    # residual reaches snes_linesearch_maxlambda = 1 and does not depend on c.
    c_new = Function(R, val=0.5)
    with stop_annotating():
        J_new = J(c_new)
    assert_approx_equal(rf(c_new), J_new)


@pytest.mark.skipcomplex
def test_lvs_replay_is_linear_solve():
    """Check that a taped LinearVariationalSolver replays as one linear solve.

    One conjugate gradient iteration gives an inexact solution. A replay as a
    Newton solve repeats the linear solve until the residual is small, so it
    does not reproduce the forward solve.
    """
    mesh = UnitSquareMesh(4, 4)
    V = FunctionSpace(mesh, "CG", 1)
    x, y = SpatialCoordinate(mesh)
    u = TrialFunction(V)
    v = TestFunction(V)
    sp = {"ksp_type": "cg", "ksp_max_it": 1, "ksp_convergence_test": "skip", "pc_type": "none"}

    def J(c):
        uh = Function(V)
        problem = LinearVariationalProblem(inner(u, v)*dx, inner(c, v)*dx, uh)
        LinearVariationalSolver(problem, solver_parameters=sp).solve()
        return assemble(uh**2*dx)

    c = Function(V).interpolate(1 + x*y)
    rf = ReducedFunctional(J(c), Control(c))
    c_new = Function(V).interpolate(2 + y**2)
    with stop_annotating():
        J_new = J(c_new)
    assert_approx_equal(rf(c_new), J_new)


@pytest.mark.skipcomplex
@pytest.mark.parametrize("reuse_bc", [False, True])
def test_time_dependent_dirichlet_bc_from_other_space(reuse_bc):
    mesh = UnitSquareMesh(4, 4)
    V1 = FunctionSpace(mesh, "CG", 1)
    V2 = FunctionSpace(mesh, "CG", 2)
    R = FunctionSpace(mesh, "R", 0)
    x, y = SpatialCoordinate(mesh)

    dt = 0.1
    nsteps = 2

    def J(amp):
        u = Function(V1)
        u_old = Function(V1)
        v = TestFunction(V1)

        F = inner(u - u_old, v)*dx + dt*inner(grad(u), grad(v))*dx

        if reuse_bc:
            g = Function(V2)
            bc = DirichletBC(V1, g, "on_boundary")
            problem = NonlinearVariationalProblem(F, u, bcs=bc)
            solver = NonlinearVariationalSolver(problem)

        for i in range(nsteps):
            t = (i + 1)*dt
            expr = amp*amp*amp*sin(2*pi*t)*(x + y)
            if reuse_bc:
                g.interpolate(expr)
                solver.solve()
            else:
                g = Function(V2).interpolate(expr)
                bc = DirichletBC(V1, g, "on_boundary")
                solve(F == 0, u, bcs=bc)
            u_old.assign(u)

        # Final H1 seminorm of u
        return assemble(inner(grad(u), grad(u))*dx) ** 0.5

    amp = Function(R, val=1.0)
    J0 = J(amp)
    rf = ReducedFunctional(J0, Control(amp))
    h = Function(R, val=0.1)
    dJdm = rf.derivative()._ad_dot(h)
    Hm = rf.hessian(h)._ad_dot(h)
    assert taylor_test(rf, amp, h, dJdm=dJdm, Hm=Hm) > 2.9
    assert taylor_test(rf, amp, h) > 1.95


@pytest.mark.skipcomplex
def test_dirichlet_bc_projected_value():
    # HCT does not support interpolation, so the boundary value is
    # projected into the space and the adjoint composes through the
    # taped projection.
    mesh = UnitSquareMesh(4, 4)
    V = FunctionSpace(mesh, "HCT", 3)
    R = FunctionSpace(mesh, "R", 0)
    x, y = SpatialCoordinate(mesh)

    amp = Function(R, val=1.0)
    u = Function(V)
    v = TestFunction(V)
    bc = DirichletBC(V, amp*amp*(x + y), "on_boundary")
    F = inner(grad(u), grad(v))*dx + inner(u, v)*dx
    solve(F == 0, u, bcs=bc,
          solver_parameters={"ksp_type": "preonly", "pc_type": "lu"})

    J = assemble(inner(u, u)*dx)
    rf = ReducedFunctional(J, Control(amp))
    assert taylor_test(rf, amp, Function(R, val=0.1)) > 1.95


@pytest.mark.skipcomplex
def test_dirichlet_bc_value_in_form():
    mesh = UnitSquareMesh(4, 4)
    V = FunctionSpace(mesh, "CG", 1)
    x, y = SpatialCoordinate(mesh)

    f = Function(V).interpolate(x + y)
    u = Function(V)
    v = TestFunction(V)
    F = inner(grad(u), grad(v))*dx - inner(f, v)*dx
    bc = DirichletBC(V, f, "on_boundary")
    solver = NonlinearVariationalSolver(NonlinearVariationalProblem(F, u, bcs=bc))
    solver.solve()

    J = assemble(inner(u, u)*dx)
    rf = ReducedFunctional(J, Control(f))
    h = Function(V).interpolate(x*y)
    assert taylor_test(rf, f, h) > 1.95


@pytest.mark.skipcomplex
@pytest.mark.parametrize("use_solver", (False, True))
def test_linear_problem_interpolate_rhs(use_solver, rg):
    # The rhs is an Interpolate, not a Form or a Cofunction,
    # and it depends on the control only through its operand.
    mesh = UnitSquareMesh(4, 4)
    V = FunctionSpace(mesh, "CG", 1)
    W = FunctionSpace(mesh, "CG", 2)
    X, Y = SpatialCoordinate(mesh)

    m = Function(V).interpolate(sin(pi*X)*sin(pi*Y))
    c = assemble(TestFunction(W)*dx)

    u = TrialFunction(V)
    v = TestFunction(V)
    a = (inner(u, v) + inner(grad(u), grad(v)))*dx
    L = interpolate(m**2 * v, c)
    uh = Function(V)
    if use_solver:
        LinearVariationalSolver(LinearVariationalProblem(a, L, uh)).solve()
    else:
        solve(a == L, uh)

    J = assemble(inner(uh, uh)*dx)
    rf = ReducedFunctional(J, Control(m))

    h = rg.uniform(V)
    rates = taylor_to_dict(rf, m, h)
    assert min(rates["R0"]["Rate"]) > 0.9
    assert min(rates["R1"]["Rate"]) > 1.9
    assert min(rates["R2"]["Rate"]) > 2.9


@pytest.mark.skipcomplex
def test_two_nonlinear_solves():
    # regression test for firedrake issue #1841
    mesh = UnitSquareMesh(1, 1)
    V = FunctionSpace(mesh, "CG", 1)
    R = FunctionSpace(mesh, "R", 0)
    v = TestFunction(V)
    u0 = Function(V)
    u1 = Function(V)

    ui = Function(R, val=2.0)
    c = Control(ui)
    u0.assign(ui)
    F = dot(v, (u1-u0))*dx - dot(v, u0*u1)*dx
    problem = NonlinearVariationalProblem(F, u1)
    solver = NonlinearVariationalSolver(problem)
    solver.solve()
    u0.assign(u1)
    solver.solve()
    J = assemble(dot(u1, u1)*dx)
    rf = ReducedFunctional(J, c)
    assert taylor_test(rf, ui, Constant(0.1)) > 1.95
    # Taylor test recomputes the functional 5 times.
    assert rf.tape.recompute_count == 5


@pytest.mark.skipcomplex
@pytest.mark.parametrize("use_solver", [False, True])
def test_vanishing_derivative(use_solver):
    # regression test for firedrake issue #5571
    mesh = UnitSquareMesh(1, 1)
    V = FunctionSpace(mesh, "DG", 0)
    m = Function(V).assign(1.0)
    u = Function(V)
    v = TestFunction(V)
    # Use m only in a predicate, so that dF/dm vanishes.
    F = (u - conditional(m > 0.5, 1.0, 2.0)) * v * dx
    if use_solver:
        NonlinearVariationalSolver(NonlinearVariationalProblem(F, u)).solve()
    else:
        solve(F == 0, u)
    J = assemble(u * dx)
    rf = ReducedFunctional(J, Control(m))

    dJdm = rf.derivative()
    assert isinstance(dJdm, Cofunction)
    assert np.allclose(dJdm.dat.data_ro, 0)
    assert rf.tlm(Function(V).assign(1.0)) == 0


@pytest.mark.skipcomplex
def test_real_solve(rg):
    mesh = UnitSquareMesh(8, 8)
    V = FunctionSpace(mesh, "CG", 1)
    R = FunctionSpace(mesh, "R", 0)

    u = TrialFunction(R)
    v = TestFunction(R)
    m = Function(V).assign(1.0)

    def J(m):
        a = u * v * dx
        L = m * v * dx
        solution = Function(R)
        solve(a == L, solution)
        return assemble(solution**2 * dx)

    _test_adjoint(J, m, rg)


@pytest.mark.skipcomplex
def test_multiple_meshes(rg):
    mesh1 = UnitSquareMesh(4, 4)
    mesh2 = RectangleMesh(nx=4, ny=4, Lx=3, Ly=1, originX=2, originY=0)

    V1 = FunctionSpace(mesh1, "CG", 1)
    V2 = FunctionSpace(mesh2, "CG", 1)
    V = V1*V2

    u = Function(V)
    u1, u2 = split(u)
    v1, v2 = TestFunctions(V)

    f = Function(V).assign(10.)
    f1, f2 = split(f)

    a = inner(grad(u1), grad(v1))*dx(mesh1) + inner(grad(u2), grad(v2))*dx(mesh2)
    L = inner(f1, v1)*dx(mesh1) + inner(f2, v2)*dx(mesh2)

    bc1 = DirichletBC(V.sub(0), 0, "on_boundary")
    bc2 = DirichletBC(V.sub(1), 0, "on_boundary")
    bcs = [bc1, bc2]

    solve(a - L == 0, u, bcs)

    J = assemble(u1**4*dx(mesh1) + u2**4*dx(mesh2))
    rf = ReducedFunctional(J, Control(f))
    df = rg.uniform(V)

    taylor = taylor_to_dict(rf, f, df)

    assert min(taylor['R0']['Rate']) > 0.95, taylor['R0']
    assert min(taylor['R1']['Rate']) > 1.95, taylor['R1']
    assert min(taylor['R2']['Rate']) > 2.95, taylor['R2']


@pytest.mark.skipcomplex
def test_submesh(rg):
    mesh = UnitSquareMesh(4, 4)
    x, y = SpatialCoordinate(mesh)

    DG = FunctionSpace(mesh, "DG", 0)
    ind = Function(DG).interpolate(conditional(y > 0.5, 1, 0))
    relabeled_mesh = RelabeledMesh(mesh, [ind], [10])
    submesh = Submesh(relabeled_mesh, 2, 10)
    dx_sub = Measure("dx", domain=submesh, intersect_measures=(Measure("dx", relabeled_mesh),))

    V1 = FunctionSpace(relabeled_mesh, "CG", 1)
    V2 = FunctionSpace(submesh, "CG", 1)
    V = V1*V2

    u = Function(V)
    u1, u2 = split(u)
    v1, v2 = TestFunctions(V)

    f = Function(V1).assign(10.)

    a = inner(grad(u1), grad(v1))*dx(relabeled_mesh)
    a += inner(u1 - u2, v2)*dx_sub
    L = inner(f, v1)*dx(relabeled_mesh)

    bcs = [DirichletBC(V.sub(0), 0, "on_boundary")]

    solve(a - L == 0, u, bcs)

    J = assemble(u2**4*dx_sub)
    rf = ReducedFunctional(J, Control(f))
    df = rg.uniform(V1)

    taylor = taylor_to_dict(rf, f, df)

    assert min(taylor['R0']['Rate']) > 0.95, taylor['R0']
    assert min(taylor['R1']['Rate']) > 1.95, taylor['R1']
    assert min(taylor['R2']['Rate']) > 2.95, taylor['R2']


def convergence_rates(E_values, eps_values):
    from numpy import log
    r = []
    for i in range(1, len(eps_values)):
        r.append(log(E_values[i]/E_values[i-1])/log(eps_values[i]/eps_values[i-1]))

    return r


def _test_adjoint_function_boundary(J, bc, f):
    tape = Tape()
    set_working_tape(tape)

    V = f.function_space()
    h = Function(V).assign(1.)
    g = Function(V)
    eps_ = [0.4/2.0**i for i in range(4)]
    residuals = []
    for eps in eps_:
        g.assign(f + eps*h)
        bc.set_value(g)
        Jp = J(bc)
        tape.clear_tape()
        bc.set_value(f)
        Jm = J(bc)
        Jm.block_variable.adj_value = 1.0
        tape.evaluate_adj()

        dJdbc = bc.block_variable.adj_value

        residual = abs(Jp - Jm - eps*dJdbc.inner(h))
        residuals.append(residual)

    r = convergence_rates(residuals, eps_)

    tol = 1E-1
    assert (r[-1] > 2-tol)


def _test_adjoint_constant_boundary(J, bc):
    tape = Tape()
    set_working_tape(tape)

    h = Constant(1)
    c = Constant(1)

    eps_ = [0.4/2.0**i for i in range(4)]
    residuals = []
    for eps in eps_:
        bc.set_value(Constant(c + eps*h))
        Jp = J(bc)
        tape.clear_tape()
        bc.set_value(c)
        Jm = J(bc)
        Jm.block_variable.adj_value = 1.0
        tape.evaluate_adj()

        dJdbc = bc.block_variable.adj_value[0]

        residual = abs(Jp - Jm - eps*dJdbc.sum())
        residuals.append(residual)

    r = convergence_rates(residuals, eps_)

    tol = 1E-1
    assert (r[-1] > 2-tol)


def _test_adjoint_constant(J, c):
    tape = Tape()
    set_working_tape(tape)

    h = Constant(1)

    eps_ = [0.01/2.0**i for i in range(4)]
    residuals = []
    for eps in eps_:

        Jp = J(c + eps*h)
        tape.clear_tape()
        Jm = J(c)
        Jm.block_variable.adj_value = 1.0
        tape.evaluate_adj()

        dJdc = c.block_variable.adj_value.dat.data_ro[0]

        residual = abs(Jp - Jm - eps*dJdc)
        residuals.append(residual)

    r = convergence_rates(residuals, eps_)

    tol = 1E-1
    assert (r[-1] > 2-tol)


def _test_adjoint(J, f, rg):
    tape = Tape()
    set_working_tape(tape)

    V = f.function_space()
    h = rg.uniform(V)

    eps_ = [0.01/2.0**i for i in range(5)]
    residuals = []
    for eps in eps_:

        Jp = J(f + eps*h)
        tape.clear_tape()
        Jm = J(f)
        Jm.block_variable.adj_value = 1.0
        tape.evaluate_adj()

        dJdf = f.block_variable.adj_value.dat

        residual = abs(Jp - Jm - eps*dJdf.inner(h.dat))
        residuals.append(residual)

    r = convergence_rates(residuals, eps_)

    tol = 1E-1
    assert (r[-1] > 2-tol)
