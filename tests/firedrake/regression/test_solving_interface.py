import pytest
import numpy as np
from firedrake import *
from firedrake.petsc import PETSc
from firedrake.utils import complex_mode
from numpy.linalg import norm as np_norm
import gc


def count_refs(cls):
    """ Counts references of type `cls`
    """
    gc.collect()
    # A list comprehension here can trigger:
    #  > ReferenceError: weakly-referenced object no longer exists
    # So we count references the "slow" way and ignore `ReferenceError`s
    count = 0
    object_list = gc.get_objects()
    for obj in object_list:
        try:
            if isinstance(obj, cls):
                count += 1
        except ReferenceError:
            pass
    return count


@pytest.fixture
def a_L_out():
    mesh = UnitCubeMesh(1, 1, 1)
    fs = FunctionSpace(mesh, 'CG', 1)

    f = Function(fs)
    out = Function(fs)

    u = TrialFunction(fs)
    v = TestFunction(fs)
    return inner(u, v) * dx, inner(f, v) * dx, out


def test_linear_solver_api(a_L_out):
    a, L, out = a_L_out
    p = LinearVariationalProblem(a, L, out)
    solver = LinearVariationalSolver(p, solver_parameters={'ksp_type': 'cg'})

    assert solver.parameters['snes_type'] == 'ksponly'
    assert solver.parameters['ksp_rtol'] == 1e-7
    assert solver.snes.getType() == solver.snes.Type.KSPONLY
    assert solver.snes.getKSP().getType() == solver.snes.getKSP().Type.CG
    rtol, _, _, _ = solver.snes.getKSP().getTolerances()
    assert rtol == solver.parameters['ksp_rtol']


def test_petsc_options_cleared(a_L_out):
    a, L, out = a_L_out
    opts = PETSc.Options()
    original = {}
    original.update(opts.getAll())

    solve(a == L, out, solver_parameters={'foo': 'bar'})

    assert original == opts.getAll()


def test_linear_solver_gced(a_L_out):
    a, L, out = a_L_out

    before = count_refs(LinearVariationalSolver)
    solve(a == L, out)
    out.dat.data_ro  # force evaluation
    after = count_refs(LinearVariationalSolver)

    assert before == after


def test_assembled_solver_gced(a_L_out):
    a, L, out = a_L_out

    A = assemble(a)
    b = assemble(L)

    before = count_refs(LinearSolver)
    solve(A, out, b)
    out.dat.data_ro
    after = count_refs(LinearSolver)

    assert before == after


def test_linear_solve_zero_rhs(a_L_out):
    a, L, out = a_L_out

    out.assign(1)
    solve(a == 0, out)
    assert np_norm(out.dat.data_ro) < 1E-13


def test_nonlinear_solver_gced(a_L_out):
    a, L, out = a_L_out

    before = count_refs(NonlinearVariationalSolver)
    F = action(a, out) - L
    solve(F == 0, out)
    out.dat.data_ro  # force evaluation
    after = count_refs(NonlinearVariationalSolver)

    assert before == after


def test_nonlinear_solver_api(a_L_out):
    a, L, out = a_L_out
    J = a
    F = action(a, out) - L
    p = NonlinearVariationalProblem(F, out, J=J)
    solver = NonlinearVariationalSolver(p, solver_parameters={'snes_type': 'ksponly'})

    assert solver.snes.getType() == solver.snes.Type.KSPONLY
    rtol, _, _, _ = solver.snes.getTolerances()
    assert rtol == 1e-8


def test_nonlinear_solver_flattens_params(a_L_out):
    a, L, out = a_L_out
    J = a
    F = action(a, out) - L
    p = NonlinearVariationalProblem(F, out, J=J)

    solver1 = NonlinearVariationalSolver(
        p, solver_parameters={'snes_type': 'ksponly', 'ksp_rtol': 1e-10}
    )
    solver2 = NonlinearVariationalSolver(
        p, solver_parameters={'snes_type': 'ksponly', 'ksp': {'rtol': 1e-10}}
    )

    assert solver1.parameters["ksp_rtol"] == 1e-10
    assert solver2.parameters["ksp_rtol"] == 1e-10


def test_linear_solves_equivalent():
    """solve(a == L, out) should return the same as solving with the assembled objects.

    This relies on two different code paths agreeing on the same set of solver parameters."""
    mesh = UnitSquareMesh(50, 50)

    V = FunctionSpace(mesh, "CG", 1)

    f = Function(V)
    f.assign(1)
    f.dat.data_wo[:] = 1.
    t = TestFunction(V)
    q = TrialFunction(V)

    a = inner(q, t) * dx
    L = inner(f, t) * dx

    # Solve the system using forms
    sol = Function(V)
    solve(a == L, sol)

    # And again
    sol2 = Function(V)
    solve(a == L, sol2)
    assert np_norm(sol.dat.data_ro - sol2.dat.data_ro) == 0

    # Solve the system using preassembled objects
    sol3 = Function(V)
    solve(assemble(a), sol3, assemble(L))
    assert np_norm(sol.dat.data_ro - sol3.dat.data_ro) < 5e-14


def test_linear_solver_flattens_params(a_L_out):
    a, _, _ = a_L_out
    A = assemble(a)
    solver1 = LinearSolver(A, solver_parameters={"ksp_rtol": 1e-10})
    solver2 = LinearSolver(A, solver_parameters={"ksp": {"rtol": 1e-10}})

    assert solver1.parameters["ksp_rtol"] == 1e-10
    assert solver2.parameters["ksp_rtol"] == 1e-10


def test_constant_jacobian_lvs():
    mesh = UnitSquareMesh(2, 2)
    V = FunctionSpace(mesh, "CG", 1)

    u = TrialFunction(V)
    v = TestFunction(V)

    q = Function(V)
    q.assign(1)
    a = q * inner(u, v) * dx

    f = Function(V)
    f.assign(1)
    L = inner(f, v) * dx

    out = Function(V)

    # Non-constant jacobian set
    lvp = LinearVariationalProblem(a, L, out, constant_jacobian=False)
    lvs = LinearVariationalSolver(lvp)

    lvs.solve()

    assert norm(assemble(out - f)) < 1e-7

    q.assign(5)

    lvs.solve()

    assert norm(assemble(out*5 - f)) < 2e-7

    q.assign(1)

    # This one should fail (because Jac is wrong)
    lvp = LinearVariationalProblem(a, L, out, constant_jacobian=True)
    lvs = LinearVariationalSolver(lvp)

    lvs.solve()

    assert norm(assemble(out - f)) < 1e-7

    q.assign(5)

    lvs.solve()

    assert not (norm(assemble(out*5 - f)) < 2e-7)


@pytest.fixture
def mesh(request):
    return UnitIntervalMesh(10)


def test_solve_cofunction_rhs(mesh):
    V = FunctionSpace(mesh, "CG", 1)
    x, = SpatialCoordinate(mesh)

    u = TrialFunction(V)
    v = TestFunction(V)
    a = inner(grad(u), grad(v)) * dx
    L = Cofunction(V.dual())
    bcs = [DirichletBC(V, x, "on_boundary")]
    # Set the wrong BCs on the RHS
    for bc in bcs:
        bc.set(L, 888)
    Lold = L.copy()

    w = Function(V)
    solve(a == L, w, bcs=bcs)
    assert errornorm(x, w) < 1E-10
    assert np.allclose(L.dat.data, Lold.dat.data)


def test_solve_empty_form_rhs(mesh):
    V = FunctionSpace(mesh, "CG", 1)

    u = TrialFunction(V)
    v = TestFunction(V)
    a = inner(grad(u), grad(v)) * dx
    L = rhs(a)
    assert L.empty()
    x, = SpatialCoordinate(mesh)
    bcs = DirichletBC(V, x, "on_boundary")

    w = Function(V)
    solve(a == L, w, bcs)
    assert errornorm(x, w) < 1E-10


@pytest.mark.parametrize("mat_type", ["aij", "matfree"])
def test_solve_assembled_lhs(mesh, mat_type):
    V = FunctionSpace(mesh, "CG", 1)
    x, = SpatialCoordinate(mesh)

    u = TrialFunction(V)
    v = TestFunction(V)
    a = inner(grad(u), grad(v)) * dx
    bcs = [DirichletBC(V, x, "on_boundary")]

    # Assemble the matrix with bcs
    A = assemble(a, bcs=bcs, mat_type=mat_type)
    w = Function(V)

    # Test four different RHS types
    form = inner(Constant(0), v) * dx
    cofun = Cofunction(V.dual())
    empty = Form([])
    zbf = ZeroBaseForm([v])

    for L in (form, cofun, empty, zbf):
        w.zero()
        solve(A == L, w)
        assert errornorm(x, w) < 1E-10

    # Test that we raise an error when passing bcs twice
    with pytest.raises(RuntimeError):
        solve(A == form, w, bcs=bcs)


@pytest.mark.parametrize("sub_mat_type", ["baij", "aij"])
def test_solve_sub_mat_type(mesh, sub_mat_type):
    V = VectorFunctionSpace(mesh, "DG", 0, dim=2)
    Q = FunctionSpace(mesh, "DG", 0)
    Z = V * Q

    z = Function(Z)
    a = inner(TrialFunction(Z), TestFunction(Z))*dx
    L = inner(as_vector(np.ones(z.ufl_shape)), TestFunction(Z))*dx

    params = {"mat_type": "nest", "sub_mat_type": sub_mat_type}
    problem = LinearVariationalProblem(a, L, z)
    solver = LinearVariationalSolver(problem, solver_parameters=params)
    solver.solve()

    A, P = solver.snes.ksp.pc.getOperators()
    assert P.getType() == "nest"
    for (i, j) in np.ndindex((len(Z), len(Z))):
        P.getNestSubMatrix(i, j).getType() == sub_mat_type


@pytest.mark.skipif(complex_mode, reason="Differentiation of energy not defined in Complex.")
@pytest.mark.parametrize("mixed", (False, True), ids=("primal", "mixed"))
def test_solve_pre_apply_bcs(mesh, mixed):
    """Solve a 1D hyperelasticity problem with linear exact solution.
       The default DirichletBC treatment would raise NaNs if the problem is
       linearised around an initial guess that satisfies the bcs and is zero on the interior.
       Here we test that we can linearise around an initial guess that
       does not satisfy the DirichletBCs by passing pre_apply_bcs=True."""

    V = VectorFunctionSpace(mesh, "CG", 1)
    if mixed:
        Q = FunctionSpace(mesh, "DG", 0)
        Z = V * Q
        V = Z.sub(0)
        z = Function(Z)
        u, p = split(z)
    else:
        u = Function(V)
        z = u
        p = None

    # Boundary conditions
    eps = Constant(0.1)
    x = SpatialCoordinate(mesh)
    g = -eps * x
    bcs = [DirichletBC(V, g, "on_boundary")]

    # Hyperelastic energy functional
    lam = Constant(1E3)
    dim = mesh.geometric_dimension
    F = grad(u) + Identity(dim)
    J = det(F)
    logJ = 0.5*ln(J**2)
    if p is None:
        p = lam*logJ

    W = (1/2)*(inner(F, F) - dim - 2*logJ) * dx + (inner(p, logJ - (1/(2*lam))*p)) * dx
    uh = z.subfunctions[0]

    # Raises NaNs if pre_apply_bcs=True
    F = derivative(W, z)
    z.zero()
    solve(F == 0, z, bcs, pre_apply_bcs=False)
    assert errornorm(g, uh) < 1E-10

    # Test that pre_apply_bcs=False works with a linear problem
    a = derivative(F, z)
    L = Form([])
    z.zero()
    solve(a == L, z, bcs, pre_apply_bcs=False)
    assert errornorm(g, uh) < 1E-10


class AppctxRecorderPC(PCBase):
    """Identity preconditioner that records the appctx it was given.

    The recorded values let a test check which appctx reached the
    preconditioner, without depending on the preconditioner doing any real
    work. The application is the identity, so the outer Krylov method still
    converges to the correct answer.
    """

    # Class attribute, so that the test can read what the instance built by
    # PETSc saw. Every test that reads it must clear it first.
    seen = []

    def initialize(self, pc):
        AppctxRecorderPC.seen.append(self.get_appctx(pc))

    def update(self, pc):
        pass

    def apply(self, pc, X, Y):
        X.copy(Y)

    def applyTranspose(self, pc, X, Y):
        X.copy(Y)


@pytest.fixture
def mass_system():
    """An assembled mass matrix, a right hand side and an output Function.

    The exact solution of the system is the constant 1, which makes the
    correctness check in the tests below independent of the mesh.
    """
    mesh = UnitSquareMesh(4, 4)
    V = FunctionSpace(mesh, "CG", 1)
    u = TrialFunction(V)
    v = TestFunction(V)
    A = assemble(inner(u, v) * dx)
    b = assemble(conj(v) * dx)
    return A, Function(V), b


# Solver parameters that drive the solve through AppctxRecorderPC. The
# preconditioner is the identity, so cg still converges on the mass matrix.
_recorder_parameters = {
    "ksp_type": "cg",
    "pc_type": "python",
    "pc_python_type": __name__ + ".AppctxRecorderPC",
}


def test_la_solve_appctx_kwarg(mass_system):
    """``solve(A, x, b, appctx=...)`` reaches a Python-type preconditioner."""
    A, x, b = mass_system
    AppctxRecorderPC.seen.clear()

    solve(A, x, b, appctx={"value": 42}, solver_parameters=_recorder_parameters)

    assert AppctxRecorderPC.seen[0]["value"] == 42
    assert np.allclose(x.dat.data_ro, 1.0)


def test_la_solve_appctx_in_solver_parameters(mass_system):
    """An ``"appctx"`` entry of ``solver_parameters`` still works, with a warning."""
    A, x, b = mass_system
    AppctxRecorderPC.seen.clear()
    parameters = {**_recorder_parameters, "appctx": {"value": 42}}

    with pytest.warns(FutureWarning, match="appctx inside solver_parameters"):
        solve(A, x, b, solver_parameters=parameters)

    assert AppctxRecorderPC.seen[0]["value"] == 42
    assert np.allclose(x.dat.data_ro, 1.0)
    # The appctx is removed from a copy, so the caller's own dict still has the
    # entry. Only the "value" key is checked: the solver adds its own keys
    # ("state", "form_compiler_parameters") to whatever appctx it is given.
    assert parameters["appctx"]["value"] == 42


def test_la_solve_appctx_given_twice(mass_system):
    """Giving the appctx both ways is a mistake, so it raises."""
    A, x, b = mass_system

    with pytest.raises(ValueError, match="both as a keyword argument"):
        solve(A, x, b, appctx={"value": 42},
              solver_parameters={**_recorder_parameters, "appctx": {"value": 7}})


def test_la_solve_rejects_unknown_kwarg(mass_system):
    """Kwarg validation still rejects a name that is not on the list."""
    A, x, b = mass_system
    with pytest.raises(RuntimeError, match="Illegal keyword argument"):
        solve(A, x, b, not_a_kwarg=1)


def _jacobian_solver(V, u, solver_parameters=None):
    v = TestFunction(V)
    coefficient_space = FunctionSpace(V.mesh(), "DG", 0)
    coefficient = Function(coefficient_space).assign(1)
    F = coefficient * inner(grad(u), grad(v))*dx - inner(Constant(1), v)*dx
    bc = DirichletBC(V, 0, "on_boundary")
    problem = NonlinearVariationalProblem(F, u, bcs=bc)
    return NonlinearVariationalSolver(
        problem, solver_parameters=solver_parameters
    )


def _jacobian_solver_parameters(solver_type):
    if solver_type == "lu":
        return {"ksp_type": "preonly", "pc_type": "lu"}
    elif solver_type == "mg":
        return {
            "ksp_type": "cg",
            "pc_type": "mg",
            "ksp_rtol": 1.0e-10,
            "mg_levels_ksp_type": "chebyshev",
            "mg_levels_pc_type": "jacobi",
        }
    raise ValueError(f"unknown solver type: {solver_type}")


def test_solve_jacobian_uses_own_operator():
    # Each solver uses its own KSP, not the KSP that is attached to the DM.
    mesh = UnitSquareMesh(4, 4)
    V = FunctionSpace(mesh, "CG", 1)

    first = _jacobian_solver(V, Function(V))
    first.solve()

    L = inner(Constant(1), TestFunction(V))*dx
    b = assemble(L)
    expected = Function(V)
    first._ctx.solve_jacobian(b, expected)

    # Solve a different problem on the same space.
    u2 = Function(V)
    v2 = TestFunction(V)
    F2 = Constant(7)*inner(grad(u2), grad(v2))*dx - inner(Constant(1), v2)*dx
    bc = DirichletBC(V, 0, "on_boundary")
    second_problem = NonlinearVariationalProblem(F2, u2, bcs=bc)
    second = NonlinearVariationalSolver(
        second_problem, solver_parameters={"ksp_type": "preonly", "pc_type": "lu"})
    second.solve()

    actual = Function(V)
    first._ctx.solve_jacobian(b, actual)
    assert np.allclose(actual.dat.data_ro, expected.dat.data_ro)

    other = Function(V)
    second._ctx.solve_jacobian(b, other)
    assert not np.allclose(other.dat.data_ro, expected.dat.data_ro)


@pytest.mark.parametrize("solver_type", ("lu", "mg"))
@pytest.mark.parametrize("use_adjoint", (False, True))
def test_solve_jacobian_matches_variational_solve(solver_type, use_adjoint):
    solver_parameters = _jacobian_solver_parameters(solver_type)
    mesh = UnitSquareMesh(4, 4)
    V = FunctionSpace(mesh, "CG", 1)
    u = Function(V)
    solver = _jacobian_solver(V, u, solver_parameters)
    solver.solve()

    bc = DirichletBC(V, 0, "on_boundary")
    L = inner(Constant(1), TestFunction(V))*dx
    b = assemble(L, bcs=bc)
    J = solver._problem.J
    if use_adjoint:
        J = adjoint(J)

    actual = Function(V)
    solver._ctx.solve_jacobian(b, actual, adjoint=use_adjoint)
    expected = Function(V)
    solve(J == L, expected, bcs=bc, solver_parameters=solver_parameters)
    assert np.allclose(actual.dat.data_ro, expected.dat.data_ro)


@pytest.mark.parametrize("solver_type", ("lu", "mg"))
def test_solve_jacobian_without_prior_solve(solver_type):
    solver_parameters = _jacobian_solver_parameters(solver_type)
    mesh = UnitSquareMesh(4, 4)
    V = FunctionSpace(mesh, "CG", 1)
    u = Function(V)
    solver = _jacobian_solver(V, u, solver_parameters)

    bc = DirichletBC(V, 0, "on_boundary")
    L = inner(Constant(1), TestFunction(V))*dx
    b = assemble(L, bcs=bc)

    actual = Function(V)
    solver._ctx.solve_jacobian(b, actual)
    expected = Function(V)
    solve(solver._problem.J == L, expected, bcs=bc, solver_parameters=solver_parameters)
    assert np.allclose(actual.dat.data_ro, expected.dat.data_ro)


@pytest.mark.parallel([1, 2])
def test_solve_jacobian_uses_fieldsplit_options():
    # The Jacobian is block triangular, so one multiplicative sweep is exact if
    # the KSP of each field is exact. The default PC of each field is not.
    mesh = UnitSquareMesh(4, 4)
    V = FunctionSpace(mesh, "CG", 1)
    Z = V * V
    z = Function(Z)
    u, p = split(z)
    v, q = TestFunctions(Z)
    F = inner(u, v)*dx + inner(u + p, q)*dx
    L = inner(Constant(1), v)*dx + inner(Constant(3), q)*dx

    problem = NonlinearVariationalProblem(F, z)
    solver = NonlinearVariationalSolver(problem, solver_parameters={
        "mat_type": "matfree",
        "ksp_type": "preonly",
        "pc_type": "fieldsplit",
        "pc_fieldsplit_type": "multiplicative",
        "fieldsplit": {
            "ksp_type": "preonly",
            "pc_type": "python",
            "pc_python_type": "firedrake.AssembledPC",
            "assembled_pc_type": "lu",
        },
    })
    b = assemble(L)
    actual = Function(Z)
    solver._ctx.solve_jacobian(b, actual)
    for sub, expected in zip(actual.subfunctions, (1, 2)):
        assert np.allclose(sub.dat.data_ro, expected)
