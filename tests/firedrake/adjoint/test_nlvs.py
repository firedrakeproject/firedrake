import gc

import pytest
from checkpoint_schedules import SingleMemoryStorageSchedule

from firedrake import *
from firedrake.adjoint import *


@pytest.fixture(autouse=True)
def autouse_set_test_tape(set_test_tape):
    pass


def forward(ic, dt, nt, bc_arg=None):
    """Burgers equation solver."""
    V = ic.function_space()

    if bc_arg:
        bc_val = bc_arg.copy(deepcopy=True)
        bcs = [DirichletBC(V, bc_val, 1),
               DirichletBC(V, 0, 2)]
    else:
        bcs = None

    nu = Function(dt.function_space()).assign(0.1)

    u0 = Function(V)
    u1 = Function(V)
    v = TestFunction(V)

    F = ((u1 - u0)*v
         + dt*u1*u1.dx(0)*v
         + dt*nu*u1.dx(0)*v.dx(0))*dx

    problem = NonlinearVariationalProblem(F, u1, bcs=bcs)
    solver = NonlinearVariationalSolver(problem)

    u1.assign(ic)

    for i in range(nt):
        u0.assign(u1)
        solver.solve()
        nu += dt
        # if bc_arg:
        #     bc_val.assign(bc_val + dt/nt)

    J = assemble(u1*u1*dx)
    return J


@pytest.mark.skipcomplex
@pytest.mark.parametrize("control_type", ["ic_control",
                                          "dt_control",
                                          "bc_control"])
@pytest.mark.parametrize("bc_type", ["neumann_bc",
                                     "dirichlet_bc"])
def test_nlvs_adjoint(control_type, bc_type):
    if control_type == 'bc_control' and bc_type == 'neumann_bc':
        pytest.skip("Cannot use Neumann BCs as control")

    nx = 100
    nt = 5

    mesh = UnitIntervalMesh(nx)
    x, = SpatialCoordinate(mesh)

    V = FunctionSpace(mesh, "CG", 1)
    R = FunctionSpace(mesh, "R", 0)

    dt = Function(R).assign(2/nx)
    ic = Function(V).interpolate(cos(2*pi*x))

    dt0 = dt.copy(deepcopy=True)
    ic0 = ic.copy(deepcopy=True)

    if bc_type == 'neumann_bc':
        bc_arg = None
        bc_arg0 = None
    elif bc_type == 'dirichlet_bc':
        bc_arg = Function(R).assign(1.)
        bc_arg0 = bc_arg.copy(deepcopy=True)
    else:
        raise ValueError(f"Unrecognised {bc_type=}")

    if control_type == 'ic_control':
        control = ic0
    elif control_type == 'dt_control':
        control = dt0
    elif control_type == 'bc_control':
        control = bc_arg0
    else:
        raise ValueError(f"Unrecognised {control_type=}")

    PETSc.Sys.Print("record tape")
    continue_annotation()
    with set_working_tape() as tape:
        J = forward(ic0, dt0, nt, bc_arg=bc_arg0)
        Jhat = ReducedFunctional(J, Control(control), tape=tape)
    pause_annotation()

    if control_type == 'ic_control':
        m = Function(V).assign(0.5*ic)
        h = Function(V).interpolate(-0.5*cos(4*pi*x))

        ic2 = m.copy(deepcopy=True)
        dt2 = dt
        bc_arg2 = bc_arg

    elif control_type == 'dt_control':
        m = Function(R).assign(0.05)
        h = Function(R).assign(0.01)

        ic2 = ic
        dt2 = m.copy(deepcopy=True)
        bc_arg2 = bc_arg

    elif control_type == 'bc_control':
        m = Function(R).assign(0.5)
        h = Function(R).assign(-0.1)

        ic2 = ic
        dt2 = dt
        bc_arg2 = m.copy(deepcopy=True)

    from mpi4py import MPI

    # recompute component
    PETSc.Sys.Print("recompute test")
    assert abs(Jhat(m) - forward(ic2, dt2, nt, bc_arg=bc_arg2)) < 1e-14

    # tlm
    PETSc.Sys.Print("tlm test")
    Jhat(m)
    assert taylor_test(Jhat, m, h, dJdm=Jhat.tlm(h)) > 1.95

    # adjoint
    PETSc.Sys.Print("adjoint test")
    Jhat(m)
    assert taylor_test(Jhat, m, h) > 1.95

    # hessian
    PETSc.Sys.Print("hessian test")
    Jhat(m)
    taylor = taylor_to_dict(Jhat, m, h)
    from pprint import pprint
    pprint(taylor)

    assert min(taylor['R0']['Rate']) > 0.95
    assert min(taylor['R1']['Rate']) > 1.95
    assert min(taylor['R2']['Rate']) > 2.95

    return

    for _ in range(3):
        stime = MPI.Wtime()
        Jhat(m)
        etime = MPI.Wtime()
        PETSc.Sys.Print(f"Recompute time: {etime - stime:.4f}")

    for _ in range(3):
        stime = MPI.Wtime()
        Jhat.derivative()
        etime = MPI.Wtime()
        PETSc.Sys.Print(f"Derivative time: {etime - stime:.4f}")

    for _ in range(3):
        stime = MPI.Wtime()
        Jhat.tlm(h)
        etime = MPI.Wtime()
        PETSc.Sys.Print(f"TLM time: {etime - stime:.4f}")

    for _ in range(3):
        stime = MPI.Wtime()
        Jhat.hessian(h, evaluate_tlm=False)
        etime = MPI.Wtime()
        PETSc.Sys.Print(f"Hessian time: {etime - stime:.4f}")


@pytest.mark.skipcomplex
def test_nlvs_adj_tlm_kwargs():
    """Check that adj_kwargs and tlm_kwargs given to the solver reach the
    cached adjoint and tangent linear solvers.
    """
    mesh = UnitSquareMesh(8, 8)
    x, y = SpatialCoordinate(mesh)
    V = FunctionSpace(mesh, "CG", 1)
    m = Function(V).interpolate(x)

    lu = {"ksp_type": "preonly", "pc_type": "lu"}
    # The adjoint and tangent linear solvers get Krylov methods that
    # differ from each other and from the forward solver, so we can
    # see which parameters each cached solver was built with.
    adj_params = {"ksp_type": "gmres", "pc_type": "lu"}
    tlm_params = {"ksp_type": "cg", "pc_type": "lu"}

    continue_annotation()
    with set_working_tape() as tape:
        u = Function(V)
        v = TestFunction(V)
        F = (inner(grad(u), grad(v)) + u*v + u**3*v - m*v)*dx
        solver = NonlinearVariationalSolver(
            NonlinearVariationalProblem(F, u),
            solver_parameters=lu,
            adj_kwargs={"solver_parameters": adj_params},
            tlm_kwargs={"solver_parameters": tlm_params})
        solver.solve()
        J = assemble(u*u*dx)
        Jhat = ReducedFunctional(J, Control(m), tape=tape)
    pause_annotation()

    h = Function(V).interpolate(y)
    Jhat(m)
    Jhat.derivative()
    Jhat.tlm(h)

    adj_solver = solver._ad_adjoint_cache.solver
    tlm_solver = solver._ad_tangent_cache.solver
    assert adj_solver.snes.ksp.getType() == "gmres"
    assert tlm_solver.snes.ksp.getType() == "cg"

    assert taylor_test(Jhat, m, h) > 1.95


def _checkpointed_adjoint_growth(nt):
    """Return how many Functions in V a checkpointed gradient leaves alive.

    The helper counts the live Functions in V before it tapes ``nt`` NLVS
    steps of the viscous Burgers equation on a new tape with checkpointing.
    It then computes the gradient twice and counts again. The return value
    is the second count minus the first count. The first count comes before
    the taping, so that data that the blocks allocate at taping time is
    also counted.
    """

    def count_functions(V):
        # Count the live Functions whose function space is V.
        # One gc pass can leave garbage behind, so collect until
        # nothing more is freed.
        while gc.collect() > 0:
            pass
        return len([obj for obj in gc.get_objects()
                    if isinstance(obj, Function) and obj.function_space() == V])

    with set_working_tape() as tape:
        # This schedule keeps all forward data in memory, so the adjoint
        # can be evaluated more than once.
        tape.enable_checkpointing(SingleMemoryStorageSchedule())

        mesh = UnitIntervalMesh(20)
        x, = SpatialCoordinate(mesh)
        V = FunctionSpace(mesh, "CG", 1)
        ic = Function(V).interpolate(cos(2*pi*x))

        # Implicit Euler step of the viscous Burgers equation.
        dt = Constant(0.05)
        nu = Constant(0.1)
        u0 = Function(V)
        u1 = Function(V)
        v = TestFunction(V)
        F = ((u1 - u0)*v
             + dt*u1*u1.dx(0)*v
             + dt*nu*u1.dx(0)*v.dx(0))*dx
        solver = NonlinearVariationalSolver(NonlinearVariationalProblem(F, u1))
        m = ic.copy(deepcopy=True)
        n_before = count_functions(V)

        u1.assign(ic)
        for _ in tape.timestepper(iter(range(nt))):
            u0.assign(u1)
            solver.solve()

        J = assemble(u1*u1*dx)
        Jhat = ReducedFunctional(J, Control(ic))

        # The checkpoint manager needs a functional evaluation before each
        # gradient.
        for _ in range(2):
            Jhat(m)
            Jhat.derivative()
        n_adjoint = count_functions(V)

    return n_adjoint - n_before


@pytest.mark.skipcomplex
def test_nlvs_checkpointed_adjoint_memory():
    """Check that a checkpointed gradient through NLVS keeps no per-step data.

    The number of Functions that the gradient leaves alive does not depend
    on the number of taped steps.
    """
    delta_short = _checkpointed_adjoint_growth(2)
    delta_long = _checkpointed_adjoint_growth(8)
    assert delta_long == delta_short


@pytest.mark.skipcomplex
@pytest.mark.parametrize("quantity", ["value", "gradient", "tlm", "hessian"])
def test_constant_jacobian_new_control_matches_new_tape(quantity):
    """Check a taped solve with constant_jacobian=True after the control changes.

    The control is in the bilinear form, so the matrix changes with the
    control. The replay and its derivatives at a new control must agree
    with those of a new tape at that control.
    """
    mesh = UnitIntervalMesh(10)
    x, = SpatialCoordinate(mesh)
    V = FunctionSpace(mesh, "CG", 1)
    k0 = Function(V).interpolate(1 + x)
    k1 = Function(V).interpolate(3 - 2*x)
    dk = Function(V).interpolate(x*x)

    def taped_functional(k):
        u_old = Function(V)
        u_new = Function(V)
        u = TrialFunction(V)
        v = TestFunction(V)
        a = (u*v + k*inner(grad(u), grad(v)))*dx
        L = u_old*v*dx
        bc = DirichletBC(V, 0, "on_boundary")
        problem = LinearVariationalProblem(a, L, u_new, bcs=bc, constant_jacobian=True)
        solver = LinearVariationalSolver(problem)
        with set_working_tape() as tape:
            u_old.interpolate(sin(pi*x))
            for _ in range(2):
                solver.solve()
                u_old.assign(u_new)
            return ReducedFunctional(assemble(k*u_old**2*dx), Control(k), tape=tape)

    def evaluate(Jhat, k):
        value = Jhat(k)
        gradient = Jhat.derivative()
        hessian = Jhat.hessian(dk)
        return {
            "value": value,
            "gradient": assemble(action(gradient, dk)),
            "tlm": Jhat.tlm(dk),
            "hessian": assemble(action(hessian, dk)),
        }

    Jhat = taped_functional(k0)
    # Assemble the cached matrices at k0.
    evaluate(Jhat, k0)
    result = evaluate(Jhat, k1)[quantity]
    expected = evaluate(taped_functional(k1.copy(deepcopy=True)), k1)[quantity]
    assert result == pytest.approx(expected, rel=1e-10)


@pytest.mark.skipcomplex
def test_constant_jacobian_solver_reused_on_new_tape():
    """Check the gradient of a second tape that reuses a solver with constant_jacobian=True.

    The control changes the matrix between the two tapes. The gradient of
    the second tape must agree with that of a tape with a new solver.
    """
    mesh = UnitIntervalMesh(10)
    x, = SpatialCoordinate(mesh)
    V = FunctionSpace(mesh, "CG", 1)
    dk = Function(V).interpolate(x*x)

    def make_solver(k, u_old, u_new):
        u = TrialFunction(V)
        v = TestFunction(V)
        a = (u*v + k*inner(grad(u), grad(v)))*dx
        L = u_old*v*dx
        bc = DirichletBC(V, 0, "on_boundary")
        problem = LinearVariationalProblem(a, L, u_new, bcs=bc, constant_jacobian=True)
        return LinearVariationalSolver(problem)

    def directional_derivative(solver, k, u_old, u_new):
        with set_working_tape() as tape:
            u_old.interpolate(sin(pi*x))
            for _ in range(2):
                solver.solve()
                u_old.assign(u_new)
            Jhat = ReducedFunctional(assemble(k*u_old**2*dx), Control(k), tape=tape)
        return assemble(action(Jhat.derivative(), dk))

    k = Function(V).interpolate(1 + x)
    u_old = Function(V)
    u_new = Function(V)
    solver = make_solver(k, u_old, u_new)
    # Assemble the cached matrices with the first k.
    directional_derivative(solver, k, u_old, u_new)
    k.interpolate(3 - 2*x)
    solver.invalidate_jacobian()
    result = directional_derivative(solver, k, u_old, u_new)

    k2 = Function(V).interpolate(3 - 2*x)
    u_old2 = Function(V)
    u_new2 = Function(V)
    expected = directional_derivative(make_solver(k2, u_old2, u_new2), k2, u_old2, u_new2)
    assert result == pytest.approx(expected, rel=1e-10)


@pytest.mark.skipcomplex
def test_restricted_problem_annotated_solve():
    """Check that an annotated solve with restrict=True gives the solution of the unrestricted problem."""
    mesh = UnitSquareMesh(4, 4)
    x, y = SpatialCoordinate(mesh)
    V = FunctionSpace(mesh, "CG", 1)
    f = Function(V).interpolate(1 + x*y)
    bc = DirichletBC(V, 0, "on_boundary")
    v = TestFunction(V)

    def solution(restrict):
        u = Function(V)
        F = (inner(grad(u), grad(v)) + u**3*v - f*v)*dx
        problem = NonlinearVariationalProblem(F, u, bcs=bc, restrict=restrict)
        NonlinearVariationalSolver(problem).solve()
        return u

    u_restricted = solution(True)
    with stop_annotating():
        u = solution(False)
    assert errornorm(u, u_restricted) < 1e-10


if __name__ == "__main__":
    control_type = "ic_control"
    bc_type = "neumann_bc"
    PETSc.Sys.Print(f"{control_type=} | {bc_type=}")
    test_nlvs_adjoint(control_type, bc_type)
