from firedrake import *
import pytest


@pytest.mark.skipcomplex
def test_bratu():
    mesh = UnitIntervalMesh(10)
    V = FunctionSpace(mesh, "CG", 3)
    x = SpatialCoordinate(mesh)[0]

    u = Function(V)
    guess = Function(V).interpolate(6*x*(1-x))
    v = TestFunction(V)

    lmbda = Constant(2)

    F = - inner(grad(u), grad(v))*dx + lmbda*inner(exp(u), v)*dx
    bcs = DirichletBC(V, 0, "on_boundary")
    problem = NonlinearVariationalProblem(F, u, bcs)

    sp = {"snes_type": "python",
          "snes_python_type": "firedrake.DeflatedSNES",
          "deflated_snes_type": "newtonls",
          "deflated_snes_monitor": None,
          "deflated_snes_linesearch_type": "basic",
          "deflated_ksp_type": "preonly",
          "deflated_pc_type": "lu"}

    deflation = Deflation(op=lambda x, y: inner(x-y, x-y)*dx)
    appctx = {"deflation": deflation}

    # Find the first solution
    solver = NonlinearVariationalSolver(problem, solver_parameters=sp, appctx=appctx)
    u.assign(guess)
    solver.solve()

    # The first solution has now been deflated.
    # Find the second solution
    u.assign(guess)
    solver.solve()

    (first, second) = deflation.roots
    assert norm(first - second) > 1


@pytest.mark.skipcomplex
def test_deflated_snes_iteration_number():
    mesh = UnitIntervalMesh(10)
    V = FunctionSpace(mesh, "CG", 3)
    x = SpatialCoordinate(mesh)[0]

    u = Function(V)
    guess = Function(V).interpolate(6*x*(1-x))
    v = TestFunction(V)

    lmbda = Constant(2)

    F = - inner(grad(u), grad(v))*dx + lmbda*inner(exp(u), v)*dx
    bcs = DirichletBC(V, 0, "on_boundary")
    problem = NonlinearVariationalProblem(F, u, bcs)

    newton_sp = {"snes_type": "newtonls",
                 "snes_linesearch_type": "basic",
                 "ksp_type": "preonly",
                 "pc_type": "lu"}
    deflated_sp = {"snes_type": "python",
                   "snes_python_type": "firedrake.DeflatedSNES",
                   **{f"deflated_{key}": value for key, value in newton_sp.items()}}

    # Deflation scales each Newton update by a factor that depends on the
    # deflated solutions. When no solution is deflated, this factor is one,
    # so DeflatedSNES takes the same steps as Newton's method.
    deflation = Deflation()
    appctx = {"deflation": deflation}
    deflated_solver = NonlinearVariationalSolver(problem, solver_parameters=deflated_sp, appctx=appctx)
    u.assign(guess)
    deflated_solver.solve()

    newton_solver = NonlinearVariationalSolver(problem, solver_parameters=newton_sp)
    u.assign(guess)
    newton_solver.solve()

    assert deflated_solver.snes.getIterationNumber() == newton_solver.snes.getIterationNumber()
