import gc
import numpy as np
import pytest
from firedrake import *
from firedrake import dmhooks
from firedrake.mg.utils import get_level
from firedrake.petsc import PETSc
from ufl.domain import extract_unique_domain


def test_marking_callback_configures_context():
    def mark_cells(ctx, current_solution):
        mesh = current_solution.function_space().mesh()
        M = FunctionSpace(mesh, "DG", 0)
        markers = Function(M)
        return markers.assign(1)

    mesh = UnitSquareMesh(1, 1)
    V = FunctionSpace(mesh, "CG", 1)
    u = Function(V)
    v = TestFunction(V)
    F = inner(u - 1.0, v) * dx
    problem = NonlinearVariationalProblem(F, u)
    solver = NonlinearVariationalSolver(problem, marking_callback=mark_cells)

    assert solver._ctx._marking_callback is mark_cells
    assert solver._ctx.snes == solver.snes
    with pytest.raises(RuntimeError):
        solver._ctx.set_snes(solver.snes)

    ctx = solver._ctx.reconstruct()
    ctx.set_snes(solver._ctx.snes)
    assert ctx.snes == solver.snes


def poisson_problem(n):
    mesh = UnitSquareMesh(n, n)
    V = FunctionSpace(mesh, "CG", 1)
    u = Function(V)
    v = TestFunction(V)
    F = inner(grad(u), grad(v))*dx - inner(1, v)*dx
    bcs = DirichletBC(V, 0, "on_boundary")
    return NonlinearVariationalProblem(F, u, bcs=bcs)


def goal_parameters(refinements):
    return {
        "ksp_type": "preonly",
        "pc_type": "lu",
        "goal_cell_ksp_type": "preonly",
        "goal_cell_pc_type": "jacobi",
        "goal_facet_ksp_type": "preonly",
        "goal_facet_pc_type": "jacobi",
        "snes_grid_sequence": refinements,
    }


@pytest.mark.parallel([1, 2])
@pytest.mark.parametrize("use_solver", [False, True], ids=["solve", "nlvs"])
def test_goal_oriented_marker_refines_mesh(use_solver):
    problem = poisson_problem(2)
    u = problem.u
    mesh = u.function_space().mesh()
    marker = GoalOrientedMarker(conj(u)*dx)
    parameters = goal_parameters(3)
    if use_solver:
        solver = NonlinearVariationalSolver(
            problem, solver_parameters=parameters, marking_callback=marker,
        )
        result = solver.solve()
        assert solver._ctx.snes == solver.snes
    else:
        result = solve(problem.F == 0, u, bcs=problem.bcs,
                       solver_parameters=parameters, marking_callback=marker)

    hierarchy, level = get_level(result.function_space().mesh())
    assert level == 3
    assert hierarchy[0] is mesh
    # The marker runs on every mesh except the finest.
    num_dofs = [FunctionSpace(m, "CG", 1).dim() for m in hierarchy[:-1]]
    assert [e.num_dofs for e in marker.estimates] == num_dofs
    assert marker.goal_functional.ufl_domain() is hierarchy[2]


@pytest.mark.parallel([1, 2])
def test_goal_oriented_marker_solver_reuse():
    problem = poisson_problem(2)
    u = problem.u
    marker = GoalOrientedMarker(conj(u)*dx)
    solver = NonlinearVariationalSolver(
        problem, solver_parameters=goal_parameters(1), marking_callback=marker,
    )
    dim0 = u.function_space().dim()

    u1 = solver.solve()
    _, level = get_level(u1.function_space().mesh())
    assert level == 1
    dim1 = u1.function_space().dim()
    assert dim1 > dim0

    u2 = solver.solve()
    hierarchy, level = get_level(u2.function_space().mesh())
    assert level == 2
    assert hierarchy[1] is u1.function_space().mesh()
    assert u2.function_space().dim() > dim1
    # The second solve starts from the mesh of the first solve.
    assert [e.num_dofs for e in marker.estimates] == [dim0, dim1]


@pytest.mark.parallel([1, 2])
def test_goal_oriented_marker_stops_at_tolerance():
    problem = poisson_problem(4)
    marker = GoalOrientedMarker(conj(problem.u)*dx)
    markers = []

    def mark_cells(ctx, current_solution):
        markers.append(marker(ctx, current_solution))
        return markers[-1]

    atol = 2.0e-3
    refinements = 8
    parameters = goal_parameters(refinements)
    parameters["goal_atol"] = atol
    solver = NonlinearVariationalSolver(
        problem, solver_parameters=parameters, marking_callback=mark_cells,
    )
    result = solver.solve()

    _, level = get_level(result.function_space().mesh())
    assert 0 < level < refinements
    assert len(markers) == level + 1
    assert markers[-1] is None
    assert len(marker.estimates) == level + 1
    assert abs(marker.estimates[-1].error_estimate) < atol


@pytest.mark.parallel([1, 2])
@pytest.mark.parametrize("subsolve", ["enriched", "cell", "facet"])
def test_goal_oriented_marker_solver_options(subsolve):
    problem = poisson_problem(4)
    parameters = goal_parameters(1)
    parameters.update({
        f"goal_{subsolve}_ksp_type": "gmres",
        f"goal_{subsolve}_pc_type": "none",
        f"goal_{subsolve}_ksp_max_it": 0,
    })
    solver = NonlinearVariationalSolver(problem, solver_parameters=parameters)
    u = solver.solve()

    solver.set_marking_callback(GoalOrientedMarker(conj(u)*dx))
    with pytest.raises(PETSc.Error) as error:
        solver.solve()
    assert isinstance(error.value.__cause__, ConvergenceError)


@pytest.mark.parallel([1, 2])
@pytest.mark.parametrize("snes_type", ["newtonls", "ksponly"])
def test_goal_oriented_marker_effectivity_index(snes_type):
    problem = poisson_problem(4)
    mesh = problem.u.function_space().mesh()
    x, y = SpatialCoordinate(mesh)
    marker = GoalOrientedMarker(conj(problem.u)*dx, exact_solution=x*(1 - x)*y*(1 - y))
    parameters = goal_parameters(2)
    parameters["snes_type"] = snes_type
    parameters["goal_monitor"] = None
    solver = NonlinearVariationalSolver(
        problem, solver_parameters=parameters, marking_callback=marker,
    )
    result = solver.solve()

    hierarchy, level = get_level(result.function_space().mesh())
    assert level == 2
    assert extract_unique_domain(marker.exact_solution) is hierarchy[1]
    assert len(marker.estimates) == 2
    for estimate in marker.estimates:
        assert estimate.effectivity_index == estimate.error_estimate / estimate.true_error
        # The marker sees the converged solution, so the solver error is small.
        assert abs(estimate.solver_error) < 1e-10 * abs(estimate.discretisation_error)


def estimate_goal_error(problem, goal, estimate_type):
    marker = GoalOrientedMarker(goal)
    parameters = goal_parameters(1)
    parameters["goal_estimate_type"] = estimate_type
    solver = NonlinearVariationalSolver(
        problem, solver_parameters=parameters, marking_callback=marker,
    )
    solver.solve()
    estimate, = marker.estimates
    return estimate.error_estimate


@pytest.mark.parallel([1, 2])
def test_goal_estimate_primal_equals_primal_adjoint_for_linear_problem():
    # For a linear problem and a linear goal, the primal residual weighted by
    # the dual error equals the adjoint residual weighted by the primal error.
    estimates = []
    for estimate_type in ["primal", "primal_adjoint"]:
        problem = poisson_problem(4)
        goal = conj(problem.u)*dx
        estimates.append(estimate_goal_error(problem, goal, estimate_type))
    assert np.isclose(estimates[0], estimates[1], rtol=1e-10, atol=0)


@pytest.mark.parallel([1, 2])
@pytest.mark.skipcomplex(reason="The energy is not complex-differentiable")
def test_goal_estimate_objective_equals_primal_adjoint_for_energy():
    # The residual of the Poisson problem is the derivative of the energy, so
    # the dual solutions are zero when the goal is the energy.
    estimates = []
    for estimate_type in ["objective", "primal_adjoint"]:
        problem = poisson_problem(4)
        u = problem.u
        energy = 0.5*inner(grad(u), grad(u))*dx - inner(1, u)*dx
        estimates.append(estimate_goal_error(problem, energy, estimate_type))
    assert np.isclose(estimates[0], estimates[1], rtol=1e-10, atol=0)


@pytest.mark.parallel([1, 2])
@pytest.mark.parametrize("sequence", ["snes_grid_sequence", "snes_adapt_sequence"])
@pytest.mark.parametrize("refine", [False, True], ids=["noop", "refine"])
def test_adaptive_refine_references(refine: bool, sequence: str) -> None:
    problem = poisson_problem(2)
    parameters = {
        "ksp_type": "preonly",
        "pc_type": "lu",
        "adaptor_criterion": "refine",
        sequence: 1,
    }
    mesh = problem.u.function_space().mesh()
    markers = Function(FunctionSpace(mesh, "DG", 0)).assign(1) if refine else None
    solver = NonlinearVariationalSolver(
        problem, solver_parameters=parameters,
        marking_callback=lambda ctx, u: None,
    )
    solver.solve()
    dm = solver.snes.getDM()
    work = solver.snes.getSolution()
    gc.collect()
    dm_references = dm.getRefCount()
    vector_references = work.getRefCount()
    solver.set_marking_callback(lambda ctx, u: markers)

    result = solver.solve()
    gc.collect()

    # The SNES, KSP and PC release their DM references, and the refined
    # context retains a reference to the parent DM.
    assert dm.getRefCount() == dm_references - 2 * int(refine)
    # Refinement releases the SNES reference to the original vector.
    assert work.getRefCount() == vector_references - int(refine)
    assert (result.function_space().mesh() is mesh) == (not refine)


@pytest.mark.parallel([1, 2])
def test_adaptive_refine_without_marking_callback_is_uniform():
    problem = poisson_problem(2)
    parameters = {
        "ksp_type": "preonly",
        "pc_type": "lu",
        "snes_grid_sequence": 2,
    }
    solver = NonlinearVariationalSolver(problem, solver_parameters=parameters)
    result = solver.solve()

    _, level = get_level(result.function_space().mesh())
    assert level == 2
    # Two uniform refinements of a 2x2 mesh give a 8x8 mesh.
    assert result.function_space().dim() == 81


@pytest.mark.parallel([1, 2])
def test_adaptive_refine_with_prebuilt_hierarchy():
    problem = poisson_problem(2)
    mesh = problem.u.function_space().mesh()
    hierarchy = MeshHierarchy(mesh, 2)
    parameters = {
        "ksp_type": "preonly",
        "pc_type": "lu",
        "snes_grid_sequence": 3,
    }
    solver = NonlinearVariationalSolver(problem, solver_parameters=parameters)
    result = solver.solve()

    _, level = get_level(result.function_space().mesh())
    assert level == 3
    assert hierarchy[0] is mesh
    assert result.function_space().dim() == 289


@pytest.mark.skipnetgen
def test_marking_callback_refine_hook_reconstructs_problem():
    from netgen.geom2d import SplineGeometry
    seen = []

    def mark_cells(ctx, current_solution):
        current_mesh = current_solution.function_space().mesh()
        seen.append(current_mesh)
        M = FunctionSpace(current_mesh, "DG", 0)
        markers = Function(M)
        markers.assign(1)
        return markers

    geo = SplineGeometry()
    geo.AddRectangle((0, 0), (1, 1), bc="boundary")
    mesh = Mesh(geo.GenerateMesh(maxh=0.5))
    V = FunctionSpace(mesh, "CG", 1)
    old_dim = V.dim()
    u = Function(V)
    v = TestFunction(V)
    F = inner(u - 1.0, v) * dx
    problem = NonlinearVariationalProblem(F, u)
    solver = NonlinearVariationalSolver(problem, marking_callback=mark_cells)

    dm = solver.snes.getDM()
    with dmhooks.add_hooks(dm, solver, appctx=solver._ctx):
        newdm = dm.refine()
        solver._ctx = dmhooks.get_appctx(newdm)

    adapted = solver.get_solution()
    adapted_mesh = adapted.function_space().mesh()
    hierarchy, level = get_level(adapted_mesh)

    assert seen[0] is mesh
    assert newdm == solver._ctx._problem.dm
    assert adapted_mesh is not mesh
    assert level == 1
    assert hierarchy[1] is adapted_mesh
    assert adapted.function_space().dim() > old_dim


@pytest.mark.parallel([1, 2])
def test_snes_grid_sequence_solver_reuse():
    def mark_cells(ctx, current_solution):
        M = FunctionSpace(current_solution.function_space().mesh(), "DG", 0)
        return Function(M).assign(1)

    mesh = UnitSquareMesh(2, 2)
    V = FunctionSpace(mesh, "CG", 1)
    u = Function(V)
    v = TestFunction(V)
    F = inner(grad(u), grad(v))*dx - inner(1, v)*dx
    problem = NonlinearVariationalProblem(F, u, bcs=DirichletBC(V, 0, "on_boundary"))
    params = {
        "snes_type": "ksponly",
        "ksp_type": "preonly",
        "pc_type": "lu",
        "snes_grid_sequence": 1,
    }
    solver = NonlinearVariationalSolver(problem, solver_parameters=params, marking_callback=mark_cells)
    u1 = solver.solve()
    # The second solve starts from the mesh of the first solve.
    u2 = solver.solve()

    hierarchy, level = get_level(u2.function_space().mesh())
    assert level == 2
    assert hierarchy[1] is u1.function_space().mesh()


@pytest.mark.skipnetgen
@pytest.mark.parallel([1, 2])
def test_snes_grid_sequence_with_adaptive_multigrid():
    from netgen.occ import WorkPlane, Axes, OCCGeometry, X, Z

    rect1 = WorkPlane(Axes((0, 0, 0), n=Z, h=X)).Rectangle(1, 2).Face()
    rect2 = WorkPlane(Axes((0, 1, 0), n=Z, h=X)).Rectangle(2, 1).Face()
    mesh = Mesh(OCCGeometry(rect1 + rect2, dim=2).GenerateMesh(maxh=0.8))
    mh = MeshHierarchy(mesh)

    V = FunctionSpace(mesh, "CG", 1)
    old_dim = V.dim()
    u = TrialFunction(V)
    v = TestFunction(V)
    uh = Function(V, name="solution")
    a = inner(grad(u), grad(v))*dx
    L = inner(Constant(1), v)*dx
    bcs = DirichletBC(V, 0, "on_boundary")
    problem = LinearVariationalProblem(a, L, uh, bcs=bcs)

    def estimate_error(current_solution):
        current_mesh = current_solution.function_space().mesh()
        Q = FunctionSpace(current_mesh, "DG", 0)
        eta_sq = Function(Q)
        p = TrialFunction(Q)
        q = TestFunction(Q)
        residual = Constant(1) + div(grad(current_solution))
        h = CellDiameter(current_mesh)
        n = FacetNormal(current_mesh)
        vol = CellVolume(current_mesh)

        a = inner(p, q / vol) * dx
        L = (inner(residual**2, q * h**2) * dx
             + inner(jump(grad(current_solution), n)**2, avg(q * h)) * dS)
        sp = {"mat_type": "matfree", "ksp_type": "preonly", "pc_type": "jacobi"}
        solve(a == L, eta_sq, solver_parameters=sp)
        return Function(Q).interpolate(sqrt(eta_sq))

    seen = []

    def mark_cells(ctx, current_solution):
        current_mesh = current_solution.function_space().mesh()
        seen.append(current_mesh)
        eta = estimate_error(current_solution)
        with eta.dat.vec_ro as eta_vec:
            _, eta_max = eta_vec.max()
        markers = Function(eta.function_space())
        markers.interpolate(conditional(gt(abs(eta), 0.5 * eta_max), 1, 0))
        return markers

    refinements = 5
    params = {
        "mat_type": "aij",
        "snes_grid_sequence": refinements,
        "ksp_type": "cg",
        "ksp_max_it": 10,
        "ksp_monitor": None,
        "pc_type": "mg",
        "mg_levels": {
            "ksp_type": "chebyshev",
            "ksp_max_it": 1,
            "pc_type": "jacobi",
        },
        "mg_levels_0": {
            "mat_type": "aij",
            "ksp_type": "preonly",
            "pc_type": "lu",
        },
    }
    solver = LinearVariationalSolver(problem,
                                     solver_parameters=params,
                                     marking_callback=mark_cells)
    u_adapted = solver.solve()

    adapted_mesh = u_adapted.function_space().mesh()
    hierarchy, level = get_level(adapted_mesh)

    assert seen[0] == mesh
    assert hierarchy is mh
    assert level == refinements
    assert len(mh) == refinements + 1
    assert adapted_mesh is not mesh
    assert u_adapted is not uh
    assert u_adapted.function_space().dim() > old_dim


@pytest.mark.parallel([1, 2])
@pytest.mark.parametrize("sequence", ["snes_grid_sequence", "snes_adapt_sequence"])
@pytest.mark.parametrize("pc_type", ["lu", "mg"])
def test_transient_coarsening_and_refinement(sequence, pc_type):
    """Follow a moving source with markers that refine ahead of it and coarsen behind it."""
    n = 8
    radius = 0.2
    base_volume = 0.5 / n**2
    dt = Constant(0.05)
    centre = Constant(0)
    parameters = {
        "snes_type": "ksponly",
        "mat_type": "aij",
        "ksp_type": "cg",
        "ksp_rtol": 1e-12,
        "pc_type": pc_type,
        "mg_levels": {"ksp_type": "chebyshev", "pc_type": "jacobi"},
        "mg_coarse": {"ksp_type": "preonly", "pc_type": "lu"},
        "adaptor_criterion": "refine",
        sequence: 1,
    }

    def distance(mesh):
        x, y = SpatialCoordinate(mesh)
        return sqrt((x - centre)**2 + (y - 0.5)**2)

    def mark_cells(ctx, current_solution):
        mesh = current_solution.function_space().mesh()
        M = FunctionSpace(mesh, "DG", 0)
        unrefined = conditional(gt(CellVolume(mesh), 0.75 * base_volume), 1, 0)
        return Function(M).interpolate(conditional(lt(distance(mesh), radius), unrefined, -1))

    def heat_equation(V, u_old):
        source = exp(-distance(V.mesh())**2 / 0.01)
        u = TrialFunction(V)
        v = TestFunction(V)
        a = inner(u, v)*dx + dt*inner(grad(u), grad(v))*dx
        L = inner(u_old + dt*source, v)*dx
        return a, L

    mesh = UnitSquareMesh(n, n)
    u_old = Function(FunctionSpace(mesh, "CG", 1))
    for step in range(4):
        centre.assign(0.2 + 0.2*step)
        V = u_old.function_space()
        a, L = heat_equation(V, u_old)
        problem = LinearVariationalProblem(a, L, Function(V))
        solver = LinearVariationalSolver(problem, solver_parameters=parameters, marking_callback=mark_cells)
        u = solver.solve()

        Vnew = u.function_space()
        hierarchy, level = get_level(Vnew.mesh())
        assert level == step + 1
        assert hierarchy[level - 1] is V.mesh()

        # The source is resolved, and no refined cells remain far behind it.
        M = FunctionSpace(Vnew.mesh(), "DG", 0)
        volume = Function(M).interpolate(conditional(lt(distance(Vnew.mesh()), radius), CellVolume(Vnew.mesh()), 0))
        with volume.dat.vec_ro as vec:
            assert vec.max()[1] < 0.75 * base_volume
        volume.interpolate(conditional(gt(distance(Vnew.mesh()), radius + 2/n), CellVolume(Vnew.mesh()), base_volume))
        with volume.dat.vec_ro as vec:
            assert vec.min()[1] > 0.75 * base_volume
        if step > 0:
            cell_maps = Vnew.mesh()._adaptive_cell_maps
            assert cell_maps is not None

        # Solve the same step directly on the adapted mesh.
        a, L = heat_equation(Vnew, assemble(interpolate(u_old, Vnew)))
        expected = Function(Vnew)
        solve(a == L, expected, solver_parameters={"ksp_type": "preonly", "pc_type": "lu"})
        assert errornorm(expected, u) < 1e-9 * norm(expected)
        u_old = u
