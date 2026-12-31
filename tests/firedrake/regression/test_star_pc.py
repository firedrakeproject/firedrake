import numpy
import pytest
import warnings
from firedrake import *
from firedrake.petsc import PETSc, DEFAULT_DIRECT_SOLVER


@pytest.fixture(params=["scalar",
                        "vector",
                        "mixed"])
def problem_type(request):
    return request.param


@pytest.fixture(params=["petscasm", "tinyasm"])
def backend(request):
    return request.param


def filter_warnings(caller):
    with warnings.catch_warnings():
        warnings.filterwarnings("error", "Creating new TransferManager", RuntimeWarning)
        caller()


def test_star_equivalence(problem_type, backend):
    distribution_parameters = {"partition": True,
                               "overlap_type": (DistributedMeshOverlapType.VERTEX, 1)}

    if problem_type == "scalar":
        base = UnitSquareMesh(10, 10, distribution_parameters=distribution_parameters)
        mh = MeshHierarchy(base, 2, distribution_parameters=distribution_parameters)
        mesh = mh[-1]
        V = FunctionSpace(mesh, "CG", 1)

        u = Function(V)
        v = TestFunction(V)

        a = inner(grad(u), grad(v))*dx - inner(Constant(1), v)*dx
        bcs = DirichletBC(V, 0, "on_boundary")
        nsp = None

        star_params = {"mat_type": "aij",
                       "snes_type": "ksponly",
                       "snes_view": None,
                       "ksp_type": "richardson",
                       "pc_type": "mg",
                       "pc_mg_type": "multiplicative",
                       "pc_mg_cycles": "v",
                       "mg_levels_ksp_type": "richardson",
                       "mg_levels_ksp_richardson_scale": 0.5,
                       "mg_levels_ksp_max_it": 1,
                       "mg_levels_pc_type": "python",
                       "mg_levels_pc_python_type": "firedrake.ASMStarPC",
                       "mg_levels_pc_star_construct_dim": 0}

        comp_params = {"mat_type": "aij",
                       "snes_type": "ksponly",
                       "ksp_type": "richardson",
                       "pc_type": "mg",
                       "pc_mg_type": "multiplicative",
                       "pc_mg_cycles": "v",
                       "mg_levels_ksp_type": "richardson",
                       "mg_levels_ksp_richardson_scale": 0.5,
                       "mg_levels_ksp_max_it": 1,
                       "mg_levels_pc_type": "jacobi"}

    elif problem_type == "vector":
        base = UnitCubeMesh(2, 2, 2, distribution_parameters=distribution_parameters)
        mh = MeshHierarchy(base, 2, distribution_parameters=distribution_parameters)
        mesh = mh[-1]
        V = FunctionSpace(mesh, "RT", 2)

        u = Function(V)
        v = TestFunction(V)

        (x, y, z) = SpatialCoordinate(mesh)
        f = as_vector([x*(1-x), y*(1-y), z*(1-z)])
        a = inner(div(u), div(v))*dx + inner(u, v)*dx - inner(f, v)*dx
        bcs = DirichletBC(V, 0, "on_boundary")
        nsp = None

        star_params = {"mat_type": "aij",
                       "snes_type": "ksponly",
                       "ksp_type": "cg",
                       "pc_type": "mg",
                       "pc_mg_type": "multiplicative",
                       "pc_mg_cycle_type": "v",
                       "mg_levels_ksp_type": "richardson",
                       "mg_levels_ksp_richardson_scale": 1/4,
                       "mg_levels_ksp_max_it": 1,
                       "mg_levels_pc_type": "python",
                       "mg_levels_pc_python_type": "firedrake.ASMStarPC",
                       "mg_levels_pc_star_construct_dim": 1,
                       "mg_coarse_pc_type": "lu",
                       "mg_coarse_pc_factor_mat_solver_type": DEFAULT_DIRECT_SOLVER}

        comp_params = {"mat_type": "matfree",
                       "snes_type": "ksponly",
                       "ksp_type": "cg",
                       "pc_type": "mg",
                       "pc_mg_type": "multiplicative",
                       "pc_mg_cycle_type": "v",
                       "mg_levels_ksp_type": "richardson",
                       "mg_levels_ksp_richardson_scale": 1/4,
                       "mg_levels_ksp_max_it": 1,
                       "mg_levels_pc_type": "python",
                       "mg_levels_pc_python_type": "firedrake.PatchPC",
                       "mg_levels_patch_pc_patch_save_operators": True,
                       "mg_levels_patch_pc_patch_construct_type": "star",
                       "mg_levels_patch_pc_patch_construct_dim": 1,
                       "mg_levels_patch_pc_patch_sub_mat_type": "seqdense",
                       "mg_levels_patch_sub_ksp_type": "preonly",
                       "mg_levels_patch_sub_pc_type": "lu",
                       "mg_coarse_mat_type": "aij",
                       "mg_coarse_pc_type": "lu",
                       "mg_coarse_pc_factor_mat_solver_type": DEFAULT_DIRECT_SOLVER}

    elif problem_type == "mixed":
        base = UnitSquareMesh(5, 5, distribution_parameters=distribution_parameters, quadrilateral=True)
        mh = MeshHierarchy(base, 1, distribution_parameters=distribution_parameters)
        mesh = mh[-1]
        V1 = VectorFunctionSpace(mesh, "CG", 2)
        V2 = FunctionSpace(mesh, "CG", 1)
        V = MixedFunctionSpace([V1, V2])

        u = Function(V)
        (z, p) = split(u)
        (v, q) = split(TestFunction(V))

        a = inner(grad(z), grad(v))*dx + inner(p, q)*dx

        bcs = DirichletBC(V.sub(0), Constant((1., 0.)), "on_boundary")
        nsp = MixedVectorSpaceBasis(
            V, [V.sub(0), VectorSpaceBasis(constant=True, comm=COMM_WORLD)]
        )

        star_params = {"mat_type": "aij",
                       "snes_type": "ksponly",
                       "ksp_type": "richardson",
                       "pc_type": "mg",
                       "pc_mg_type": "multiplicative",
                       "pc_mg_cycle_type": "v",
                       "mg_levels_ksp_type": "chebyshev",
                       "mg_levels_ksp_max_it": 2,
                       "mg_levels_ksp_convergence_test": "skip",
                       "mg_levels_pc_type": "python",
                       "mg_levels_pc_python_type": "firedrake.ASMStarPC",
                       "mg_levels_pc_star_construct_dim": 0,
                       "mg_coarse_pc_type": "lu"}

        comp_params = {"mat_type": "matfree",
                       "snes_type": "ksponly",
                       "ksp_type": "richardson",
                       "pc_type": "mg",
                       "pc_mg_type": "multiplicative",
                       "pc_mg_cycle_type": "v",
                       "mg_levels_ksp_type": "chebyshev",
                       "mg_levels_ksp_max_it": 2,
                       "mg_levels_ksp_convergence_test": "skip",
                       "mg_levels_pc_type": "python",
                       "mg_levels_pc_python_type": "firedrake.PatchPC",
                       "mg_levels_patch_pc_patch_save_operators": True,
                       "mg_levels_patch_pc_patch_construct_type": "star",
                       "mg_levels_patch_pc_patch_construct_dim": 0,
                       "mg_levels_patch_pc_patch_sub_mat_type": "seqdense",
                       "mg_levels_patch_sub_ksp_type": "preonly",
                       "mg_levels_patch_sub_pc_type": "lu",
                       "mg_coarse_mat_type": "aij",
                       "mg_coarse_pc_type": "lu"}

    star_params["mg_levels_pc_star_backend"] = backend
    star_params["mg_levels_pc_star_mat_ordering_type"] = "rcm"
    nvproblem = NonlinearVariationalProblem(a, u, bcs=bcs)
    star_solver = NonlinearVariationalSolver(nvproblem, solver_parameters=star_params, nullspace=nsp)
    filter_warnings(star_solver.solve)
    star_its = star_solver.snes.getLinearSolveIterations()

    u.assign(0)
    comp_solver = NonlinearVariationalSolver(nvproblem, solver_parameters=comp_params, nullspace=nsp)
    filter_warnings(comp_solver.solve)
    comp_its = comp_solver.snes.getLinearSolveIterations()

    assert star_its == comp_its


def test_vanka_equivalence(problem_type, backend):
    distribution_parameters = {"partition": True,
                               "overlap_type": (DistributedMeshOverlapType.VERTEX, 2)}

    if problem_type == "scalar":
        base = UnitSquareMesh(10, 10, distribution_parameters=distribution_parameters)
        mh = MeshHierarchy(base, 2, distribution_parameters=distribution_parameters)
        mesh = mh[-1]
        V = FunctionSpace(mesh, "CG", 1)

        u = Function(V)
        v = TestFunction(V)

        a = inner(grad(u), grad(v))*dx - inner(Constant(1), v)*dx
        bcs = DirichletBC(V, 0, "on_boundary")
        nsp = None

        vanka_params = {"mat_type": "aij",
                        "snes_type": "ksponly",
                        "ksp_type": "richardson",
                        "pc_type": "mg",
                        "pc_mg_type": "multiplicative",
                        "pc_mg_cycle_type": "v",
                        "mg_levels_ksp_type": "richardson",
                        "mg_levels_ksp_richardson_scale": 1/10,
                        "mg_levels_ksp_max_it": 1,
                        "mg_levels_pc_type": "python",
                        "mg_levels_pc_python_type": "firedrake.ASMVankaPC",
                        "mg_levels_pc_vanka_construct_codim": 0,
                        "mg_coarse_pc_type": "lu",
                        "mg_coarse_pc_factor_mat_solver_type": DEFAULT_DIRECT_SOLVER}

        comp_params = {"mat_type": "matfree",
                       "snes_type": "ksponly",
                       "ksp_type": "richardson",
                       "pc_type": "mg",
                       "pc_mg_type": "multiplicative",
                       "pc_mg_cycle_type": "v",
                       "mg_levels_ksp_type": "richardson",
                       "mg_levels_ksp_richardson_scale": 1/10,
                       "mg_levels_ksp_max_it": 1,
                       "mg_levels_pc_type": "python",
                       "mg_levels_pc_python_type": "firedrake.PatchPC",
                       "mg_levels_patch_pc_patch_save_operators": True,
                       "mg_levels_patch_pc_patch_construct_type": "vanka",
                       "mg_levels_patch_pc_patch_construct_codim": 0,
                       "mg_levels_patch_pc_patch_sub_mat_type": "seqdense",
                       "mg_levels_patch_sub_ksp_type": "preonly",
                       "mg_levels_patch_sub_pc_type": "lu",
                       "mg_coarse_mat_type": "aij",
                       "mg_coarse_pc_type": "lu",
                       "mg_coarse_pc_factor_mat_solver_type": DEFAULT_DIRECT_SOLVER}

    elif problem_type == "vector":
        base = UnitSquareMesh(2, 2, distribution_parameters=distribution_parameters)
        mh = MeshHierarchy(base, 1, distribution_parameters=distribution_parameters)
        mesh = mh[-1]
        V = FunctionSpace(mesh, "RT", 1)

        u = Function(V)
        v = TestFunction(V)

        (x, y) = SpatialCoordinate(mesh)
        f = as_vector([x*(1-x), y*(1-y)])
        a = inner(div(u), div(v))*dx + inner(u, v)*dx - inner(f, v)*dx
        bcs = DirichletBC(V, 0, "on_boundary")
        nsp = None

        vanka_params = {"mat_type": "aij",
                        "snes_type": "ksponly",
                        "ksp_type": "cg",
                        "pc_type": "mg",
                        "pc_mg_type": "full",
                        "mg_levels_ksp_type": "richardson",
                        "mg_levels_ksp_richardson_scale": 3/10,
                        "mg_levels_ksp_max_it": 1,
                        "mg_levels_pc_type": "python",
                        "mg_levels_pc_python_type": "firedrake.ASMVankaPC",
                        "mg_levels_pc_vanka_construct_codim": 0,
                        "mg_coarse_pc_type": "lu",
                        "mg_coarse_pc_factor_mat_solver_type": DEFAULT_DIRECT_SOLVER}

        comp_params = {"mat_type": "matfree",
                       "snes_type": "ksponly",
                       "ksp_type": "cg",
                       "pc_type": "mg",
                       "pc_mg_type": "full",
                       "mg_levels_ksp_type": "richardson",
                       "mg_levels_ksp_richardson_scale": 3/10,
                       "mg_levels_ksp_max_it": 1,
                       "mg_levels_pc_type": "python",
                       "mg_levels_pc_python_type": "firedrake.PatchPC",
                       "mg_levels_patch_pc_patch_save_operators": True,
                       "mg_levels_patch_pc_patch_construct_type": "vanka",
                       "mg_levels_patch_pc_patch_construct_codim": 0,
                       "mg_levels_patch_pc_patch_sub_mat_type": "seqdense",
                       "mg_levels_patch_sub_ksp_type": "preonly",
                       "mg_levels_patch_sub_pc_type": "lu",
                       "mg_coarse_mat_type": "aij",
                       "mg_coarse_pc_type": "lu",
                       "mg_coarse_pc_factor_mat_solver_type": DEFAULT_DIRECT_SOLVER}

    elif problem_type == "mixed":
        base = UnitSquareMesh(5, 5, distribution_parameters=distribution_parameters, quadrilateral=True)
        mh = MeshHierarchy(base, 1, distribution_parameters=distribution_parameters)
        mesh = mh[-1]
        V1 = VectorFunctionSpace(mesh, "CG", 2)
        V2 = FunctionSpace(mesh, "CG", 1)
        V = MixedFunctionSpace([V1, V2])

        u = Function(V)
        (z, p) = split(u)
        (v, q) = split(TestFunction(V))

        a = inner(grad(z), grad(v))*dx - inner(p, div(v))*dx - inner(div(z), q)*dx

        bcs = DirichletBC(V.sub(0), Constant((1., 0.)), "on_boundary")
        nsp = MixedVectorSpaceBasis(
            V, [V.sub(0), VectorSpaceBasis(constant=True, comm=COMM_WORLD)]
        )

        vanka_params = {"mat_type": "aij",
                        "snes_type": "ksponly",
                        "ksp_type": "richardson",
                        "pc_type": "mg",
                        "pc_mg_type": "multiplicative",
                        "pc_mg_cycle_type": "v",
                        "mg_levels_ksp_type": "chebyshev",
                        "mg_levels_ksp_max_it": 2,
                        "mg_levels_ksp_convergence_test": "skip",
                        "mg_levels_pc_type": "python",
                        "mg_levels_pc_python_type": "firedrake.ASMVankaPC",
                        "mg_levels_pc_vanka_construct_dim": 0,
                        "mg_levels_pc_vanka_exclude_subspaces": "1",
                        "mg_coarse_pc_type": "cholesky",
                        "mg_coarse_pc_factor_mat_solver_type": DEFAULT_DIRECT_SOLVER}
        if backend == "petscasm":
            vanka_params["mg_levels_pc_vanka_sub_sub_pc_type"] = "cholesky"

        comp_params = {"mat_type": "matfree",
                       "snes_type": "ksponly",
                       "ksp_type": "richardson",
                       "pc_type": "mg",
                       "pc_mg_type": "multiplicative",
                       "pc_mg_cycle_type": "v",
                       "mg_levels_ksp_type": "chebyshev",
                       "mg_levels_ksp_max_it": 2,
                       "mg_levels_ksp_convergence_test": "skip",
                       "mg_levels_pc_type": "python",
                       "mg_levels_pc_python_type": "firedrake.PatchPC",
                       "mg_levels_patch_pc_patch_save_operators": True,
                       "mg_levels_patch_pc_patch_construct_type": "vanka",
                       "mg_levels_patch_pc_patch_construct_dim": 0,
                       "mg_levels_patch_pc_patch_exclude_subspaces": "1",
                       "mg_levels_patch_pc_patch_sub_mat_type": "seqdense",
                       "mg_levels_patch_sub_ksp_type": "preonly",
                       "mg_levels_patch_sub_pc_type": "lu",
                       "mg_coarse_mat_type": "aij",
                       "mg_coarse_pc_type": "lu",
                       "mg_coarse_pc_factor_mat_solver_type": DEFAULT_DIRECT_SOLVER}

    vanka_params["mg_levels_pc_vanka_backend"] = backend
    vanka_params["mg_levels_pc_vanka_mat_ordering_type"] = "rcm"
    nvproblem = NonlinearVariationalProblem(a, u, bcs=bcs)
    star_solver = NonlinearVariationalSolver(nvproblem, solver_parameters=vanka_params, nullspace=nsp)
    filter_warnings(star_solver.solve)
    star_its = star_solver.snes.getLinearSolveIterations()

    u.assign(0)
    comp_solver = NonlinearVariationalSolver(nvproblem, solver_parameters=comp_params, nullspace=nsp)
    filter_warnings(comp_solver.solve)
    comp_its = comp_solver.snes.getLinearSolveIterations()

    assert star_its == comp_its


@pytest.fixture(params=["interval", "square"])
def base(request):
    dp = {"overlap_type": (DistributedMeshOverlapType.VERTEX, 1)}
    if request.param == "interval":
        return UnitIntervalMesh(5, distribution_parameters=dp)
    elif request.param == "square":
        return UnitSquareMesh(5, 5, quadrilateral=True, distribution_parameters=dp)


@pytest.mark.parametrize("family,degree", [("Q", 3), ("NCF", 3)])
@pytest.mark.parametrize("periodic", (False, True), ids=("extruded", "extruded-periodic"))
def test_asm_extruded_star(base, periodic, family, degree):
    mesh = ExtrudedMesh(base, 5, periodic=periodic)
    if mesh.topological_dimension == 2:
        family = family.replace("N", "RT")
    V = FunctionSpace(mesh, family, degree)
    space = V.ufl_element().sobolev_space
    d = {H1: grad, HCurl: curl, HDiv: div}[space]

    x = SpatialCoordinate(mesh)
    uexact = x[0]*(1-x[0])
    if V.value_shape != uexact.ufl_shape:
        uexact = grad(uexact)

    u = TrialFunction(V)
    v = TestFunction(V)
    a = inner(d(u), d(v)) * dx + inner(u, v)*dx
    L = a(v, uexact)

    patch_dim = 1 if family == "NCF" else 0
    params = {
        "ksp_type": "cg",
        "pc_type": "python",
        "pc_python_type": "firedrake.P1PC",
        "pmg_mg_coarse_ksp_type": "preonly",
        "pmg_mg_coarse_pc_type": "lu",
        "pmg_mg_coarse_pc_factor_mat_solver_type": "mumps",
        "pmg_mg_levels_ksp_type": "chebyshev",
        "pmg_mg_levels_pc_type": "python",
        "pmg_mg_levels_pc_python_type": "firedrake.ASMStarPC",
        "pmg_mg_levels_pc_star_construct_dim": patch_dim,
        "pmg_mg_levels_pc_star_column": 0,
    }

    uh = Function(V)
    problem = LinearVariationalProblem(a, L, uh)
    solver = LinearVariationalSolver(problem, solver_parameters=params)
    solver.solve()

    expected = 7
    assert solver.snes.getLinearSolveIterations() <= expected
    assert errornorm(uexact, uh) < 1E-7


@pytest.mark.parametrize("extruded", [False, True], ids=["quad", "hex"])
def test_star_coloring(extruded):
    nx = 4
    mesh = UnitSquareMesh(nx, nx, quadrilateral=True)
    if extruded:
        mesh = ExtrudedMesh(mesh, nx)

    x = SpatialCoordinate(mesh)
    uexact = x[0]*(1-x[0]) * x[1]*(1-x[1])

    V = FunctionSpace(mesh, "Lagrange", 3)
    u = TrialFunction(V)
    v = TestFunction(V)
    a = inner(grad(u), grad(v)) * dx
    L = a(v, uexact)
    bcs = DirichletBC(V, uexact, "on_boundary")

    params = lambda color: {
        "ksp_type": "cg",
        "pc_type": "python",
        "pc_python_type": "firedrake.P1PC",
        "pmg_mg_coarse_ksp_type": "preonly",
        "pmg_mg_coarse_pc_type": "lu",
        "pmg_mg_coarse_pc_factor_mat_solver_type": "mumps",
        "pmg_mg_levels_ksp_type": "chebyshev",
        "pmg_mg_levels_pc_type": "python",
        "pmg_mg_levels_pc_python_type": "firedrake.ASMExtrudedStarPC",
        "pmg_mg_levels_pc_star_construct_dim": 0,
        "pmg_mg_levels_pc_star_use_coloring": color,
    }

    uh = Function(V)
    problem = LinearVariationalProblem(a, L, uh, bcs=bcs)

    its = {}
    for color in (True, False):
        uh.zero()
        solver = LinearVariationalSolver(problem, solver_parameters=params(color))
        solver.solve()

        pmg = solver.snes.ksp.pc.getPythonContext().ppc
        npatches = len(pmg.getMGSmoother(1).pc.getPythonContext().asmpc.getASMSubKSP())
        its[color] = solver.snes.getLinearSolveIterations()

        if color:
            expected = len(mesh.topology_dm.createColoring(depth=0, distance=1))
        else:
            CG1 = FunctionSpace(mesh, "Lagrange", 1)
            pstart, pend = CG1.template_vec.getOwnershipRange()
            expected = pend - pstart
        assert npatches == expected

    assert its[True] == its[False]


def test_vanka_coloring():
    nx = 4
    refine = 1
    base = UnitSquareMesh(nx, nx, quadrilateral=False)
    mh = MeshHierarchy(base, refine)
    mesh = mh[-1]

    x = SpatialCoordinate(mesh)
    psi = x[0]*(1-x[0]) * x[1]*(1-x[1])
    uexact = curl(psi)
    pexact = x[0]

    V = VectorFunctionSpace(mesh, "Lagrange", 2)
    Q = FunctionSpace(mesh, "Lagrange", 1)
    Z = V * Q
    u, p = TrialFunctions(Z)
    v, q = TestFunctions(Z)

    a = (inner(grad(u), grad(v)) * dx
         - inner(p, div(v)) * dx
         - inner(div(u), q) * dx)

    test, trial = a.arguments()
    L = a(test, as_vector([uexact[0], uexact[1], pexact]))
    bcs = DirichletBC(Z.sub(0), uexact, "on_boundary")

    params = lambda color: {
        "ksp_type": "gmres",
        "pc_type": "mg",
        "mg_coarse_ksp_type": "preonly",
        "mg_coarse_pc_type": "lu",
        "mg_coarse_pc_factor_mat_solver_type": "mumps",
        "mg_levels_ksp_type": "chebyshev",
        "mg_levels_ksp_max_it": 2,
        "mg_levels_pc_type": "python",
        "mg_levels_pc_python_type": "firedrake.ASMVankaPC",
        "mg_levels_pc_vanka_exclude_subspaces": "1",
        "mg_levels_pc_vanka_construct_dim": 0,
        "mg_levels_pc_vanka_use_coloring": color,
    }

    zh = Function(Z)
    problem = LinearVariationalProblem(a, L, zh, bcs=bcs)
    nsp = MixedVectorSpaceBasis(Z, [Z.sub(0), VectorSpaceBasis(constant=True, comm=mesh.comm)])

    its = {}
    for color in (True, False):
        zh.zero()
        solver = LinearVariationalSolver(problem, solver_parameters=params(color),
                                         nullspace=nsp, transpose_nullspace=nsp)
        solver.solve()
        gmg = solver.snes.ksp.pc
        npatches = len(gmg.getMGSmoother(refine).pc.getPythonContext().asmpc.getASMSubKSP())
        its[color] = solver.snes.getLinearSolveIterations()

        if color:
            plex = mesh.topology_dm
            PETSc.Options().setValue("mat_coloring_type", "power")
            colors = plex.createColoring(depth=0, distance=3)
            expected = len(colors)
        else:
            pstart, pend = Q.template_vec.getOwnershipRange()
            expected = pend - pstart
        assert npatches == expected

    assert its[True] == its[False]


@pytest.mark.parallel(nprocs=[1, 2])
def test_star_operator_update(backend):
    """Refresh in-place factors and dense inverses when the operator changes.

    A subsolver asked to factor in place overwrites its submatrix with the
    factors. `PCSetUp_ASM` refills those submatrices with `MAT_REUSE_MATRIX`
    on a later setup, which fails unless the factored flag has been cleared,
    so a second solve with a changed coefficient errors or gives the wrong
    answer.
    """
    distribution_parameters = {"partition": True,
                               "overlap_type": (DistributedMeshOverlapType.VERTEX, 1)}
    mesh = UnitSquareMesh(8, 8, distribution_parameters=distribution_parameters)
    x, y = SpatialCoordinate(mesh)

    V = FunctionSpace(mesh, "CG", 1)
    u = TrialFunction(V)
    v = TestFunction(V)
    uh = Function(V)

    kappa = Constant(1)
    a = inner(kappa*grad(u), grad(v))*dx
    L = inner(cos(pi*x)*cos(pi*y), v)*dx
    bcs = DirichletBC(V, 0, "on_boundary")

    solver_parameters = {
        "ksp_type": "preonly",
        "pc_type": "python",
        "pc_python_type": "firedrake.ASMStarPC",
        "pc_star_backend": backend,
        "pc_star_construct_dim": 0,
    }
    if backend == "petscasm":
        solver_parameters["pc_star_sub_sub_pc_type"] = "ilu"
        solver_parameters["pc_star_sub_sub_pc_factor_in_place"] = None

    problem = LinearVariationalProblem(a, L, uh, bcs=bcs)
    solver = LinearVariationalSolver(problem, solver_parameters=solver_parameters)

    solver.solve()
    first = norm(uh)

    # A preonly solve applies the preconditioner once, so starting from zero
    # again makes the second solve directly comparable: tripling the
    # coefficient must divide the result by three.
    kappa.assign(3)
    uh.zero()
    solver.solve()
    assert abs(first/norm(uh) - 3) < 1.0e-8


@pytest.mark.parallel([1, 3])
@pytest.mark.parametrize("column", [False, True])
@pytest.mark.parametrize("coloring", [False, True])
@pytest.mark.parametrize("periodic", [False, True])
def test_extruded_star_patches(column, coloring, periodic):
    """Compare the patches with the support of the hat function of each vertex."""
    distribution_parameters = {"overlap_type": (DistributedMeshOverlapType.VERTEX, 1)}
    base = UnitSquareMesh(3, 3, quadrilateral=True, distribution_parameters=distribution_parameters)
    mesh = ExtrudedMesh(base, 3, periodic=periodic)
    V = VectorFunctionSpace(mesh, "Q", 2)
    u = TrialFunction(V)
    v = TestFunction(V)
    a = inner(grad(u), grad(v))*dx + inner(u, v)*dx
    A = assemble(a, mat_type="aij")

    # A hat function that is constant along the columns vanishes outside the column patch
    if column:
        P = FunctionSpace(mesh, "CG", 1, vfamily="R", vdegree=0)
    else:
        P = FunctionSpace(mesh, "Q", 1)
    hat = Function(P)
    support = Function(V)
    rows = V.lgmap().indices
    ises = []
    for vertex in range(P.dim()):
        with hat.dat.vec_wo as x:
            x.set(0)
            start, end = x.getOwnershipRange()
            if start <= vertex < end:
                x[vertex] = 1
            x.assemble()
        support.interpolate(as_vector([hat]*3))
        nodes = numpy.flatnonzero(support.dat.data_ro_with_halos.real.ravel() > 1E-8)
        if start <= vertex < end:
            ises.append(PETSc.IS().createGeneral(rows[nodes], comm=PETSc.COMM_SELF))

    expected_pc = PETSc.PC().create(comm=mesh.comm)
    expected_pc.setType("asm")
    expected_pc.setASMType(PETSc.PC.ASMType.BASIC)
    expected_pc.setASMLocalSubdomains(len(ises), ises)
    actual_parameters = {
        "ksp_type": "preonly",
        "pc_type": "asm",
        "pc_asm_construct_type": "star",
        "pc_asm_construct_columns": column,
        "pc_asm_use_coloring": coloring,
        "sub_pc_type": "lu",
    }
    solver = LinearSolver(A, solver_parameters=actual_parameters)
    b = assemble(inner(as_vector(SpatialCoordinate(mesh)), v)*dx)
    actual = Function(V)
    solver.solve(actual, b)

    expected = Function(V)
    expected_pc.setOperators(A.petscmat)
    expected_pc.setUp()
    for ksp in expected_pc.getASMSubKSP():
        ksp.setType("preonly")
        ksp.pc.setType("lu")
    with b.dat.vec_ro as x, expected.dat.vec_wo as y:
        expected_pc.apply(x, y)
    assert norm(expected) > 0
    assert errornorm(expected, actual) < 1E-10 * norm(expected)
