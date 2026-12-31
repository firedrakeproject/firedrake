import pytest
from firedrake import *
from firedrake.petsc import DEFAULT_DIRECT_SOLVER


@pytest.fixture(params=["Interval", "Triangle", "Quad"])
def mesh_type(request):
    return request.param


@pytest.fixture
def mesh(mesh_type):
    if mesh_type == "Interval":
        return ExtrudedMesh(IntervalMesh(10, 100), 5, 1/5)
    elif mesh_type == "Triangle":
        return ExtrudedMesh(RectangleMesh(10, 10, 100, 100), 5, 1/5)
    elif mesh_type == "Quad":
        return ExtrudedMesh(RectangleMesh(10, 10, 100, 100,
                                          quadrilateral=True), 5, 1/5)


@pytest.fixture
def S1family(mesh_type):
    if mesh_type == "Interval":
        return "CG"
    elif mesh_type == "Triangle":
        return "BDM"
    elif mesh_type == "Quad":
        return "RTCF"


@pytest.fixture
def expected(mesh_type):
    if mesh_type == "Interval":
        return [5, 9]
    elif mesh_type == "Triangle":
        return [5, 11]
    elif mesh_type == "Quad":
        return [5, 11]


@pytest.fixture(params=["petscasm", "tinyasm"])
def backend(request):
    return request.param


@pytest.mark.parametrize("rhs", ["form_rhs", "cofunc_rhs"])
def test_linesmoother(mesh, S1family, expected, backend, rhs):
    base_cell = mesh._base_mesh.ufl_cell()
    S2family = "DG" if base_cell.is_simplex else "DQ"
    DGfamily = "DG" if mesh.ufl_cell().is_simplex else "DQ"
    nits = []
    for degree in range(2):
        S1 = FiniteElement(S1family, base_cell, degree+1)
        S2 = FiniteElement(S2family, base_cell, degree)
        T0 = FiniteElement("CG", interval, degree+1)
        T1 = FiniteElement("DG", interval, degree)

        V2h_elt = HDiv(TensorProductElement(S1, T1))
        V2t_elt = TensorProductElement(S2, T0)
        V2v_elt = HDiv(V2t_elt)
        V2_elt = V2h_elt + V2v_elt

        V = FunctionSpace(mesh, V2_elt)
        Q = FunctionSpace(mesh, DGfamily, degree, variant="integral")

        W = MixedFunctionSpace((V, Q))

        u, p = TrialFunctions(W)
        v, q = TestFunctions(W)

        a = (-inner(u, v) * dx(degree=2*(degree+1))
             + (inner(p, div(v)) + inner(p + div(u), q)) * dx(degree=2*degree))

        gamma = Constant(1)
        aP = (inner(u, v) * dx(degree=2*(degree+1))
              + (inner(div(u) * gamma, div(v)) + inner(p * (1/gamma), q)) * dx(degree=2*degree))

        bcs = [DirichletBC(W.sub(0), 0, "on_boundary"),
               DirichletBC(W.sub(0), 0, "top"),
               DirichletBC(W.sub(0), 0, "bottom")]

        x = SpatialCoordinate(mesh)
        if len(x) == 2:
            rsq = (x[0]-50)**2/20**2 + (x[1]-0.5)**2/0.2**2
        else:
            rsq = (x[0]-50)**2/20**2 + (x[1] - 50)**2/20**2 + (x[2]-0.5)**2/0.2**2
        f = exp(-rsq)

        L = inner(f, q)*dx(degree=2*(degree+1))
        if rhs == 'cofunc_rhs':
            L = assemble(L)
        elif rhs != 'form_rhs':
            raise ValueError("Unknown right hand side type")

        w0 = Function(W)
        problem = LinearVariationalProblem(a, L, w0, bcs=bcs, aP=aP, form_compiler_parameters={"mode": "vanilla"})

        wave_parameters = {'mat_type': 'matfree',
                           'pmat_type': 'nest',
                           'ksp_type': 'minres',
                           'ksp_monitor': None,
                           'ksp_norm_type': 'preconditioned',
                           'pc_type': 'fieldsplit',
                           'pc_fieldsplit_type': 'additive',
                           'fieldsplit_ksp_type': 'preonly',
                           'fieldsplit_0_pc_type': 'python',
                           'fieldsplit_0_pc_python_type': 'firedrake.ASMLinesmoothPC',
                           'fieldsplit_0_pc_linesmooth_backend': backend,
                           'fieldsplit_0_pc_linesmooth_codims': '0',
                           'fieldsplit_1_pc_type': 'jacobi'}

        solver = LinearVariationalSolver(problem, solver_parameters=wave_parameters)
        solver.solve()
        nits.append(solver.snes.ksp.getIterationNumber())
    assert nits == expected


def test_linesmoother_mixed_poisson(backend):
    base_mesh = UnitIntervalMesh(2)
    base_hierarchy = MeshHierarchy(base_mesh, 1)
    height = 0.1
    hierarchy = ExtrudedMeshHierarchy(base_hierarchy, height, base_layer=4, refinement_ratio=1)
    mesh = hierarchy[-1]
    V = FunctionSpace(mesh, "RTCF", 3)
    Q = FunctionSpace(mesh, "DQ", 2)
    W = V * Q
    sigma, u = TrialFunctions(W)
    tau, v = TestFunctions(W)

    x, z = SpatialCoordinate(mesh)
    # Choose an exact solution that belongs to Q and vanishes on the boundary.
    u_exact = x * (1 - x) * z * (height - z) / height
    sigma_exact = -grad(u_exact)
    a = (inner(sigma, tau) - inner(u, div(tau)) - inner(div(sigma), v)) * dx
    L = -inner(div(sigma_exact), v) * dx

    w = Function(W)
    solve(a == L, w, solver_parameters={
        "mat_type": "aij",
        "ksp_type": "fgmres",
        "ksp_max_it": 10,
        "ksp_rtol": 1E-8,
        "pc_type": "mg",
        "mg_levels_ksp_type": "gmres",
        "mg_levels_ksp_max_it": 2,
        "mg_levels_ksp_convergence_test": "skip",
        "mg_levels_pc_type": "python",
        "mg_levels_pc_python_type": "firedrake.ASMLinesmoothPC",
        "mg_levels_pc_linesmooth_backend": backend,
        "mg_coarse_pc_type": "lu",
        "mg_coarse_pc_factor_mat_solver_type": DEFAULT_DIRECT_SOLVER,
    })
    sigma_h, u_h = w.subfunctions
    flux_error = errornorm(sigma_exact, sigma_h) / norm(sigma_exact)
    solution_error = errornorm(u_exact, u_h) / norm(u_exact)
    assert max(flux_error, solution_error) < 1E-8
