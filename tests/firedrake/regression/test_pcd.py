from firedrake import *
from firedrake.petsc import DEFAULT_DIRECT_SOLVER


def test_pcdpc_applies_mass_inv_fp_stiffness_inv():
    mesh = UnitSquareMesh(2, 2)
    V = VectorFunctionSpace(mesh, "CG", 1)
    Q = FunctionSpace(mesh, "CG", 1)
    Z = V * Q

    state = Function(Z)
    velocity, _ = state.subfunctions
    x, y = SpatialCoordinate(mesh)
    # A non-gradient velocity so that F_p does not commute with K.
    velocity.interpolate(as_vector([y, -x]))

    Re = 2.0
    p = TrialFunction(Q)
    q = TestFunction(Q)
    u0 = split(state)[0]
    a = inner(p, q) * dx

    pressure_rhs = Function(Q)
    pressure_rhs.interpolate(x * y)
    rhs = pressure_rhs.riesz_representation(riesz_map="l2")

    lu = {
        "ksp_type": "preonly",
        "pc_type": "lu",
        "pc_factor_mat_solver_type": DEFAULT_DIRECT_SOLVER,
    }

    pcd_out = Function(Q)
    problem = LinearVariationalProblem(a, rhs, pcd_out)
    solver = LinearVariationalSolver(
        problem,
        solver_parameters={
            "mat_type": "matfree",
            "ksp_type": "preonly",
            "pc_type": "python",
            "pc_python_type": "firedrake.PCDPC",
            "pcd_Mp_ksp_type": "preonly",
            "pcd_Mp_pc_type": "lu",
            "pcd_Mp_pc_factor_mat_solver_type": DEFAULT_DIRECT_SOLVER,
            "pcd_Kp_ksp_type": "preonly",
            "pcd_Kp_pc_type": "lu",
            "pcd_Kp_pc_factor_mat_solver_type": DEFAULT_DIRECT_SOLVER,
            "pcd_Fp_mat_type": "aij",
        },
        appctx={"Re": Re, "velocity_space": 0, "state": state},
    )
    solver.solve()

    mass = inner(p, q) * dx
    stiffness = inner(grad(p), grad(q)) * dx
    fp = (1.0 / Re) * inner(grad(p), grad(q)) * dx + inner(dot(u0, grad(p)), q) * dx
    nullspace = VectorSpaceBasis(constant=True, comm=mesh.comm)

    Mp = assemble(mass)
    Kp = assemble(stiffness)

    k_inv_x = Function(Q)
    solve(
        Kp, k_inv_x, rhs,
        solver_parameters=lu,
        nullspace=nullspace,
        transpose_nullspace=nullspace,
    )
    fp_k_inv_x = assemble(action(fp, k_inv_x))
    expected = Function(Q)
    solve(Mp, expected, fp_k_inv_x, solver_parameters=lu)

    assert errornorm(expected, pcd_out) < 1e-12


def test_pcdpc_gmres_converges_in_few_iterations():
    mesh = UnitSquareMesh(4, 4)
    V = VectorFunctionSpace(mesh, "CG", 2)
    Q = FunctionSpace(mesh, "CG", 1)
    Z = V * Q

    u, p = TrialFunctions(Z)
    v, q = TestFunctions(Z)

    u0 = Function(V)
    x, y = SpatialCoordinate(mesh)
    u0.interpolate(as_vector([y - 0.5, 0.5 - x]))

    Re = 10.0
    a = (
        (1.0 / Re) * inner(grad(u), grad(v)) * dx
        + inner(dot(grad(u), u0), v) * dx
        - inner(p, div(v)) * dx
        + inner(div(u), q) * dx
    )
    L = inner(Constant((0, 0)), v) * dx

    bcs = [DirichletBC(Z.sub(0), u0, "on_boundary")]
    nullspace = MixedVectorSpaceBasis(
        Z, [Z.sub(0), VectorSpaceBasis(constant=True, comm=mesh.comm)]
    )

    state = Function(Z)
    state.subfunctions[0].assign(u0)

    w = Function(Z)
    problem = LinearVariationalProblem(a, L, w, bcs=bcs)
    solver = LinearVariationalSolver(
        problem,
        solver_parameters={
            "mat_type": "matfree",
            "ksp_type": "gmres",
            "ksp_rtol": 1e-8,
            "ksp_max_it": 50,
            "pc_type": "fieldsplit",
            "pc_fieldsplit_type": "schur",
            "pc_fieldsplit_schur_fact_type": "lower",
            "fieldsplit_0": {
                "ksp_type": "preonly",
                "pc_type": "python",
                "pc_python_type": "firedrake.AssembledPC",
                "assembled_pc_type": "lu",
                "assembled_pc_factor_mat_solver_type": DEFAULT_DIRECT_SOLVER,
            },
            "fieldsplit_1": {
                "ksp_type": "preonly",
                "pc_type": "python",
                "pc_python_type": "firedrake.PCDPC",
                "pcd_Mp_ksp_type": "preonly",
                "pcd_Mp_pc_type": "lu",
                "pcd_Mp_pc_factor_mat_solver_type": DEFAULT_DIRECT_SOLVER,
                "pcd_Kp_ksp_type": "preonly",
                "pcd_Kp_pc_type": "lu",
                "pcd_Kp_pc_factor_mat_solver_type": DEFAULT_DIRECT_SOLVER,
                "pcd_Fp_mat_type": "matfree",
            },
        },
        appctx={"Re": Re, "velocity_space": 0, "state": state},
        nullspace=nullspace,
        transpose_nullspace=nullspace,
    )
    solver.solve()
    assert solver.snes.ksp.getIterationNumber() <= 40
