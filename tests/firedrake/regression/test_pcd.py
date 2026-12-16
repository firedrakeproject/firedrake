from firedrake import *


def test_pcdpc_applies_mass_inv_fp_stiffness_inv():
    mesh = UnitSquareMesh(2, 2)
    V = VectorFunctionSpace(mesh, "CG", 1)
    Q = FunctionSpace(mesh, "CG", 1)
    Z = V * Q

    state = Function(Z)
    velocity, _ = state.subfunctions
    x, y = SpatialCoordinate(mesh)
    # A non-gradient velocity so that F_p does not commute with K, and
    # the reversed product K^{-1} F_p M^{-1} cannot match this test.
    velocity.interpolate(as_vector([y, -x]))

    Re = 2.0
    p = TrialFunction(Q)
    q = TestFunction(Q)
    u0 = split(state)[0]
    a = p * q * dx

    pressure_rhs = Function(Q)
    pressure_rhs.interpolate(x * y)
    rhs = pressure_rhs.riesz_representation(riesz_map="l2")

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
            "pcd_Kp_ksp_type": "preonly",
            "pcd_Kp_pc_type": "lu",
            "pcd_Fp_mat_type": "aij",
        },
        appctx={"Re": Re, "velocity_space": 0, "state": state},
    )
    solver.solve()

    mass = p * q * dx
    # PCDPC regularises the pressure stiffness so that K is invertible
    # without a pressure nullspace.
    stiffness = inner(grad(p), grad(q)) * dx + Constant(1e-6) * p * q * dx
    fp = (1.0 / Re) * inner(grad(p), grad(q)) * dx + inner(u0, grad(p)) * q * dx

    Mp = assemble(mass)
    Kp = assemble(stiffness)
    exact_inv = {"ksp_type": "preonly", "pc_type": "lu"}

    k_inv_x = Function(Q)
    solve(Kp, k_inv_x, rhs, solver_parameters=exact_inv)
    fp_k_inv_x = assemble(action(fp, k_inv_x))
    expected = Function(Q)
    solve(Mp, expected, fp_k_inv_x, solver_parameters=exact_inv)

    assert errornorm(expected, pcd_out) < 1e-12
