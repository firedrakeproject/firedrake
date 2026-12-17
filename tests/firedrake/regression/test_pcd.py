from firedrake import *
from firedrake.petsc import DEFAULT_DIRECT_SOLVER


class ReversedPCDPC(PCDPC):
    """Apply the reversed product K^{-1} F_p M^{-1} that issue #5486 reports."""

    def apply(self, pc, x, y):
        a, b = self.workspace
        self.Mksp.solve(x, a)
        self.Fp.petscmat.mult(a, b)
        self.Kksp.solve(b, y)

    def applyTranspose(self, pc, x, y):
        a, b = self.workspace
        self.Kksp.solveTranspose(x, a)
        self.Fp.petscmat.multTranspose(a, b)
        self.Mksp.solveTranspose(b, y)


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
    # PCDPC regularises K by 1e-6 M, so the constant eigenmode of the
    # stiffness has eigenvalue about 1e-6. A dual vector that is not
    # orthogonal to that mode is amplified by 1e6, and two independent
    # LU factorisations then differ by about 1e-9 after F_p annihilates
    # the constant. Interpolated (x-1/2)(y-1/2) has zero vertex sum on
    # this mesh, so it does not excite that mode.
    pressure_rhs.interpolate((x - 0.5) * (y - 0.5))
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

    mass = p * q * dx
    # PCDPC regularises the pressure stiffness so that K is invertible
    # without a pressure nullspace.
    stiffness = inner(grad(p), grad(q)) * dx + Constant(1e-6) * p * q * dx
    fp = (1.0 / Re) * inner(grad(p), grad(q)) * dx + inner(u0, grad(p)) * q * dx

    Mp = assemble(mass)
    Kp = assemble(stiffness)

    k_inv_x = Function(Q)
    solve(Kp, k_inv_x, rhs, solver_parameters=lu)
    fp_k_inv_x = assemble(action(fp, k_inv_x))
    expected = Function(Q)
    solve(Mp, expected, fp_k_inv_x, solver_parameters=lu)

    assert errornorm(expected, pcd_out) < 1e-12


def _oseen_gmres_iterations(pressure_pc_python_type):
    """Return the GMRES iteration count for Oseen with a Schur PCD-type PC."""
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
                "pc_python_type": pressure_pc_python_type,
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
    return solver.snes.ksp.getIterationNumber()


def test_pcdpc_gmres_converges_in_few_iterations():
    its = _oseen_gmres_iterations("firedrake.PCDPC")
    assert its <= 40


def test_pcdpc_gmres_iteration_count_is_at_most_the_reversed_order():
    pcd_its = _oseen_gmres_iterations("firedrake.PCDPC")
    reversed_its = _oseen_gmres_iterations(f"{__name__}.ReversedPCDPC")
    assert pcd_its <= reversed_its
