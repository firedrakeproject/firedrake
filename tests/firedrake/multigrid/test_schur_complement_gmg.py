import pytest
from firedrake import *


def darcy_forms(mesh, lumped):
    """Return the Darcy operator, its approximate Schur complement preconditioner, and the boundary conditions.

    The preconditioner differs from the operator only in the pressure block,
    which is the approximate Schur complement :math:`E - C D B`. Here
    :math:`D` is the inverse of the diagonal or of the row sums of the
    velocity mass matrix.
    """
    V = FunctionSpace(mesh, "RTCF", 1)
    Q = FunctionSpace(mesh, "DQ", 0)
    W = V * Q
    u, p = TrialFunctions(W)
    v, q = TestFunctions(W)
    bcs = [DirichletBC(W.sub(0), 0, (1, 2))]
    mass = inner(u, v) * dx
    gradient = -inner(p, div(v)) * dx
    divergence = inner(div(u), q) * dx
    a = mass + gradient + divergence + inner(p, q) * dx
    D = DiagonalInverseMatrix(mass, bcs=bcs, lumped=lumped)
    aP = a - action(divergence, action(D, gradient))
    return a, aP, bcs


@pytest.mark.parallel([1, 3])
@pytest.mark.parametrize("lumped", [False, True])
def test_coarse_schur_complement_is_rediscretized(lumped):
    hierarchy = MeshHierarchy(UnitSquareMesh(4, 4, quadrilateral=True), 1)
    a, aP, bcs = darcy_forms(hierarchy[-1], lumped)
    W = a.arguments()[0].function_space()
    x = SpatialCoordinate(W.mesh())
    L = inner(x[0], TestFunctions(W)[1]) * dx
    w = Function(W)
    parameters = {
        "mat_type": "aij",
        "ksp_type": "gmres",
        "pc_type": "fieldsplit",
        "pc_fieldsplit_type": "schur",
        "pc_fieldsplit_schur_fact_type": "full",
        "pc_fieldsplit_schur_precondition": "a11",
        "fieldsplit_0_ksp_type": "preonly",
        "fieldsplit_0_pc_type": "lu",
        "fieldsplit_1_ksp_type": "preonly",
        "fieldsplit_1_pc_type": "mg",
        # Use the preconditioning matrix, which is the Schur complement, on every level.
        "fieldsplit_1_pc_use_amat": False,
        "fieldsplit_1_mg_coarse_pc_type": "lu",
    }
    problem = LinearVariationalProblem(a, L, w, bcs=bcs, aP=aP)
    solver = LinearVariationalSolver(problem, solver_parameters=parameters)
    solver.solve()

    _, schur_ksp = solver.snes.ksp.pc.getFieldSplitSubKSP()
    _, actual = schur_ksp.pc.getMGCoarseSolve().getOperators()
    _, coarse_aP, coarse_bcs = darcy_forms(hierarchy[0], lumped)
    expected = assemble(coarse_aP, bcs=coarse_bcs, mat_type="aij").petscmat
    Q = coarse_aP.arguments()[0].function_space()
    expected = expected.createSubMatrix(Q.field_ises[1], Q.field_ises[1])
    actual = actual.copy()
    actual.axpy(-1, expected, structure=PETSc.Mat.Structure.DIFFERENT_NONZERO_PATTERN)
    assert actual.norm(PETSc.NormType.NORM_FROBENIUS) < 1E-12 * expected.norm(PETSc.NormType.NORM_FROBENIUS)
