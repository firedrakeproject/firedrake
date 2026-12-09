from firedrake import *
from firedrake.petsc import PETSc
from firedrake.utils import ScalarType
from firedrake.solving_utils import DEFAULT_KSP_PARAMETERS
import pytest
import numpy as np
from mpi4py import MPI
from itertools import product


@pytest.fixture
def mesh():
    return UnitSquareMesh(4, 4)


@pytest.fixture(params=["scalar", "vector"])
def V(mesh, request):
    if request.param == "scalar":
        return FunctionSpace(mesh, "CG", 1)
    elif request.param == "vector":
        return VectorFunctionSpace(mesh, "CG", 1)


@pytest.fixture
def L(V):
    x = SpatialCoordinate(V.mesh())
    v = TestFunction(V)
    if V.shape == ():
        return inner(sin(x[0]*2*pi)*sin(x[1]*2*pi), v)*dx
    elif V.shape == (2, ):
        return inner(as_vector([sin(x[0]*2*pi)*sin(x[1]*2*pi),
                                cos(x[0]*2*pi)*cos(x[1]*2*pi) - 1]),
                     v)*dx


@pytest.fixture(params=["Poisson", "Mass"])
def problem(request):
    return request.param


@pytest.fixture
def a(problem, V):
    u = TrialFunction(V)
    v = TestFunction(V)
    if problem == "Poisson":
        return inner(grad(u), grad(v))*dx
    elif problem == "Mass":
        return inner(u, v)*dx


@pytest.fixture
def bcs(problem, V):
    if problem == "Poisson":
        return DirichletBC(V, zero(V.shape), (1, 2, 3, 4))
    elif problem == "Mass":
        return None


@pytest.mark.parametrize("pc_type", ("none",
                                     "ilu",
                                     "lu"))
@pytest.mark.parametrize("pmat_type", ("matfree", "aij"))
def test_assembled_pc_equivalence(V, a, L, bcs, pc_type, pmat_type):
    u = Function(V)

    def residuals(parameters):
        u.assign(0)
        problem = LinearVariationalProblem(a, L, u, bcs=bcs)
        solver = LinearVariationalSolver(problem, solver_parameters=parameters)
        solver.snes.ksp.setConvergenceHistory()
        solver.solve()
        return solver.snes.ksp.getConvergenceHistory()

    assembled_parameters = {"ksp_type": "cg",
                            "pc_type": pc_type}

    matrixfree_parameters = {"mat_type": "matfree",
                             "pmat_type": pmat_type,
                             "ksp_type": "cg"}

    if pmat_type == "aij":
        matrixfree_parameters["pc_type"] = pc_type
    else:
        matrixfree_parameters["pc_type"] = "python"
        matrixfree_parameters["pc_python_type"] = "firedrake.AssembledPC"
        matrixfree_parameters["assembled_pc_type"] = pc_type

    expect = residuals(assembled_parameters)
    actual = residuals(matrixfree_parameters)

    # The converged residual sits at the cancellation floor, so scale the
    # tolerance by the initial residual rather than by each entry.
    assert len(expect) == len(actual)
    assert np.allclose(actual, expect, rtol=0, atol=1E-11*expect[0])


@pytest.mark.parametrize("bcs", [False, True],
                         ids=["no bcs", "bcs"])
def test_matrixfree_action(a, V, bcs):
    f = Function(V)
    expect = Function(V)
    actual = Function(V)

    x = SpatialCoordinate(V.mesh())
    if V.shape == ():
        f.interpolate(x[0]*sin(x[1]*2*pi))
    elif V.shape == (2, ):
        f.interpolate(as_vector([x[0]*sin(x[1]*2*pi),
                                 x[1]*cos(x[0]*2*pi)]))

    if bcs:
        bcs = DirichletBC(V, zero(V.shape), (1, 2))
    else:
        bcs = None
    A = assemble(a, bcs=bcs)
    Amf = assemble(a, mat_type="matfree", bcs=bcs)

    with f.dat.vec_ro as x:
        with expect.dat.vec_wo as y:
            A.petscmat.mult(x, y)
        with actual.dat.vec_wo as y:
            Amf.petscmat.mult(x, y)

    assert np.allclose(expect.dat.data_ro, actual.dat.data_ro)

    with f.dat.vec_ro as y:
        with expect.dat.vec as x:
            A.petscmat.multTranspose(y, x)
        with actual.dat.vec as x:
            Amf.petscmat.multTranspose(y, x)

    assert np.allclose(expect.dat.data_ro, actual.dat.data_ro)


def assert_matfree_matches_aij(Mmf, Maij):
    """Compare mult and multTranspose of a matrix-free and an aij PETSc matrix."""
    x, y = Mmf.createVecs()
    x.setRandom()
    y.setRandom()

    actual = Mmf.createVecLeft()
    expect = Maij.createVecLeft()
    Mmf.mult(x, actual)
    Maij.mult(x, expect)
    assert (actual - expect).norm() < 1e-12 * max(expect.norm(), 1)

    actual = Mmf.createVecRight()
    expect = Maij.createVecRight()
    Mmf.multTranspose(y, actual)
    Maij.multTranspose(y, expect)
    assert (actual - expect).norm() < 1e-12 * max(expect.norm(), 1)


@pytest.mark.parallel(nprocs=[1, 3])
@pytest.mark.parametrize("case", ["component", "mixed", "mixed_equationbc",
                                  "equationbc_nested", "mixed_equationbc_nested"])
def test_matrixfree_action_transpose_blocks(case):
    # mult and multTranspose of the matrix-free operator, and of each
    # field block from createSubMatrix, must match the aij matrix with the
    # same bcs. The advection term makes the operator nonsymmetric.
    mesh = UnitSquareMesh(4, 4)
    b = Constant([1.0, 0.5])
    if case == "equationbc_nested":
        # Build an EquationBC on side 1 with DirichletBCs at the end points of
        # side 1, as in linear_poisson_bbc in test_equation_bcs.py.
        V = FunctionSpace(mesh, "CG", 2)
        u = TrialFunction(V)
        v = TestFunction(V)
        a = inner(grad(u), grad(v)) * dx + inner(dot(grad(u), b), v) * dx
        t = as_vector([0, 1])
        a1 = (-inner(dot(grad(u), t), dot(grad(v), t)) + inner(u, v)) * ds(1)
        ebc = EquationBC(a1 == inner(Constant(0), v) * ds(1), Function(V), 1,
                         bcs=[DirichletBC(V, 0, ((1, 3), (1, 4)))])
        bcs = [ebc.extract_form("J")]
    elif case == "component":
        V = VectorFunctionSpace(mesh, "CG", 2)
        u = TrialFunction(V)
        v = TestFunction(V)
        a = inner(grad(u), grad(v)) * dx + inner(dot(grad(u), b), v) * dx + inner(u, v) * dx
        bcs = [DirichletBC(V.sub(0), 0, 1), DirichletBC(V.sub(1), 0, 3)]
    else:
        V2 = VectorFunctionSpace(mesh, "CG", 2)
        Q1 = FunctionSpace(mesh, "CG", 1)
        V = V2 * Q1
        u, p = TrialFunctions(V)
        v, q = TestFunctions(V)
        a = (inner(grad(u), grad(v)) * dx + inner(dot(grad(u), b), v) * dx
             - inner(p, div(v)) * dx - inner(div(u), q) * dx)
        if case == "mixed":
            bcs = [DirichletBC(V.sub(0).sub(0), 0, 1), DirichletBC(V.sub(0).sub(1), 0, 3),
                   DirichletBC(V.sub(0), 0, 4)]
        elif case == "mixed_equationbc":
            # The EquationBC rows of the velocity couple to the pressure
            # DirichletBC columns in the off-diagonal block.
            n = FacetNormal(mesh)
            ebc = EquationBC(inner(dot(grad(u), n) - p * n, v) * ds(2) == inner(Constant((0, 0)), v) * ds(2),
                             Function(V), 2, V=V.sub(0))
            bcs = [ebc.extract_form("J"), DirichletBC(V.sub(1), 0, 2), DirichletBC(V.sub(0), 0, 1)]
        elif case == "mixed_equationbc_nested":
            # The velocity EquationBC has a DirichletBC on one velocity
            # component at the end points of side 2. The other component
            # keeps the EquationBC rows at these nodes.
            n = FacetNormal(mesh)
            ebc = EquationBC(inner(dot(grad(u), n) - p * n, v) * ds(2) == inner(Constant((0, 0)), v) * ds(2),
                             Function(V), 2, V=V.sub(0), bcs=[DirichletBC(V.sub(0).sub(1), 0, ((2, 3), (2, 4)))])
            bcs = [ebc.extract_form("J"), DirichletBC(V.sub(0), 0, 1)]

    Mmf = assemble(a, bcs=bcs, mat_type="matfree").petscmat
    Maij = assemble(a, bcs=bcs, mat_type="aij").petscmat
    assert_matfree_matches_aij(Mmf, Maij)
    ises = V.field_ises
    for isrow, iscol in product(ises, ises):
        assert_matfree_matches_aij(Mmf.createSubMatrix(isrow, iscol),
                                   Maij.createSubMatrix(isrow, iscol))


@pytest.mark.parallel(nprocs=[1, 2])
def test_matrixfree_repeated_transpose_with_dirichlet_bc(mesh):
    V = FunctionSpace(mesh, "CG", 1)
    u = TrialFunction(V)
    v = TestFunction(V)
    a = (inner(grad(u), grad(v)) + inner(grad(u)[0], v)) * dx
    bc = DirichletBC(V, 0, 1)
    A = assemble(a, bcs=bc, mat_type="matfree").petscmat
    B = assemble(a, bcs=bc).petscmat
    x, y = A.createVecs()
    x.set(1)
    expected = y.duplicate()
    B.multTranspose(x, expected)
    for _ in range(3):
        A.multTranspose(x, y)
        assert (y - expected).norm() < 1e-12


@pytest.mark.parametrize("preassembled", [False, True],
                         ids=["variational", "preassembled"])
@pytest.mark.parametrize("rhs", ["form_rhs", "cofunc_rhs"])
@pytest.mark.parametrize("parameters",
                         [{"ksp_type": "preonly",
                           "pc_type": "python",
                           "pc_python_type": "firedrake.AssembledPC",
                           "assembled_pc_type": "lu"},
                          {"ksp_type": "preonly",
                           "pc_type": "fieldsplit",
                           "pc_fieldsplit_type": "additive",
                           "fieldsplit_pc_type": "python",
                           "fieldsplit_pc_python_type": "firedrake.AssembledPC",
                           "fieldsplit_assembled_pc_type": "lu"},
                          {"ksp_type": "preonly",
                           "pc_type": "fieldsplit",
                           "pc_fieldsplit_type": "additive",
                           "pc_fieldsplit_0_fields": "1",
                           "pc_fieldsplit_1_fields": "0,2",
                           "fieldsplit_0_pc_type": "python",
                           "fieldsplit_0_pc_python_type": "firedrake.MassInvPC",
                           "fieldsplit_0_Mp_pc_type": "lu",
                           "fieldsplit_1_pc_type": "python",
                           "fieldsplit_1_pc_python_type": "firedrake.AssembledPC",
                           "fieldsplit_1_assembled_pc_type": "lu"},
                          {"ksp_type": "preonly",
                           "pc_type": "fieldsplit",
                           "pc_fieldsplit_type": "additive",
                           "pc_fieldsplit_0_fields": "1",
                           "pc_fieldsplit_1_fields": "0,2",
                           "fieldsplit_0_pc_type": "python",
                           "fieldsplit_0_pc_python_type": "firedrake.MassInvPC",
                           "fieldsplit_0_Mp_pc_type": "lu",
                           "fieldsplit_1_pc_type": "fieldsplit",
                           "fieldsplit_1_pc_fieldsplit_type": "additive",
                           "fieldsplit_1_fieldsplit_0_pc_type": "python",
                           "fieldsplit_1_fieldsplit_0_pc_python_type": "firedrake.MassInvPC",
                           "fieldsplit_1_fieldsplit_0_Mp_pc_type": "lu",
                           "fieldsplit_1_fieldsplit_1_pc_type": "python",
                           "fieldsplit_1_fieldsplit_1_pc_python_type": "firedrake.AssembledPC",
                           "fieldsplit_1_fieldsplit_1_assembled_pc_type": "lu"}])
def test_fieldsplitting(mesh, preassembled, parameters, rhs):
    V = FunctionSpace(mesh, "CG", 1)
    P = FunctionSpace(mesh, "DG", 0)
    Q = VectorFunctionSpace(mesh, "DG", 1)
    W = V*P*Q

    expect = Function(W)
    expect.sub(0).assign(1)
    expect.sub(1).assign(2)
    expect.sub(2).assign(Constant((3, 4)))

    u = TrialFunction(W)
    v = TestFunction(W)

    a = inner(u, v)*dx

    L = inner(expect, v)*dx
    if rhs == 'cofunc_rhs':
        L = assemble(L)
    elif rhs != 'form_rhs':
        raise ValueError("Unknown right hand side type")

    f = Function(W)

    if preassembled:
        A = assemble(a, mat_type="matfree")
        b = assemble(L)
        solve(A, f, b, solver_parameters=parameters)
    else:
        parameters = parameters.copy()
        parameters["mat_type"] = "matfree"
        solve(a == L, f, solver_parameters=parameters)

    f -= expect

    for d in f.dat.data_ro:
        assert np.allclose(d, 0.0)


@pytest.mark.parallel(nprocs=4)
def test_matrix_free_split_communicators():

    wcomm = COMM_WORLD

    if wcomm.rank == 0:
        # On rank zero, we build a unit triangle,
        wcomm.Split(MPI.UNDEFINED)

        m = UnitTriangleMesh(comm=COMM_SELF)
        V = FunctionSpace(m, 'DG', 0)

        u = TrialFunction(V)
        v = TestFunction(V)

        volume = assemble(inner(u, v)*dx).M.values

        assert np.allclose(volume, 0.5)
    else:
        # On the other ranks, we'll build a collective mesh
        comm = wcomm.Split(0)

        m = UnitSquareMesh(4, 4, quadrilateral=True, comm=comm)

        V = VectorFunctionSpace(m, 'DG', 0)

        f = Function(V)

        u = TrialFunction(V)
        v = TestFunction(V)

        const = Constant((1, 0))
        solve(inner(u, v)*dx == inner(const, v)*dx, f,
              solver_parameters={"mat_type": "matfree"})

        expect = Function(V).interpolate(const)
        assert np.allclose(expect.dat.data, f.dat.data)


@pytest.mark.parallel(nprocs=2)
@pytest.mark.parametrize("infotype",
                         ["local", "sum", "max"])
def test_get_info(a, bcs, infotype):
    A = assemble(a, mat_type="matfree")
    ctx = A.petscmat.getPythonContext()

    itype = {"local": A.petscmat.InfoType.LOCAL,
             "sum": A.petscmat.InfoType.GLOBAL_SUM,
             "max": A.petscmat.InfoType.GLOBAL_MAX}[infotype]
    info = ctx.getInfo(A.petscmat, info=itype)
    test, trial = a.arguments()
    expect = (test.function_space().dof_count + trial.function_space().dof_count)
    expect *= ScalarType.itemsize

    if infotype == "sum":
        expect = A.comm.allreduce(expect, op=MPI.SUM)
    elif infotype == "max":
        expect = A.comm.allreduce(expect, op=MPI.MAX)

    assert info["memory"] == expect

    if bcs is not None:
        A = assemble(a, mat_type="matfree", bcs=bcs)
        ctx = A.petscmat.getPythonContext()
        info = ctx.getInfo(A.petscmat, info=itype)
        assert info["memory"] == 2*expect


def test_duplicate(a, bcs):

    test, trial = a.arguments()

    if test.function_space().shape == ():
        rhs_form = inner(Constant(1), test)*dx
    elif test.function_space().shape == (2, ):
        rhs_form = inner(Constant((1, 1)), test)*dx

    if bcs is not None:
        Af = assemble(a, mat_type="matfree", bcs=bcs)
        rhs = assemble(rhs_form, bcs=bcs)
    else:
        Af = assemble(a, mat_type="matfree")
        rhs = assemble(rhs_form)

    # matrix-free duplicate creates a matrix-free copy of Af
    # we have not implemented the default copy = False
    B_petsc = Af.petscmat.duplicate(copy=True)

    ksp = PETSc.KSP().create()
    ksp.setOperators(Af.petscmat)
    ksp.setFromOptions()

    solution1 = Function(test.function_space())
    solution2 = Function(test.function_space())

    # Solve system with original matrix A
    with rhs.dat.vec_ro as b, solution1.dat.vec as x:
        ksp.solve(b, x)

    # Multiply with copied matrix B
    with solution1.dat.vec_ro as x, solution2.dat.vec_wo as y:
        B_petsc.mult(x, y)
    # Check if original rhs is equal to BA^-1 (rhs)
    assert np.allclose(rhs.dat.data_ro, solution2.dat.data_ro)


def test_matrix_free_fieldsplit_with_real():
    mesh = RectangleMesh(10, 10, 1, 1)

    U = VectorFunctionSpace(mesh, 'CG', 2)
    Q = FunctionSpace(mesh, 'CG', 1)
    R = FunctionSpace(mesh, 'R', 0)
    V = MixedFunctionSpace([U, Q, R])

    eps = 1e-8

    w_, p_, l_water_ = TrialFunctions(V)
    v_, q_, m_water_ = TestFunctions(V)

    f = as_vector([0, -9.8])

    A = 2 * inner(sym(grad(w_)), sym(grad(v_))) * dx \
        - inner(p_, div(v_)) * dx \
        + inner(div(w_), q_) * dx \
        + eps * inner(p_, q_) * dx
    A += inner(dot(w_, f), m_water_) * dx - inner(l_water_, v_[1]) * dx
    L = inner(f, v_) * dx(domain=mesh)

    u_bdy = Function(U)
    bc = DirichletBC(V.sub(0), u_bdy, 'on_boundary')

    sol = Function(V)
    stokes_problem = LinearVariationalProblem(A, L, sol, bcs=bc)
    # Full Schur complement eliminating onto Real blocks.
    # The following is currently automatically set by `solving_utils.set_defaults()`.
    opts = {"mat_type": "matfree",
            "ksp_type": "fgmres",
            "pc_type": "fieldsplit",
            "pc_fieldsplit_type": "schur",
            "pc_fieldsplit_schur_fact_type": "full",
            "pc_fieldsplit_0_fields": '0,1',
            "pc_fieldsplit_1_fields": '2',
            "fieldsplit_0": {
                "ksp_type": "preonly",
                "pc_type": "python",
                "pc_python_type": "firedrake.AssembledPC",
                "assembled": DEFAULT_KSP_PARAMETERS,
            },
            "fieldsplit_1": {
                "ksp_type": "gmres",
                "pc_type": "none",
            }}
    stokes_solver = LinearVariationalSolver(stokes_problem, solver_parameters=opts)
    stokes_solver.solve()


@pytest.mark.parametrize("shape", ["scalar", "mixed"])
def test_sub_matrix_not_subfield(shape):
    mesh = UnitSquareMesh(2, 2)
    if shape == "mixed":
        V = VectorFunctionSpace(mesh, "CG", 2)
        Q = FunctionSpace(mesh, "CG", 1)
        Z = V * Q
        u, p = TrialFunctions(Z)
        v, q = TestFunctions(Z)
        a = inner(grad(u), grad(v)) * dx - inner(p, div(v))*dx - inner(div(u), q)*dx
        bcs = DirichletBC(Z.sub(0), 0, (1, 3))

    elif shape == "scalar":
        V = FunctionSpace(mesh, "CG", 1)
        u = TrialFunction(V)
        v = TestFunction(V)
        a = inner(grad(u), grad(v)) * dx
        bcs = DirichletBC(V, 0, (1, 3))

    args = a.arguments()
    rows = PETSc.IS().createGeneral(range(0, args[0].function_space().dim(), 2))
    cols = PETSc.IS().createGeneral(range(1, args[1].function_space().dim(), 2))

    A = assemble(a, bcs=bcs, mat_type="matfree")
    Amat = A.petscmat
    Asub = Amat.createSubMatrix(rows, cols)
    x, y = Asub.createVecs()

    m, n = Asub.getSize()
    Asub_dense = np.zeros((m, n))
    for i in range(n):
        x.set(0.0)
        x[i] = 1.0
        Asub.mult(x, y)
        Asub_dense[:, i] = y[:]

    A = assemble(a, bcs=bcs, mat_type="aij")
    Amat = A.petscmat
    Asub_aij = Amat.createSubMatrix(rows, cols)
    assert np.allclose(Asub_aij[:, :], Asub_dense)


@pytest.mark.parametrize("shape", ["scalar", "vector", "component"])
def test_sub_matrix_whole_field_keeps_bcs(shape):
    # A general (non-stride) IS that spans the whole space selects field 0.
    # The resulting submatrix must keep the Dirichlet rows of the original matrix.
    mesh = UnitSquareMesh(2, 2)
    if shape == "scalar":
        V = FunctionSpace(mesh, "CG", 1)
        bcs = DirichletBC(V, 0, (1, 3))
    else:
        V = VectorFunctionSpace(mesh, "CG", 1)
        bcs = DirichletBC(V if shape == "vector" else V.sub(0), 0, (1, 3))
    u = TrialFunction(V)
    v = TestFunction(V)
    a = inner(grad(u), grad(v)) * dx

    n = V.dim()
    rows = PETSc.IS().createGeneral(range(n))

    A = assemble(a, bcs=bcs, mat_type="matfree")
    Amat = A.petscmat
    Asub = Amat.createSubMatrix(rows, rows)
    x, y = Asub.createVecs()

    Asub_dense = np.zeros((n, n))
    for i in range(n):
        x.set(0.0)
        x[i] = 1.0
        Asub.mult(x, y)
        Asub_dense[:, i] = y[:]

    A = assemble(a, bcs=bcs, mat_type="aij")
    Amat = A.petscmat
    Asub_aij = Amat.createSubMatrix(rows, rows)
    assert np.allclose(Asub_aij[:, :], Asub_dense)
