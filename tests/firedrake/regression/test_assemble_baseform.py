import pytest
import numpy as np
from firedrake import *
from firedrake.assemble import get_assembler
from firedrake.matrix import ImplicitMatrix
from firedrake.petsc import PETSc
from firedrake.utils import ScalarType, complex_mode
import ufl


@pytest.fixture(scope='module')
def mesh():
    return UnitSquareMesh(5, 5)


@pytest.fixture(scope='module', params=['cg1', 'vcg1', 'tcg1',
                                        'cg1cg1', 'cg1cg1[0]', 'cg1cg1[1]',
                                        'cg1vcg1[0]', 'cg1vcg1[1]',
                                        'cg1dg0', 'cg1dg0[0]', 'cg1dg0[1]',
                                        'cg2dg1', 'cg2dg1[0]', 'cg2dg1[1]'])
def fs(request, mesh):
    cg1 = FunctionSpace(mesh, "CG", 1)
    cg2 = FunctionSpace(mesh, "CG", 2)
    vcg1 = VectorFunctionSpace(mesh, "CG", 1)
    tcg1 = TensorFunctionSpace(mesh, "CG", 1)
    dg0 = FunctionSpace(mesh, "DG", 0)
    dg1 = FunctionSpace(mesh, "DG", 1)
    return {'cg1': cg1,
            'vcg1': vcg1,
            'tcg1': tcg1,
            'cg1cg1': cg1*cg1,
            'cg1cg1[0]': (cg1*cg1)[0],
            'cg1cg1[1]': (cg1*cg1)[1],
            'cg1vcg1': cg1*vcg1,
            'cg1vcg1[0]': (cg1*vcg1)[0],
            'cg1vcg1[1]': (cg1*vcg1)[1],
            'cg1dg0': cg1*dg0,
            'cg1dg0[0]': (cg1*dg0)[0],
            'cg1dg0[1]': (cg1*dg0)[1],
            'cg2dg1': cg2*dg1,
            'cg2dg1[0]': (cg2*dg1)[0],
            'cg2dg1[1]': (cg2*dg1)[1]}[request.param]


@pytest.fixture
def f(fs):
    f = Function(fs, name="f")
    x = SpatialCoordinate(fs.mesh())[0]
    f.interpolate(as_tensor(np.full(f.ufl_shape, x)))
    return f


@pytest.fixture
def one(fs):
    one = Function(fs, name="one")
    one.interpolate(Constant(np.ones(one.ufl_shape)))
    return one


@pytest.fixture
def M(fs):
    uhat = TrialFunction(fs)
    v = TestFunction(fs)
    return inner(uhat, v) * dx


@pytest.fixture
def a(fs, f):
    v = TestFunction(fs)
    return inner(f, v) * dx


def test_assemble_cofun(a):
    res = assemble(a)
    assert isinstance(res, Cofunction)


def test_assemble_matrix(M):
    res = assemble(M)
    assert isinstance(res, ufl.Matrix)


def test_assemble_adjoint(M):
    res = assemble(adjoint(M))
    assembledM = assemble(M)
    res2 = assemble(adjoint(assembledM))
    assert isinstance(res, ufl.Matrix)
    assert res.M.handle == res.petscmat
    assert np.allclose(res.M.handle[:, :], res2.M.handle[:, :], rtol=1e-14)


@pytest.mark.parallel(nprocs=[1, 2])
@pytest.mark.parametrize("mat_type", [
    "aij",
    pytest.param("nest", marks=pytest.mark.xfail(
        complex_mode, raises=PETSc.Error,
        reason="PETSc MatNest does not implement conjugation.",
    )),
])
@pytest.mark.parametrize("degree", [1, 2])
@pytest.mark.parametrize("measure", [dx, ds], ids=["cell", "boundary"])
def test_assemble_adjoint_tensor(mat_type: str, degree: int, measure: ufl.Measure) -> None:
    """Update an independent output matrix while preserving the input matrix."""
    mesh = UnitIntervalMesh(4)
    V = FunctionSpace(mesh, "CG", 1)
    W = FunctionSpace(mesh, "CG", degree)
    u = TrialFunction(V)
    v = TestFunction(W)
    value = 1 + 2j if complex_mode else 1
    coefficient = Constant(value)
    form = inner(coefficient * (u + u.dx(0)), v) * measure
    source = assemble(form, mat_type=mat_type)
    target = assemble(inner(TrialFunction(W), TestFunction(V)) * dx, mat_type=mat_type)
    handle = target.petscmat.handle
    x, = SpatialCoordinate(mesh)
    f = Function(V).interpolate(1 + x)
    g = Function(W).interpolate(2 - x)

    for scale in (1, 2, -1, 0):
        coefficient.assign(scale * value)
        assemble(form, tensor=source)
        result = assemble(ufl.Adjoint(source), tensor=target)
        assert result is target
        assert result.petscmat.handle == handle

        expected = assemble(action(adjoint(form), g))
        error = assemble(assemble(action(result, g)) - expected)
        with error.dat.vec_ro as vector:
            assert vector.norm() < 1e-12

        expected = assemble(action(form, f))
        error = assemble(assemble(action(source, f)) - expected)
        with error.dat.vec_ro as vector:
            assert vector.norm() < 1e-12


def test_assemble_action(M, f):
    res = assemble(action(M, f))
    assembledM = assemble(M)
    expr = action(assembledM, f)

    res2 = assemble(expr)
    assert isinstance(res2, Cofunction)
    assert isinstance(res, Cofunction)
    for f, f2 in zip(res.subfunctions, res2.subfunctions):
        assert abs(f.dat.data.sum() - f2.dat.data.sum()) < 1.0e-12
        if f.function_space().rank == 2:
            assert abs(f.dat.data.sum() - 0.5*sum(f.function_space().shape)) < 1.0e-12
        else:
            assert abs(f.dat.data.sum() - 0.5*f.function_space().value_size) < 1.0e-12

    out = assemble(expr, tensor=res2)
    assert out is res2
    for f, f2 in zip(res.subfunctions, res2.subfunctions):
        assert abs(f.dat.data.sum() - f2.dat.data.sum()) < 1.0e-12
        if f.function_space().rank == 2:
            assert abs(f.dat.data.sum() - 0.5*sum(f.function_space().shape)) < 1.0e-12
        else:
            assert abs(f.dat.data.sum() - 0.5*f.function_space().value_size) < 1.0e-12


@pytest.mark.parametrize("output", ["new", "tensor"])
@pytest.mark.parametrize("assembled", ["matrix", "matrix-sum", "form-matrix-sum"])
def test_assemble_action_adjoint(mesh, assembled, output):
    V = FunctionSpace(mesh, "CG", 1)
    W = FunctionSpace(mesh, "CG", 2)
    x = Function(V).interpolate(SpatialCoordinate(mesh)[0])
    w = TestFunction(W)
    form = inner(TrialFunction(W), TestFunction(V)) * dx
    A = assemble(form)
    operand, scale = {
        "matrix": (A, 1),
        "matrix-sum": (ufl.FormSum((A, 3), (assemble(form), 2)), 5),
        "form-matrix-sum": (ufl.FormSum((form, 3), (A, 2)), 5),
    }[assembled]
    tensor = Cofunction(W.dual()) if output == "tensor" else None

    res = assemble(action(ufl.Adjoint(operand), x), tensor=tensor)

    if tensor is not None:
        assert res is tensor
    assert np.allclose(res.dat.data_ro, scale * assemble(inner(x, w) * dx).dat.data_ro)


@pytest.mark.parametrize("scale", ["float", "numpy", "ufl", "Constant", "Real"])
def test_scalar_formsum(f, scale):
    c = Cofunction(f.function_space().dual())
    c.assign(1)

    q = action(c, f)
    expected = 2 * assemble(q)

    s1 = 1.5
    s2 = 0.5
    if scale == "numpy":
        s1 = np.asarray(s1)
        s2 = np.asarray(s2)
    elif scale == "ufl":
        s1 = as_ufl(s1)
        s2 = as_ufl(s2)
    elif scale == "Constant":
        s1 = Constant(s1)
        s2 = Constant(s2)
    elif scale == "Real":
        mesh = f.function_space().mesh()
        R = FunctionSpace(mesh.unique(), "R", 0)
        s1 = Function(R, val=s1)
        s2 = Function(R, val=s2)

    formsum = s1 * q + s2 * q
    assert isinstance(formsum, ufl.form.FormSum)
    res2 = assemble(formsum)
    assert res2 == expected

    mesh = f.function_space().mesh().unique()
    R = FunctionSpace(mesh, "R", 0)
    tensor = Cofunction(R.dual())

    result = assemble(formsum, tensor=tensor)
    assert result is tensor
    assert result.dat.global_data.item() == expected


def test_vector_formsum(a):
    res = assemble(a)
    preassemble = assemble(a + a)
    formsum = res + a
    res2 = assemble(formsum)

    assert isinstance(formsum, ufl.FormSum)
    assert isinstance(res2, Cofunction)
    assert isinstance(preassemble, Cofunction)
    for f, f2 in zip(preassemble.subfunctions, res2.subfunctions):
        assert np.allclose(f.dat.data, f2.dat.data, atol=1e-12)

    out = assemble(formsum, tensor=res2)
    assert out is res2
    for f, f2 in zip(preassemble.subfunctions, res2.subfunctions):
        assert np.allclose(f.dat.data, f2.dat.data, atol=1e-12)


@pytest.mark.parallel(nprocs=[1, 2])
@pytest.mark.parametrize("foreign_operand", [False, True])
def test_vector_formsum_rejects_different_spaces(foreign_operand):
    spaces = [FunctionSpace(UnitIntervalMesh(4), "CG", 1).dual() for _ in range(2)]
    V, W = spaces
    a = Cofunction(V)
    b = Cofunction(W if foreign_operand else V)
    out = Cofunction(V if foreign_operand else W)
    a.dat.data_wo[:] = 2
    b.dat.data_wo[:] = 3
    out.dat.data_wo[:] = 7
    with pytest.raises(ValueError, match="function space"):
        assemble(2 * a + 3 * b, tensor=out)
    assert np.all(out.dat.data_ro == 7)


def test_matrix_formsum(M):
    res = assemble(M)
    sumfirst = assemble(M+M)
    formsum = res + M
    assert isinstance(formsum, ufl.form.FormSum)
    res2 = assemble(formsum)
    assert isinstance(res2, ufl.Matrix)
    assert np.allclose(sumfirst.petscmat[:, :], res2.petscmat[:, :], rtol=1E-14)

    out = assemble(formsum, tensor=res2)
    assert out is res2
    assert np.allclose(sumfirst.petscmat[:, :], res2.petscmat[:, :], rtol=1E-14)


@pytest.mark.parallel([1, 3])
def test_matfree_form_sum_uses_implicit_matrix(mesh):
    V = FunctionSpace(mesh, "CG", 1)
    W = FunctionSpace(mesh, "DG", 0)
    u = TrialFunction(V)
    A = interpolate(u, W)
    B = interpolate(2 * u, W)
    form = ufl.FormSum((A, 1), (B, 1))
    assert len(form.components()) == 2

    assembled = assemble(form, mat_type="matfree")

    assert isinstance(assembled, ImplicitMatrix)
    assert isinstance(assembled.a, ufl.FormSum)
    assert len(assembled.a.components()) == 2


def test_formsum_vector_self(a):
    operand = assemble(a)
    tensor = assemble(a)

    w = (42, 3.1416, 666)
    formsum = w[0] * tensor + w[1] * operand + w[2] * tensor
    assert isinstance(formsum, ufl.FormSum)

    result = assemble(formsum, tensor=tensor)
    assert result is tensor

    expected = assemble(Constant(sum(w)) * a)
    for f, f2 in zip(expected.subfunctions, result.subfunctions):
        assert np.allclose(f.dat.data, f2.dat.data, atol=1e-12)


def test_formsum_matrix_self(M):
    operand = assemble(M)
    tensor = assemble(M)

    w = (42, 3.1416, 666)
    formsum = w[0] * tensor + w[1] * operand + w[2] * tensor
    assert isinstance(formsum, ufl.FormSum)

    result = assemble(formsum, tensor=tensor)
    assert result is tensor

    expected = assemble(Constant(sum(w)) * M)
    assert np.allclose(expected.petscmat[:, :], result.petscmat[:, :], rtol=1E-14)


def test_zero_form(M, f, one):
    zero_form = assemble(action(action(M, f), one))
    assert isinstance(zero_form, ScalarType.type)
    assert abs(zero_form - 0.5 * np.prod(f.ufl_shape)) < 1.0e-12


def test_assemble_zero_base_form(fs):
    v = TestFunction(fs)

    zero = assemble(ufl.ZeroBaseForm(()))
    assert isinstance(zero, ScalarType.type)
    assert zero == 0

    res = assemble(ufl.ZeroBaseForm((v,)))
    assert isinstance(res, Cofunction)
    assert res.function_space() == fs.dual()
    with res.dat.vec_ro as rv:
        assert rv.norm() == 0


@pytest.mark.parametrize("mat_type", ["aij", "nest", "matfree"])
def test_assemble_zero_base_form_matrix(fs, mat_type):
    v = TestFunction(fs)
    u = TrialFunction(fs)

    res = assemble(ufl.ZeroBaseForm((v, u)), mat_type=mat_type)
    assert isinstance(res, MatrixBase)
    assert res.arguments() == (v, u)
    x = Function(fs).assign(1)
    y = Cofunction(fs.dual())
    with x.dat.vec_ro as xv, y.dat.vec_wo as yv:
        res.petscmat.mult(xv, yv)
        assert yv.norm() == 0


def test_tensor_output(a, M):

    # 1-form tensor
    V = a.arguments()[0].function_space()
    tensor = Cofunction(V.dual())
    formsum = assemble(a) + a
    res = assemble(formsum, tensor=tensor)

    assert isinstance(formsum, ufl.form.FormSum)
    assert res is tensor

    # 2-form tensor
    tensor = get_assembler(M).allocate()
    formsum = assemble(M) + M
    res = assemble(formsum, tensor=tensor)

    assert isinstance(formsum, ufl.form.FormSum)
    assert res is tensor


def test_cofunction_assign(a, M, f):
    c1 = assemble(a)
    # Scale the action to obtain a different value than c1
    c2 = assemble(2 * action(M, f))
    assert isinstance(c1, Cofunction)
    assert isinstance(c2, Cofunction)

    # Assign Cofunction to Cofunction
    c1.assign(c2)
    for a, b in zip(c1.subfunctions, c2.subfunctions):
        assert np.allclose(a.dat.data, b.dat.data)

    # Assign BaseForm to Cofunction
    c1.assign(action(M, f))
    for a, b in zip(c1.subfunctions, c2.subfunctions):
        assert np.allclose(a.dat.data, 0.5 * b.dat.data)


def test_cofunction_action(a, f):
    zero_form_ref = assemble(ufl.action(a, f))
    v = assemble(a)

    zero_form = assemble(action(v, f))
    assert np.allclose(zero_form, zero_form_ref, rtol=1.0e-14)

    zero_form = assemble(0.5 * action(v, f))
    assert np.allclose(zero_form, 0.5 * zero_form_ref, rtol=1.0e-14)

    zero_form = assemble(0.5 * action(v, f) - 0.25 * action(v, f))
    assert np.allclose(zero_form, 0.25 * zero_form_ref, rtol=1.0e-14)


def test_cofunction_riesz_representation(a):
    # Get a Cofunction
    c = assemble(a)
    assert isinstance(c, Cofunction)

    V = c.function_space().dual()
    u = TrialFunction(V)
    v = TestFunction(V)

    # Define Riesz maps
    riesz_maps = {'L2': inner(u, v) * dx,
                  'H1': (inner(u, v) + inner(grad(u), grad(v))) * dx,
                  'l2': None}

    # Check Riesz representation for each map
    for riesz_map, mass in riesz_maps.items():

        # Get Riesz representation of c
        r = c.riesz_representation(riesz_map=riesz_map)

        assert isinstance(r, Function)
        assert r.function_space() == V

        if mass:
            M = assemble(mass)
            Mr = Function(V)
            with r.dat.vec_ro as v_vec:
                with Mr.dat.vec_wo as res_vec:
                    M.petscmat.mult(v_vec, res_vec)
        else:
            # l2 mass matrix is identity
            Mr = Function(V, val=r.dat)

        # Check residual
        for a, b in zip(Mr.subfunctions, c.subfunctions):
            assert np.allclose(a.dat.data_ro, b.dat.data_ro, rtol=1e-14)


def test_function_riesz_representation(f):
    # Get a Function
    assert isinstance(f, Function)

    V = f.function_space()
    u = TrialFunction(V)
    v = TestFunction(V)

    # Define Riesz maps
    riesz_maps = {'L2': inner(u, v) * dx,
                  'H1': (inner(u, v) + inner(grad(u), grad(v))) * dx,
                  'l2': None}

    # Check Riesz representation for each map
    for riesz_map, mass in riesz_maps.items():

        # Get Riesz representation of f
        r = f.riesz_representation(riesz_map=riesz_map)

        assert isinstance(r, Cofunction)
        assert r.function_space() == V.dual()

        if mass:
            M = assemble(mass)
            Mf = Function(V)
            with f.dat.vec_ro as v_vec:
                with Mf.dat.vec_wo as res_vec:
                    M.petscmat.mult(v_vec, res_vec)
        else:
            # l2 mass matrix is identity
            Mf = Cofunction(V.dual(), val=f.dat)

        # Check residual
        for a, b in zip(Mf.subfunctions, r.subfunctions):
            assert np.allclose(a.dat.data_ro, b.dat.data_ro, rtol=1e-14)


def helmholtz(r, quadrilateral=False, degree=2, mesh=None):
    # Create mesh and define function space
    if mesh is None:
        mesh = UnitSquareMesh(2 ** r, 2 ** r, quadrilateral=quadrilateral)
    V = FunctionSpace(mesh, "CG", degree)

    # Define variational problem
    lmbda = 1
    u = TrialFunction(V)
    v = TestFunction(V)
    f = Function(V)
    x = SpatialCoordinate(mesh)
    f.interpolate((1+8*pi*pi)*cos(x[0]*pi*2)*cos(x[1]*pi*2))
    a = (inner(grad(u), grad(v)) + lmbda * inner(u, v)) * dx

    assembled_matrix = assemble(a)
    preassemble_action = assemble(action(a, f))
    postassemble_action = assemble(action(assembled_matrix, f))

    assert np.allclose(preassemble_action.M.values, postassemble_action.M.values, rtol=1e-14)


def test_assemble_baseform_return_tensor_if_given():
    mesh = UnitIntervalMesh(1)
    space = FunctionSpace(mesh, "Discontinuous Lagrange", 0)
    test = TestFunction(space)

    form = ufl.conj(test) * dx
    tensor = Cofunction(space.dual())

    b0 = assemble(form)
    b1 = assemble(b0, tensor=tensor)

    assert b0 is not b1
    assert b1 is tensor


@pytest.mark.parallel([1, 3])
@pytest.mark.usefixtures("garbage_cleanup")
@pytest.mark.parametrize("mat_type", ["aij", "matfree"])
def test_diagonal_inverse_matrix_of_bilinear_form_inverts_diagonal(mat_type):
    mesh = UnitSquareMesh(4, 4)
    V = FunctionSpace(mesh, "CG", 2)
    u = TrialFunction(V)
    v = TestFunction(V)
    a = (inner(grad(u), grad(v)) + inner(u, v)) * dx
    bcs = [DirichletBC(V, 0, 1)]

    D = assemble(DiagonalInverseMatrix(a, bcs=bcs), mat_type=mat_type).petscmat
    expected = assemble(a, diagonal=True)
    for bc in bcs:
        bc.zero(expected)
    with expected.dat.vec_rw as d:
        d.reciprocal()
        actual = D.getDiagonal()
        actual.axpy(-1, d)
        assert actual.norm() < 1E-12 * d.norm()
    # The matrix has no entries outside its diagonal.
    actual_norm = D.norm(PETSc.NormType.NORM_FROBENIUS)
    assert np.isclose(actual_norm, D.getDiagonal().norm())


@pytest.mark.parallel([1, 3])
def test_diagonal_inverse_matrix_of_linear_form_inverts_lumped_diagonal():
    mesh = UnitSquareMesh(4, 4)
    V = FunctionSpace(mesh, "CG", 1)
    u = TrialFunction(V)
    v = TestFunction(V)
    a = inner(u, v) * dx
    ones = Function(V)
    ones.assign(1)

    D = assemble(DiagonalInverseMatrix(action(a, ones))).petscmat
    A = assemble(a).petscmat
    with ones.dat.vec_ro as x:
        row_sums = x.duplicate()
        A.mult(x, row_sums)
    row_sums.reciprocal()
    actual = D.getDiagonal()
    actual.axpy(-1, row_sums)
    assert actual.norm() < 1E-12 * row_sums.norm()


@pytest.mark.parallel([1, 3])
def test_diagonal_inverse_matrix_is_zero_outside_block():
    mesh = UnitSquareMesh(4, 4)
    V = FunctionSpace(mesh, "CG", 1)
    Q = FunctionSpace(mesh, "DG", 0)
    W = V * Q
    u, p = TrialFunctions(W)
    v, q = TestFunctions(W)
    a = inner(u, v) * dx

    D = assemble(DiagonalInverseMatrix(a)).petscmat
    diagonal = D.getDiagonal()
    V_diagonal = diagonal.getSubVector(W.field_ises[0])
    Q_diagonal = diagonal.getSubVector(W.field_ises[1])
    expected = assemble(inner(TrialFunction(V), TestFunction(V)) * dx, diagonal=True)
    with expected.dat.vec_rw as d:
        d.reciprocal()
        V_diagonal.axpy(-1, d)
        error = V_diagonal.norm()
        reference_norm = d.norm()
    off_block_norm = Q_diagonal.norm()
    diagonal.restoreSubVector(W.field_ises[0], V_diagonal)
    diagonal.restoreSubVector(W.field_ises[1], Q_diagonal)
    assert error < 1E-12 * reference_norm
    assert off_block_norm == 0


@pytest.mark.parallel([1, 3])
def test_action_of_diagonal_inverse_matrix_is_approximate_schur_complement():
    mesh = UnitSquareMesh(4, 4, quadrilateral=True)
    V = FunctionSpace(mesh, "RTCF", 1)
    Q = FunctionSpace(mesh, "DQ", 0)
    u = TrialFunction(V)
    v = TestFunction(V)
    p = TrialFunction(Q)
    q = TestFunction(Q)
    a = inner(u, v) * dx
    b = -inner(p, div(v)) * dx
    c = inner(div(u), q) * dx
    bcs = [DirichletBC(V, 0, (1, 2))]

    S = assemble(action(c, action(DiagonalInverseMatrix(a, bcs=bcs), b))).petscmat
    d = assemble(a, diagonal=True)
    for bc in bcs:
        bc.zero(d)
    B = assemble(b).petscmat
    with d.dat.vec_rw as dvec:
        dvec.reciprocal()
        B.diagonalScale(L=dvec)
    expected = assemble(c).petscmat.matMult(B)
    S.axpy(-1, expected, structure=PETSc.Mat.Structure.DIFFERENT_NONZERO_PATTERN)
    assert S.norm(PETSc.NormType.NORM_FROBENIUS) < 1E-12 * expected.norm(PETSc.NormType.NORM_FROBENIUS)


@pytest.mark.parallel([1, 3])
@pytest.mark.usefixtures("garbage_cleanup")
@pytest.mark.parametrize("mat_type", ["aij", "matfree"])
def test_lumped_diagonal_inverse_matrix_inverts_row_sums_without_bc_nodes(mat_type):
    mesh = UnitSquareMesh(4, 4)
    V = FunctionSpace(mesh, "CG", 1)
    u = TrialFunction(V)
    v = TestFunction(V)
    a = inner(u, v) * dx
    bcs = [DirichletBC(V, 0, 1)]

    D = assemble(DiagonalInverseMatrix(a, bcs=bcs, lumped=True), mat_type=mat_type).petscmat
    A = assemble(a).petscmat
    ones = Function(V)
    ones.assign(1)
    row_sums = Cofunction(V.dual())
    bcs[0].zero(ones)
    with ones.dat.vec_ro as x, row_sums.dat.vec_wo as y:
        A.mult(x, y)
    bcs[0].zero(row_sums)
    with row_sums.dat.vec_rw as y:
        y.reciprocal()
        actual = D.getDiagonal()
        actual.axpy(-1, y)
        assert actual.norm() < 1E-12 * y.norm()


@pytest.mark.parallel([1, 3])
@pytest.mark.usefixtures("garbage_cleanup")
@pytest.mark.parametrize("lumped", [False, True])
def test_matrix_free_schur_complement_action(lumped):
    mesh = UnitIntervalMesh(6)
    V = FunctionSpace(mesh, "CG", 1)
    Q = FunctionSpace(mesh, "DG", 0)
    u = TrialFunction(V)
    v = TestFunction(V)
    p = TrialFunction(Q)
    q = TestFunction(Q)
    x = Function(Q)
    x.interpolate(SpatialCoordinate(mesh)[0])
    a = inner(u, v) * dx
    b = inner(p, v) * dx
    c = inner(u, q) * dx
    bcs = [DirichletBC(V, 0, 1)]
    D = DiagonalInverseMatrix(a, bcs=bcs, lumped=lumped)
    S = action(c, action(D, b))

    actual = assemble(action(assemble(S, mat_type="matfree"), x))
    expected = assemble(action(assemble(S, mat_type="aij"), x))
    with actual.dat.vec_rw as y, expected.dat.vec_ro as z:
        y.axpy(-1, z)
        assert y.norm() < 1e-12 * z.norm()
