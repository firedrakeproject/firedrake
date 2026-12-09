import pytest
import numpy as np
from firedrake import *
from firedrake.formmanipulation import split_form


@pytest.fixture(scope='module', params=[False, True])
def mesh(request):
    return UnitSquareMesh(2, 2, quadrilateral=request.param)


@pytest.fixture(scope='module', params=['cg1', 'cg2', 'dg0', 'dg1',
                                        'vcg1', 'vcg2', 'tcg1', 'tcg2'])
def function_space(request, mesh):
    """Generates function spaces for testing SLATE tensor assembly."""
    cg1 = FunctionSpace(mesh, "CG", 1)
    cg2 = FunctionSpace(mesh, "CG", 2)
    dg0 = FunctionSpace(mesh, "DG", 0)
    dg1 = FunctionSpace(mesh, "DG", 1)
    vcg1 = VectorFunctionSpace(mesh, "CG", 1)
    vcg2 = VectorFunctionSpace(mesh, "CG", 2)
    tcg1 = TensorFunctionSpace(mesh, "CG", 1)
    tcg2 = TensorFunctionSpace(mesh, "CG", 2)
    return {'cg1': cg1,
            'cg2': cg2,
            'dg0': dg0,
            'dg1': dg1,
            'vcg1': vcg1,
            'vcg2': vcg2,
            'tcg1': tcg1,
            'tcg2': tcg2}[request.param]


@pytest.fixture
def f(function_space):
    """Generate a Firedrake function given a particular function space."""
    f = Function(function_space)
    f_split = f.subfunctions
    x = SpatialCoordinate(function_space.mesh())

    # NOTE: interpolation of UFL expressions into mixed
    # function spaces is not yet implemented
    for fi in f_split:
        fs_i = fi.function_space()
        if fs_i.rank == 1:
            fi.interpolate(as_vector((x[0]*x[1],) * fs_i.value_size))
        elif fs_i.rank == 2:
            fi.interpolate(as_tensor([[x[0]*x[1] for i in range(fs_i.mesh().geometric_dimension)]
                                      for j in range(fs_i.rank)]))
        else:
            fi.interpolate(x[0]*x[1])
    return f


@pytest.fixture
def g(function_space):
    """Generates a Firedrake function given a particular function space."""
    g = Function(function_space)
    g_split = g.subfunctions
    x = SpatialCoordinate(function_space.mesh())

    # NOTE: interpolation of UFL expressions into mixed
    # function spaces is not yet implemented
    for gi in g_split:
        fs_i = gi.function_space()
        if fs_i.rank == 1:
            gi.interpolate(as_vector((x[0]*sin(x[1]),) * fs_i.value_size))
        elif fs_i.rank == 2:
            gi.interpolate(as_tensor([[x[0]*sin(x[1]) for i in range(fs_i.mesh().geometric_dimension)]
                                      for j in range(fs_i.rank)]))
        else:
            gi.interpolate(x[0]*sin(x[1]))
    return g


@pytest.fixture
def mass(function_space):
    """Generate a generic mass form."""
    u = TrialFunction(function_space)
    v = TestFunction(function_space)
    return inner(u, v) * dx


@pytest.fixture
def matrix_mixed_nofacet():
    mesh = UnitSquareMesh(2, 2)
    U = FunctionSpace(mesh, "RT", 1)
    V = FunctionSpace(mesh, "DG", 0)
    T = FunctionSpace(mesh, "HDiv Trace", 0)
    W = U * V * T
    u, p, lambdar = TrialFunctions(W)
    w, q, gammar = TestFunctions(W)

    return (inner(u, w)*dx + inner(p, q)*dx
            - inner(p, div(w))*dx + inner(div(u), q)*dx)


@pytest.fixture
def rank_one_tensor(mass, f):
    return Tensor(action(mass, f))


@pytest.fixture
def rank_two_tensor(mass):
    return Tensor(mass)


def test_tensor_action(mass, f):
    V = assemble(Tensor(mass) * AssembledVector(f))
    ref = assemble(action(mass, f))
    assert isinstance(V, Cofunction)
    assert np.allclose(V.dat.data, ref.dat.data, rtol=1e-14)


def test_sum_tensor_actions(mass, f, g):
    V = assemble(Tensor(mass) * AssembledVector(f)
                 + Tensor(0.5*mass) * AssembledVector(g))
    ref = assemble(action(mass, f) + action(0.5*mass, g))
    assert isinstance(V, Cofunction)
    assert np.allclose(V.dat.data, ref.dat.data, rtol=1e-14)


def test_assemble_vector(rank_one_tensor):
    V = assemble(rank_one_tensor)
    assert isinstance(V, Cofunction)
    assert np.allclose(V.dat.data, assemble(rank_one_tensor.form).dat.data, rtol=1e-14)


def test_assemble_matrix(rank_two_tensor):
    M = assemble(rank_two_tensor)
    assert np.allclose(M.M.values, assemble(rank_two_tensor.form).M.values, rtol=1e-14)


def test_assemble_vector_into_tensor(mesh):
    V = FunctionSpace(mesh, "DG", 1)
    v = TestFunction(V)
    f = Cofunction(V.dual())
    # Assemble a SLATE tensor into f
    f = assemble(Tensor(conj(v) * dx), tensor=f)
    # Assemble a different tensor into f
    f = assemble(Tensor(Constant(2) * conj(v) * dx), tensor=f)
    assert np.allclose(f.dat.data, 2*assemble(Tensor(conj(v) * dx)).dat.data, rtol=1e-14)


def test_assemble_scalar_multiplication(mesh):
    V = FunctionSpace(mesh, "DG", 1)
    v = TestFunction(V)
    tensor = Tensor(conj(v) * dx)
    reference = assemble(tensor).dat.data

    for scalar in (0, 0.5, 2):
        assert np.allclose(assemble(scalar * tensor).dat.data,
                           scalar * reference, rtol=1e-14)
        assert np.allclose(assemble(tensor * scalar).dat.data,
                           scalar * reference, rtol=1e-14)


def test_assemble_matrix_into_tensor(mesh):
    V = FunctionSpace(mesh, "DG", 0)
    u = TestFunction(V)
    v = TrialFunction(V)
    M = assemble(Tensor(inner(v, u) * dx))
    # Assemble a different SLATE tensor into M
    M = assemble(Tensor(Constant(2) * inner(v, u) * dx), tensor=M)
    assert np.allclose(M.M.values, 2*assemble(Tensor(inner(v, u) * dx)).M.values, rtol=1e-14)


def test_mixed_coefficient_matrix(mesh):
    V = FunctionSpace(mesh, "CG", 1)
    U = FunctionSpace(mesh, "DG", 0)
    W = V * U
    f = Function(W)
    f.assign(1)
    u = TrialFunction(V)
    v = TestFunction(V)
    T = Tensor(inner((f[0] + f[1]) * u, v) * dx)
    ref = assemble(inner((f[0] + f[1]) * u, v) * dx)

    assert np.allclose(assemble(T).M.values, ref.M.values, rtol=1e-14)


def test_mixed_coefficient_scalar(mesh):
    V = FunctionSpace(mesh, "DG", 0)
    W = V * V
    f = Function(W)
    g, h = f.subfunctions
    f.assign(1)
    assert np.allclose(assemble(Tensor((g + f[0] + h + f[1])*dx)), 4.0)


def test_nested_coefficients_matrix(mesh):
    V = VectorFunctionSpace(mesh, "CG", 1)
    U = FunctionSpace(mesh, "CG", 1)
    f = Function(U).assign(2.0)
    n = FacetNormal(mesh)

    def T(arg):
        k = Constant([0.0, 1.0])
        return k*inner(arg, k)

    u = TrialFunction(V)
    v = TestFunction(V)
    form = inner(f*u, v)*dx - inner(inner(u, n), div(T(v)))*ds
    A = Tensor(form)
    M = assemble(A)

    assert np.allclose(M.M.values, assemble(form).M.values, rtol=1e-14)


def test_mixed_argument_tensor(mesh):
    V = FunctionSpace(mesh, "CG", 1)
    U = FunctionSpace(mesh, "DG", 0)
    W = V * U
    sigma, _ = TrialFunctions(W)
    tau, _ = TestFunctions(W)
    T = Tensor(inner(sigma, tau) * dx)
    As = assemble(T)
    A = assemble(inner(sigma, tau) * dx)
    assert np.allclose(As.M.values, A.M.values)


def test_vector_subblocks(mesh):
    V = VectorFunctionSpace(mesh, "DG", 1)
    U = FunctionSpace(mesh, "DG", 1)
    T = FunctionSpace(mesh, "DG", 0)
    W = V * U * T
    x = SpatialCoordinate(mesh)
    q = Function(V).project(grad(sin(pi*x[0])*cos(pi*x[1])))
    p = Function(U).interpolate(-x[0]*exp(-x[1]**2))
    r = Function(T).assign(42.0)
    u, phi, eta = TrialFunctions(W)
    v, psi, nu = TestFunctions(W)

    K = Tensor(inner(u, v)*dx + inner(phi, psi)*dx + inner(eta, nu)*dx)
    F = Tensor(inner(q, v)*dx + inner(p, psi)*dx + inner(r, nu)*dx)
    E = K.inv * F
    _E = E.blocks
    items = [(_E[0], q), (_E[1], p), (_E[2], r)]

    for tensor, ref in items:
        assert np.allclose(assemble(tensor).dat.data, ref.dat.data, rtol=1e-14)


def test_matrix_subblocks(mesh):
    if mesh.ufl_cell() == quadrilateral:
        U = FunctionSpace(mesh, "RTCF", 1)
    else:
        U = FunctionSpace(mesh, "RT", 1)
    V = FunctionSpace(mesh, "DG", 0)
    T = FunctionSpace(mesh, "HDiv Trace", 0)
    n = FacetNormal(mesh)
    W = U * V * T
    u, p, lambdar = TrialFunctions(W)
    w, q, gammar = TestFunctions(W)

    A = Tensor(inner(u, w)*dx + inner(p, q)*dx
               - inner(p, div(w))*dx + inner(div(u), q)*dx
               + inner(lambdar('+'), jump(w, n=n))*dS
               + inner(jump(u, n=n), gammar('+'))*dS
               + inner(lambdar, gammar)*ds)

    # Test individual blocks
    indices = [(0, 0), (0, 1), (1, 0), (1, 1), (1, 2), (2, 1), (2, 2)]
    refs = dict(split_form(A.form))
    _A = A.blocks
    for x, y in indices:
        block = _A[x, y]
        ref = refs[x, y]
        if isinstance(ref, Form):
            assert np.allclose(assemble(block).M.values,
                               assemble(ref).M.values, rtol=1e-14)
        elif isinstance(ref, ZeroBaseForm):
            assert block.form == ref

    # Mixed blocks
    A0101 = _A[:2, :2]
    A1212 = _A[1:3, 1:3]

    _A0101 = A0101.blocks
    _A1212 = A1212.blocks

    # Block of blocks
    A0101_00 = _A0101[0, 0]
    A0101_11 = _A0101[1, 1]
    A0101_01 = _A0101[0, 1]
    A0101_10 = _A0101[1, 0]
    A1212_00 = _A1212[0, 0]
    A1212_11 = _A1212[1, 1]
    A1212_01 = _A1212[0, 1]
    A1212_10 = _A1212[1, 0]

    items = [(A0101_00, refs[(0, 0)]),
             (A0101_11, refs[(1, 1)]),
             (A0101_01, refs[(0, 1)]),
             (A0101_10, refs[(1, 0)]),
             (A1212_00, refs[(1, 1)]),
             (A1212_11, refs[(2, 2)]),
             (A1212_01, refs[(1, 2)]),
             (A1212_10, refs[(2, 1)])]

    # Test assembly of blocks of mixed blocks
    for block, ref in items:
        if isinstance(ref, Form):
            assert np.allclose(assemble(block).M.values,
                               assemble(ref).M.values, rtol=1e-14)
        elif isinstance(ref, ZeroBaseForm):
            assert block.form == ref


def test_diagonal(mass, matrix_mixed_nofacet):
    n, _ = Tensor(mass).shape

    # test vector built from diagonal
    res = assemble(Tensor(mass, diagonal=True)).dat.data
    ref = assemble(mass, diagonal=True).dat.data
    for r, d in zip(ref, res):
        assert np.allclose(r, d, rtol=1e-14)

    # test matrix built from diagonal
    res = assemble(DiagonalTensor(Tensor(mass))).M.values
    ref = assemble(mass, diagonal=True).dat.data
    ref = np.concatenate(ref) if len(np.shape(ref)) > 1 else ref  # vectorspace
    ref = np.concatenate(ref) if len(np.shape(ref)) > 1 else ref  # tensorspace
    assert np.allclose(ref, np.diag(res), rtol=1e-14)

    # test matrix built from diagonal for non mass matrix
    res2 = assemble(DiagonalTensor(Tensor(matrix_mixed_nofacet))).M.values
    ref2 = assemble(matrix_mixed_nofacet, diagonal=True).dat.data_ro
    assert np.allclose(ref2, np.diag(res2), rtol=1e-14)

    # test matrix built from diagonal
    # for a Slate expression on a non mass matrix
    A = Tensor(matrix_mixed_nofacet)
    res3 = assemble(DiagonalTensor(A+A)).M.values
    ref3 = assemble(matrix_mixed_nofacet+matrix_mixed_nofacet, diagonal=True).dat.data_ro
    assert np.allclose(ref3, np.diag(res3), rtol=1e-14)


@pytest.mark.parametrize("make_operator, make_diagonal", [
    pytest.param(lambda D: D, lambda m: m, id="diagonal"),
    pytest.param(lambda D: D.inv, lambda m: 1/m, id="inverse"),
])
def test_diagonal_tensor_from_assembled_vector_times_tensor(make_operator, make_diagonal):
    base = UnitSquareMesh(1, 1, quadrilateral=True)
    mesh = ExtrudedMesh(base, 2)
    V = FunctionSpace(mesh, "DQ", 0, vfamily="CG", vdegree=1)
    Q = FunctionSpace(mesh, "DQ", 0, vfamily="DG", vdegree=0)
    u = TrialFunction(V)
    v = TestFunction(V)
    q = TrialFunction(Q)
    one = Function(V).assign(1)
    # The row sums of the mass matrix, which differ at the dofs shared by two cells
    m = assemble(action(inner(u, v)*dx, one))
    P_form = inner(q, v)*dx

    D = DiagonalTensor(AssembledVector(m))
    res = assemble(make_operator(D) * Tensor(P_form)).M.values
    P = assemble(P_form).M.values
    ref = np.diag(make_diagonal(m.dat.data_ro)) @ P
    assert np.allclose(res, ref, rtol=1e-14)


def test_reciprocal(mesh):
    function_space = FunctionSpace(mesh, "DG", 0)
    # test reciprocal of vector built from diagonal
    # note: reciprocal does not commute with addition so one can only test DG
    u = TrialFunction(function_space)
    v = TestFunction(function_space)
    mass = inner(u, v) * dx
    res = assemble(Reciprocal(Tensor(mass, diagonal=True))).dat.data
    ref = assemble(mass, diagonal=True).dat.data
    for r, d in zip([1./d for d in ref], res):
        assert np.allclose(r, d, rtol=1e-14)

    # test inverse of matrix built from diagonal
    # for a Slate expression on a mass matrix
    A = Tensor(mass)
    res = assemble(DiagonalTensor(A+A).inv).M.values
    ref = [1./d for d in assemble(mass + mass, diagonal=True).dat.data]
    for r, d in zip(res, np.diag(ref)):
        assert np.allclose(r, d, rtol=1e-14)


def test_diagonal_of_zero_block():
    mesh = UnitIntervalMesh(3)
    V = FunctionSpace(mesh, "CG", 1)
    W = V * V
    u0, u1 = TrialFunctions(W)
    v0, v1 = TestFunctions(W)
    # The form has no (0, 0) block
    a = inner(u1, v0)*dx

    A = Tensor(a)
    res = assemble(DiagonalTensor(A.blocks[0, 0])).M.values
    assert np.allclose(res, np.zeros((V.dim(), V.dim())), rtol=1e-14)


@pytest.mark.parametrize("degree", (0, 1))
def test_nested_block(mesh, degree):
    V = FunctionSpace(mesh, "CG", degree+1)
    Q = FunctionSpace(mesh, "DG", degree, variant="integral")
    Z = V * Q

    v0, q0 = TestFunctions(Z)
    v1, q1 = TrialFunctions(Z)
    a = (inner(grad(v1), grad(v0)) * dx
         + inner(q1, v0) * dx
         + inner(v1, q0) * dx
         - inner(q1, q0) * dx
         )

    b = inner(q1, v0) * dx
    J = Tensor(a)
    D = Block(J, (1, 1))
    B = Block(Tensor(b), ((0, 1), 1))
    Jp = J - B * Inverse(D) * B.T

    expect = assemble(Jp, mat_type="nest").petscmat.getNestSubMatrix(0, 0)

    result = assemble(Block(Jp, (0, 0))).petscmat

    assert np.allclose(result[:, :], expect[:, :])


def test_slate_tensor_interp():
    mesh = UnitSquareMesh(2, 2)
    V = FunctionSpace(mesh, "CG", 2)
    W = FunctionSpace(mesh, "DG", 1)
    x, y = SpatialCoordinate(mesh)
    u = Function(V).interpolate(x**2 + y)
    w = TrialFunction(W)
    v = TestFunction(W)
    interpolation = interpolate(u, W)

    mass = Tensor(inner(w, v) * dx)
    actual = assemble(mass.inv * Tensor(inner(interpolation, v) * dx))

    interpolated = assemble(interpolation)
    expected = assemble(mass.inv * Tensor(inner(interpolated, v) * dx))
    assert np.allclose(actual.dat.data, expected.dat.data)


def test_slate_tensor_nonfusible_interp():
    source_mesh = UnitSquareMesh(1, 1)
    target_mesh = UnitSquareMesh(1, 1)
    V = FunctionSpace(source_mesh, "CG", 1)
    W = FunctionSpace(target_mesh, "CG", 1)
    v = TestFunction(W)
    form = inner(interpolate(Function(V), W), v) * dx(domain=target_mesh)

    with pytest.raises(MismatchingDomainError):
        assemble(Tensor(form))
