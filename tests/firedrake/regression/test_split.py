import pytest
from firedrake import *
from firedrake.formmanipulation import ExtractSubBlock
import ufl
import numpy as np


@pytest.mark.parametrize("shape,symmetry", [((2, 2), None), ((2, 2), True), ((2, 2, 2), None)],
                         ids=["unsymmetric", "symmetric", "rank3"])
@pytest.mark.parametrize("dual", [False, True], ids=["primal", "dual"])
def test_tensor_function_sub(shape, symmetry, dual):
    mesh = UnitSquareMesh(1, 1)
    V = TensorFunctionSpace(mesh, "CG", 1, shape=shape, symmetry=symmetry)
    if dual:
        V = V.dual()
    f = Cofunction(V) if dual else Function(V)
    n = V.block_size
    for k in range(n):
        view = f.sub(k)
        assert view.function_space() is V.sub(k)
        assert f.sub((k,)) is view
        view.assign(k + 1)
    assert np.allclose(f.dat.data_ro.reshape(-1, n), np.arange(1, n + 1))
    assert f.sub(range(n)) is f
    with pytest.raises(NotImplementedError):
        f.sub((0, n - 1))


def test_assemble_split_derivative():
    """Assemble the derivative of a form with a zero block."""
    mesh = UnitSquareMesh(1, 1)
    V1 = FunctionSpace(mesh, "BDM", 1, name="V")
    V2 = FunctionSpace(mesh, "DG", 0, name="P")
    W = V1 * V2

    x = Function(W)
    u, p = split(x)
    v, q = TestFunctions(W)

    F = (inner(u, v) + inner(p, v[1])) * dx

    assert assemble(derivative(F, x))


@pytest.mark.parallel([1, 2])
@pytest.mark.parametrize("mat_type", ["nest", "aij"])
def test_assemble_split_derivative_coefficient_tuple(mat_type):
    """Assemble the derivative of a form wrt a tuple of coefficients."""
    mesh = UnitSquareMesh(3, 3)
    V = FunctionSpace(mesh, "CG", 1)
    Q = FunctionSpace(mesh, "CG", 2)
    W = V * Q * V
    x = SpatialCoordinate(mesh)
    u = Function(V).interpolate(1 + x[0])
    p = Function(Q).interpolate(2 + x[0]*x[1])
    v, q, r = TestFunctions(W)
    du, dp, _ = TrialFunctions(W)

    F = inner(u*p, v)*dx + inner(p, q)*dx + inner(u, r)*dx
    # The last column has a zero direction for both coefficients
    J = ufl.derivative(F, (u, p), (du, dp))
    J_ref = inner(du*p + u*dp, v)*dx + inner(dp, q)*dx + inner(du, r)*dx

    actual = assemble(J, mat_type=mat_type).petscmat
    expected = assemble(J_ref, mat_type=mat_type).petscmat
    if mat_type == "nest":
        blocks = [(actual.getNestSubMatrix(i, j), expected.getNestSubMatrix(i, j))
                  for i, j in np.ndindex(3, 3)]
    else:
        blocks = [(actual, expected)]
    for A, B in blocks:
        A.axpy(-1, B, structure=PETSc.Mat.Structure.DIFFERENT_NONZERO_PATTERN)
        assert A.norm(PETSc.NormType.NORM_FROBENIUS) < 1e-12


@pytest.mark.skipif(utils.complex_mode, reason="The derivative of u*p*dx does not conjugate the test function.")
@pytest.mark.parallel([1, 2])
def test_assemble_split_gradient_coefficient_tuple():
    """Assemble the gradient of a functional wrt a tuple of coefficients."""
    mesh = UnitSquareMesh(3, 3)
    V = FunctionSpace(mesh, "CG", 1)
    Q = FunctionSpace(mesh, "CG", 2)
    W = V * Q
    x = SpatialCoordinate(mesh)
    u = Function(V).interpolate(1 + x[0])
    p = Function(Q).interpolate(2 + x[0]*x[1])
    v, q = TestFunctions(W)

    dG = ufl.derivative(u*p*dx, (u, p), (v, q))
    dG_ref = (v*p + u*q)*dx

    actual = assemble(dG)
    expected = assemble(dG_ref)
    for a, e in zip(actual.subfunctions, expected.subfunctions):
        assert np.allclose(a.dat.data_ro, e.dat.data_ro)


def test_function_split_raises():
    mesh = UnitSquareMesh(1, 1)
    V = FunctionSpace(mesh, "DG", 0)

    W = V*V

    f = Function(W)

    u, p = f.subfunctions

    phi = u*dx + p*dx

    with pytest.raises(ValueError):
        derivative(phi, f)


@pytest.mark.skipif(utils.complex_mode, reason="u**2 not complex Gateaux differentiable.")
def test_split_function_derivative():
    mesh = UnitSquareMesh(1, 1)
    V = FunctionSpace(mesh, "DG", 0)

    W = V*V

    f = Function(W)

    u, p = f.subfunctions

    f.assign(1)

    phi = u**2*dx + p*dx

    actual = assemble(derivative(phi, u))
    expect = assemble(2*conj(TestFunction(V))*dx)

    assert np.allclose(actual.dat.data_ro, expect.dat.data_ro)

    actual = assemble(derivative(derivative(phi, u), u))
    expect = assemble(2 * inner(TrialFunction(V), TestFunction(V)) * dx)

    assert np.allclose(actual.M.values, expect.M.values)


@pytest.mark.skipif(utils.complex_mode, reason="inner(grad(u), grad(u)) not complex Gateaux differentiable.")
def test_assemble_split_mixed_derivative():
    """Assemble the derivative of a form wrt part of mixed function."""
    mesh = UnitSquareMesh(1, 1)
    V1 = FunctionSpace(mesh, "P", 1)
    W = V1 * V1

    x = Function(W)
    u, p = split(x)
    v, q = TestFunctions(W)

    I = 0.5*inner(grad(u), grad(u))*dx
    F = derivative(I, u, v)
    J = derivative(F, u, TrialFunctions(W)[0])

    x.sub(0).interpolate(SpatialCoordinate(mesh)[0])

    actual = assemble(F)
    expect = assemble(inner(grad(u), grad(v))*dx)

    assert np.allclose(actual.dat.data_ro, expect.dat.data_ro)

    actual = assemble(J, mat_type="aij")
    u_trial, _ = TrialFunctions(W)
    expect = assemble(inner(grad(u_trial), grad(v))*dx, mat_type="aij")

    assert np.allclose(actual.M.values, expect.M.values)


def test_split_coordinate_derivative():
    mesh = UnitSquareMesh(1, 1)
    V = FunctionSpace(mesh, "P", 1)
    Q = FunctionSpace(mesh, "DP", 0)
    W = V*Q
    v = TestFunction(W)
    w = Function(W)
    x = SpatialCoordinate(mesh)
    J = derivative(inner(v, w)*dx, x)
    splitter = ExtractSubBlock()

    J00 = splitter.split(J, (0, 0))
    expect = derivative(inner(as_vector([TestFunction(V), 0]), w)*dx, x)

    assert J00.signature() == expect.signature()


def test_split_coefficient_not_argument():
    mesh = UnitSquareMesh(1, 1)
    V = FunctionSpace(mesh, "P", 1)
    Q = FunctionSpace(mesh, "DP", 0)
    W = V*Q
    w = Function(W)
    wr = Function(W)
    J = derivative(derivative(inner(grad(w), grad(w))*dx, w), w, wr)
    splitter = ExtractSubBlock()

    J00 = splitter.split(J, (0, 0))

    expect = derivative(derivative(inner(grad(w), grad(w))*dx,
                                   w,
                                   as_vector([TestFunction(V), 0])),
                        w, wr)
    assert J00.signature() == expect.signature()


@pytest.mark.parallel([1, 3])
def test_split_adjoint_action():
    V = FunctionSpace(UnitSquareMesh(4, 4), "CG", 1)
    W = V * V
    u, _ = TrialFunctions(W)
    c = Cofunction(V.dual()).assign(1)
    F = action(adjoint(interpolate(u, V)), c)
    splitter = ExtractSubBlock()

    F0 = splitter.split(F, (0,))
    assert F0.arguments() == (TestFunction(V),)
    actual = assemble(F0)
    expected = assemble(interpolate(TestFunction(V), c))
    assert np.allclose(actual.dat.data_ro, expected.dat.data_ro)

    F1 = splitter.split(F, (1,))
    assert F1 == 0
    assert F1.arguments() == (TestFunction(V),)


@pytest.mark.parallel([1, 3])
def test_split_action_composition():
    mesh = UnitSquareMesh(4, 4)
    V = FunctionSpace(mesh, "CG", 1)
    Q = FunctionSpace(mesh, "CG", 2)
    W = V * Q
    u, p = TrialFunctions(W)
    I = interpolate(as_vector((u + p, 2*u + 3*p)), W)
    mass = inner(TrialFunction(W), TestFunction(W))*dx
    A = action(adjoint(I), action(mass, I))
    matrix = assemble(A, mat_type="aij").petscmat
    ises = W.field_ises
    splitter = ExtractSubBlock()

    for i, j in np.ndindex(2, 2):
        block = splitter.split(A, (i, j))
        assert block.arguments() == (TestFunction(W[i].collapse()), TrialFunction(W[j].collapse()))
        actual = assemble(block, mat_type="aij").petscmat
        expected = matrix.createSubMatrix(ises[i], ises[j])
        actual.axpy(-1, expected, structure=PETSc.Mat.Structure.DIFFERENT_NONZERO_PATTERN)
        assert actual.norm(PETSc.NormType.NORM_FROBENIUS) < 1e-12


@pytest.mark.parallel([1, 2])
@pytest.mark.parametrize("cofunction", [True, False])
def test_split_duplicate_mixed_spaces(cofunction):
    mesh = UnitSquareMesh(2, 2)
    V = VectorFunctionSpace(mesh, "CG", 2)
    Q = FunctionSpace(mesh, "CG", 1)
    W = V * Q * V * Q
    expected = Function(W)
    for i, sub in enumerate(expected.subfunctions):
        sub.assign(i + 1)

    w = Function(W)
    u0, p0, u1, p1 = split(w)
    v0, q0, v1, q1 = TestFunctions(W)
    F = (inner(u0, v0) + inner(grad(u0), grad(v0)) - inner(p0, div(v0)) + inner(div(u0), q0)
         + inner(u1, v1) + inner(grad(u1), grad(v1)) - inner(p1, div(v1)) + inner(div(u1), q1)) * dx
    forcing = replace(F, {w: expected})
    if cofunction:
        forcing = assemble(forcing)
    F -= forcing

    splitter = ExtractSubBlock()
    blocks = [splitter.split(F, (fields,)) for fields in ((0, 1), (2, 3))]
    W_01, W_23 = [block.arguments()[0].function_space() for block in blocks]
    assert W_01 != W_23
    assert len({W_01, W_23}) == 2
    assert TestFunction(W_01) != TestFunction(W_23)

    w.assign(expected)
    for block in blocks:
        residual = assemble(block)
        with residual.dat.vec_ro as vec:
            assert vec.norm() < 1e-10
