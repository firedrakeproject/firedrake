import pytest
import numpy as np
import pyop3 as op3
from pytest_mpi.parallel_assert import parallel_assert
from firedrake import *
from firedrake.assemble import TwoFormAssembler
from firedrake.utils import ScalarType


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
    x = SpatialCoordinate(fs.mesh())[0]
    return Function(fs, name="f").interpolate(as_tensor(np.full(fs.value_shape, x)))


@pytest.fixture
def one(fs):
    return Function(fs, name="one").interpolate(Constant(np.ones(fs.value_shape)))


@pytest.fixture
def M(fs):
    uhat = TrialFunction(fs)
    v = TestFunction(fs)
    return inner(uhat, v) * dx


def test_one_form(M, f):
    one_form = assemble(action(M, f))
    assert isinstance(one_form, Cofunction)
    for f in one_form.subfunctions:
        if f.function_space().rank == 2:
            assert abs(f.dat.data.sum() - 0.5*sum(f.function_space().shape)) < 1.0e-12
        else:
            assert abs(f.dat.data.sum() - 0.5*f.function_space().value_size) < 1.0e-12


def test_zero_form(M, f, one):
    zero_form = assemble(action(action(M, f), one))
    assert isinstance(zero_form, ScalarType.type)
    assert abs(zero_form - 0.5 * np.prod(f.ufl_shape)) < 1.0e-12


def test_assemble_with_tensor(mesh):
    V = FunctionSpace(mesh, "CG", 1)
    v = TestFunction(V)
    L = conj(v) * dx
    f = Cofunction(V.dual())
    # Assemble a form into f
    f = assemble(L, tensor=f)
    # Assemble a different form into f
    f = assemble(Constant(2)*L, tensor=f)
    # Make sure we get the result of the last assembly
    assert np.allclose(f.dat.data, 2*assemble(L).dat.data, rtol=1e-14)


def test_assemble_mat_with_tensor(mesh):
    V = FunctionSpace(mesh, "DG", 0)
    u = TrialFunction(V)
    v = TestFunction(V)
    a = inner(u, v) * dx
    M = assemble(a)
    # Assemble a different form into M
    M = assemble(Constant(2)*a, tensor=M)
    # Make sure we get the result of the last assembly
    assert np.allclose(M.M.values, 2*assemble(a).M.values, rtol=1e-14)


@pytest.mark.skipcomplex
def test_mat_nest_real_block_assembler_correctly_reuses_tensor(mesh):
    V = FunctionSpace(mesh, "CG", 1)
    R = FunctionSpace(mesh, "R", 0)
    W = V * R

    u = TrialFunction(W)
    v = TestFunction(W)
    a = inner(v, u) * dx

    assembler = TwoFormAssembler(a, mat_type="nest")
    A1 = assembler.assemble()
    A2 = assembler.assemble(tensor=A1)

    assert A2.M is A1.M


@pytest.mark.parallel
@pytest.mark.parametrize("shape,mat_type", [("scalar", "is"), ("vector", "is"), ("mixed", "is"),
                                            ("mixed_blocks", "is"), ("mixed", "nest")])
@pytest.mark.parametrize("dirichlet_bcs", [False, True])
def test_assemble_matis(mesh, shape, mat_type, dirichlet_bcs):
    if shape == "scalar":
        V = FunctionSpace(mesh, "CG", 1)
    elif shape == "vector":
        V = VectorFunctionSpace(mesh, "CG", 1, dim=3)
    elif shape == "mixed":
        V = VectorFunctionSpace(mesh, "CG", 1)
        Q = FunctionSpace(mesh, "CG", 1)
        V = V * Q
    elif shape == "mixed_blocks":
        # The blocked subspace comes second, so that it starts at a degree of freedom
        # of the mixed space that is not a multiple of its own block size.
        V = FunctionSpace(mesh, "CG", 2)
        Q = VectorFunctionSpace(mesh, "CG", 1, dim=3)
        V = V * Q
    else:
        raise ValueError(f"Unrecognized shape {shape}.")

    if V.value_size == 1:
        A = 1
    else:
        n = V.value_size
        A = as_matrix((2*np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)).tolist())

    u = TrialFunction(V)
    v = TestFunction(V)
    a = inner(A * grad(u), grad(v))*dx
    if dirichlet_bcs:
        subspaces = [V] if len(V) == 1 else [V.sub(i) for i in range(len(V))]
        components = []
        for i, Vi in enumerate(subspaces):
            if Vi.block_size == 1:
                components.append(Vi)
            else:
                components.extend(Vi.sub(j) for j in range(Vi.block_size))

        assert len(components) == V.value_size
        bcs = [DirichletBC(components[i], 0, (i % 4+1, (i+2) % 4+1)) for i in range(len(components))]
    else:
        bcs = None

    aij_ref = assemble(a, bcs=bcs, mat_type="aij").petscmat
    ais = assemble(a, bcs=bcs, mat_type=mat_type, sub_mat_type="is").petscmat

    aij = PETSc.Mat()
    if ais.type == "nest":
        blocks = []
        for i in range(len(V)):
            row = []
            for j in range(len(V)):
                bis = ais.getNestSubMatrix(i, j)
                if i == j:
                    assert bis.type == "is"
                    bij = PETSc.Mat()
                    bis.convert("aij", bij)
                else:
                    bij = bis
                row.append(bij)
            blocks.append(row)
        anest = PETSc.Mat()
        anest.createNest(blocks,
                         isrows=V.field_ises,
                         iscols=V.field_ises,
                         comm=ais.comm)
        anest.convert("aij", aij)
    else:
        assert ais.type == "is"
        ais.convert("aij", aij)

    aij_ref.axpy(-1, aij)
    ind, iptr, values = aij_ref.getValuesCSR()
    parallel_assert(np.allclose(values, 0))


@pytest.mark.parallel
def test_assemble_matis_nest_local_rows(mesh):
    V = FunctionSpace(mesh, "CG", 1)
    Z = V * V
    u0, u1 = TrialFunctions(Z)
    v0, v1 = TestFunctions(Z)
    # The integrals of the off-diagonal blocks cover more degrees of freedom
    # than the integrals of the diagonal blocks.
    a = inner(u0, v0) * ds(1) + inner(u1, v1) * ds(1) + inner(u1, v0) * dx + inner(u0, v1) * dx
    A = assemble(a, mat_type="nest", sub_mat_type="is").petscmat
    # Each row of the local matrix of each diagonal block must contain one or
    # more nonzero entries.
    for i in range(len(Z)):
        local_mat = A.getNestSubMatrix(i, i).getISLocalMat()
        indptr, _ = local_mat.getRowIJ()
        parallel_assert(np.all(np.diff(indptr) > 0))


@pytest.mark.parallel([1, 3])
@pytest.mark.parametrize("mat_type", ["aij", "is"])
def test_assemble_bcs_outside_integral(mesh, mat_type):
    V = FunctionSpace(mesh, "CG", 1)
    u = TrialFunction(V)
    v = TestFunction(V)
    # The integral is only over boundary 1. Thus it does not cover most of the
    # nodes of the boundary condition on boundary 3.
    bc = DirichletBC(V, 0, 3)
    A = assemble(inner(u, v) * ds(1), bcs=bc, mat_type=mat_type).petscmat
    aij = PETSc.Mat()
    A.convert("aij", aij)
    diagonal = aij.getDiagonal().array_r
    # The owned nodes come before the ghost nodes in the local numbering.
    owned_nodes = bc.nodes[bc.nodes < diagonal.size]
    parallel_assert(np.allclose(diagonal[owned_nodes], 1))


def test_assemble_diagonal(mesh):
    V = FunctionSpace(mesh, "P", 3)
    u = TrialFunction(V)
    v = TestFunction(V)
    a = inner(u, v)*dx
    M = assemble(a, mat_type="aij")
    Mdiag = assemble(a, diagonal=True)
    assert np.allclose(M.petscmat.getDiagonal().array_r, Mdiag.dat.data_ro)


def test_assemble_diagonal_bcs(mesh):
    V = FunctionSpace(mesh, "P", 3)
    u = TrialFunction(V)
    v = TestFunction(V)
    bc = DirichletBC(V, 0, (1, 4))
    a = inner(grad(u), grad(v))*dx
    M = assemble(a, mat_type="aij", bcs=bc)
    Mdiag = assemble(a, bcs=bc, diagonal=True)
    assert np.allclose(M.petscmat.getDiagonal().array_r, Mdiag.dat.data_ro)


def test_zero_bc_nodes(mesh):
    V = FunctionSpace(mesh, "P", 3)
    x, y = SpatialCoordinate(mesh)
    f = Function(V).interpolate(sin(x + y))
    v = TestFunction(V)
    bcs = [DirichletBC(V, 1.0, 1), DirichletBC(V, 2.0, 3)]
    a = inner(grad(f), grad(v))*dx

    b1 = assemble(a)
    for bc in bcs:
        bc.zero(b1)
    b2 = assemble(a, bcs=bcs, zero_bc_nodes=True)
    assert np.allclose(b1.dat.data, b2.dat.data)


@pytest.mark.parametrize("measure", [dx, ds])
def test_assemble_vanishing_zero_form(mesh, measure):
    # regression test for firedrake issue #3598
    result = assemble(0 * measure(domain=mesh))
    assert isinstance(result, ScalarType.type)
    assert result == 0


@pytest.mark.xfail(reason="Assembler caching not currently supported for zero forms")
def test_zero_form_assembler_cache(mesh):
    from firedrake.assemble import _FORM_CACHE_KEY

    V = FunctionSpace(mesh, "CG", 1)
    v = TestFunction(V)
    f = Function(V)
    zero_form = action(conj(v)*dx, f)

    assert _FORM_CACHE_KEY not in zero_form._cache.keys()

    assemble(zero_form)
    assert len(zero_form._cache[_FORM_CACHE_KEY]) == 1

    # changing form_compiler_parameters should increase the cache size
    assemble(zero_form, form_compiler_parameters={"quadrature_degree": 2})
    assert len(zero_form._cache[_FORM_CACHE_KEY]) == 2


def test_one_form_assembler_cache(mesh):
    from firedrake.assemble import _FORM_CACHE_KEY

    V = FunctionSpace(mesh, "CG", 1)
    v = TestFunction(V)
    L = conj(v) * dx

    assert _FORM_CACHE_KEY not in L._cache.keys()

    assemble(L)
    assert len(L._cache[_FORM_CACHE_KEY]) == 1

    # changing tensor should not increase the cache size
    tensor = Cofunction(V.dual())
    assemble(L, tensor=tensor)
    assert len(L._cache[_FORM_CACHE_KEY]) == 1

    # changing bcs should increase the cache size
    bc = DirichletBC(V, 0, (1, 4))
    assemble(L, bcs=bc)
    assert len(L._cache[_FORM_CACHE_KEY]) == 2

    # changing form_compiler_parameters should increase the cache size
    assemble(L, form_compiler_parameters={"quadrature_degree": 2})
    assert len(L._cache[_FORM_CACHE_KEY]) == 3

    # changing zero_bc_nodes should increase the cache size
    assemble(L, zero_bc_nodes=False)
    assert len(L._cache[_FORM_CACHE_KEY]) == 4


def standalone_cofunction(V):
    return Cofunction(V.dual())


def first_subfunction(V):
    W = V * V
    w = Cofunction(W.dual())
    return w.subfunctions[0]


def second_subfunction(V):
    W = V * V
    w = Cofunction(W.dual())
    return w.subfunctions[1]


@pytest.mark.parallel([1, 3])
@pytest.mark.parametrize("make_tensor", [standalone_cofunction, first_subfunction, second_subfunction])
@pytest.mark.parametrize("make_previous_tensor", [standalone_cofunction, first_subfunction, second_subfunction])
def test_assemble_one_form_into_tensor_after_another_tensor(mesh, make_previous_tensor, make_tensor):
    x, y = SpatialCoordinate(mesh)
    V = FunctionSpace(mesh, "CG", 2)
    v = TestFunction(V)
    L = inner(1 + x*y, v) * dx
    previous_tensor = make_previous_tensor(V)
    tensor = make_tensor(V)
    assemble(L, tensor=previous_tensor)
    assemble(L, tensor=tensor)
    # The basis functions sum to one, so the entries sum to the integral of 1 + x*y
    with tensor.dat.vec_ro as vec:
        assert np.isclose(vec.sum(), 1.25)


@pytest.mark.parallel([1, 3])
def test_assemble_one_form_into_subfunction_leaves_other_subfunction_zero(mesh):
    x, y = SpatialCoordinate(mesh)
    V = FunctionSpace(mesh, "CG", 2)
    W = V * V
    v = TestFunction(V)
    L = inner(1 + x*y, v) * dx
    c = Cofunction(V.dual())
    w = Cofunction(W.dual())
    assemble(L, tensor=c)
    assemble(L, tensor=w.subfunctions[1])
    with w.subfunctions[0].dat.vec_ro as vec:
        assert vec.norm() == 0


@pytest.mark.parallel([1, 3])
def test_assemble_one_form_without_tensor_after_subfunction(mesh):
    x, y = SpatialCoordinate(mesh)
    V = FunctionSpace(mesh, "CG", 2)
    W = V * V
    v = TestFunction(V)
    L = inner(1 + x*y, v) * dx
    w = Cofunction(W.dual())
    assemble(L, tensor=w.subfunctions[1])
    c = assemble(L)
    # The basis functions sum to one, so the entries sum to the integral of 1 + x*y
    with c.dat.vec_ro as vec:
        assert np.isclose(vec.sum(), 1.25)


@pytest.mark.parallel([1, 3])
def test_assemble_interpolate_into_subfunction_after_function(mesh):
    x, y = SpatialCoordinate(mesh)
    V = FunctionSpace(mesh, "CG", 2)
    W = V * V
    expr = interpolate(1 + x*y, V)
    f = Function(V)
    w = Function(W)
    assemble(expr, tensor=f)
    assemble(expr, tensor=w.subfunctions[1])
    # 1 + x*y is in the CG2 space, so the interpolation is exact
    assert errornorm(1 + x*y, w.subfunctions[1]) < 1e-12


@pytest.mark.xfail(reason="Assembler caching not currently supported for two forms")
def test_two_form_assembler_cache(mesh):
    from firedrake.assemble import _FORM_CACHE_KEY

    V = FunctionSpace(mesh, "CG", 1)
    u = TrialFunction(V)
    v = TestFunction(V)
    a = inner(grad(u), grad(v))*dx

    assert _FORM_CACHE_KEY not in a._cache.keys()

    M = assemble(a)
    assert len(a._cache[_FORM_CACHE_KEY]) == 1

    # changing tensor should not increase the cache size
    assemble(a, tensor=M.copy())
    assert len(a._cache[_FORM_CACHE_KEY]) == 1

    # changing mat_type should not increase the cache size
    assemble(a, mat_type="nest")
    assert len(a._cache[_FORM_CACHE_KEY]) == 1

    # changing bcs should increase the cache size
    bc = DirichletBC(V, 0, (1, 4))
    assemble(a, bcs=bc)
    assert len(a._cache[_FORM_CACHE_KEY]) == 2

    # specifying diagonal should increase the cache size
    assemble(a, diagonal=True)
    assert len(a._cache[_FORM_CACHE_KEY]) == 3

    # changing form_compiler_parameters should increase the cache size
    assemble(a, form_compiler_parameters={"quadrature_degree": 2})
    assert len(a._cache[_FORM_CACHE_KEY]) == 4


def test_assemble_only_valid_with_floats(mesh):
    V = FunctionSpace(mesh, "CG", 1)
    f = Function(V, dtype=np.int32)
    u = TrialFunction(V)
    v = TestFunction(V)
    a = dot(f*u, v) * dx
    with pytest.raises(ValueError):
        assemble(a)


def test_assemble_mixed_function_sparse():
    mesh = UnitSquareMesh(1, 1)
    V0 = FunctionSpace(mesh, "CG", 1)
    V = V0 * V0 * V0 * V0 * V0 * V0 * V0 * V0
    f = Function(V)
    f.sub(1).interpolate(Constant(2.0))
    f.sub(4).interpolate(Constant(3.0))
    v = assemble((inner(f[1], f[1]) + inner(f[4], f[4])) * dx)
    assert np.allclose(v, 13.0)


def test_3125():
    # see https://github.com/firedrakeproject/firedrake/issues/3125
    mesh = UnitSquareMesh(3, 3)
    V = VectorFunctionSpace(mesh, "CG", 2)
    W = FunctionSpace(mesh, "CG", 1)
    Z = MixedFunctionSpace([V, W])
    z = Function(Z)
    u, p = split(z)
    tst = TestFunction(Z)
    v, q = split(tst)
    d = Function(W)
    F = inner(z, tst)*dx + inner(u, v)/(d+p)*dx(2, degree=10)
    # should run without error
    solve(F == 0, z)


@pytest.mark.xfail(reason="Arguments on vector-valued R spaces are not supported")
def test_assemble_vector_rspace_one_form(mesh):
    V = VectorFunctionSpace(mesh, "Real", 0, dim=2)
    u = Function(V)
    U = inner(u, u)*dx
    L = derivative(U, u)
    assemble(L)


def test_assemble_sparsity_no_redundant_entries():
    mesh = UnitSquareMesh(2, 2, quadrilateral=True)
    V = FunctionSpace(mesh, "CG", 1)
    W = V * V * V
    u = TrialFunction(W)
    v = TestFunction(W)
    A = assemble(inner(u, v) * dx, mat_type="nest")
    for i in range(len(W)):
        for j in range(len(W)):
            if i != j:
                assert np.allclose(A.petscmat.getNestSubMatrix(i, j).getRowSum(), 0)


def test_assemble_sparsity_diagonal_entries_for_bc():
    mesh = UnitSquareMesh(1, 1, quadrilateral=True)
    V = FunctionSpace(mesh, "CG", 1)
    W = V * V
    u = TrialFunction(W)
    v = TestFunction(W)
    bc = DirichletBC(W.sub(1), 0, "on_boundary")
    A = assemble(inner(u[1], v[0]) * dx, bcs=[bc], mat_type="nest")
    # Make sure that diagonals are allocated.
    assert np.allclose(A.petscmat.getNestSubMatrix(1, 1).getRowSum(), 1)


def test_assemble_reuses_sparsity(monkeypatch):
    # Count the sparsities that are built
    make_sparsity = op3.Mat.sparsity
    nbuilt = []

    def counted_make_sparsity(*args, **kwargs):
        nbuilt.append(1)
        return make_sparsity(*args, **kwargs)

    monkeypatch.setattr(op3.Mat, "sparsity", counted_make_sparsity)

    mesh = UnitSquareMesh(3, 3)
    V = FunctionSpace(mesh, "DG", 1)
    u = TrialFunction(V)
    v = TestFunction(V)
    A = assemble(inner(u, v) * dx)
    assert len(nbuilt) == 1

    # A different form with the same pattern reuses the sparsity
    B = assemble(2 * inner(u, v) * dx)
    assert len(nbuilt) == 1
    assert np.allclose(B.M.values, 2 * A.M.values)

    # The matrices do not share their values
    A.petscmat.zeroEntries()
    assert not np.allclose(B.M.values, 0)

    # Interior facet integrals need a new sparsity
    C = assemble(inner(jump(u), jump(v)) * dS)
    assert len(nbuilt) == 2
    assert C.petscmat.getInfo()["nz_allocated"] > B.petscmat.getInfo()["nz_allocated"]


@pytest.mark.skipcomplex
def test_assemble_power_zero_minmax():
    mesh = UnitSquareMesh(1, 1)
    V = FunctionSpace(mesh, "CG", 1)
    f = Function(V).assign(1.)
    g = Function(V).assign(2.)
    assert assemble(zero()**min_value(f, g) * dx) == 0.0
    assert assemble(zero()**max_value(f, g) * dx) == 0.0


def test_split_subdomain_ids():
    mesh = UnitSquareMesh(1, 1)
    q = Function(FunctionSpace(mesh, "DG", 0), dtype=int)
    q.dat.data[1] = 1
    rmesh = RelabeledMesh(mesh, (q,), (1,))

    V = FunctionSpace(rmesh, "DG", 0)
    Z = V * V
    v0, v1 = TestFunctions(Z)

    a = assemble(conj(v0)*dx + conj(v1)*dx)
    b = assemble(conj(v0)*dx + conj(v1)*dx(1))

    assert (a.dat[Z._labels[0]].data == b.dat[Z._labels[0]].data).all()
    assert b.dat[Z._labels[1]].data[0] == 0.0
    assert b.dat[Z._labels[1]].data[1] == a.dat[Z._labels[1]].data[1]


def test_assemble_tensor_empty_shape(mesh):
    W = TensorFunctionSpace(mesh, "CG", 1, shape=())
    w = Function(W).assign(1)
    result = assemble(inner(w, w)*dx)

    V = FunctionSpace(mesh, "CG", 1)
    v = Function(V).assign(1)
    expected = assemble(inner(v, v)*dx)
    assert np.allclose(result, expected)


@pytest.mark.parametrize("coefficient", [False, True], ids=["Expr", "Function"])
def test_cell_avg(coefficient):
    mesh = UnitSquareMesh(3, 3)
    x = SpatialCoordinate(mesh)
    expr = dot(x, x) ** 2
    if coefficient:
        V = FunctionSpace(mesh, "CG", 4)
        expr = Function(V).interpolate(expr)

    result = assemble(inner(cell_avg(expr), expr) * dx)

    Q = FunctionSpace(mesh, "DG", 0)
    p = Function(Q)
    p.project(expr)
    expect = assemble(inner(p, expr) * dx)
    assert np.isclose(result, expect)


def test_cell_avg_mfs():
    mesh = UnitSquareMesh(3, 3)
    V = VectorFunctionSpace(mesh, "CG", 2)
    Q = FunctionSpace(mesh, "DG", 0)
    Z = MixedFunctionSpace([V, Q])
    z = Function(Z)
    usub, psub = z.subfunctions
    usub.interpolate(SpatialCoordinate(mesh))
    psub.interpolate(Constant(1))

    expect = 6
    result1 = assemble(inner(cell_avg(div(usub)), psub + div(usub))*dx)
    assert np.isclose(result1, expect)

    # This fails if do_replace_functions=True in entity_avg in tscf/ufl_utils.py
    u, p = split(z)
    result2 = assemble(inner(cell_avg(div(u)), p + div(u))*dx)
    assert np.isclose(result2, expect)
