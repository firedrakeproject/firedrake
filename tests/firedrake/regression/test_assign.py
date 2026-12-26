import gc
import weakref

from firedrake import *
from firedrake.assign import Assigner
import numpy as np
import pytest


def test_single_mesh_mixed_assign():
    """Assigning between functions on separately constructed but equivalent
    MixedFunctionSpaces should work and preserve values."""
    mesh = UnitSquareMesh(4, 4)
    V = VectorFunctionSpace(mesh, "CG", 1)
    W = FunctionSpace(mesh, "CG", 1)

    z = Function(MixedFunctionSpace([V, W]))
    z.subfunctions[0].assign(Constant((1.0, 2.0)))
    z.subfunctions[1].assign(3.0)

    w = Function(MixedFunctionSpace([V, W]))
    w.assign(z)

    assert np.allclose(w.subfunctions[0].dat.data_ro, [1.0, 2.0])
    assert np.allclose(w.subfunctions[1].dat.data_ro, 3.0)


@pytest.mark.parallel([1, 3])
def test_multiple_mesh_self_assign():
    mesh1 = UnitSquareMesh(2, 2)
    mesh2 = UnitSquareMesh(3, 3)
    V1 = FunctionSpace(mesh1, "CG", 1)
    V2 = FunctionSpace(mesh2, "CG", 1)
    W = V1 * V2

    u = Function(W)
    u.subfunctions[0].assign(1.0)
    u.subfunctions[1].assign(2.0)

    u.assign(2 * u)

    assert np.allclose(u.subfunctions[0].dat.data_ro, 2.0)
    assert np.allclose(u.subfunctions[1].dat.data_ro, 4.0)


@pytest.fixture(params=["scalar", "vector"])
def V(request):
    mesh = UnitSquareMesh(6, 6)
    if request.param == "scalar":
        return FunctionSpace(mesh, "CG", 2)
    else:
        return VectorFunctionSpace(mesh, "CG", 2)


@pytest.mark.parallel([1, 3])
def test_assign_subset_repeated(V):
    """Repeat an assignment over a subset with changed inputs and compare it,
    halos included, with the same assignment into a new function."""
    g = Function(V)
    h = Function(V)
    f = Function(V)
    bc = DirichletBC(V, 0, 1)
    for i in range(3):
        # Change only the owned values of g, so that its halo is out of date
        g.dat.data_wo[...] = np.arange(g.dat.data_ro.size).reshape(g.dat.data_ro.shape) + i
        h.assign(i + 1)
        f.assign(2 * g + h, subset=bc.node_set)

        expected = Function(V)
        expected.assign(2 * g + h, subset=bc.node_set)
        assert np.allclose(f.dat.data_ro_with_halos, expected.dat.data_ro_with_halos)
        assert np.allclose(f.dat.data_ro_with_halos[bc.nodes],
                           2 * g.dat.data_ro_with_halos[bc.nodes] + i + 1)

    # The expression is built again on every call, but the assignment is
    # reused, also for another function of the same space
    other = Function(V)
    assert (Assigner(f, 2 * g + h, bc.node_set)._assign_op.func
            is Assigner(other, 2 * h + g, bc.node_set)._assign_op.func)


def test_assign_subset_is_part_of_cache_key(V):
    """Assign the same expression over two subsets and check that the second
    call writes the second subset only."""
    g = Function(V).assign(1)
    f = Function(V)
    bc1 = DirichletBC(V, 0, 1)
    bc2 = DirichletBC(V, 0, 2)
    f.assign(2 * g, subset=bc1.node_set)
    f.assign(0)
    f.assign(2 * g, subset=bc2.node_set)

    only_bc1 = np.setdiff1d(bc1.nodes, bc2.nodes)
    assert np.allclose(f.dat.data_ro_with_halos[bc2.nodes], 2)
    assert np.allclose(f.dat.data_ro_with_halos[only_bc1], 0)


@pytest.mark.parametrize("subset", [False, True])
@pytest.mark.parametrize("temporary", ["assignee", "expression"])
def test_assign_does_not_keep_temporary_alive(V, subset, temporary):
    """Assign with a temporary function as the assignee or in the expression
    and check that no cache keeps the function or its data alive."""
    f = Function(V)
    g = Function(V).assign(1)
    subset = DirichletBC(V, 0, 1).node_set if subset else None
    tmp = Function(V).assign(1)
    if temporary == "assignee":
        tmp.assign(2 * g, subset=subset)
    else:
        f.assign(2 * tmp, subset=subset)
    refs = [weakref.ref(tmp), weakref.ref(tmp.dat), weakref.ref(tmp.dat.buffer)]
    del tmp
    gc.collect()
    assert all(ref() is None for ref in refs)


def test_assign_subset_shared_between_functions(V):
    """Assign the same expression with different functions of one space and
    check that each assignment uses its own functions."""
    bc = DirichletBC(V, 0, 1)
    fs = [Function(V) for _ in range(3)]
    gs = [Function(V).assign(i + 1) for i in range(3)]
    c = Function(V).assign(10)
    for f, g in zip(fs, gs):
        f.assign(c + 2 * g, subset=bc.node_set)
    for i, f in enumerate(fs):
        assert np.allclose(f.dat.data_ro_with_halos[bc.nodes], 10 + 2 * (i + 1))
        assert np.allclose(np.delete(f.dat.data_ro_with_halos, bc.nodes, axis=0), 0)


def test_cofunction_assign_subset_shared_between_dual_spaces(V):
    """Assign on a subset into cofunctions of separately built dual spaces and
    check that they share one assignment."""
    bc = DirichletBC(V, 0, 1)
    c1 = Cofunction(V.dual())
    c2 = Cofunction(V.dual())
    d = Cofunction(V.dual()).assign(1)
    assert (Assigner(c1, d, bc.node_set)._assign_op.func
            is Assigner(c2, d, bc.node_set)._assign_op.func)


def test_assign_repeated_sees_changed_constant_and_real():
    """Repeat an assignment that contains a Constant and a Real-space Function
    and check that every call uses their current values."""
    mesh = UnitSquareMesh(4, 4)
    V = FunctionSpace(mesh, "CG", 1)
    R = FunctionSpace(mesh, "R", 0)
    g = Function(V).assign(1)
    c = Constant(0)
    r = Function(R)
    f = Function(V)
    for i in range(3):
        c.assign(i)
        r.assign(10 * i)
        f.assign(g + c + r)
        assert np.allclose(f.dat.data_ro, 1 + 11 * i)


@pytest.mark.parallel(2)
@pytest.mark.parametrize("source_element", [lambda e: e, lambda e: e["facet"]], ids=["full", "facet"])
def test_assign_subset_selected_on_ghost(source_element):
    # Each rank owns one cell. Select the shared edge only on the rank
    # that holds a ghost copy of its nodes.
    distribution = {"partitioner_type": "simple", "overlap_type": (DistributedMeshOverlapType.NONE, 0)}
    mesh = UnitSquareMesh(2, 1, quadrilateral=True, distribution_parameters=distribution)
    V = FunctionSpace(mesh, "CG", 3)
    W = FunctionSpace(mesh, source_element(V.ufl_element()))
    x, y = SpatialCoordinate(mesh)
    source = Function(W).interpolate(1 + y)
    target = Function(V).assign(-1)
    ghosts = np.arange(target.dat.data_ro.size, target.dat.data_ro_with_halos.size)
    target.assign(source, subset=ghosts)
    expected = Function(V).interpolate(conditional(abs(x - 0.5) < 1e-12, 1 + y, -1))
    assert norm(target - expected) < 1e-12


@pytest.mark.parallel([1, 3])
@pytest.mark.parametrize("make_element", [
    pytest.param(lambda cell: FiniteElement("CG", cell, 3), id="scalar"),
    pytest.param(lambda cell: FiniteElement("RT", cell, 2), id="rt"),
    pytest.param(lambda cell: VectorElement("CG", cell, 3), id="vector"),
    pytest.param(lambda cell: TensorElement("CG", cell, 3, symmetry=True), id="symmetric"),
])
def test_assign_complementary_restrictions(make_element):
    mesh = UnitSquareMesh(2, 2)
    element = make_element(mesh.ufl_cell())
    V = FunctionSpace(mesh, element)
    I = FunctionSpace(mesh, element["interior"])
    F = FunctionSpace(mesh, element["facet"])
    f = Function(V)
    data = f.dat.data_wo
    data[:] = np.arange(1, data.size + 1).reshape(data.shape)
    interior = Function(I).assign(3 * f)
    facet = Function(F).assign(2 * f)
    target = Function(V).assign(-1)
    target.assign(2 * interior + 3 * facet)
    assert norm(target - 6 * f) < 1e-12


@pytest.mark.parallel([1, 3])
def test_assign_restricted_element_dual():
    mesh = UnitSquareMesh(2, 2)
    V = FunctionSpace(mesh, "CG", 3)
    F = FunctionSpace(mesh, V.ufl_element()["facet"])
    x, y = SpatialCoordinate(mesh)
    f = Function(V).interpolate(x + y)
    v = TestFunction(F)
    r = assemble(inner(1 + x, v) * dx)
    s = Cofunction(V.dual()).assign(r, allow_missing_dofs=True)
    trace = Function(F).interpolate(x + y)
    assert np.isclose(assemble(action(s, f)), assemble(action(r, trace)))


@pytest.mark.parallel([1, 3])
@pytest.mark.parametrize("quadrilateral", [False, True])
def test_assign_facet_nodes(quadrilateral):
    mesh = UnitSquareMesh(2, 2, quadrilateral=quadrilateral)
    V = FunctionSpace(mesh, "CG", 3)
    F = FunctionSpace(mesh, V.ufl_element()["facet"])
    x, y = SpatialCoordinate(mesh)
    expr = x**2 + 2*y
    f = Function(V).interpolate(expr)
    actual = Function(F).assign(f)
    expected = Function(F).interpolate(expr)
    assert norm(actual - expected) < 1e-12


@pytest.mark.parallel([1, 3])
def test_assign_cell_subset():
    mesh = UnitSquareMesh(4, 2, distribution_parameters={"overlap_type": (DistributedMeshOverlapType.NONE, 0)})
    x, y = SpatialCoordinate(mesh)
    DG0 = FunctionSpace(mesh, "DG", 0)
    marker = Function(DG0).interpolate(conditional(x < 0.5, 1, 0))
    mesh.mark_entities(marker, 7)
    V = VectorFunctionSpace(mesh, "CG", 2)
    expr = as_vector([x, 1 + y])
    source = Function(V).interpolate(expr)
    target = Function(V).assign(-1)
    target.assign(source, subset=7)
    expected = Function(V).interpolate(conditional(x <= 0.5, expr, as_vector([-1, -1])))
    assert norm(target - expected) < 1e-12
