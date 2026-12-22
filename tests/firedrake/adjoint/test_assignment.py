import operator

import pytest

from firedrake import *
from firedrake.adjoint import *
from checkpoint_schedules import SingleMemoryStorageSchedule

from numpy.testing import assert_approx_equal, assert_allclose
from pytest_mpi.parallel_assert import parallel_assert


@pytest.fixture(autouse=True)
def autouse_set_test_tape(set_test_tape):
    pass


@pytest.fixture
def rg():
    return RandomGenerator(PCG64(seed=1234))


@pytest.mark.skipcomplex
def test_assign_linear_combination(rg):
    mesh = IntervalMesh(10, 0, 1)
    V = FunctionSpace(mesh, "CG", 1)

    x, = SpatialCoordinate(mesh)
    f = assemble(interpolate(x, V))
    g = assemble(interpolate(sin(x), V))
    u = Function(V)

    u.assign(3*f + g)

    J = assemble(u**2*dx)
    rf = ReducedFunctional(J, Control(f))

    h = rg.uniform(V)
    assert taylor_test(rf, f, h) > 1.9


@pytest.mark.skipcomplex
def test_assign_vector_valued():
    mesh = UnitSquareMesh(10, 10)
    element = VectorElement("CG", mesh.ufl_cell(), degree=1, dim=2)
    V = FunctionSpace(mesh, element)

    x = SpatialCoordinate(mesh)
    f = assemble(interpolate(as_vector((x[0]*x[1], x[0]+x[1])), V))
    g = assemble(interpolate(as_vector((sin(x[1])+x[0], cos(x[0])*x[1])), V))
    u = Function(V)

    u.assign(f - 0.5*g)

    J = assemble(inner(f, g)*u**2*dx)
    rf = ReducedFunctional(J, Control(f))

    h = Function(V).assign(1.)
    assert taylor_test(rf, f, h) > 1.9


@pytest.mark.skipcomplex
def test_assign_tlm():
    mesh = UnitSquareMesh(10, 10)
    element = VectorElement("CG", mesh.ufl_cell(), degree=1, dim=2)
    V = FunctionSpace(mesh, element)

    x = SpatialCoordinate(mesh)
    f = assemble(interpolate(as_vector((x[0]*x[1], x[0]+x[1])), V))
    g = assemble(interpolate(as_vector((sin(x[1])+x[0], cos(x[0])*x[1])), V))
    u = Function(V)

    u.assign(f - 0.5*g)

    J = assemble(inner(f, g)*u**2*dx)
    rf = ReducedFunctional(J, Control(f))

    h = Function(V).assign(1.)
    f.block_variable.tlm_value = h

    tape = get_working_tape()
    tape.evaluate_tlm()

    assert J.block_variable.tlm_value is not None
    assert taylor_test(rf, f, h, dJdm=J.block_variable.tlm_value) > 1.9


@pytest.mark.skipcomplex
def test_assign_tlm_with_constant():
    mesh = IntervalMesh(10, 0, 1)
    V = FunctionSpace(mesh, "CG", 1)
    R = FunctionSpace(mesh, "R", 0)

    x = SpatialCoordinate(mesh)
    f = assemble(interpolate(x[0], V))
    g = assemble(interpolate(sin(x[0]), V))
    c = Function(R, val=5.0)

    u = Function(V)
    u.interpolate(c * f**2)

    c.block_variable.tlm_value = Function(R, val=0.3)
    tape = get_working_tape()
    tape.evaluate_tlm()
    assert_allclose(u.block_variable.tlm_value.dat.data, 0.3 * f.dat.data ** 2)

    tape.reset_tlm_values()
    c.block_variable.tlm_value = Function(R, val=0.4)
    f.block_variable.tlm_value = g
    tape.evaluate_tlm()
    assert_allclose(u.block_variable.tlm_value.dat.data, 0.4 * f.dat.data ** 2 + 10. * f.dat.data * g.dat.data)


@pytest.mark.skipcomplex
@pytest.mark.parametrize("make_space", [
    pytest.param(lambda mesh: FunctionSpace(mesh, "CG", 1), id="CG1"),
    pytest.param(lambda mesh: FunctionSpace(mesh, "R", 0), id="R0"),
])
def test_assign_adjfloat_tlm(make_space):
    mesh = UnitSquareMesh(4, 4)
    V = make_space(mesh)
    alpha = AdjFloat(0.5)
    u = Function(V)

    u.assign(alpha)
    # J = alpha**2 on the unit square, so its TLM in direction h is 2 alpha h.
    J = assemble(u ** 2 * dx)

    rf = ReducedFunctional(J, Control(alpha))
    assert_allclose(rf.tlm(AdjFloat(0.3)), 2 * 0.5 * 0.3)


@pytest.mark.skipcomplex
def test_assign_hessian():
    mesh = UnitSquareMesh(10, 10)
    element = VectorElement("CG", mesh.ufl_cell(), degree=1, dim=2)
    V = FunctionSpace(mesh, element)

    x = SpatialCoordinate(mesh)
    f = assemble(interpolate(as_vector((x[0]*x[1], x[0]+x[1])), V))
    g = assemble(interpolate(as_vector((sin(x[1])+x[0], cos(x[0])*x[1])), V))
    u = Function(V)

    u.assign(f - 0.5*g)

    J = assemble(inner(f, g)*u**2*dx)
    rf = ReducedFunctional(J, Control(f))

    dJdm = rf.derivative()

    h = Function(V).assign(1.)
    Hm = rf.hessian(h)
    assert taylor_test(rf, f, h, dJdm=h._ad_dot(dJdm), Hm=h._ad_dot(Hm)) > 2.9


@pytest.mark.skipcomplex
def test_assign_nonlincom(rg):
    mesh = IntervalMesh(10, 0, 1)
    V = FunctionSpace(mesh, "CG", 1)

    x = SpatialCoordinate(mesh)
    f = assemble(interpolate(x[0], V))
    g = assemble(interpolate(sin(x[0]), V))
    u = Function(V)

    u.interpolate(f*g)

    J = assemble(u ** 2 * dx)
    rf = ReducedFunctional(J, Control(f))

    h = rg.uniform(V)
    assert taylor_test(rf, f, h) > 1.9


@pytest.mark.skipcomplex
def test_assign_with_constant():
    mesh = IntervalMesh(10, 0, 1)
    V = FunctionSpace(mesh, "CG", 1)
    R = FunctionSpace(mesh, "R", 0)
    x = SpatialCoordinate(mesh)
    f = assemble(interpolate(x[0], V))
    c = Function(R, val=3.0)
    d = Function(R, val=2.0)
    u = Function(V)

    u.assign(c*f+d**3)

    J = assemble(u ** 2 * dx)

    rf = ReducedFunctional(J, Control(c))
    dJdc = rf.derivative(apply_riesz=True)
    assert_approx_equal(float(dJdc), 10.)

    rf = ReducedFunctional(J, Control(d))
    dJdd = rf.derivative(apply_riesz=True)
    assert_approx_equal(float(dJdd), 228.)


@pytest.mark.skipcomplex
@pytest.mark.parallel([1, 2])
@pytest.mark.parametrize("make_space", [
    pytest.param(lambda mesh: FunctionSpace(mesh, "CG", 1), id="CG1"),
    pytest.param(lambda mesh: FunctionSpace(mesh, "R", 0), id="R0"),
])
def test_assign_adjfloat_derivative(make_space):
    mesh = UnitSquareMesh(4, 4)
    V = make_space(mesh)
    alpha = AdjFloat(1.5)
    u = Function(V)

    u.assign(alpha)
    J = assemble(u ** 2 * dx)

    rf = ReducedFunctional(J, Control(alpha))
    rate = taylor_test(rf, alpha, AdjFloat(0.1))
    parallel_assert(rate > 1.9)


@pytest.mark.skipcomplex
@pytest.mark.parallel([1, 2])
def test_assign_real_function_derivative():
    mesh = UnitSquareMesh(4, 4)
    V = FunctionSpace(mesh, "CG", 1)
    R = FunctionSpace(mesh, "R", 0)
    c = Function(R, val=1.5)
    u = Function(V)

    u.assign(c)
    J = assemble(u ** 2 * dx)

    rf = ReducedFunctional(J, Control(c))
    h = Function(R, val=0.1)
    rate = taylor_test(rf, c, h)
    parallel_assert(rate > 1.9)


@pytest.mark.skipcomplex
def test_assign_nonlin_changing(rg):
    mesh = IntervalMesh(10, 0, 1)
    V = FunctionSpace(mesh, "CG", 1)

    x = SpatialCoordinate(mesh)
    f = assemble(interpolate(x[0], V))
    g = assemble(interpolate(sin(x[0]), V))
    control = Control(g)

    test = TestFunction(V)
    trial = TrialFunction(V)
    a = inner(grad(trial), grad(test))*dx
    L = inner(g, test)*dx

    bc = DirichletBC(V, g, "on_boundary")
    sol = Function(V)
    solve(a == L, sol, bc)

    u = Function(V)

    u.interpolate(f*sol*g)

    J = assemble(u ** 2 * dx)
    rf = ReducedFunctional(J, control)

    g = rg.uniform(V)

    h = rg.uniform(V)
    assert taylor_test(rf, g, h) > 1.9


@pytest.mark.skipcomplex
def test_assign_constant_scale():
    mesh = UnitSquareMesh(10, 10)
    V = VectorFunctionSpace(mesh, "CG", 1)
    R = FunctionSpace(mesh, "R", 0)
    f = Function(V)
    c = Function(R, val=2.0)
    x, y = SpatialCoordinate(mesh)
    g = assemble(interpolate(as_vector([sin(y)+x, cos(x)*y]), V))

    f.assign(c * g)
    J = assemble(inner(f, f) ** 2 * dx)

    rf = ReducedFunctional(J, Control(c))
    r = taylor_to_dict(rf, c, Constant(0.1))

    assert min(r["R0"]["Rate"]) > 0.9
    assert min(r["R1"]["Rate"]) > 1.9
    assert min(r["R2"]["Rate"]) > 2.9


@pytest.mark.skipcomplex
@pytest.mark.parametrize("scheduler", (None, SingleMemoryStorageSchedule()))
def test_adjoint_cleanup(scheduler, rg):
    # This test checks that the adjoint does not discard too many checkpoint
    # variables. This is achieved by computing the derivative before conducting
    # the Taylor test. This extra derivative is the thing that would cause the
    # spurious discards.

    # get tape
    tape = get_working_tape()
    tape.clear_tape()
    continue_annotation()

    if scheduler is not None:
        tape.enable_checkpointing(scheduler)

    mesh = SquareMesh(1, 1, 1, quadrilateral=True)

    V = FunctionSpace(mesh, "CG", 1)
    R = FunctionSpace(mesh, "R", 0)

    u_0 = Function(V).assign(1.0)
    u = Function(V).assign(u_0)
    r = Function(R)

    r.assign(2.0)
    u.project(r * u)
    r.assign(1.0)
    u.project(r * u)

    J = assemble((u - Function(V).assign(1.0)) ** 2 * dx)

    pause_annotation()
    reduced_functional = ReducedFunctional(J, Control(u_0))

    # Deliberate additional derivative computation.
    reduced_functional.derivative()

    # Choosing fixed perturbation
    dtemp = rg.uniform(u_0.function_space())

    assert taylor_test(reduced_functional, u_0, dtemp) > 1.99999999


def _cofunction_inplace_functional(update):
    mesh = UnitSquareMesh(4, 4)
    V = FunctionSpace(mesh, "CG", 1)
    x, y = SpatialCoordinate(mesh)
    f = assemble(interpolate(1 + x*y, V))
    v = TestFunction(V)
    b = assemble(f**2*v*dx)
    b2 = assemble(sin(f)*v*dx)
    update(b, b2)
    J = assemble(action(b, f))
    return J, f


_cofunction_inplace_updates = [
    pytest.param(lambda b, b2: operator.imul(b, 2.0), id="imul"),
    pytest.param(operator.iadd, id="iadd"),
    pytest.param(operator.isub, id="isub"),
]


@pytest.mark.skipcomplex
@pytest.mark.parametrize("update", _cofunction_inplace_updates)
def test_cofunction_inplace_replay(update):
    J, f = _cofunction_inplace_functional(update)
    rf = ReducedFunctional(J, Control(f))

    assert_allclose(rf(f), J, rtol=1e-10)


@pytest.mark.skipcomplex
@pytest.mark.parametrize("update", _cofunction_inplace_updates)
def test_cofunction_inplace_gradient(update, rg):
    J, f = _cofunction_inplace_functional(update)
    rf = ReducedFunctional(J, Control(f))
    h = rg.uniform(f.function_space())

    assert taylor_test(rf, f, h) > 1.9


@pytest.mark.skipcomplex
@pytest.mark.parametrize("update", _cofunction_inplace_updates)
def test_cofunction_inplace_hessian(update, rg):
    J, f = _cofunction_inplace_functional(update)
    rf = ReducedFunctional(J, Control(f))
    h = rg.uniform(f.function_space())
    rates = taylor_to_dict(rf, f, h)

    assert min(rates["R2"]["Rate"]) > 2.9
