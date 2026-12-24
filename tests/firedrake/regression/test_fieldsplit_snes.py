from firedrake import *
from firedrake import dmhooks
import pytest


def _get_split_solvers(solver):
    """Return the split solvers before the first solve."""
    with solver.inserted_options(), \
            dmhooks.add_hooks(solver.snes.dm, solver._ctx, appctx=solver._ctx):
        return solver.snes.getFieldSplitSubSNES()


def _solve_native(solver, rhs):
    """Pass a nonzero right-hand side directly to PETSc."""
    u = solver.get_solution()
    with u.dat.vec_ro as v:
        x = v.copy()
    with solver.inserted_options(), rhs.dat.vec_ro as b, \
            dmhooks.add_hooks(solver.snes.dm, solver._ctx, appctx=solver._ctx):
        solver.snes.solve(b, x)
    with u.dat.vec_wo as v:
        x.copy(v)


@pytest.mark.parallel([1, 2])
@pytest.mark.parametrize("fs_type", ["additive", "lower", "upper"])
def test_fieldsplit_snes(fs_type):
    max_it = 3

    mesh = PeriodicUnitIntervalMesh(50)
    x, = SpatialCoordinate(mesh)
    V1 = FunctionSpace(mesh, "CG", 1)
    V2 = FunctionSpace(mesh, "CG", 2)
    W = V2 * V1

    w0 = Function(W)
    u0, T0 = w0.subfunctions
    u0.interpolate(1 + 0.4*cos(2*pi*x))
    T0.interpolate(1 + 0.3*cos(4*pi*(x + 0.25)))

    dt = Constant(0.1)
    re = Constant(30)

    def nu(T):
        return (1 - 0.5*(T - 1)**2)/re

    def FT(u, T, dT):
        return (
            inner(T - T0, dT)*dx
            + dt*inner(as_vector([u]), grad(T))*dT*dx
            + dt*inner(nu(T)*grad(T), grad(dT))*dx
        )

    def Fu(u, T, du):
        return (
            inner(u - u0, du)*dx
            + dt*inner(as_vector([u]), grad(u))*du*dx
            + dt*inner(nu(T)*grad(u), grad(du))*dx
            - dt*(0.1*sin(2*pi*x))*du*dx
        )

    # Compute the reference solution with a separate solver for each field.
    wk1 = Function(W).zero()
    wk = Function(W).zero()

    uk1, Tk1 = wk1.subfunctions
    uk, Tk = wk.subfunctions

    du = TestFunction(V2)
    dT = TestFunction(V1)

    if fs_type == "additive":
        Gu = Fu(uk1, Tk, du)
        GT = FT(uk, Tk1, dT)
    elif fs_type == "lower":
        Gu = Fu(uk1, Tk, du)
        GT = FT(uk1, Tk1, dT)
    elif fs_type == "upper":
        Gu = Fu(uk1, Tk1, du)
        GT = FT(uk, Tk1, dT)

    sub_params = {
        'snes_rtol': 1e-8,
        'snes_type': 'newtonls',
        'mat_type': 'aij',
        'ksp_type': 'preonly',
        'pc_type': 'lu',
    }

    Gu_problem = NonlinearVariationalProblem(Gu, uk1)
    Gu_solver = NonlinearVariationalSolver(Gu_problem, solver_parameters=sub_params)

    GT_problem = NonlinearVariationalProblem(GT, Tk1)
    GT_solver = NonlinearVariationalSolver(GT_problem, solver_parameters=sub_params)

    for i in range(max_it):
        wk.assign(wk1)
        if fs_type == "upper":
            GT_solver.solve()
            Gu_solver.solve()
        else:
            Gu_solver.solve()
            GT_solver.solve()

    w = Function(W).zero()
    u, T = split(w)
    du, dT = TestFunctions(W)

    F = (
        Fu(u, T, du)
        + FT(u, T, dT)
    )

    if fs_type == "additive":
        fs_options = {
            'snes_fieldsplit_type': 'additive',
            'snes_fieldsplit_0_fields': '0',
            'snes_fieldsplit_1_fields': '1',
        }
    elif fs_type == "lower":
        fs_options = {
            'snes_fieldsplit_type': 'multiplicative',
            'snes_fieldsplit_0_fields': '0',
            'snes_fieldsplit_1_fields': '1',
        }
    elif fs_type == "upper":
        fs_options = {
            'snes_fieldsplit_type': 'multiplicative',
            'snes_fieldsplit_0_fields': '1',
            'snes_fieldsplit_1_fields': '0',
        }

    fs_params = {
        'snes_convergence_test': 'skip',
        'snes_max_it': max_it,
        'snes_type': 'fieldsplit',
        **fs_options,
        'fieldsplit': sub_params,
    }

    fs_problem = NonlinearVariationalProblem(F, w)
    fs_solver = NonlinearVariationalSolver(fs_problem, solver_parameters=fs_params)

    fs_solver.solve()
    u, T = w.subfunctions
    uref, Tref = wk1.subfunctions
    assert errornorm(uref, u) < 1e-14
    assert errornorm(Tref, T) < 1e-14


@pytest.mark.parametrize("fs_type", ["additive", "lower", "upper"])
def test_fieldsplit_snes_forcing(fs_type):
    """Compare one sweep with separate solves for a nonzero right-hand side."""
    mesh = UnitIntervalMesh(20)
    x, = SpatialCoordinate(mesh)
    V1 = FunctionSpace(mesh, "CG", 1)
    V2 = FunctionSpace(mesh, "CG", 2)
    W = V2 * V1

    def Fu(u, T, du):
        return (inner(grad(u), grad(du))*dx
                + inner(u + u*u*u + T*T, du)*dx)

    def FT(u, T, dT):
        return (inner(grad(T), grad(dT))*dx
                + inner(T + T*T*T + u*T, dT)*dx)

    # Use the same initial solution and right-hand side for both sweeps.
    wk = Function(W)
    wk.subfunctions[0].interpolate(0.5 + 0.2*sin(2*pi*x))
    wk.subfunctions[1].interpolate(0.3 + 0.1*cos(2*pi*x))

    du, dT = TestFunctions(W)
    r = assemble(inner(1 + x, du)*dx + inner(2 - x, dT)*dx)

    # Solve each equation separately to obtain the reference solution.
    wk1 = Function(W).assign(wk)
    uk1, Tk1 = wk1.subfunctions
    uk, Tk = wk.subfunctions
    ru, rT = r.subfunctions
    vu = TestFunction(V2)
    vT = TestFunction(V1)

    if fs_type == "additive":
        Gu = Fu(uk1, Tk, vu)
        GT = FT(uk, Tk1, vT)
    elif fs_type == "lower":
        Gu = Fu(uk1, Tk, vu)
        GT = FT(uk1, Tk1, vT)
    elif fs_type == "upper":
        Gu = Fu(uk1, Tk1, vu)
        GT = FT(uk, Tk1, vT)

    sub_params = {
        'snes_rtol': 1e-12,
        'snes_atol': 1e-14,
        'snes_type': 'newtonls',
        'mat_type': 'aij',
        'ksp_type': 'preonly',
        'pc_type': 'lu',
    }

    Gu_problem = NonlinearVariationalProblem(Gu - ru, uk1)
    Gu_solver = NonlinearVariationalSolver(Gu_problem, solver_parameters=sub_params)
    GT_problem = NonlinearVariationalProblem(GT - rT, Tk1)
    GT_solver = NonlinearVariationalSolver(GT_problem, solver_parameters=sub_params)

    if fs_type == "upper":
        GT_solver.solve()
        Gu_solver.solve()
    else:
        Gu_solver.solve()
        GT_solver.solve()

    # Pass the full right-hand side to SNESFIELDSPLIT.
    w = Function(W)
    u, T = split(w)
    F = Fu(u, T, du) + FT(u, T, dT)

    if fs_type == "additive":
        fs_options = {'snes_fieldsplit_type': 'additive'}
    elif fs_type == "lower":
        fs_options = {'snes_fieldsplit_type': 'multiplicative'}
    elif fs_type == "upper":
        fs_options = {
            'snes_fieldsplit_type': 'multiplicative',
            'snes_fieldsplit_0_fields': '1',
            'snes_fieldsplit_1_fields': '0',
        }

    fs_params = {
        'snes_convergence_test': 'skip',
        'snes_max_it': 1,
        'snes_type': 'fieldsplit',
        **fs_options,
        'fieldsplit': sub_params,
    }

    fs_problem = NonlinearVariationalProblem(F, w)
    fs_solver = NonlinearVariationalSolver(fs_problem, solver_parameters=fs_params)

    w.assign(wk)
    _solve_native(fs_solver, r)
    assert errornorm(wk1, w) < 1e-10


def test_fieldsplit_snes_independent_solvers():
    """Keep restricted equations independent on a shared FunctionSpace."""
    mesh = UnitIntervalMesh(10)
    V = FunctionSpace(mesh, "CG", 1)
    Q = FunctionSpace(mesh, "DG", 0)
    W = V * Q

    v, q = TestFunctions(W)
    solutions = [Function(W), Function(W)]
    params = {
        'snes_type': 'fieldsplit',
        'snes_fieldsplit_type': 'multiplicative',
        'snes_max_it': 2,
        'snes_convergence_test': 'skip',
        'fieldsplit_ksp_type': 'preonly',
        'fieldsplit_pc_type': 'lu',
    }
    solvers = []
    for i, w in enumerate(solutions):
        u, p = split(w)
        F = ((u + 0.1*p - (i + 1))*v + (p + 0.1*u - 2)*q)*dx
        problem = NonlinearVariationalProblem(F, w)
        solver = NonlinearVariationalSolver(problem, solver_parameters=params)
        solvers.append(solver)

    for solver in solvers:
        solver.set_transfer_manager(TransferManager())
    solvers[0].solve()
    saved = solutions[0].copy(deepcopy=True)
    solvers[1].solve()
    assert errornorm(saved, solutions[0]) == 0
    assert errornorm(solutions[0], solutions[1]) > 0.1
    solutions[0].zero()
    solvers[0].solve()
    assert errornorm(saved, solutions[0]) < 1e-13


@pytest.mark.parametrize("options,nfields,expected", [
    # Use one split per field by default.
    ({}, 3, [[0], [1], [2]]),
    ({'default': None}, 3, [[0], [1], [2]]),
    # Specify every field.
    ({'0_fields': '2', '1_fields': '0,1'}, 3, [[2], [0, 1]]),
    # Append the remaining fields in their original order.
    ({'0_fields': '2', 'default': None}, 4, [[2], [0], [1], [3]]),
    ({'0_fields': '1,3', 'default': None}, 4, [[1, 3], [0], [2]]),
    ({'0_fields': '3', '1_fields': '1', 'default': None}, 4,
     [[3], [1], [0], [2]]),
    # Keep the specified order when no fields remain.
    ({'0_fields': '1', '1_fields': '0', 'default': None}, 2, [[1], [0]]),
])
def test_fieldsplit_snes_get_splits(options, nfields, expected):
    mesh = UnitIntervalMesh(2)
    spaces = [FunctionSpace(mesh, "DG", degree) for degree in range(nfields)]
    W = MixedFunctionSpace(spaces)

    w = Function(W)
    v = TestFunction(W)
    F = inner(w, v)*dx
    params = {
        'snes_type': 'fieldsplit',
        **{f'snes_fieldsplit_{k}': v for k, v in options.items()},
    }
    problem = NonlinearVariationalProblem(F, w)
    solver = NonlinearVariationalSolver(problem, solver_parameters=params)

    snes = solver.snes
    splits = [snes.getFieldSplitFields(i) for i in range(len(_get_split_solvers(solver)))]
    assert [list(s) for s in splits] == expected


def test_fieldsplit_snes_default_fields():
    """Compare the default splits for the remaining fields with explicit splits."""
    mesh = UnitIntervalMesh(10)
    V = FunctionSpace(mesh, "CG", 1)
    Q = FunctionSpace(mesh, "CG", 2)
    T = FunctionSpace(mesh, "DG", 1)
    W = V * Q * T

    def solve_with(fs_options):
        w = Function(W)
        u0, u1, u2 = split(w)
        v0, v1, v2 = TestFunctions(W)
        F = (inner(grad(u0), grad(v0))*dx + inner(u0 + 0.1*u1*u2 - 1, v0)*dx
             + inner(grad(u1), grad(v1))*dx + inner(u1 + 0.1*u0*u2 - 2, v1)*dx
             + inner(grad(u2), grad(v2))*dx + inner(u2 + 0.1*u0*u1 - 3, v2)*dx)
        sub_params = {
            'snes_type': 'newtonls',
            'mat_type': 'aij',
            'ksp_type': 'preonly',
            'pc_type': 'lu',
        }
        params = {
            'snes_convergence_test': 'skip',
            'snes_max_it': 2,
            'snes_type': 'fieldsplit',
            'snes_fieldsplit_type': 'multiplicative',
            **fs_options,
            'fieldsplit': sub_params,
        }
        problem = NonlinearVariationalProblem(F, w)
        solver = NonlinearVariationalSolver(problem, solver_parameters=params)
        solver.solve()
        return w, [solver.snes.getFieldSplitFields(i)
                   for i in range(len(solver.snes.getFieldSplitSubSNES()))]

    w_default, splits_default = solve_with({
        'snes_fieldsplit_0_fields': '2',
        'snes_fieldsplit_default': None,
    })
    w_explicit, splits_explicit = solve_with({
        'snes_fieldsplit_0_fields': '2',
        'snes_fieldsplit_1_fields': '0',
        'snes_fieldsplit_2_fields': '1',
    })

    assert [list(s) for s in splits_default] == [[2], [0], [1]]
    assert [list(s) for s in splits_explicit] == [[2], [0], [1]]
    assert errornorm(w_explicit, w_default) < 1e-14


@pytest.mark.parallel([1, 2])
@pytest.mark.parametrize("accelerator", ["ngmres", "anderson"])
def test_fieldsplit_snes_npc_frozen_field(accelerator):
    """Use the first field from the current preconditioner sweep in the second equation."""
    mesh = UnitIntervalMesh(4)
    x, = SpatialCoordinate(mesh)
    V = FunctionSpace(mesh, "CG", 1)
    Q = FunctionSpace(mesh, "CG", 2)
    W = V * Q
    w = Function(W)
    u, p = split(w)
    v, q = TestFunctions(W)
    exact = 1 + x
    F = (inner(u - exact, v) + inner(p - u, q))*dx
    solve(F == 0, w, solver_parameters={
        "snes_type": accelerator,
        "snes_max_it": 1,
        "snes_convergence_test": "skip",
        "npc_snes_type": "fieldsplit",
        "npc_snes_fieldsplit_type": "multiplicative",
        "npc_snes_max_it": 1,
        "npc_fieldsplit_ksp_type": "preonly",
        "npc_fieldsplit_pc_type": "lu",
    })
    assert errornorm(exact, w.subfunctions[1]) < 1e-12


@pytest.mark.parallel([1, 2])
@pytest.mark.parametrize("npc", [False, True])
@pytest.mark.parametrize("named", [False, True])
def test_fieldsplit_snes_split_options(named, npc):
    """Check the options prefix and solver settings for each field."""
    mesh = UnitIntervalMesh(10)
    if named:
        V0 = FunctionSpace(mesh, "CG", 1, name="first")
        V1 = FunctionSpace(mesh, "CG", 2, name="second")
        names = ["first", "second"]
    else:
        V0 = FunctionSpace(mesh, "CG", 1)
        V1 = FunctionSpace(mesh, "CG", 2)
        names = ["0", "1"]
    W = V0 * V1

    w = Function(W)
    u0, u1 = split(w)
    v0, v1 = TestFunctions(W)
    F = (inner(grad(u0), grad(v0))*dx + inner(u0 + 0.1*u1*u1 - 1, v0)*dx
         + inner(grad(u1), grad(v1))*dx + inner(u1 + 0.1*u0*u0 - 2, v1)*dx)

    params = {
        'snes_type': 'fieldsplit',
        'snes_fieldsplit_type': 'multiplicative',
        'snes_max_it': 2,
        'snes_convergence_test': 'skip',
    }
    for name, rtol in zip(names, [1e-3, 1e-7]):
        params.update({
            f'fieldsplit_{name}_snes_rtol': rtol,
            f'fieldsplit_{name}_ksp_type': 'gmres',
            f'fieldsplit_{name}_pc_type': 'lu',
        })

    if npc:
        params = {
            'snes_type': 'ngmres',
            'snes_max_it': 2,
            'snes_convergence_test': 'skip',
            **{f'npc_{key}': value for key, value in params.items()},
            'npc_snes_max_it': 1,
        }

    problem = NonlinearVariationalProblem(F, w)
    solver = NonlinearVariationalSolver(problem, solver_parameters=params)
    solver.solve()

    fs_snes = solver.snes.getNPC() if npc else solver.snes
    split_solvers = fs_snes.getFieldSplitSubSNES()
    assert [s.getOptionsPrefix() for s in split_solvers] == [
        f"{fs_snes.getOptionsPrefix()}fieldsplit_{name}_" for name in names]

    expected_rtols = [1e-3, 1e-7]
    for snes, rtol in zip(split_solvers, expected_rtols):
        assert snes.getTolerances()[0] == rtol
        assert snes.ksp.getType() == "gmres"
        assert snes.ksp.pc.getType() == "lu"


@pytest.mark.parallel([1, 2])
@pytest.mark.parametrize(
    ('auxiliary', 'group', 'reverse_sweep', 'late_type'),
    [(False, (0, 1), False, False), (True, (0, 1), False, False),
     (False, (0, 1), True, False), (False, (0, 1), True, True),
     (False, (1, 0), False, False), (False, (1, 0), False, True),
     (False, (0, 2), False, False)]
)
def test_fieldsplit_snes_nested(auxiliary, group, reverse_sweep, late_type):
    """Match nested and flat sweeps with and without forcing."""
    mesh = UnitIntervalMesh(10)
    V = FunctionSpace(mesh, "CG", 1)
    Q = FunctionSpace(mesh, "CG", 2)
    T = FunctionSpace(mesh, "DG", 1)
    W = V * Q * T

    def make_solver(params):
        w = Function(W)
        u0, u1, u2 = split(w)
        v0, v1, v2 = TestFunctions(W)
        F = (inner(grad(u0), grad(v0))*dx + inner(u0 + 0.1*u1*u2 - 1, v0)*dx
             + inner(grad(u1), grad(v1))*dx + inner(u1 + 0.1*u0*u2 - 2, v1)*dx
             + inner(grad(u2), grad(v2))*dx + inner(u2 + 0.1*u0*u1 - 3, v2)*dx)
        problem = NonlinearVariationalProblem(F, w)
        solver = NonlinearVariationalSolver(problem, solver_parameters=params)
        return solver

    newton = {
        'snes_type': 'newtonls',
        'snes_rtol': 1e-12,
        'mat_type': 'aij',
        'ksp_type': 'preonly',
        'pc_type': 'lu',
    }

    def fieldsplit(max_it):
        return {
            'snes_type': 'fieldsplit',
            'snes_fieldsplit_type': 'multiplicative',
            'snes_max_it': max_it,
            'snes_convergence_test': 'skip',
            **{f'fieldsplit_{key}': value for key, value in newton.items()},
        }

    # Set the defaults for the inner splits under their own prefix.
    inner_options = fieldsplit(1)
    if auxiliary:
        inner_options = {
            'snes_type': 'python',
            'snes_python_type': 'firedrake.AuxiliaryOperatorSNES',
            'snes_max_it': 1,
            'snes_convergence_test': 'skip',
            **{f'aux_{key}': value for key, value in inner_options.items()},
        }
    if reverse_sweep:
        inner_options.update({
            'snes_fieldsplit_0_fields': '1',
            'snes_fieldsplit_1_fields': '0',
        })
    if late_type:
        inner_options.pop('snes_type')
    remaining_field, = set(range(len(W))).difference(group)
    nested_params = {
        **fieldsplit(3),
        'snes_fieldsplit_0_fields': ','.join(map(str, group)),
        'snes_fieldsplit_1_fields': str(remaining_field),
        **{f'fieldsplit_0_{key}': value for key, value in inner_options.items()},
    }
    nested_solver = make_solver(nested_params)
    if late_type:
        with nested_solver.inserted_options(), \
                dmhooks.add_hooks(nested_solver.snes.dm, nested_solver._ctx, appctx=nested_solver._ctx):
            nested_solver.snes.setUp()
            inner_fs = nested_solver.snes.getFieldSplitSubSNES()[0]
            assert inner_fs.getType() != 'fieldsplit'
            inner_fs.setType('fieldsplit')
            inner_fs.setFieldSplitType(PETSc.SNES.CompositeType.MULTIPLICATIVE)

    # The flat sweep visits the fields in the order of the inner sweep, then the remaining field.
    inner_order = (1, 0) if reverse_sweep else (0, 1)
    flat_order = [group[i] for i in inner_order] + [remaining_field]
    flat_params = {
        **fieldsplit(3),
        **{f'snes_fieldsplit_{i}_fields': str(field) for i, field in enumerate(flat_order)},
    }
    flat_solver = make_solver(flat_params)

    flat_solver.solve()
    nested_solver.solve()

    outer_prefix = nested_solver.snes.getOptionsPrefix()
    inner_fs = nested_solver.snes.getFieldSplitSubSNES()[0]
    if auxiliary:
        inner_fs = inner_fs.getPythonContext().solver.snes
        outer_prefix += "fieldsplit_0_aux_"
    else:
        outer_prefix += "fieldsplit_0_"
    assert inner_fs.getType() == "fieldsplit"
    expected_splits = [(1,), (0,)] if reverse_sweep else [(0,), (1,)]
    assert [inner_fs.getFieldSplitFields(i) for i in range(2)] == expected_splits
    assert [s.getOptionsPrefix() for s in inner_fs.getFieldSplitSubSNES()] == [
        f"{outer_prefix}fieldsplit_{i}_" for i in range(2)]

    w_flat = flat_solver.get_solution()
    w_nested = nested_solver.get_solution()
    assert errornorm(w_flat, w_nested) < 1e-12

    # Check that the inner splits receive the correct components of r.
    x = Function(W)
    for i, xi in enumerate(x.subfunctions):
        xi.assign(0.5 + 0.1*i)
    v0, v1, v2 = TestFunctions(W)
    r = assemble(inner(1, v0)*dx + inner(2, v1)*dx + inner(3, v2)*dx)

    def step(solver):
        solver.get_solution().assign(x)
        solver.snes.setTolerances(max_it=1)
        _solve_native(solver, r)
        return solver.get_solution().copy(deepcopy=True)

    y_flat = step(flat_solver)
    y_nested = step(nested_solver)
    assert norm(y_flat) > 0
    assert errornorm(y_flat, y_nested) < 1e-12


def test_fieldsplit_snes_nullspaces():
    """Check the nullspaces of the Jacobians assembled for the two splits."""
    mesh = UnitIntervalMesh(2)
    V = FunctionSpace(mesh, "CG", 1)
    Q = FunctionSpace(mesh, "CG", 2)
    T = FunctionSpace(mesh, "DG", 1)
    W = V * Q * T
    w = Function(W)
    u, p, t = split(w)
    v, q, r = TestFunctions(W)
    x, = SpatialCoordinate(mesh)
    F = (inner(grad(u - x), grad(v)) + inner(grad(p - x), grad(q)) + inner(t - 1, r))*dx

    constant = VectorSpaceBasis(constant=True, comm=mesh.comm)
    nullspace = MixedVectorSpaceBasis(W, [constant, constant, W.sub(2)])
    near_nullspace = MixedVectorSpaceBasis(W, [W.sub(0), W.sub(1), constant])
    problem = NonlinearVariationalProblem(F, w)
    solver = NonlinearVariationalSolver(
        problem, nullspace=nullspace, transpose_nullspace=nullspace,
        near_nullspace=near_nullspace, solver_parameters={
            'snes_type': 'fieldsplit',
            'snes_fieldsplit_0_fields': '0',
            'snes_fieldsplit_1_fields': '1,2',
            'fieldsplit_ksp_type': 'cg',
            'fieldsplit_pc_type': 'none',
        })
    solver.solve()

    first, second = solver.snes.getFieldSplitSubSNES()
    for child in (first, second):
        J, _, _ = child.getJacobian()
        assert J.getNullSpace().test(J)
        assert J.getTransposeNullSpace().test(J)

    # Only the last field has a near nullspace.
    Z = Q * T
    mode = Function(Z)
    mode.sub(1).assign(1)
    J, _, _ = second.getJacobian()
    with mode.dat.vec_rw as vec:
        J.getNearNullSpace().remove(vec)
    assert norm(mode) < 1e-12


@pytest.mark.parallel([1, 2])
@pytest.mark.parametrize("mat_type", ["aij", "matfree"])
@pytest.mark.parametrize(("pre_apply_bcs", "restrict"), [(False, False), (True, False), (True, True)])
def test_fieldsplit_snes_bcs_jp(pre_apply_bcs, mat_type, restrict):
    """Preserve nonzero BCs and distinct assembled preconditioning forms."""
    mesh = UnitIntervalMesh(5)
    x, = SpatialCoordinate(mesh)
    V = FunctionSpace(mesh, "CG", 2)
    Q = FunctionSpace(mesh, "CG", 1)
    W = V * Q

    w = Function(W)
    u, p = split(w)
    v, q = TestFunctions(W)
    du, dp = TrialFunctions(W)
    u_exact, p_exact = 1 + x**2, 2 - x
    F = ((u + u**3 + 0.1*p - u_exact - u_exact**3 - 0.1*p_exact)*v
         + (p + p**3 + 0.1*u - p_exact - p_exact**3 - 0.1*u_exact)*q)*dx
    Jp = ((1 + 3*u**2)*du*v + (1 + 3*p**2)*dp*q)*dx
    bcs = [DirichletBC(W.sub(0), u_exact, "on_boundary"),
           DirichletBC(W.sub(1), p_exact, "on_boundary")]

    params = {
        'snes_type': 'fieldsplit',
        'snes_fieldsplit_type': 'multiplicative',
        'snes_rtol': 1e-10,
        'mat_type': mat_type,
        'pmat_type': 'aij',
        'fieldsplit_ksp_type': 'gmres',
        'fieldsplit_ksp_rtol': 1e-12,
        'fieldsplit_pc_type': 'lu',
    }
    problem = NonlinearVariationalProblem(F, w, bcs=bcs, Jp=Jp, restrict=restrict)
    solver = NonlinearVariationalSolver(
        problem, pre_apply_bcs=pre_apply_bcs, solver_parameters=params)

    solver.solve()
    solver.snes.reset()
    w.zero()
    solver.solve()
    u, p = w.subfunctions
    assert errornorm(u_exact, u) < 1e-9
    assert errornorm(p_exact, p) < 1e-9


@pytest.mark.parametrize("grouped", [False, True])
def test_fieldsplit_snes_reset_options_invalidation(grouped):
    """Check that each split reassembles its Jacobian after invalidation."""
    mesh = UnitIntervalMesh(3)
    V = FunctionSpace(mesh, "CG", 1)
    Q = FunctionSpace(mesh, "DG", 0)
    W = V * Q

    u, p = TrialFunctions(W)
    v, q = TestFunctions(W)
    w = Function(W)
    forcing = Constant(1)
    coefficient = Constant(1)
    a = coefficient*(u*v + p*q)*dx
    L = forcing*(v + 2*q)*dx
    parameters = {
        'snes_type': 'fieldsplit',
        'fieldsplit_ksp_type': 'preonly',
        'fieldsplit_pc_type': 'lu',
    }
    if grouped:
        parameters.update({
            'snes_fieldsplit_0_fields': '0,1',
            'fieldsplit_ksp_type': 'gmres',
            'fieldsplit_pc_type': 'fieldsplit',
            'fieldsplit_fieldsplit_ksp_type': 'preonly',
            'fieldsplit_fieldsplit_pc_type': 'lu',
        })
    problem = LinearVariationalProblem(a, L, w, constant_jacobian=True)
    solver = LinearVariationalSolver(problem, solver_parameters=parameters)

    children = _get_split_solvers(solver)
    children[0].setTolerances(rtol=1e-9)
    solver.solve()
    assert children[0].getTolerances()[0] == 1e-9
    solver.invalidate_jacobian()
    solver.snes.reset()
    forcing.assign(3)
    coefficient.assign(2)
    solver.solve()
    assert children[0].getTolerances()[0] == 1e-9
    u, p = w.subfunctions
    assert errornorm(Constant(1.5), u) < 1e-12
    assert errornorm(Constant(3), p) < 1e-12


@pytest.mark.parallel([1, 2])
@pytest.mark.parametrize("fields", ["0,1", "1,0"])
def test_fieldsplit_snes_grouped_linear_fieldsplit(fields):
    """Use a matrix-free grouped equation with a linear field decomposition."""
    mesh = UnitIntervalMesh(3)
    V = FunctionSpace(mesh, "CG", 1)
    Q = FunctionSpace(mesh, "CG", 2)
    W = V * Q

    w = Function(W)
    u, p = split(w)
    v, q = TestFunctions(W)
    F = ((u + 0.1*p - 1)*v + (p + 0.1*u - 2)*q)*dx
    params = {
        'snes_type': 'fieldsplit',
        'snes_fieldsplit_0_fields': fields,
        'mat_type': 'matfree',
        'pmat_type': 'aij',
        'fieldsplit_ksp_type': 'gmres',
        'fieldsplit_pc_type': 'fieldsplit',
        'fieldsplit_fieldsplit_ksp_type': 'preonly',
        'fieldsplit_fieldsplit_pc_type': 'lu',
    }
    problem = NonlinearVariationalProblem(F, w)
    solver = NonlinearVariationalSolver(problem, solver_parameters=params)

    solver.solve()
    u, p = w.subfunctions
    assert errornorm(Constant(0.8/0.99), u) < 1e-9
    assert errornorm(Constant(1.9/0.99), p) < 1e-9


def test_fieldsplit_snes_child_fd():
    """Solve again after resetting a split with a finite-difference Jacobian."""
    mesh = UnitIntervalMesh(3)
    V = FunctionSpace(mesh, "CG", 1)
    # Use the same space to check that the finite-difference Jacobian
    # of the first split does not affect the second split.
    W = V * V

    w = Function(W)
    u, p = split(w)
    v, q = TestFunctions(W)
    F = ((u + 0.1*p - 1)*v + (p + 0.1*u - 2)*q)*dx
    params = {
        'snes_type': 'fieldsplit',
        'fieldsplit_ksp_type': 'preonly',
        'fieldsplit_pc_type': 'lu',
        'snes_rtol': 1e-10,
        'fieldsplit_0_snes_fd': None,
    }
    problem = NonlinearVariationalProblem(F, w)
    solver = NonlinearVariationalSolver(problem, solver_parameters=params)

    solver.solve()
    solver.snes.reset()
    w.zero()
    solver.solve()
    u, p = w.subfunctions
    assert errornorm(Constant(0.8/0.99), u) < 1e-8
    assert errornorm(Constant(1.9/0.99), p) < 1e-8


@pytest.mark.parallel([1, 2])
def test_fieldsplit_snes_single_field():
    """Solve a nonlinear equation on an unmixed space with one split."""
    mesh = UnitIntervalMesh(8)
    x, = SpatialCoordinate(mesh)
    V = FunctionSpace(mesh, "CG", 1)

    exact = Function(V).interpolate(1 + x)
    u = Function(V)
    v = TestFunction(V)
    F = inner(u**3 - exact**3, v)*dx
    params = {
        'snes_type': 'fieldsplit',
        'snes_fieldsplit_0_fields': '0',
        'snes_rtol': 1e-12,
        'fieldsplit_0_snes_type': 'ksponly',
        'fieldsplit_0_ksp_type': 'preonly',
        'fieldsplit_0_pc_type': 'lu',
    }
    problem = NonlinearVariationalProblem(F, u)
    solver = NonlinearVariationalSolver(problem, solver_parameters=params)

    u.assign(1)
    solver.solve()
    assert errornorm(exact, u) < 1e-10


@pytest.mark.parallel([1, 2])
def test_fieldsplit_snes_objective():
    """Check that each line search uses the objective with the other field held fixed."""
    mesh = UnitIntervalMesh(2)
    V = FunctionSpace(mesh, "CG", 1)
    Q = FunctionSpace(mesh, "DG", 0)
    W = V * Q
    w = Function(W)
    for field in w.subfunctions:
        field.assign(1)
    u, p = split(w)
    E = ((u**4 + p**4)/4 + u*p - 5*(u + p))*dx
    F = derivative(E, w)

    # With the other field fixed at 1, the residual is u**3 - 4.
    # The full Newton step from 1 to 2 decreases the objective but
    # increases the magnitude of the residual from 3 to 4.
    solve(F == 0, w, objective=E, solver_parameters={
        'snes_type': 'fieldsplit',
        'snes_fieldsplit_type': 'additive',
        'snes_max_it': 1,
        'snes_convergence_test': 'skip',
        'fieldsplit_snes_type': 'newtonls',
        'fieldsplit_snes_linesearch_type': 'bt',
        'fieldsplit_snes_max_it': 1,
        'fieldsplit_snes_convergence_test': 'skip',
        'fieldsplit_ksp_type': 'preonly',
        'fieldsplit_pc_type': 'lu',
    })
    for field in w.subfunctions:
        assert errornorm(Constant(2), field) < 1e-12


@pytest.mark.parallel([1, 2])
@pytest.mark.parametrize("fs_type", ["additive", "multiplicative"])
def test_fieldsplit_snes_preconditioning_form(fs_type):
    """Check one sweep with a distinct preconditioning form for each field."""
    mesh = UnitIntervalMesh(2)
    V = FunctionSpace(mesh, "CG", 1)
    Q = FunctionSpace(mesh, "DG", 0)
    W = V * Q
    w = Function(W)
    u, p = split(w)
    v, q = TestFunctions(W)
    du, dp = TrialFunctions(W)
    F = ((u**2 + p - 7)*v + (p**2 + u - 10)*q)*dx
    Jp = ((1 + p)*du*v + (1 + u)*dp*q)*dx
    problem = NonlinearVariationalProblem(F, w, Jp=Jp)
    solver = NonlinearVariationalSolver(problem, solver_parameters={
        'snes_type': 'fieldsplit',
        'snes_fieldsplit_type': fs_type,
        'snes_max_it': 1,
        'snes_convergence_test': 'skip',
        'fieldsplit_snes_type': 'ksponly',
        'fieldsplit_ksp_type': 'preonly',
        'fieldsplit_pc_type': 'lu',
    })

    # For constant fields, the mass matrix cancels when we apply the
    # inverse of Jp to the residual. Divide by the coefficient of each block.
    for u0, p0 in [(1, 2), (2, 1)]:
        w.sub(0).assign(u0)
        w.sub(1).assign(p0)
        solver.solve()
        u1 = u0 - (u0**2 + p0 - 7)/(1 + p0)
        fixed = u0 if fs_type == "additive" else u1
        p1 = p0 - (p0**2 + fixed - 10)/(1 + fixed)
        assert errornorm(Constant(u1), w.sub(0)) < 1e-12
        assert errornorm(Constant(p1), w.sub(1)) < 1e-12


@pytest.mark.parallel([1, 2])
@pytest.mark.parametrize("split_type", ["pc", "snes"])
def test_fieldsplit_multigrid_updates_coarse_state(split_type):
    """Assemble the coarse operators of a split at the current solution."""
    base = UnitSquareMesh(4, 4)
    mesh = MeshHierarchy(base, 2)[-1]
    V = FunctionSpace(mesh, "CG", 1)
    Q = FunctionSpace(mesh, "DG", 0)
    W = V * Q
    x, y = SpatialCoordinate(mesh)
    v, q = TestFunctions(W)
    multigrid = {
        'ksp_type': 'cg',
        'ksp_rtol': 1e-8,
        'pc_type': 'mg',
        'mg_levels_ksp_type': 'chebyshev',
        'mg_levels_pc_type': 'jacobi',
        'mg_coarse_pc_type': 'lu',
    }
    params = {
        f'{split_type}_type': 'fieldsplit',
        f'{split_type}_fieldsplit_type': 'additive',
        'snes_max_it': 1,
        'snes_convergence_test': 'skip',
        'fieldsplit_0': multigrid,
        'fieldsplit_1_pc_type': 'jacobi',
    }
    if split_type == "pc":
        params['ksp_type'] = 'fgmres'
    else:
        params['fieldsplit_snes_max_it'] = 1
        params['fieldsplit_snes_convergence_test'] = 'skip'

    def create_solver():
        w = Function(W)
        u, p = split(w)
        F = inner((1 + 1000*u**2)*grad(u), grad(v))*dx + inner(u - 1, v)*dx + inner(p - 1, q)*dx
        du, dp = TrialFunctions(W)
        J = inner((1 + 1000*u**2)*grad(du), grad(v))*dx
        J += inner(du, v)*dx + inner(dp, q)*dx
        problem = NonlinearVariationalProblem(F, w, J=J)
        return w, NonlinearVariationalSolver(problem, solver_parameters=params)

    def count_iterations(w, solver):
        w.subfunctions[0].interpolate(conditional(x < 0.5, 1, 0)*(1 + y))
        w.subfunctions[1].assign(0)
        solver.solve()
        if split_type == "pc":
            ksp = solver.snes.ksp.pc.getFieldSplitSubKSP()[0]
        else:
            ksp = solver.snes.getFieldSplitSubSNES()[0].ksp
        return ksp.getIterationNumber(), ksp.getResidualNorm()

    w, solver = create_solver()
    solver.solve()
    reused = count_iterations(w, solver)
    fresh = count_iterations(*create_solver())
    assert reused[0] == fresh[0]
    assert reused[1] == pytest.approx(fresh[1], rel=1e-6)
