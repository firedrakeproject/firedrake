Conjugate heat transfer
===================================================

.. code-block:: python

    from firedrake import *
    from irksome import *

    N = 50
    mesh = UnitSquareMesh(N, N)
    x, y = SpatialCoordinate(mesh)

    SOLID = 10
    FLUID = 20
    interface_height = 0.2

    DG0 = FunctionSpace(mesh, "DG", 0)

    solid_marker = assemble(interpolate(
        conditional(lt(y, interface_height), 1, 0),
        DG0
    ))

    fluid_marker = assemble(interpolate(
        conditional(gt(y, interface_height), 1, 0),
        DG0
    ))

    mesh.mark_entities(solid_marker, SOLID)
    mesh.mark_entities(fluid_marker, FLUID)

    solid = Submesh(mesh, subdomain_id=SOLID)
    fluid = Submesh(mesh, subdomain_id=FLUID)

    dxf = Measure("dx", domain=fluid, intersect_measures=[Measure("dx", domain=mesh)])
    dxs = Measure("dx", domain=solid, intersect_measures=[Measure("dx", domain=mesh)])

    V = VectorFunctionSpace(fluid, "CG", 2)
    Q = FunctionSpace(fluid, "CG", 1)
    W = FunctionSpace(mesh, "CG", 1)
    Z = V * Q * W

    z = Function(Z, name="Solution")

    u, p, T = split(z)
    v, q, S = TestFunctions(Z)

    Ra = Constant(1.0e5)
    Pr = Constant(6.8)

    k_s = Constant(5.0)
    C_s = Constant(2.0)

    T_bottom = 1 + 0.01*(x-0.5)

    F_momentum = (
        inner(Dt(u), v)
        + inner(dot(grad(u), u), v)
        + Pr * inner(grad(u), grad(v))
        - inner(p, div(v))
        - Ra * Pr * inner(T*Constant([0,1]), v)
    ) * dxf

    F_continuity = inner(q, div(u)) * dxf

    F_fluid_temperature = (
        Dt(T) * S
        + dot(u, grad(T)) * S
        + inner(grad(T), grad(S))
    ) * dxf

    F_solid_temperature = (
        C_s * Dt(T) * S
        + k_s * inner(grad(T), grad(S))
    ) * dxs

    T_end = 0.1
    t = Constant(0.0)
    dt = Constant(1.0e-3)

    #h = CellDiameter(fluid)
    #tau = 1 / sqrt((2 / dt)**2 + 4 * inner(u, u) / h**2 + (4 / h**2)**2)
    #F_SUPG = tau * dot(u, grad(S)) * (Dt(T) + dot(u, grad(T)) - div(grad(T))) * dxf

    #tau_m = 1 / sqrt((2 / dt)**2 + 4 * inner(u, u) / h**2 + (4 * Pr / h**2)**2)
    #F_SUPG_momentum = tau_m * inner(dot(grad(v), u), Dt(u) + dot(grad(u), u) - Pr * div(grad(u)) + grad(p) - Ra * Pr * T * Constant([0,1])) * dxf

    F = (
        F_momentum
        + F_continuity
        + F_fluid_temperature
        + F_solid_temperature
        #+ F_SUPG
        #+ F_SUPG_momentum
    )

    bcs = [
        DirichletBC(Z.sub(0), Constant((0.0, 0.0)),"on_boundary"),
        DirichletBC(Z.sub(2), T_bottom, 3),
    ]

    method = BDF(2)

    solver_parameters = {
        "snes_monitor": None,
        "snes_atol": 1e-7,
        "snes_linesearch_type": "bt",
        "ksp_monitor": None,
    }

    startup_parameters = {
        "tableau": RadauIIA(1),
        "num_startup_steps": 1,
        "stepper_kwargs": {
            "stage_type": "deriv",
            "solver_parameters": solver_parameters,
        },
    }
    
    stepper = TimeStepper(
        F,
        method,
        t,
        dt,
        z,
        bcs=bcs,
        solver_parameters=solver_parameters,
        startup_parameters=startup_parameters,
    )

    file = VTKFile("output/conjugate_heat_transfer.pvd")

    uh, ph, Th = z.subfunctions
    uh.rename("Velocity")
    ph.rename("Pressure")
    Th.rename("Temperature")

    step = 0

    stepper.startup()
    t.assign(stepper.startup_t)
    
    print(f"time = {float(t)}")
    file.write(Th, time=float(t))
    
    for step in range(1, round(T_end / float(dt))):
        stepper.advance()
        t.assign(t + dt)
        print(f"time = {float(t)}")
        file.write(Th, time=float(t))

