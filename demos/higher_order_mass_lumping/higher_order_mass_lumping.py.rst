Scalar wave equation with higher-order mass lumping
===================================================

.. rst-class:: emphasis

    In this demo, we solve the scalar wave equation with a fully explicit, higher-order
    (up to degree 6) mass lumping technique for triangular and tetrahedral meshes.

    The demo was contributed by `Keith J. Roberts <mailto:krober@usp.br>`__.

This scalar wave equation is widely used in seismology to model seismic waves and is especially popular
in algorithms for geophysical exploration such as Full Waveform
Inversion and Reverse Time Migration. This tutorial demonstrates how to
use the mass-lumped triangular elements from
:cite:`Chin:1999` and later improved upon in :cite:`Geevers:2018` and :cite:`Mulder:2022` in the
Firedrake computing environment.

The scalar wave equation is:

.. math::

    \rho \partial_{t}^2 u = \nabla \cdot c^2 \nabla u + f

    u \vert_{t=0} = u_0

    \partial_{t} u \vert_{t=0} = v_0

where :math:`c` is the scalar wave speed and :math:`\rho` is the density (assumed to be 1 for simplicity).

The weak formulation is finding :math:`u \in V` such that:

.. math::

    (\rho \partial_{t}^2 u, v) + a(u,v) = \langle f, v \rangle

where :math:`\langle \cdot, \cdot \rangle` denotes the pairing between :math:`V^{*}` and :math:`V`, :math:`(\cdot, \cdot)` denotes the :math:`L^{2}(\Omega)` inner product, and :math:`a(\cdot, \cdot) : H^{1}(\Omega) \times H^{1}(\Omega)\rightarrow \mathbb{R}` is the elliptic operator given by:

.. math::

    a(u, v) := \int_{\Omega} c^2 \nabla u \cdot \nabla v  \mathrm d x

We solve the above weak formulation using the finite element method.

In the work of :cite:`Chin:1999`, :cite:`Geevers:2018`, and later :cite:`Mulder:2022`, several triangular and tetrahedral elements were discovered that could produce convergent and stable mass lumping for :math:`p \ge 2`. These elements have enriched function spaces in the interior of the element that lead to more degree-of-freedom per element than the standard Lagrange element. However, this additional computational cost is offset by the fact that these elements produce diagonal matrices that are comparatively quick to solve, which improve simulation throughput especially at scale. Firedrake supports (through FInAT) these elements up to degree 6 on triangular, and degree 3 on tetrahedral meshes. They can be selected by choosing the ``"KMV"`` finite element.

We import Firedrake as usual:

.. code-block:: python

    from firedrake import *

A simple uniform triangular mesh is created:

.. code-block:: python

    mesh = UnitSquareMesh(50, 50)

We choose a degree 2 ``KMV`` continuous function space, set it up and then create some functions used in time-stepping:

.. code-block:: python

    degree = 2
    V = FunctionSpace(mesh, "KMV", degree)

    u = TrialFunction(V)
    v = TestFunction(V)

    u_np1 = Function(V)  # timestep n+1
    u_n = Function(V)    # timestep n
    u_nm1 = Function(V)  # timestep n-1

.. note::
    The user can select orders up to p=6 for triangles and up to p=3 for tetrahedra.

We create a list to hold snapshots of the solution:

.. code-block:: python

    snapshots = []

Now we set the time-stepping variables performing a simulation for 1 second with a timestep of 0.001 seconds:

.. code-block:: python

    T = 1.0
    dt = 0.001
    t = Constant(0.0)
    step = 0

Ricker wavelets are often used to excite the domain in seismology. They have one free parameter: a peak frequency :math:`\text{peak}`, which represents the frequency with peak amplitude, not the highest frequency in the wavelet.

Here we inject a Ricker wavelet into the domain with a frequency of 6 Hz. For simplicity, we set the seismic velocity in the domain to be a constant:

.. code-block:: python

    freq = 6
    c = Constant(1.5)

We model the time evolution of the Ricker wavelet with a symbolic expression that depends on the time ``t``:

.. code-block:: python

    def RickerWavelet(t, freq, amp=1.0):
        # Shift in time so the entire wavelet is injected
        t_shifted = t - 1.0 / freq  # Time shift to center the wavelet

        factor = 1 - 2 * pi**2 * (freq**2) * (t_shifted**2)
        envelope = exp(-pi**2 * (freq**2) * (t_shifted**2))

        return amp * factor * envelope

To assemble the diagonal mass matrix, we need the matching colocated quadrature rule.
We select it by passing ``scheme="lump"`` to the measure, along with the degree of the element:

.. code-block:: python

    dxlump = dx(scheme="lump", degree=degree)

To discretize :math:`\partial_{t}^2 u` we use a central scheme

.. math::

    \partial_{t}^2 u = \frac{u^{n+1} - 2 u^{n} + u^{n-1}}{\Delta t^2}

Substituting the above into the time derivative term in the variational form leads to

.. math::

    \left(\frac{u^{n+1} - 2 u^{n} + u^{n-1}}{\Delta t^2}, v\right) + a(u,v) = \langle f, v \rangle

Using Firedrake, we specify the mass matrix using the special quadrature rule with the Measure object we created above like so:

.. code-block:: python

    m = (u - 2.0 * u_n + u_nm1) / Constant(dt * dt) * v * dxlump

.. note::
    Mass lumping is a common technique in finite elements to produce a diagonal mass matrix that can be trivially inverted resulting in a very efficient explicit time integration scheme. It's usually done with nodal basis functions and an inexact quadrature rule for the mass matrix. A diagonal matrix is obtained when the integration points coincide with the nodes of the basis function. However, when using elements of :math:`p \ge 2`, this technique does not result in a stable and accurate finite element scheme and new elements must be found such as those detailed in :cite:`Chin:1999`.

The stiffness matrix :math:`a(u,v)` is formed using a standard quadrature rule and is treated explicitly:

.. code-block:: python

    a = c*c*dot(grad(u_n), grad(v)) * dx

The source is a Dirac delta function at the center :math:`x_0` of the unit square, scaled by the Ricker wavelet :math:`\psi(t)`:

.. math::

    \langle f, v \rangle = \psi(t) v(x_0)

We represent the point :math:`x_0` with a :func:`.VertexOnlyMesh`, and define the source as a linear form on this mesh.
To apply it to :math:`v`, we interpolate the test function at :math:`x_0`:

.. code-block:: python

    source_mesh = VertexOnlyMesh(mesh, [[0.5, 0.5]])
    V_s = FunctionSpace(source_mesh, "DG", 0)
    v_s = TestFunction(V_s)
    f = interpolate(v, RickerWavelet(t, freq) * v_s * dx)

Next, we define the variational form :math:`F`, add the source term to its right-hand side, and create a :class:`.LinearVariationalSolver` to timestep with.
The mass matrix does not change in time, so we set ``constant_jacobian=True`` to assemble it only once:

.. code-block:: python

    F = m + a
    problem = LinearVariationalProblem(lhs(F), rhs(F) + f, u_np1, constant_jacobian=True)
    solver = LinearVariationalSolver(problem, solver_parameters={"ksp_type": "preonly", "pc_type": "jacobi"})

.. note::
    Since we have arranged that the mass matrix is diagonal, we can invert it with a single application of Jacobi iteration. We select this here using appropriate solver parameters, which tell PETSc to construct a solver which just applies a single step of Jacobi preconditioning.

Now we are ready to start the time-stepping loop:

.. code-block:: python

    step = 0
    while float(t) < T:
        step += 1

        # Call the solver object to do point-wise division to solve the system.

        solver.solve()

        # Exchange the solution at the two time-stepping levels.

        u_nm1.assign(u_n)
        u_n.assign(u_np1)

        # Increment the time and store a snapshot of the solution for the animation.

        t.assign(float(t) + dt)
        if step % 20 == 0:
            print(f"Elapsed time is: {float(t)}")
            snapshots.append(u_n.copy(deepcopy=True))

Finally, we plot each snapshot with matplotlib, and save the plots as an animation.
We use filled contours because a GIF file is much smaller when the plots have few colors.
The levels are closer together near zero, where most of the values of the solution lie, and consecutive levels are equally spaced in the colormap:

.. code-block:: python

    from firedrake.pyplot import tricontourf
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.animation import ArtistAnimation
    from matplotlib.colors import BoundaryNorm

    fig, axes = plt.subplots(figsize=(6, 5))
    axes.set_aspect("equal")
    s = np.linspace(-1, 1, 64)
    levels = 0.04 * np.sign(s) * np.abs(s)**1.5
    norm = BoundaryNorm(levels, 256, extend="both")
    frames = [[tricontourf(u, levels=levels, norm=norm, cmap="coolwarm", extend="both", axes=axes)] for u in snapshots]
    colorbar = fig.colorbar(frames[0][0], ticks=[-0.04, -0.02, -0.01, 0, 0.01, 0.02, 0.04])
    colorbar.minorticks_off()
    fig.tight_layout()

    animation = ArtistAnimation(fig, frames)
    animation.save("higher_order_mass_lumping.gif", writer="pillow", fps=10, dpi=80)

.. only:: html

    .. image:: higher_order_mass_lumping.gif
        :align: center
        :alt: wave that propagates from the center of the unit square

A Python script version of this demo can be found :demo:`here <higher_order_mass_lumping.py>`.

.. rubric:: References

.. bibliography:: demo_references.bib
   :filter: docname in docnames
