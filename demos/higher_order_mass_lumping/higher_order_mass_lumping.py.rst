Scalar wave equation with higher-order mass lumping
===================================================

.. rst-class:: emphasis

    In this demo, we solve the scalar wave equation with a fully explicit, higher-order
    (up to degree 6) mass lumping technique for triangular and tetrahedral meshes.
    The top boundary is a free surface, and a Clayton-Engquist absorbing boundary condition removes most reflections from the other sides.

    The demo was contributed by `Keith J. Roberts <mailto:krober@usp.br>`__, with additions from `Alexandre Olender <mailto:olender@usp.br>`__.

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

The domain :math:`\Omega` represents a small part of a medium below a free surface, for example the surface of the Earth.
The top boundary :math:`\Gamma_F` is the free surface:

.. math::

    c^2 \nabla u \cdot n = 0 \quad \text{on} \ \Gamma_F

The other sides :math:`\Gamma_A` are artificial. Thus waves must leave :math:`\Omega` through
:math:`\Gamma_A` and not reflect back into the domain.
We apply the first-order Clayton-Engquist absorbing boundary condition of :cite:`Clayton:1977`:

.. math::

    \partial_{t} u + c \nabla u \cdot n = 0 \quad \text{on} \ \Gamma_A

where :math:`n` is the outward unit normal. This condition absorbs exactly the plane waves that arrive
normal to the boundary. It absorbs most of the other waves, but a small part of them reflects back into the domain. Therefore, other absorbing boundary conditions can also be used instead of this one or together with it.

The weak formulation is finding :math:`u \in V` such that, for all :math:`v \in V`:

.. math::

    (\rho \partial_{t}^2 u, v) + a(u,v) + b(\partial_{t} u, v) = \langle f, v \rangle

where :math:`\langle \cdot, \cdot \rangle` denotes the pairing between :math:`V^{*}` and :math:`V`, :math:`(\cdot, \cdot)` denotes the :math:`L^{2}(\Omega)` inner product, and :math:`a(\cdot, \cdot) : H^{1}(\Omega) \times H^{1}(\Omega)\rightarrow \mathbb{R}` is the elliptic operator given by:

.. math::

    a(u, v) := \int_{\Omega} c^2 \nabla u \cdot \nabla v  \mathrm d x

The boundary term :math:`b(\cdot, \cdot)` comes from integration by parts and the absorbing boundary condition:

.. math::

    b(\partial_{t} u, v) := \int_{\Gamma_A} c \, \partial_{t} u \, v \mathrm d s

The free surface condition is natural in the finite element method: integration by parts gives the term
:math:`-\int_{\Gamma_F} c^2 \nabla u \cdot n \, v \mathrm d s`, which is zero on :math:`\Gamma_F`.
Thus we impose this condition when we leave out the integral over :math:`\Gamma_F`.

We solve the above weak formulation using the finite element method.

In the work of :cite:`Chin:1999`, :cite:`Geevers:2018`, and later :cite:`Mulder:2022`, several triangular and tetrahedral elements were discovered that could produce convergent and stable mass lumping for :math:`p \ge 2`. These elements have enriched function spaces in the interior of the element that lead to more degrees of freedom per element than the standard Lagrange element. However, this additional computational cost is offset by the fact that these elements produce diagonal matrices that are comparatively quick to solve, which improve simulation throughput especially at scale. Firedrake supports (through FInAT) these elements up to degree 6 on triangular, and degree 3 on tetrahedral meshes. They can be selected by choosing the ``"KMV"`` finite element.

We import Firedrake as usual:

.. code-block:: python

    from firedrake import *

We use element sizes from :cite:`Roberts:2022` for this frequency, thus we use 9 cells
along each side:

.. code-block:: python

    mesh = UnitSquareMesh(9, 9)

We choose a degree 4 ``KMV`` continuous function space, set it up and then create some functions used in time-stepping:

.. code-block:: python

    degree = 4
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

The explicit central scheme that we use below is stable only if the timestep is sufficiently small.
:cite:`Mulder:2014` gives the maximum stable timestep

.. math::

    \Delta t_{\max} = \frac{2}{\sqrt{\mu_{\max}}}

where :math:`\mu_{\max}` is the largest eigenvalue of :math:`M^{-1} K`, :math:`M` is the lumped mass matrix,
and :math:`K` is the matrix of :math:`a(\cdot, \cdot)`. The applied absorbing boundary condition introduces a dissipative contribution and does not impose a more restrictive stability condition than the undamped central-difference scheme.
For this mesh, :math:`\Delta t_{\max} \approx 5.6` ms.
We round it down to :math:`\Delta t = 5` ms, so that the simulation time :math:`T = 1` second contains a whole number of timesteps:

.. code-block:: python

    T = 1.0
    dt = 0.005  # 200 timesteps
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

We also lump the boundary term :math:`b(\cdot, \cdot)`. On each boundary edge, we use the ``KMV`` nodes on
that edge as the quadrature points. The weight of each node is the integral of its basis function over the edge,
which we compute with FIAT. Thus the boundary term also gives a diagonal matrix:

.. code-block:: python

    import FIAT
    import finat
    import numpy as np

    def kmv_edge_rule(degree):
        triangle = FIAT.ufc_simplex(2)
        interval = FIAT.ufc_simplex(1)
        element = FIAT.KongMulderVeldhuizen(triangle, degree)
        nodes = np.array([next(iter(ell.get_point_dict())) for ell in element.dual_basis()])
        on_edge = np.isclose(nodes[:, 1], 0.0)  # The edge where the second coordinate is zero

        # Integrate the basis functions along the edge
        line_rule = FIAT.create_quadrature(interval, element.degree())
        s = np.asarray(line_rule.get_points())[:, 0]
        values = element.tabulate(0, np.column_stack([s, 0 * s]))[(0, 0)]
        weights = values[on_edge] @ line_rule.get_weights()

        points = finat.point_set.PointSet(nodes[on_edge, :1])
        return finat.quadrature.QuadratureRule(points, weights, ref_el=interval)

We pass this rule to the exterior facet measure ``ds``.
:func:`.UnitSquareMesh` marks the sides :math:`x = 0`, :math:`x = 1`, :math:`y = 0` and :math:`y = 1`
with the boundary ids 1, 2, 3 and 4. We integrate only over :math:`\Gamma_A`, which has the ids 1, 2 and 3:

.. code-block:: python

    absorbing_ids = (1, 2, 3)
    dslump = ds(absorbing_ids, scheme=kmv_edge_rule(degree))

To discretize :math:`\partial_{t}^2 u` we use a central scheme

.. math::

    \partial_{t}^2 u = \frac{u^{n+1} - 2 u^{n} + u^{n-1}}{\Delta t^2}

We also approximate :math:`\partial_{t} u` in the boundary term with the central difference

.. math::

    \partial_{t} u = \frac{u^{n+1} - u^{n-1}}{2 \Delta t}

which has the same second-order accuracy. We evaluate :math:`a(\cdot, \cdot)` at the known solution :math:`u^{n}`.
Substituting the above into the variational form leads to

.. math::

    \left(\frac{u^{n+1} - 2 u^{n} + u^{n-1}}{\Delta t^2}, v\right) + a(u^{n},v) + b\left(\frac{u^{n+1} - u^{n-1}}{2 \Delta t}, v\right) = \langle f, v \rangle

Using Firedrake, we specify the mass matrix using the special quadrature rule with the Measure object we created above like so:

.. code-block:: python

    m = (u - 2.0 * u_n + u_nm1) / Constant(dt * dt) * v * dxlump

.. note::
    Mass lumping is a common technique in finite elements to produce a diagonal mass matrix that can be trivially inverted resulting in a very efficient explicit time integration scheme. It's usually done with nodal basis functions and an inexact quadrature rule for the mass matrix. A diagonal matrix is obtained when the integration points coincide with the nodes of the basis function. However, when using elements of :math:`p \ge 2`, this technique does not result in a stable and accurate finite element scheme and new elements must be found such as those detailed in :cite:`Chin:1999`.

The stiffness matrix :math:`a(u,v)` is formed using a standard quadrature rule and is treated explicitly:

.. code-block:: python

    a = c*c*dot(grad(u_n), grad(v)) * dx

The boundary term contains the unknown :math:`u^{n+1}`, which we represent with the trial function ``u``.
The lumped boundary term adds a diagonal matrix to the diagonal mass matrix, thus the time integration stays explicit:

.. code-block:: python

    b = c * (u - u_nm1) / Constant(2 * dt) * v * dslump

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
The matrix on the left-hand side is the sum of the mass matrix and the matrix of the boundary term.
This matrix does not change in time, so we set ``constant_jacobian=True`` to assemble it only once:

.. code-block:: python

    F = m + a + b
    problem = LinearVariationalProblem(lhs(F), rhs(F) + f, u_np1, constant_jacobian=True)
    solver = LinearVariationalSolver(problem, solver_parameters={"ksp_type": "preonly", "pc_type": "jacobi"})

.. note::
    Since we have arranged that the mass matrix and the matrix of the boundary term are diagonal, we can invert their sum with a single application of Jacobi iteration. We select this here using appropriate solver parameters, which tell PETSc to construct a solver which just applies a single step of Jacobi preconditioning.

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
        if step % 4 == 0:
            print(f"Elapsed time is: {float(t)}")
            snapshots.append(u_n.copy(deepcopy=True))

Finally, we plot each snapshot with matplotlib, and save the plots as an animation.
We use filled contours because a GIF file is much smaller when the plots have few colors.
The levels are closer together near zero, where most of the values of the solution lie, and consecutive levels are equally spaced in the colormap.

On this coarse mesh, the solution is a polynomial of degree 5 in each large cell, because the ``KMV`` element of degree 4 adds bubble functions of degree 5.
:func:`~.tricontourf` divides each cell into triangles, evaluates the solution at their vertices,
and draws a linear function on each triangle. The keyword argument ``num_sample_points`` controls how many times each cell is divided.
The default value, ``num_sample_points=10``, divides each edge into only two segments.
For this solution, the plot would then show a coarse and angular wavefront that does not represent the computed solution.
When a solution of high degree is plotted, the resolution of the plot must be sufficient
for the polynomials in each cell, not only for the mesh.
Each increase of ``num_sample_points`` by a factor of four divides each edge into two times as many segments,
thus the value should be 4, 16, 64, 256, and so on.
We use ``num_sample_points=64``, which divides each edge into 8 segments.
Thus the plot evaluates the solution at points that are approximately 0.014 apart:

.. code-block:: python

    from firedrake.pyplot import tricontourf
    import matplotlib.pyplot as plt
    from matplotlib.animation import ArtistAnimation
    from matplotlib.colors import BoundaryNorm

    fig, axes = plt.subplots(figsize=(6, 5))
    axes.set_aspect("equal")
    s = np.linspace(-1, 1, 64)
    levels = 0.04 * np.sign(s) * np.abs(s)**1.5
    norm = BoundaryNorm(levels, 256, extend="both")
    frames = [[tricontourf(u, levels=levels, norm=norm, cmap="coolwarm", extend="both", axes=axes,
                           num_sample_points=64)] for u in snapshots]
    colorbar = fig.colorbar(frames[0][0], ticks=[-0.04, -0.02, -0.01, 0, 0.01, 0.02, 0.04])
    colorbar.minorticks_off()
    fig.tight_layout()

    animation = ArtistAnimation(fig, frames)
    animation.save("higher_order_mass_lumping.gif", writer="pillow", fps=10, dpi=80)

.. only:: html

    .. image:: higher_order_mass_lumping.gif
        :align: center
        :alt: wave that propagates from the center of the unit square, reflects from the top, and leaves through the other sides

A Python script version of this demo can be found :demo:`here <higher_order_mass_lumping.py>`.

.. rubric:: References

.. bibliography:: demo_references.bib
   :filter: docname in docnames
