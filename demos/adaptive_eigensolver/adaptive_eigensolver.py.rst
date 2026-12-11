Goal-oriented adaptivity for eigenvalue problems
================================================

.. rst-class:: emphasis

    Eigenfunctions of elliptic operators are often singular near re-entrant
    corners, where uniform mesh refinement converges slowly. In this demo,
    we compute an eigenvalue on adaptively refined meshes. The cells to refine
    are marked with an a posteriori estimate of the error in the eigenvalue,
    and SLEPc runs the SOLVE--ESTIMATE--MARK--REFINE loop.

    The demo was contributed by `Pablo Brubeck
    <mailto:brubeck@protonmail.com>`__.

The Laplace eigenvalue problem on an L-shaped domain
----------------------------------------------------

We consider the Dirichlet eigenvalue problem for the Laplacian: find
:math:`u \neq 0` and :math:`\lambda` such that

.. math::
    -\Delta u = \lambda u \text{ in } \Omega, \quad u = 0 \text{ on } \partial \Omega.

We solve it on the L-shaped domain
:math:`\Omega = (0, 2)^2 \setminus [1, 2) \times [0, 1)`. The first
eigenfunction behaves like :math:`r^{2/3}` near the re-entrant corner at
:math:`(1, 1)`, so its gradient is singular there. The lowest eigenvalue is
known to many digits :cite:`Trefethen:2006`, so we can compute the
effectivity index of the error estimate. Guaranteed bounds for the same
eigenvalue are computed in the demo :doc:`poisson_adaptive_eigenvalue.py`.

We build the domain with Netgen's Open CASCADE interface, and we start from a
coarse mesh:

.. code-block:: python

  from firedrake import *
  from netgen.occ import WorkPlane, Axes, OCCGeometry, X, Z

  rect1 = WorkPlane(Axes((0, 0, 0), n=Z, h=X)).Rectangle(1, 2).Face()
  rect2 = WorkPlane(Axes((0, 1, 0), n=Z, h=X)).Rectangle(2, 1).Face()
  geometry = OCCGeometry(rect1 + rect2, dim=2)
  mesh = Mesh(geometry.GenerateMesh(maxh=0.5))

  lambda_exact = 9.6397238440219410527

We discretise the eigenproblem with quadratic Lagrange elements. We restrict
the function space to the nodes that are not on the boundary, so that the
boundary condition adds no spurious eigenvalues:

.. code-block:: python

  V = FunctionSpace(mesh, "CG", 2)
  u = TrialFunction(V)
  v = TestFunction(V)
  a = inner(grad(u), grad(v))*dx
  m = inner(u, v)*dx
  bc = DirichletBC(V, 0, "on_boundary")
  eigenproblem = LinearEigenproblem(a, m, bcs=bc, restrict=True)

Error estimate
--------------

Let :math:`(\lambda_h, u_h)` be the discrete eigenpair, and let

.. math::
    F(u_h; v) = a(u_h, v) - \lambda_h m(u_h, v)

be its residual, with :math:`a(u, v) = (\nabla u, \nabla v)` and
:math:`m(u, v) = (u, v)`. For a symmetric eigenproblem, the error in the
eigenvalue is the residual weighted by the exact eigenfunction :math:`u`
:cite:`Heuveline:2001`. Since :math:`a` is symmetric,
:math:`F(u_h; u) = (\lambda - \lambda_h)\, m(u, u_h)`. If we scale :math:`u` such
that :math:`m(u, u_h) = m(u_h, u_h)`, then

.. math::
    \lambda - \lambda_h = \frac{F(u_h; u - u_h) + F(u_h; u_h)}{m(u_h, u_h)}.

The second term is the error from solving the eigenproblem inexactly. It
vanishes when :math:`\lambda_h` is the Rayleigh quotient of :math:`u_h`.
:class:`~.EigenvalueAdaptiveMarker` replaces :math:`u` with the
eigenfunction computed in a space of one degree higher. The cell indicators
are computed with projections onto cell and facet bubbles, which are local
problems :cite:`Rognes:2013`. The indicators are computed from the forms, so
the strong form of the equation is not needed.

Adaptive solver settings
------------------------

We look for the eigenvalue closest to zero with a shift-and-invert spectral
transformation, and we solve with the shifted matrix by a sparse Cholesky
factorisation. We use a tight tolerance on the eigensolver, so that the
discretisation error dominates:

.. code-block:: python

  solver_parameters = {
      "eps_gen_hermitian": None,
      "eps_target": 0,
      "eps_tol": 1.0e-12,
      "st_type": "sinvert",
      "st_ksp_type": "preonly",
      "st_pc_type": "cholesky",
  }

The maximum number of SOLVE--ESTIMATE--MARK--REFINE cycles is set with
``eps_grid_sequence``. The loop stops early when the estimated error in the eigenvalue is
below ``goal_atol``. A cell is marked if its error indicator is at least
``goal_marking_fraction`` times the largest error indicator.
The estimate at each cycle is printed if ``goal_monitor`` is set:

.. code-block:: python

  solver_parameters.update({
      "goal_atol": 1.0e-4,
      "goal_monitor": None,
  })

Adaptive solve and error plots
------------------------------

``solve`` runs the whole loop. SLEPc assembles the operators on each new
mesh, interpolates the eigenvector from the previous mesh as the initial
guess, and solves again. The marking callback returns the cells to refine. We
pass the exact eigenvalue only so that the monitor can report the true error
and the effectivity index.

``eigenfunction`` returns the eigenfunction on the final mesh, and
``marker.estimates`` holds the estimate on each mesh. The monitor reports the
eigenvalue, the errors, and the effectivity index:

.. math::

    I = \frac{\eta}{\lambda - \lambda_h}.

We put the solve and the plots in a function, so that we can compare adaptive
and uniform refinement from the same initial mesh. Each refined mesh is added
to the mesh hierarchy of the initial mesh, so the function starts a new
:func:`~.MeshHierarchy` before each solve:

.. code-block:: python

  import matplotlib.pyplot as plt
  from firedrake.pyplot import tripcolor, triplot


  def solve_adaptively(name, marking_fraction, max_cycles):
      MeshHierarchy(mesh)

      # Solve on a sequence of adapted meshes.
      marker = EigenvalueAdaptiveMarker(exact_eigenvalue=lambda_exact)
      parameters = {**solver_parameters,
                    "eps_grid_sequence": max_cycles,
                    "goal_marking_fraction": marking_fraction}
      solver = LinearEigensolver(eigenproblem, 1, solver_parameters=parameters,
                                 marking_callback=marker)
      solver.solve()
      uh, _ = solver.eigenfunction(0)
      # The sign of an eigenfunction is arbitrary, so we choose a positive mean.
      if assemble(uh*dx) < 0:
          uh.assign(-uh)

      # Plot the eigenfunction and the final mesh.
      fig, (solution_axes, error_axes) = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
      colours = tripcolor(uh, axes=solution_axes, cmap="coolwarm")
      fig.colorbar(colours, ax=solution_axes, location="left", label="$u_h$")
      triplot(uh.function_space().mesh().unique(), axes=solution_axes,
              interior_kw={"alpha": 0.4})
      solution_axes.set_aspect("equal")

      # Plot the estimated and the true errors in the eigenvalue on each mesh.
      dofs = [estimate.num_dofs for estimate in marker.estimates]
      estimated_errors = [abs(estimate.error_estimate) for estimate in marker.estimates]
      true_errors = [abs(estimate.true_error) for estimate in marker.estimates]
      error_axes.loglog(dofs, estimated_errors, "o--", label="Error estimate")
      error_axes.loglog(dofs, true_errors, "s-", label="True error")
      error_axes.set_xlabel("Degrees of freedom")
      error_axes.set_ylabel("Absolute error in the eigenvalue")
      error_axes.legend()
      fig.savefig(f"adaptive_eigensolver_{name}.png", bbox_inches="tight")
      return marker.estimates

Adaptive refinement
-------------------

We first refine the cells whose error indicator is at least half of the
largest error indicator:

.. code-block:: python

  adaptive = solve_adaptively("adaptive", marking_fraction=0.5, max_cycles=30)

The left plot shows the eigenfunction and the adapted mesh. The right plot
shows the estimated and the true error in the eigenvalue on each mesh.

.. image:: adaptive_eigensolver_adaptive.png
   :width: 100%
   :alt: Left, the first eigenfunction and the adapted mesh, with the finest cells near the re-entrant corner. Right, the error estimate and the true error in the eigenvalue, which agree on the finer meshes.
   :align: center

The finest cells lie near the re-entrant corner, where the eigenfunction is
singular. The loop stops on the fourteenth mesh, with about 4000 degrees of
freedom, when the estimate falls below :math:`10^{-4}`. The error decays like
:math:`N^{-2}` in the number of degrees of freedom :math:`N`, which is the
optimal rate for quadratic elements. The effectivity index grows from 0.7 on
the initial mesh to 0.99 on the final mesh.

Uniform refinement
------------------

All cells are marked if the marking fraction is 0, which gives uniform refinement. We
run four cycles:

.. code-block:: python

  uniform = solve_adaptively("uniform", marking_fraction=0, max_cycles=4)

.. image:: adaptive_eigensolver_uniform.png
   :width: 100%
   :alt: Left, the first eigenfunction on a uniformly refined mesh. Right, the error estimate and the true error in the eigenvalue, which decay slowly.
   :align: center

Because of the corner singularity, the error of uniform refinement decays only
like :math:`N^{-2/3}`. The error on the final mesh, with about 2700 degrees of
freedom, is about :math:`10^{-2}`. This is about a hundred times the error on
an adapted mesh of similar size. The singularity is not resolved in the
enriched space either, so the effectivity index stays near 0.6.

A Python script version of this demo can be found :demo:`here
<adaptive_eigensolver.py>`.

.. rubric:: References

.. bibliography:: demo_references.bib
   :filter: docname in docnames
