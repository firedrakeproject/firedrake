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

Let :math:`V_h \subset H^1_0(\Omega)` be the finite element space. Write
:math:`a(u,v) = (\nabla u, \nabla v)` and :math:`m(u,v) = (u,v)` for the
stiffness and mass forms. We seek a pair
:math:`(u_h, \lambda_h) \in V_h \times \mathbb{R}` such that

.. math::

    a(u_h,v_h) = \lambda_h m(u_h,v_h) \quad \forall v_h \in V_h,
    \qquad m(u_h,u_h) = 1.

This is equation (7.3) of Bangerth and Rannacher :cite:`Bangerth:2003`.
The second equation fixes the scale of the eigenfunction. We can test it
with a scalar :math:`\mu` and write both equations as one variational problem.
Define the residual of the first equation by

.. math::

    F(u_h,\lambda_h;v) = a(u_h,v) - \lambda_h m(u_h,v).

Then the pair satisfies

.. math::

    F(u_h,\lambda_h;v_h) + \mu\bigl(m(u_h,u_h)-1\bigr) = 0
    \quad \forall (v_h,\mu) \in V_h \times \mathbb{R}.

How symmetry simplifies the error estimate
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

In general, the error representation involves both a primal and a dual
eigenfunction :cite:`Heuveline:2001`. Here both forms are real and symmetric,
so we can use the same eigenfunction for both. To see how the normalisation
enters the estimate, let :math:`u` and :math:`u_h` have unit mass norm and
write :math:`e = u-u_h`. In equation (7.10) of :cite:`Bangerth:2003`, choose
both discrete test functions to be zero. The two residual terms are equal,
and the remainder contributes the second term in the following identity.

.. math::

    \lambda-\lambda_h = F(u_h,\lambda_h;u)
        + \tfrac12(\lambda-\lambda_h)m(e,e).

Since :math:`1-\tfrac12 m(e,e) = m(u_h,u)`, we obtain

.. math::

    (\lambda-\lambda_h)m(u_h,u) = F(u_h,\lambda_h;u).

We can also derive this identity directly by testing the exact equation
with :math:`u_h` and using symmetry. This derivation works for any scale
of either eigenfunction and even for an inexact discrete solve.

Assume that :math:`m(u_h,u) \ne 0`. Rescale the exact eigenfunction to
:math:`w = u\,m(u_h,u_h)/m(u_h,u)`. Then :math:`m(u_h,w)=m(u_h,u_h)`.
Split the test function as :math:`w=(w-u_h)+u_h` to obtain

.. math::

    \lambda-\lambda_h =
    \frac{F(u_h,\lambda_h;w-u_h)}{m(u_h,u_h)}
    + \frac{F(u_h,\lambda_h;u_h)}{m(u_h,u_h)}.

:class:`~.EigenvalueAdaptiveMarker` approximates :math:`w` by solving the
same eigenproblem in a space of one degree higher and applying the same
scaling. The first term estimates the discretisation error. To distribute
it over the cells, the marker uses local projections onto cell and facet
bubbles :cite:`Rognes:2013`. The second term measures the solver error and
vanishes when :math:`\lambda_h` is the Rayleigh quotient of :math:`u_h`.

The built-in marker assumes symmetry. For a nonsymmetric problem, pass
a custom ``marking_callback`` to :class:`~.LinearEigensolver`. If the
estimator needs a dual eigenfunction, the callback must compute it.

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

Set ``eps_grid_sequence`` to the maximum number of SOLVE--ESTIMATE--MARK--REFINE
cycles. The marker stops refinement when the absolute value of the error
estimate falls below ``goal_atol``. It marks cells whose indicator magnitude
is at least ``goal_marking_fraction`` times the largest magnitude.
Set ``goal_monitor`` to print each estimate.

.. code-block:: python

  solver_parameters.update({
      "eps_grid_sequence": 30,
      "goal_marking_fraction": 0.5,
      "goal_atol": 1.0e-4,
      "goal_monitor": None,
  })

Adaptive solve and error plots
------------------------------

``solve`` runs the whole loop. Firedrake assembles the operators on each new
mesh. SLEPc interpolates the eigenvector from the previous mesh to use as
the initial guess and solves again. The marking callback returns the cells
to refine. We supply the exact eigenvalue to compute the true error and
the effectivity index for the monitor and the plots.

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


  def solve_adaptively(name, parameters):
      MeshHierarchy(mesh)

      # Solve on a sequence of adapted meshes.
      marker = EigenvalueAdaptiveMarker(exact_eigenvalue=lambda_exact)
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

  adaptive = solve_adaptively("adaptive", solver_parameters)

The left plot shows the eigenfunction and the adapted mesh. The right plot
shows the estimated and the true error in the eigenvalue on each mesh.

.. image:: adaptive_eigensolver_adaptive.png
   :width: 100%
   :alt: Left, the first eigenfunction and the adapted mesh, with the finest cells near the re-entrant corner. Right, the error estimate and the true error in the eigenvalue, which agree on the finer meshes.
   :align: center

The finest cells lie near the re-entrant corner, where the eigenfunction is
singular. The loop stops on the fourteenth mesh, with 3909 degrees of
freedom, when the estimate falls below :math:`10^{-4}`. The error decays like
:math:`N^{-2}` in the number of degrees of freedom :math:`N`, which is the
optimal rate for quadratic elements. The effectivity index grows from 0.7 on
the initial mesh to 0.99 on the final mesh.

Uniform refinement
------------------

All cells are marked if the marking fraction is 0, which gives uniform refinement. We
run four cycles:

.. code-block:: python

  uniform_parameters = {**solver_parameters, "eps_grid_sequence": 4, "goal_marking_fraction": 0}
  uniform = solve_adaptively("uniform", uniform_parameters)

.. image:: adaptive_eigensolver_uniform.png
   :width: 100%
   :alt: Left, the first eigenfunction on a uniformly refined mesh. Right, the error estimate and the true error in the eigenvalue, which decay slowly.
   :align: center

Because of the corner singularity, the error of uniform refinement decays only
like :math:`N^{-2/3}`. The enriched space also resolves the singularity
slowly, so the effectivity index stays near 0.6.

Comparison of adaptive and uniform refinement
---------------------------------------------

We plot the true errors on the same axes to compare the two strategies at
a given number of degrees of freedom.

.. code-block:: python

  fig, axes = plt.subplots(figsize=(7, 4), layout="constrained")
  for estimates, style, label in [(adaptive, "o-", "Adaptive"), (uniform, "s--", "Uniform")]:
      dofs = [estimate.num_dofs for estimate in estimates]
      errors = [abs(estimate.true_error) for estimate in estimates]
      axes.loglog(dofs, errors, style, label=label)
  axes.set_xlabel("Degrees of freedom")
  axes.set_ylabel("Absolute error in the eigenvalue")
  axes.grid(alpha=0.3)
  axes.legend()
  fig.savefig("adaptive_eigensolver_comparison.png", bbox_inches="tight")

.. image:: adaptive_eigensolver_comparison.png
   :width: 85%
   :alt: The two curves start at the same error. The error decreases faster with adaptive refinement.
   :align: center

With 2037 degrees of freedom, adaptive refinement gives an absolute error
of :math:`2.47 \times 10^{-4}`. Uniform refinement uses 2689 degrees of
freedom and still gives an error of :math:`9.37 \times 10^{-3}`.

A Python script version of this demo can be found :demo:`here
<adaptive_eigensolver.py>`.

.. rubric:: References

.. bibliography:: demo_references.bib
   :filter: docname in docnames
