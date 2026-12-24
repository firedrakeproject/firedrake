Using nonlinear fieldsplit in Firedrake
=======================================

Contributed by `Pablo Brubeck <mailto:brubeck@protonmail.com>`_.

In this demo we show how to use PETSc's
`SNESFIELDSPLIT <https://petsc.org/release/manualpages/SNES/SNESFIELDSPLIT/>`__
in Firedrake, both as a nonlinear solver and as a nonlinear preconditioner.

When solving a mixed problem with Newton's method, we can use
`PCFIELDSPLIT <https://petsc.org/release/manualpages/PC/PCFIELDSPLIT/>`__
to :ref:`precondition the linear system <mixed-preconditioning>` at each
Newton step.
With ``SNESFIELDSPLIT`` we split the nonlinear equations themselves.
Each split solves for one field or group of fields while holding the
others fixed. We write a single variational form on a mixed function
space. Firedrake assembles the residual and Jacobian for each split,
so we can specify the entire iteration through solver parameters.

We illustrate this with the Ambrosio--Tortorelli model for image
segmentation :cite:`Ambrosio:1990`. The two unknowns are the intensity
of a smoothed image and a field that identifies its edges. The coupled
problem is nonlinear, but fixing either field gives a symmetric
positive definite linear system for the other. We first solve these
systems alternately using nonlinear block Gauss--Seidel. We then use
one sweep to precondition Anderson acceleration and compare both
methods with Newton's method.

Image segmentation
------------------

Download :download:`david_talking.jpg <../images/david_talking.jpg>`
and put it in the directory where you run the script. The photograph
shows David Ham presenting Firedrake. We use Pillow to sample the
intensity on a grid with one pixel per vertex. Zero is black and one
is white.

.. code-block:: python

   from firedrake import *
   import matplotlib.pyplot as plt
   import numpy as np
   from PIL import Image

   nx, ny = 192, 128
   with Image.open("david_talking.jpg") as photo:
       pixels = np.asarray(photo.convert("L").resize((nx + 1, ny + 1))) / 255

We measure distances in pixels. On this mesh the coordinates and the
continuous piecewise linear functions have the same vertex ordering.
We use the coordinates to find the pixel at each vertex, since Firedrake
can reorder the vertices. The first row of the image is at the top of
the mesh.

.. code-block:: python

   mesh = RectangleMesh(nx, ny, nx, ny)
   V = FunctionSpace(mesh, "CG", 1)
   g = Function(V)
   i, j = np.rint(mesh.coordinates.dat.data_ro).astype(int).T
   g.dat.data[:] = pixels[ny - j, i]

The energy
----------

Let :math:`g` be the input intensity, :math:`u` the restored intensity
and :math:`w` the edge indicator. We seek a local minimum of

.. math::

   E(w, u) = \int_\Omega (u-g)^2
     + \alpha (w^2 + \eta) |\nabla u|^2
     + \beta \left(\varepsilon |\nabla w|^2
                  + \frac{(1-w)^2}{4\varepsilon}\right) \,\mathrm{d}x.

The first term keeps :math:`u` close to the photograph. The parameter
:math:`\alpha` sets the strength of the smoothing penalty. Where
:math:`w` is close to zero, the penalty is small and :math:`u` can
change sharply. The small positive constant :math:`\eta` keeps the diffusion
coefficient positive even at an edge. The last term favours :math:`w=1`
away from edges. The coefficient :math:`\beta` sets the cost of creating
edges and :math:`\varepsilon` sets the width of the transition.
We use a :class:`.Constant` for each parameter so that we can change
its value without rebuilding the form.

We put :math:`w` first in the mixed space so that the first solve
detects edges in the original photograph. We differentiate the energy
to obtain both equations and use natural boundary conditions. We pass
the energy as the objective to :class:`.NonlinearVariationalProblem`
so that the SNES line search and trust region can use it to assess
trial steps.

.. code-block:: python

   Z = V * V
   z = Function(Z)
   w, u = split(z)
   alpha = Constant(1.0)
   beta = Constant(0.01)
   eps = Constant(0.5)
   eta = Constant(1.0e-5)
   E = ((u - g)**2 + alpha*(w**2 + eta)*inner(grad(u), grad(u))
        + beta*(eps*inner(grad(w), grad(w)) + (1 - w)**2/(4*eps)))*dx
   F = derivative(E, z)
   problem = NonlinearVariationalProblem(F, z, objective=E)

Alternating minimisation
------------------------

At fixed :math:`u`, the equation for :math:`w` is

.. math::

   -\beta\varepsilon\Delta w
   + \left(\frac{\beta}{4\varepsilon} + \alpha |\nabla u|^2\right)w
   = \frac{\beta}{4\varepsilon}.

The extra reaction term drives :math:`w` towards zero where the
intensity changes rapidly. With this updated :math:`w`, we solve

.. math::

   u - \alpha\nabla\cdot\left((w^2+\eta)\nabla u\right) = g.

Each equation has a symmetric positive definite matrix. An exact
solve minimises the energy in that field, so a sweep cannot increase
the energy. The energy is not jointly convex, so this argument does
not guarantee a global minimum. Bourdin :cite:`Bourdin:1999` describes
the same alternating minimisation with the image updated first.

A multiplicative fieldsplit implements this nonlinear block Gauss--Seidel
sweep. PETSc takes one split per field in order. We use a
:ref:`nested options block <nested_options_blocks>` to apply the prefix
``fieldsplit_`` to the options for both splits. Here
`ksponly <https://petsc.org/release/manualpages/SNES/SNESKSPONLY/>`__
performs one linear solve per field. We use conjugate gradients (CG)
with PETSc's algebraic multigrid preconditioner
`GAMG <https://petsc.org/release/manualpages/PC/PCGAMG/>`__.
To change the linear solver for :math:`u` alone,
use the prefix ``fieldsplit_1_``.

.. code-block:: python

   cg = {"ksp_norm_type": "unpreconditioned", "ksp_rtol": 1.0e-8}
   gauss_seidel = {
       "snes_type": "fieldsplit",
       "snes_fieldsplit_type": "multiplicative",
       "fieldsplit": {
           **cg,
           "snes_type": "ksponly",
           "ksp_type": "cg",
           "pc_type": "gamg",
       },
   }

For nonlinear block Jacobi, change ``multiplicative`` to ``additive``
and increase ``snes_max_it`` to 100 in the options below.
Both solves will then use the fields from the start of the sweep.
In particular, the first smoothing step will ignore the edges that
the first solve detects. For the reverse Gauss--Seidel order, set
``snes_fieldsplit_0_fields`` to ``"1"`` and ``snes_fieldsplit_1_fields``
to ``"0"``.

We use the same problem and initial guess :math:`(w,u)=(1,g)` for all
five solvers. We test convergence with the Euclidean norm of the
coupled residual relative to its initial value. To compare methods
that stop before they reach the tolerance, we specify which stopping
reasons to accept when we call the solver.

.. code-block:: python

   rtol = 1.0e-8


   def solve_with(problem: NonlinearVariationalProblem, parameters: dict,
                  *, allowed_reasons: tuple = ()) -> np.ndarray:
       """Return the relative residual norms, including the initial value.

       Parameters
       ----------
       problem
           The coupled problem.
       parameters
           The options for the nonlinear solver.
       allowed_reasons
           The SNES divergence reasons for which to retain the history.
       """
       problem.u.sub(0).assign(1)
       problem.u.sub(1).assign(g)
       options = {"snes_rtol": rtol, "snes_stol": 0.0, "snes_max_it": 50, **parameters}
       solver = NonlinearVariationalSolver(problem, solver_parameters=options)
       snes = solver.snes
       snes.setConvergenceHistory()
       try:
           solver.solve()
       except ConvergenceError:
           if snes.getConvergedReason() not in allowed_reasons:
               raise
       print(snes.getType(), snes.getConvergedReason().name, f"energy {assemble(problem.E):.6f}")
       norms, _ = snes.getConvergenceHistory()
       return norms / norms[0]


   gs = solve_with(problem, gauss_seidel)

We put the nodal values back in pixel order to display the two fields
alongside the input. Dark pixels in the last panel mark edges.

.. code-block:: python

   edges = np.empty_like(pixels)
   restored = np.empty_like(pixels)
   edges[ny - j, i] = z.sub(0).dat.data_ro
   restored[ny - j, i] = z.sub(1).dat.data_ro

   fig, axes = plt.subplots(1, 3, figsize=(12, 3.1), layout="constrained")
   for ax, data, title in zip(axes, (pixels, restored, edges),
                              ("Photograph", "Restored intensity $u$", "Edge indicator $w$")):
       ax.imshow(data, cmap="gray", vmin=0, vmax=1)
       ax.set_title(title)
       ax.set_axis_off()
   fig.savefig("fieldsplit_segmentation.png", dpi=160, bbox_inches="tight")

.. image:: fieldsplit_segmentation.png
   :align: center
   :width: 100%
   :alt: David Ham presenting Firedrake, the smoothed photograph and the edge indicator.

The outline of the pointing hand remains sharp, while much of the
projected text fades. The edge indicator also picks out the watch
and the conference badge.

Nonlinear preconditioning
-------------------------

We can accelerate Gauss--Seidel by using the result of one sweep as
a candidate for
`Anderson acceleration <https://petsc.org/release/manualpages/SNES/SNESANDERSON/>`__
:cite:`brune2015composing`.
Anderson acceleration combines information from previous sweeps.
The options under ``npc`` configure the nonlinear preconditioner.
We skip its convergence test so that it performs exactly one sweep.
The outer solver still tests the coupled residual.

.. code-block:: python

   one_sweep = {
       **gauss_seidel,
       "snes_max_it": 1,
       "snes_convergence_test": "skip",
   }
   anderson = solve_with(problem, {"snes_type": "anderson", "npc": one_sweep})

To try nonlinear GMRES with the same preconditioner, replace
``anderson`` with ``ngmres``. See also the
:doc:`Allen--Cahn demo <nonlinear_pc_allen_cahn.py>` for an introduction
to nonlinear preconditioning.

Comparison with Newton's method
-------------------------------

The mixed derivative of :math:`w^2|\nabla u|^2` couples the two fields.
The full Hessian can be indefinite even though both diagonal blocks
are positive definite. We first solve the coupled Newton equations by
LU factorisation. Both the backtracking line search and the trust-region
method use :math:`E` to decide whether to accept a step. If the Hessian
is indefinite, the Newton direction need not decrease :math:`E`, so
backtracking can fail.

.. code-block:: python

   lu = {
       "mat_type": "aij",
       "ksp_type": "preonly",
       "pc_type": "lu",
       "pc_factor_mat_solver_type": "mumps",
   }
   backtracking = {**lu, "snes_type": "newtonls", "snes_linesearch_type": "bt"}
   trust_lu = {**lu, "snes_type": "newtontr"}
   Reason = PETSc.SNES.ConvergedReason
   newton = solve_with(problem, backtracking,
                       allowed_reasons=(Reason.DIVERGED_LINE_SEARCH, Reason.DIVERGED_MAX_IT))
   trust_region = solve_with(problem, trust_lu, allowed_reasons=(Reason.DIVERGED_MAX_IT,))

A trust region also lets us use negative curvature. The Steihaug--Toint
method truncates conjugate gradients when it encounters negative
curvature or reaches the boundary of the trust region.

For a fair comparison with nonlinear Gauss--Seidel, we use the same
GAMG settings for each field and the same relative tolerance on the
unpreconditioned residual for both the scalar and coupled CG solves.
Truncated CG requires a symmetric positive definite preconditioner.
We therefore use a symmetric multiplicative ``PCFIELDSPLIT`` on the
positive definite diagonal blocks of the Hessian. Each application
visits the fields in the order :math:`w, u, w` and uses one GAMG
V-cycle per visit.

.. code-block:: python

   truncated = solve_with(problem, {
       **cg,
       "snes_type": "newtontr",
       "ksp_type": "stcg",
       "pc_type": "fieldsplit",
       "pc_fieldsplit_type": "symmetric_multiplicative",
       "fieldsplit": {"ksp_type": "preonly", "pc_type": "gamg"},
   })

We plot the relative residual norm after each outer iteration.

.. code-block:: python

   fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
   for name, history in [
       ("Newton (backtracking)", newton),
       ("Trust region (LU)", trust_region),
       ("Trust region (truncated CG)", truncated),
       ("Gauss–Seidel", gs),
       ("Anderson with Gauss–Seidel", anderson),
   ]:
       print(f"{name}: {len(history) - 1} iterations, relative residual {history[-1]:.2e}")
       ax.semilogy(history, label=name, linewidth=2)
   ax.axhline(rtol, color="0.4", linestyle=":")
   ax.set(xlabel="Outer iteration", ylabel="Relative residual norm")
   ax.legend()
   fig.savefig("fieldsplit_convergence.png", dpi=160)

.. image:: fieldsplit_convergence.png
   :align: center
   :width: 90%
   :alt: Relative residual norms for the two fieldsplit methods and three Newton solvers.

The table shows how much work the inner solvers did for this image.
The methods that converge give the same energy to six decimal places,
:math:`E = 20.585490`.

.. list-table:: Solver outcomes and counts over each run
   :header-rows: 1

   * - Method
     - Outcome
     - Outer iterations
     - CG iterations
     - GAMG V-cycles
   * - Newton (backtracking, LU)
     - Line search failed
     - 13
     - --
     - --
   * - Trust region (LU)
     - Iteration limit
     - 50
     - --
     - --
   * - Trust region (truncated CG)
     - Converged
     - 16
     - 92 (coupled)
     - 276
   * - Gauss--Seidel
     - Converged
     - 33
     - 528 (scalar)
     - 528
   * - Anderson with Gauss--Seidel
     - Converged
     - 15
     - 240 (scalar)
     - 240

The CG iterations solve different problems. Gauss--Seidel uses CG
on each scalar equation in turn. Newton uses CG on the coupled
Hessian and can truncate the solve at the trust-region boundary or
when it detects negative curvature. The last column counts scalar
V-cycles across both fields. It excludes assembly, multigrid setup
and the cost of applying the coupled Hessian, so these counts alone
cannot tell us which method is fastest.

To reproduce the CG counts, add ``"ksp_converged_reason": None`` to
``cg``. To count V-cycles, add ``"mg_coarse_ksp_converged_reason": None``
to each block that sets ``"pc_type": "gamg"``. Each V-cycle solves
one problem on the coarsest grid.

Try doubling :math:`\beta`. Which details of the photograph disappear
from the edge indicator as edges become more expensive?

A Python script version of this demo is available as
:demo:`nonlinear_fieldsplit.py <nonlinear_fieldsplit.py>`.

.. rubric:: References

.. bibliography:: demo_references.bib
   :filter: docname in docnames
