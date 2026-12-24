Nonlinear fieldsplit for coupled reaction-diffusion equations
==============================================================

Contributed by Robert C. Kirby
and `Josh Hope-Collins <https://profiles.imperial.ac.uk/joshua.hope-collins13>`_.

The linear ``fieldsplit`` preconditioner divides a system into blocks
and combines the updates from the block solves. Its nonlinear analogue,
the PETSc SNES type ``fieldsplit``, solves the equations for one field or
group of fields while holding the other fields fixed.

In a nonlinear block Jacobi sweep, all splits start from the same
solution. The updates are applied together at the end of the sweep.
In a nonlinear block Gauss-Seidel sweep, each update is applied
immediately, so the next split uses the latest values of the fields
updated by the preceding splits.

This demo shows how to use ``fieldsplit`` as a solver by itself
and as a nonlinear preconditioner for an accelerated nonlinear solver.
For a review of these methods, see :cite:`brune2015composing`. The
demo on :doc:`nonlinear preconditioning for the Allen-Cahn equation
<nonlinear_pc_allen_cahn.py>` gives an introduction to
nonlinear preconditioning.

The problem
-----------

We solve two coupled semilinear diffusion-reaction equations on the
unit square :math:`\Omega`,

.. math::

   -\Delta u_1 + u_1^3 + \beta u_1 u_2^2 &= f_1, \\
   -\Delta u_2 + u_2^3 + \beta u_1^2 u_2 &= f_2,

with :math:`u_1 = u_2 = 0` on :math:`\partial\Omega`. The parameter
:math:`\beta \geq 0` sets how strongly the equations are coupled. When
:math:`\beta = 0` the equations are independent.

These equations are the Euler-Lagrange equations of the energy

.. math::

   E(u_1, u_2) = \int_\Omega \frac{1}{2}|\nabla u_1|^2
   + \frac{1}{2}|\nabla u_2|^2
   + \frac{1}{4}u_1^4 + \frac{1}{4}u_2^4
   + \frac{\beta}{2}u_1^2 u_2^2
   - f_1 u_1 - f_2 u_2 \, \mathrm{d}x.

The Hessian of the reaction part of the integrand has the determinant

.. math::

   3\beta(u_1^4 + u_2^4) + (9 - 3\beta^2)u_1^2 u_2^2.

For :math:`0 \leq \beta \leq 3`, this determinant and both diagonal
entries of the Hessian are nonnegative. The reaction energy is therefore
convex. The gradient terms make the total energy strictly convex under
the Dirichlet boundary conditions, so the problem has a unique solution.

A nonlinear block Gauss-Seidel sweep minimizes :math:`E` first with
respect to :math:`u_1` at fixed :math:`u_2`, then with respect to
:math:`u_2` at the updated value of :math:`u_1`. Neither step can
increase the energy. Each subproblem is a strictly monotone semilinear
equation, for which Newton's method works well.

We first import Firedrake and make the mesh and the mixed function
space.

.. code-block:: python

  from firedrake import *

  mesh = UnitSquareMesh(32, 32)
  V = FunctionSpace(mesh, "CG", 1)
  W = V * V

We use the strongest coupling for which the energy is convex, and two
forcing terms with different shapes so that the solution is not
symmetric in :math:`u_1` and :math:`u_2`.

.. code-block:: python

  x, y = SpatialCoordinate(mesh)
  beta = Constant(3)
  f1 = Constant(200)
  f2 = 800*x*sin(pi*x)*sin(pi*y)

The residual is the weak form of the two equations, and there is a
homogeneous Dirichlet condition on each field. We put the code that
makes the solver into a function because we will use several different
sets of solver parameters.

.. code-block:: python

  w = Function(W)
  u1, u2 = split(w)
  v1, v2 = TestFunctions(W)

  F = (inner(grad(u1), grad(v1))*dx
       + inner(u1**3 + beta*u1*u2**2 - f1, v1)*dx
       + inner(grad(u2), grad(v2))*dx
       + inner(u2**3 + beta*u1**2*u2 - f2, v2)*dx)

  bcs = [DirichletBC(W.sub(i), 0, "on_boundary") for i in range(2)]

  problem = NonlinearVariationalProblem(F, w, bcs)


  def solve_with(parameters, monitor=None):
      w.zero()
      solver = NonlinearVariationalSolver(
          problem, solver_parameters=parameters)
      if monitor is not None:
          solver.snes.setMonitor(monitor)
      solver.solve()
      return solver.snes.getIterationNumber()

For reference, Newton's method on the coupled system converges in a few
iterations.

.. code-block:: python

  newton = {
      "snes_type": "newtonls",
      "snes_rtol": 1e-8,
      "mat_type": "aij",
      "ksp_type": "preonly",
      "pc_type": "lu",
  }

  print(f"Newton: {solve_with(newton)} iterations")

Nonlinear Gauss-Seidel
----------------------

To use nonlinear block Gauss-Seidel, we set the SNES type to
``fieldsplit`` and choose the ``multiplicative`` fieldsplit type. By default there is one
split for each field of the mixed space, and the splits are solved in
field order. The ``-snes_fieldsplit_%d_fields`` options change how the
fields are grouped into splits and the order of the splits, in the
same way as for the linear ``fieldsplit`` preconditioner.

Each split has its own PETSc SNES. Options with the prefix
``fieldsplit_`` apply to all splits. Here, both splits use Newton's
method with a direct linear solver. To override a default for split
``i``, use the prefix ``fieldsplit_i_``. For example,
``"fieldsplit_1": {"snes_rtol": 1e-10}`` changes the relative tolerance
only for the second split.

.. code-block:: python

  def fieldsplit(fieldsplit_type):
      return {
          "snes_type": "fieldsplit",
          "snes_fieldsplit_type": fieldsplit_type,
          "fieldsplit": newton,
      }

  ngs = {
      **fieldsplit("multiplicative"),
      "snes_rtol": 1e-8,
      "snes_max_it": 100,
  }

To see that each sweep decreases the energy, we add a monitor to the
outer SNES. The monitor evaluates the energy at the current solution.

.. code-block:: python

  w_k = Function(W)
  u1_k, u2_k = split(w_k)
  energy = (0.5*inner(grad(u1_k), grad(u1_k))
            + 0.5*inner(grad(u2_k), grad(u2_k))
            + 0.25*u1_k**4 + 0.25*u2_k**4
            + 0.5*beta*u1_k**2*u2_k**2
            - f1*u1_k - f2*u2_k)*dx


  def energy_monitor(snes, its, fnorm):
      with w_k.dat.vec_wo as wvec:
          snes.getSolution().copy(wvec)
      print(f"  {its:2d}  residual {fnorm:.3e}  energy {assemble(energy):.8e}")


  print("Nonlinear Gauss-Seidel:")
  its = solve_with(ngs, monitor=energy_monitor)
  print(f"Nonlinear Gauss-Seidel: {its} iterations")

The residual decreases linearly, and the energy decreases at every
sweep, as the convexity argument predicts.

.. code-block:: console

    Nonlinear Gauss-Seidel:
       0  residual 8.981e+00  energy 0.00000000e+00
       1  residual 2.890e+00  energy -6.45687623e+02
       2  residual 1.633e+00  energy -7.03207311e+02
       3  residual 8.559e-01  energy -7.21415730e+02
       4  residual 3.852e-01  energy -7.26118950e+02
       5  residual 1.625e-01  energy -7.27067166e+02
       ...
      20  residual 2.561e-07  energy -7.27273908e+02
      21  residual 1.050e-07  energy -7.27273908e+02
      22  residual 4.304e-08  energy -7.27273908e+02
    Nonlinear Gauss-Seidel: 22 iterations

Nonlinear Jacobi
----------------

The ``additive`` fieldsplit type gives nonlinear block Jacobi. Every
split is solved with the other fields at their values from the
previous iteration, so the splits are independent of each other.
This lets the splits be solved at the same time, but each sweep uses
less up-to-date information.

.. code-block:: python

  jacobi = {
      **fieldsplit("additive"),
      "snes_rtol": 1e-8,
      "snes_max_it": 100,
  }

  print(f"Nonlinear Jacobi: {solve_with(jacobi)} iterations")

As in the linear case, Jacobi needs about twice as many iterations as
Gauss-Seidel. The energy argument does not apply to Jacobi, because a
Jacobi sweep changes both fields at the same time.

Nonlinear preconditioning
-------------------------

As :math:`\beta` increases, the fields are more strongly coupled and
nonlinear Gauss-Seidel needs more sweeps. We can accelerate it by
using one sweep as a nonlinear preconditioner for an outer method such
as Anderson acceleration or nonlinear GMRES. The parameters for the
nonlinear preconditioner have the prefix ``npc_``. We set
``snes_max_it`` to 1 and skip the convergence test, so that the
preconditioner does exactly one sweep each time it is applied.

.. code-block:: python

  one_sweep = {
      **fieldsplit("multiplicative"),
      "snes_max_it": 1,
      "snes_convergence_test": "skip",
  }

  anderson = {
      "snes_type": "anderson",
      "snes_rtol": 1e-8,
      "snes_max_it": 100,
      "npc": one_sweep,
  }

  ngmres = {
      "snes_type": "ngmres",
      "snes_rtol": 1e-8,
      "snes_max_it": 100,
      "npc": one_sweep,
  }

  print(f"Anderson + Gauss-Seidel: {solve_with(anderson)} iterations")
  print(f"NGMRES + Gauss-Seidel: {solve_with(ngmres)} iterations")

The iteration counts are:

.. code-block:: console

    Newton: 8 iterations
    Nonlinear Gauss-Seidel: 22 iterations
    Nonlinear Jacobi: 44 iterations
    Anderson + Gauss-Seidel: 10 iterations
    NGMRES + Gauss-Seidel: 13 iterations

Both accelerated methods require fewer sweeps than nonlinear
Gauss-Seidel alone. For this small problem, Newton's method on the
coupled system takes the fewest iterations.

Field splitting is particularly useful when the coupled system is
difficult to solve and an efficient solver is available for each
field. Each split has its own PETSc SNES, so a split with several
fields can itself use ``fieldsplit``.

Try changing ``beta`` to see how the coupling strength changes the
iteration counts. With ``beta = 0`` the equations are independent, and
one sweep of either fieldsplit method gives the solution.

This demo can be found as a script in
:demo:`nonlinear_fieldsplit.py <nonlinear_fieldsplit.py>`.

.. rubric:: References

.. bibliography:: demo_references.bib
   :filter: docname in docnames
