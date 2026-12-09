Using patch relaxation for multigrid
====================================

Contributed by `Robert Kirby <https://sites.baylor.edu/robert_kirby/>`_
and `Pablo Brubeck <mailto:brubeck@protonmail.com>`_.

Simple multigrid relaxation methods like point Jacobi are not optimal or even suitable
smoothers for all applications.  Firedrake supports additive Schwarz methods
based on local patch-based decompositions through two different paths.

This demonstration illustrates basic usage of these methods for the Poisson
problem.  Here, multigrid with point Jacobi relaxation works, but the iteration
count degrades with polynomial degree, while vertex star patches give
degree-independent iteration counts.  Here, all the degrees of freedom in the cells
(but not on the boundary) around each vertex are included in a patch

.. figure:: star.svg
   :align: center

For many problems, point Jacobi is even worse, and patches are required even to
get a convergent method.  We refer the reader to other demos.

We start by importing firedrake and setting up a :func:`MeshHierarchy <firedrake.MeshHierarchy>` and the
exact solution and forcing data. Crucially, the meshes must have an overlapping
parallel domain decomposition that supports the vertex star patches. This is set
via the ``distribution_parameters`` kwarg of the :func:`Mesh <firedrake.Mesh>` constructor.

.. code-block:: python

  from firedrake import *

  dparams = {"overlap_type": (DistributedMeshOverlapType.VERTEX, 1)}
  base = UnitSquareMesh(4, 4, distribution_parameters=dparams)
  mh = MeshHierarchy(base, 1)
  mesh = mh[-1]

Next, this function solves the Poisson equation discretized with
a user-provided degree of Lagrange elements and set of solver
parameters and returns the iteration count required for convergence.
To stress-test the solver, the forcing function is taken as a randomly
generated cofunction.

.. code-block:: python

  def run_solve(deg, params):
      V = FunctionSpace(mesh, "CG", deg)
      u = TrialFunction(V)
      v = TestFunction(V)
      uh = Function(V)
      a = inner(grad(u), grad(v)) * dx
      rg = RandomGenerator(PCG64(seed=123456789))
      L = rg.uniform(V.dual(), -1, 1)
      bcs = DirichletBC(V, 0, "on_boundary")

      problem = LinearVariationalProblem(a, L, uh, bcs)
      solver = LinearVariationalSolver(problem, solver_parameters=params)

      solver.solve()

      return solver.snes.getLinearSolveIterations()


This function creates multigrid parameters using a given set of
relaxation options and matrix assembly type.  On the coarsest level of the
multigrid hierarchy, we force the matrix to be assembled and use a sparse direct
solver.

.. code-block:: python

  def mg_params(relax, mat_type="aij"):
      return {
          "mat_type": mat_type,
          "ksp_type": "cg",
          "pc_type": "mg",
          "mg_levels": {
              "ksp_type": "chebyshev",
              "ksp_max_it": 1,
              **relax
          },
          "mg_coarse": {
              "mat_type": "aij",
              "ksp_type": "preonly",
              "pc_type": "lu"
          }
      }

The simplest parameter case will use point Jacobi smoothing on each level.
Here, a matrix-free implementation is appropriate, and Firedrake will
automatically assemble the diagonal for us.
Point Jacobi, however, will require more multigrid iterations as the polynomial
degree increases.

.. code-block:: python

  jacobi_relax = mg_params({"pc_type": "jacobi"}, mat_type="matfree")

These options specify an additive Schwarz relaxation through :class:`PatchPC <firedrake.PatchPC>`.
:class:`PatchPC <firedrake.PatchPC>` builds the patch operators by assembling the bilinear form over
each subdomain.  Hence, it does not require the global stiffness
matrix to be assembled.
These options tell the patch mechanism to use vertex star patches, storing
the element matrices in a dense format.  The patch problems are solved by
LU factorizations without a Krylov iteration.  As an optimization,
patch is told to precompute all the element matrices and store the inverses
in dense format.

.. code-block:: python

  patch_relax = mg_params({
      "pc_type": "python",
      "pc_python_type": "firedrake.PatchPC",
      "patch": {
          "pc_patch": {
	      "construct_type": "star",
              "construct_dim": 0,
              "sub_mat_type": "seqdense",
	      "dense_inverse": True,
	      "save_operators": True,
	      "precompute_element_tensors": True},
          "sub_ksp_type": "preonly",
          "sub_pc_type": "lu"}},
      mat_type="matfree")

:class:`ASMStarPC <firedrake.ASMStarPC>`, on the other hand, does no re-discretization, but extracts the
submatrices for each patch from the already-assembled global stiffness matrix.

The `"tinyasm"` backend uses LAPACK to invert all the patch operators, which is ideal
for low-order discretizations:

.. code-block:: python

  tinyasm_relax = mg_params({
      "pc_type": "python",
      "pc_python_type": "firedrake.ASMStarPC",
      "pc_star_backend": "tinyasm"})

If the backend option is not specified, PETSc's ASM framework will set up a KSP for each patch.
This can be useful when the patches become larger and one wants to use a sparse
direct solver or a Krylov iteration on each one.

Moreover, the option `"use_coloring"` applies a mesh coloring to combine
subsets of non-overlapping patches into sparse block-diagonal matrices. This
results in a mathematically equivalent preconditioner, while reducing the
overhead costs of calling the sparse factorization library many times.

.. code-block:: python

  color_relax = mg_params({
      "pc_type": "python",
      "pc_python_type": "firedrake.ASMStarPC",
      "pc_star_use_coloring": True})

Now, for each parameter choice, we report the iteration count for the Poisson problem
over a range of polynomial degrees.  We see that the Jacobi relaxation leads to growth
in iteration count, while both :class:`PatchPC <firedrake.PatchPC>` and :class:`ASMStarPC <firedrake.ASMStarPC>` do not.  Mathematically, the two
latter options do the same operations, just via different code paths.

.. code-block:: python

  names = {"Jacobi": jacobi_relax,
           "Patch": patch_relax,
           "Tiny ASM": tinyasm_relax,
           "Color ASM": color_relax}

  for name, method in names.items():
      print(name)
      print("Degree | Iterations")
      print("-------------------")
      for deg in range(1, 8):
          its = run_solve(deg, method)
          print(f"     {deg} |    {its}")

For Jacobi, we expect output such as

======== ================
 Degree    Iterations
======== ================
   1         8
   2         8
   3         10
   4         11
   5         14
   6         16
   7         19
======== ================

While for either :class:`PatchPC <firedrake.PatchPC>` or :class:`ASMStarPC <firedrake.ASMStarPC>` (with dense inversion or with coloring + sparse factorization), we expect

======== ================
 Degree    Iterations
======== ================
   1         8
   2         8
   3         8
   4         8
   5         8
   6         8
   7         8
======== ================

A runnable python version of this demo can be found :demo:`here<poisson_mg_patches.py>`.
