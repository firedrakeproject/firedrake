.. only:: html

  .. contents::


================================
 Preconditioning infrastructure
================================

Firedrake has tight coupling with the `PETSc <https://petsc.org>`__
library which provides support for a wide range of preconditioning
strategies, see the relevant `PETSc documentation
<https://petsc.org/release/manual/ksp/#preconditioners>`__ for an
overview.

In addition to these algebraic approaches, Firedrake offers a flexible
framework for defining preconditioners that need to construct or apply
auxiliary operators. The basic approach is described in
:cite:`Kirby2017`. Here we provide a brief overview of the
preconditioners available in Firedrake that use this approach. To use
these preconditioners, one sets ``"pc_type": "python"`` and
``"pc_python_type": "fully_qualified.NameOfPC"`` in the
``solver_parameters``.

Additive Schwarz methods
========================

Small-block overlapping additive Schwarz preconditioners built on top
of `PCASM
<https://petsc.org/release/manualpages/PC/PCASM.html>`__ that can
be used as components of robust multigrid schemes when using geometric
multigrid.

These preconditioners select the patches with the options of PCASM, which can
also be used directly with ``"pc_type": "asm"`` and
``"pc_asm_construct_type": "star"`` or ``"vanka"``. On :func:`extruded meshes <.ExtrudedMesh>`,
``"pc_asm_construct_columns": True`` constructs the patches on the base mesh
and extends them through all the layers.

:class:`.ASMPatchPC`
   Abstract base class. Subclasses override
   :meth:`.ASMPatchPC.get_parameters` to select the patches.
   Needs to be used with assembled sparse matrices
   (``"mat_type": "aij"``).
:class:`.ASMStarPC`
   Constructs patches by gathering degrees of freedom in the star of
   specified mesh entities.
:class:`.ASMVankaPC`
   Constructs patches using the Vanka scheme by gathering degrees of
   freedom in the closure of the star of specified mesh entities.
:class:`.ASMLinesmoothPC`
   Constructs patches gathering degrees of freedom in vertical columns
   on :func:`extruded meshes <.ExtrudedMesh>`.

In addition to these algebraic approaches to constructing patches,
Firedrake also interfaces with `PCPATCH
<https://petsc.org/release/manualpages/PC/PCPATCH.html>`__ for
both linear and nonlinear overlapping Schwarz methods. The approach is
described in detail in :cite:`Farrell2019d`. These preconditioners can
be used with both sparse matrices and Firedrake's :doc:`matrix-free
operators <matrix-free>`, and can be applied either additively or
multiplicatively within an MPI rank and additively between ranks.

:class:`.PatchPC`
   Small-block overlapping Schwarz smoother with topological
   definition of patches. Does not support extruded meshes.
:class:`.PatchSNES`
   Nonlinear overlapping Schwarz smoother with topological definition
   of patches. Does not support extruded meshes.
:class:`.PlaneSmoother`
   A Python construction class for :class:`.PatchPC` and
   :class:`.PatchSNES` that approximately groups mesh
   entities into lines or planes (useful for advection-dominated
   problems).

.. note::
   The additive Schwarz preconditioners listed here construct patches around
   mesh entities.  Crucially, the mesh must have an overlapping parallel domain
   decomposition that supports the patches. This is set via the
   ``distribution_parameters`` kwarg of the :func:`.Mesh` constructor.  For
   instance, vertex-star patches require:

   .. code-block:: python

      distribution_parameters["overlap_type"] = (DistributedMeshOverlapType.VERTEX, 1)

   while Vanka patches require:

   .. code-block:: python

      distribution_parameters["overlap_type"] = (DistributedMeshOverlapType.VERTEX, 2)

Multigrid methods
=================

Firedrake has support for rediscretised geometric multigrid on both
normal and extruded meshes, with regular refinement. This is obtained
by constructing a :func:`.MeshHierarchy`
and then using ``"pc_type": "mg"``. In addition to this basic support,
it also has out of the box support for a number of problem-specific
preconditioners.

:class:`.HypreADS`
   An interface to Hypre's `auxiliary space divergence solver
   <https://hypre.readthedocs.io/en/latest/solvers-ads.html>`__.
   Currently only implemented for lowest-order Raviart-Thomas
   elements.
:class:`.HypreAMS`
   An interface to Hypre's `auxiliary space Maxwell solver
   <https://hypre.readthedocs.io/en/latest/solvers-ams.html>`__.
   Currently only implemented for lowest order Nedelec elements of the
   first kind.
:class:`.PMGPC`
   Generic p-coarsening rediscretised linear multigrid. If the problem
   is built on a mesh hierarchy then the coarse grid can do further
   h-multigrid with geometric coarsening.
:class:`.P1PC`
   Coarsening directly to linear elements.
:class:`.PMGSNES`
   Generic p-coarsening nonlinear multigrid. If the problem is built
   on a mesh hierarchy then the coarse grid can do further h-multigrid
   with geometric coarsening.
:class:`.P1SNES`
   Coarsening directly to linear elements.
:class:`.GTMGPC`
   A two-level non-nested multigrid scheme for the hybridised mixed
   method that operates on the trace variable, using the approach
   of :cite:`Gopalakrishnan2009`. The Firedrake implementation is
   described in :cite:`Betteridge2021a`.

Assembled and auxiliary operators
=================================

Many preconditioning schemes call for auxiliary operators, these are
facilitated by variations on Firedrake's
:class:`~.AssembledPC` which can be used to deliver an
assembled operator inside a nested solver where the outer matrix is a
matrix-free operator. Matrix-free operators can be used "natively"
with PETSc's ``"jacobi"`` preconditioner, since they can provide their
diagonal cheaply. For more complicated things, one must assemble an
operator instead.

:class:`AssembledPC <firedrake.preconditioners.assembled.AssembledPC>`
   Assemble an operator as a sparse matrix and
   then apply an inner preconditioner. For example, this might be used
   to assemble a coarse grid in an (otherwise matrix-free) multigrid
   solver.
:class:`AuxiliaryOperatorPC <firedrake.preconditioners.assembled.AuxiliaryOperatorPC>`
   Abstract base class for preconditioners built from assembled
   auxiliary operators. One should subclass this preconditioner and
   override the :meth:`.PCSNESBase.form` method. This can be
   used to provide bilinear forms to the solver that were not there
   in the original problem, for example, the pressure mass matrix for
   block preconditioners of the Stokes equations.
:class:`FDMPC <firedrake.preconditioners.fdm.FDMPC>`
   An auxiliary operator that uses piecewise-constant coefficients
   that is assembled in the basis of shape functions that diagonalize
   separable problems in the interior of each cell. Currently
   implemented for quadrilateral and hexahedral cells. The assembled
   matrix becomes as sparse as a low-order refined preconditioner, to
   which one may apply other preconditioners such as :class:`.ASMStarPC`.
   See details in :cite:`Brubeck2022` and :cite:`Brubeck2024`.
:class:`MassInvPC <firedrake.preconditioners.massinv.MassInvPC>`
   Preconditioner for applying an inverse mass matrix.
:class:`PCDPC <firedrake.preconditioners.pcd.PCDPC>`
   A preconditioner providing the Pressure-Convection-Diffusion
   approximation to the Schur complement for the Navier-Stokes
   equations. Note that this implementation only treats problems with
   characteristic velocity boundary conditions correctly.


Hybridisation and element-wise static condensation
==================================================

Firedrake has a number of preconditioners that use the :mod:`Slate
<.slate.slate>` facility for element-wise linear algebra on
assembled tensors. These are described in detail in :cite:`Gibson2018`.

:class:`HybridizationPC <firedrake.slate.static_condensation.hybridization.HybridizationPC>`
   A preconditioner for hybridisable H(div) mixed methods that breaks
   the vector-valued space, and enforces continuity through
   introduction of a trace variable. The (now-broken) problem is
   eliminated element-wise onto the trace space to leave a
   single-variable global problem, whose solver can be configured.
:class:`SCPC <firedrake.slate.static_condensation.scpc.SCPC>`
   A preconditioner that performs element-wise static condensation
   onto a single field.

Nonlinear preconditioning
=========================

It is also possible to precondition at the nonlinear level.
To demonstrate this, following the review article :cite:`brune2015composing`,
we start with the preconditioned linear Richardson iteration for solving
:math:`Ax - b = 0` preconditioned by :math:`P` (also called the
preconditioned fixed point iteration):

.. math::

   Px_{k+1} = Px_{k} - (Ax_{k} - b)

The idea being that :math:`A` is too difficult to solve on it's own, so
instead we solve some :math:`P` that is similar to :math:`A` but easier
to solve.  Clearly the solution :math:`x_{*}` of :math:`Ax_{*}-b=0` is
a fixed point of the iteration, and if :math:`P` is similar enough to
:math:`A` then the iteration will converge, i.e. :math:`x_{k}\to x_{*}`.

Now imagine we want to solve the nonlinear problem :math:`F(x)=0`, but
for whatever reason it is too hard to solve directly (maybe we don't
have a good initial guess so Newton stagnates or diverges). Instead
we could choose an operator :math:`G(x)` that is similar to `F(x)` but
easier to solve, and use it to form a preconditioned *nonlinear*
Richardson iteration:

.. math::

   G(x_{k+1}) = G(x_{k}) - F(x_{k})

Clearly once again the solution :math:`x_{*}` of :math:`F(x_{*})` is a
fixed point of the iteration, and if :math:`G` is similar enough to
:math:`F` then the iteration will converge to :math:`x_{k}\to x_{*}`.

In practice, many nonlinear preconditioning strategies will actually
parameterise :math:`G` with the solution at the previous iteration,
i.e. :math:`G=G(x;x_{k})`, so the full iteration can be written as:

.. math::

   G(x_{k+1}; x_{k}) = G(x_{k}; x_{k}) - F(x_{k})

We can think about two cases, one where :math:`G(x; x_{k})=F(x)`,
and the other where :math:`G(x; x_{k})\neq F(x)`.

An example of the first case is the classical Picard iterations for
the Navier-Stokes equations, where the nonlinear advection term
:math:`u\cdot\nabla u` in :math:`F` is replaced in :math:`G` by
:math:`u_{k}\cdot\nabla u`, i.e. we freeze the advecting velocity
to the value at the previous iteration.
In this case where :math:`G(x;x_{k})=F(x)` the forcing terms on
the right hand side of the preconditioned Richardson iteration
cancel and the equation reduces to:

.. math::

   G(x_{k+1}; x_{k}) = 0

which is how it will often be formulated in the literature.
However, it is completely valid for :math:`G(x;x_{k})\neq F(x)`,
for example if we add some diffusion term to :math:`G` to stabilise
the inner solve at each Richardson iteration. In this case the
forcing term will not disappear.

The preconditioned nonlinear Richardson solver is implemented in Firedrake
using the :class:`.AuxiliaryOperatorSNES` class, which is analogous to the
:class:`.AuxiliaryOperatorPC` class for linear preconditioning. The
:class:`.AuxiliaryOperatorSNES` class will define the auxiliary form for
:math:`G`.

:class:`.AuxiliaryOperatorSNES`
   Abstract base class for nonlinear preconditioners built from an
   auxiliary form. This form can be nonlinear. One should subclass this
   preconditioner and override the :meth:`.AuxiliaryOperatorSNES.form`
   method. This class can be used to provide more tractable approximations
   to the original problem for iterative methods such as Anderson
   acceleration or NGMRES. For example, you can use an auxiliary SNES to
   implement the Picard method. Then you can speed up the Picard method
   with Anderson acceleration.

Assuming that you have defined a class ``UserAuxiliarySNES`` which
inherits from :class:`~.AuxiliaryOperatorSNES` and implements the
:meth:`~.AuxiliaryOperatorSNES.form` method, the following solver
parameters will specify the preconditioned Richardson iteration,
where :math:`F` is the form passed to the
:class:`.NonlinearVariationalSolver`, and :math:`G` is the form
returned by :meth:`.AuxiliaryOperatorSNES.form`.
In this example, the inner solve uses a Newton method with a
relative tolerance of 1e-4.

.. code-block:: python

    solver_parameters = {
        "snes_rtol": 1e-8,
        "snes_type": "python",
        "snes_python_type": f"{__name__}.UserAuxiliarySNES",
        "aux": {
            "snes_rtol": 1e-4,
            "snes_type": "newtonls",
            ...
        }
    }

The following parameters describe the same Richardson iteration
as the parameters above, but explicitly specifying the auxiliary
form as a nonlinear preconditioner using the ``npc_`` prefix.

.. code-block:: python

    solver_parameters = {
        "snes_rtol": 1e-8,
        "snes_type": "nrichardson",
        "npc_snes_max_it": 1,
        "npc_snes_linesearch_type": "basic",
        "npc_snes_type": "python",
        "npc_snes_python_type": f"{__name__}.UserAuxiliarySNES",
        "npc_aux": {
            "snes_rtol": 1e-4,
            "snes_type": "newtonls",
            ...
        }
    }

Although using ``"npc_"`` to specify the parameters is more verbose
than the original, it allows for a wider variety of methods. For
example, by changing the outer ``"snes_type"`` to ``"anderson"``,
we can use preconditioned Anderson acceleration
(`<https://petsc.org/release/manualpages/SNES/SNESANDERSON/>`_)

It's important to note that, by default, PETSc will switching on
linesearch for all SNES objects. However, Firedrake's
``NonlinearVariationalSolver`` solver overrides this and defaults
to not using a linesearch unless you explicitly request one in the
solver parameters.
This means that to get the "usual" Firedrake behaviour we have to
explicitly switch off the line search in the ``npc_`` parameters
with ``"npc_snes_linesearch_type": "basic"`` (although you may well
want to experiment with using a linesearch for your application).

.. bibliography:: _static/references.bib _static/firedrake-apps.bib
   :filter: docname in docnames
