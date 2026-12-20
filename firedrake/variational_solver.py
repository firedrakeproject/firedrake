from __future__ import annotations

import ufl
from contextlib import ExitStack, contextmanager
from types import MappingProxyType
from petsctools import OptionsManager, flatten_parameters
from typing import Literal

import pyop3 as op3
from pyop3.cache import with_heavy_caches

from firedrake import dmhooks, slate, solving, solving_utils, ufl_expr
from firedrake.petsc import PETSc, DEFAULT_KSP_PARAMETERS, DEFAULT_SNES_PARAMETERS
from firedrake.ufl_expr import extract_domains
from firedrake.function import Function
from firedrake.interpolation import interpolate
from firedrake.matrix import MatrixBase
from firedrake.bcs import DirichletBC, EquationBC, extract_subdomain_ids, restricted_function_space
from firedrake.adjoint_utils import NonlinearVariationalProblemMixin, NonlinearVariationalSolverMixin
from ufl import as_ufl, replace, Form, BaseForm
from functools import cached_property
from collections.abc import Callable


def check_pde_args(F, J, Jp, E=None):
    if not isinstance(F, (ufl.BaseForm, slate.slate.TensorBase)):
        raise TypeError(f"Provided residual is a '{type(F).__name__}', not a BaseForm or Slate Tensor")
    if len(F.arguments()) != 1:
        raise ValueError("Provided residual is not a linear form")
    if not isinstance(J, (ufl.BaseForm, slate.slate.TensorBase)):
        raise TypeError(f"Provided Jacobian is a '{type(J).__name__}', not a BaseForm or Slate Tensor")
    if len(J.arguments()) != 2:
        raise ValueError("Provided Jacobian is not a bilinear form")
    if Jp is not None and not isinstance(Jp, (ufl.BaseForm, slate.slate.TensorBase)):
        raise TypeError(f"Provided preconditioner is a '{type(Jp).__name__}', not a BaseForm or Slate Tensor")
    if Jp is not None and len(Jp.arguments()) != 2:
        raise ValueError("Provided preconditioner is not a bilinear form")
    if E is not None:
        if not isinstance(E, (ufl.BaseForm, slate.slate.TensorBase)):
            raise TypeError(f"Provided objective is a '{type(F).__name__}', not a BaseForm or Slate Tensor")
        if len(E.arguments()) != 0:
            raise ValueError("Provided objective is not a 0-form")


def is_form_consistent(is_linear, bcs):
    # Check form style consistency
    if not (is_linear == all(bc.is_linear for bc in bcs if not isinstance(bc, DirichletBC))
            or not is_linear == all(not bc.is_linear for bc in bcs if not isinstance(bc, DirichletBC))):
        raise TypeError("Form style mismatch: some forms are given in 'F == 0' style, but others are given in 'A == b' style.")


def _restrict_form(form: BaseForm, u: Function, u_restricted: Function) -> BaseForm:
    """Restrict a form and its solution Function.

    Parameters
    ----------
    form
        A form whose arguments belong to `u.function_space()`.
    u
        The solution Function in the original function space.
    u_restricted
        The solution Function in a restriction of the original space.

    Returns
    -------
    BaseForm
        A form whose arguments belong to the restricted space and whose
        solution Function is `u_restricted`.

    Notes
    -----
    Let V denote the original space, and let V_res denote a restriction of V.
    Let P: V_res -> V and P*: V* -> V_res* denote the interpolation operator and
    its adjoint between these spaces. Let E, F, J denote forms on V with zero, one, and two
    arguments respectively. Then

        E_res(u_res) = E(P u_res)
        F_res(u_res) = P* F(P u_res)
        J_res(u_res) = P* J(P u_res) P

    are the forms on the restricted space V_res.
    """
    V = u.function_space()
    V_restricted = u_restricted.function_space()

    if isinstance(form, Form):
        return replace(form, {u: u_restricted} | {
            a: a.reconstruct(function_space=V_restricted) for a in form.arguments()
        })
    else:
        new_form = replace(form, {u: interpolate(u_restricted, V)})
        for a in form.arguments():
            new_form = interpolate(a.reconstruct(function_space=V_restricted), new_form)
        return new_form


class NonlinearVariationalProblem(NonlinearVariationalProblemMixin):
    r"""Nonlinear variational problem F(u; v) = 0.

    Parameters
    ----------
    F : ufl.BaseForm | firedrake.slate.slate.TensorBase
        The nonlinear form.
    u : firedrake.function.Function
        The :class:`firedrake.function.Function` to solve for.
    bcs : firedrake.bcs.BCBase | firedrake.bcs.EquationBC | list | tuple | None
        The boundary conditions (optional).
    J : ufl.BaseForm | firedrake.slate.slate.TensorBase | None
        The Jacobian J = dF/du (optional).
    Jp : ufl.BaseForm | firedrake.slate.slate.TensorBase | None
        A form used for preconditioning the linear system, optional, if not supplied
        then the Jacobian itself will be used.
    objective : ufl.BaseForm | firedrake.slate.slate.TensorBase | None
        A form used for line-search or trust-region methods, optional.
    form_compiler_parameters : dict | None
        Parameters to pass to the form compiler (optional).
    is_linear : bool
        Internally used to check if all domain/bc forms are given either in 'A == b'
        style or in 'F == 0' style.
    restrict : bool
        (optional) If `True`, use restricted function spaces, that exclude Dirichlet
        boundary condition nodes, internally for the test and trial spaces.
    """

    @PETSc.Log.EventDecorator()
    @NonlinearVariationalProblemMixin._ad_annotate_init
    def __init__(self, F, u, bcs=None, J=None,
                 Jp=None,
                 objective=None,
                 form_compiler_parameters=None,
                 is_linear=False, restrict=False):
        V = u.function_space()
        self.output_space = V
        self.u = u

        if not isinstance(self.u, Function):
            raise TypeError(f"Provided solution is a '{type(self.u).__name__}', not a Function")

        # Use the user-provided Jacobian. If none is provided, derive
        # the Jacobian from the residual.
        self.J = J or ufl_expr.derivative(F, u)
        self.F = F
        self.Jp = Jp
        self.E = objective
        if isinstance(J, MatrixBase):
            if bcs:
                raise RuntimeError("It is not possible to apply or change boundary conditions to an already assembled Jacobian; pass any necessary boundary conditions to `assemble` when assembling the Jacobian.")
            if J.has_bcs:
                # Use the bcs from the assembled Jacobian
                bcs = J.bcs
        if bcs and any(isinstance(bc, EquationBC) for bc in bcs):
            restrict = False
        self.restrict = restrict and bcs

        if self.restrict:
            V_res = restricted_function_space(V, extract_subdomain_ids(bcs))
            bcs = [bc.reconstruct(V=V_res, indices=bc._indices) for bc in bcs]
            self.u_restrict = Function(V_res)

            self.F = _restrict_form(self.F, self.u, self.u_restrict)
            self.J = _restrict_form(self.J, self.u, self.u_restrict)
            self.Jp = _restrict_form(self.Jp, self.u, self.u_restrict) if self.Jp is not None else None
            self.E = _restrict_form(self.E, self.u, self.u_restrict) if self.E is not None else None

            self.restricted_space = V_res
        else:
            self.u_restrict = u

        self.bcs = solving._extract_bcs(bcs)
        # Check form style consistency
        self.is_linear = is_linear
        is_form_consistent(self.is_linear, self.bcs)
        self.Jp_eq_J = Jp is None

        # Argument checking
        check_pde_args(self.F, self.J, self.Jp, E=self.E)

        # Store form compiler parameters
        self.form_compiler_parameters = form_compiler_parameters
        self._constant_jacobian = False

    def dirichlet_bcs(self):
        for bc in self.bcs:
            yield from bc.dirichlet_bcs()

    @cached_property
    def dm(self):
        return self.u_restrict.function_space().dm

    @cached_property
    def _mesh_topologies(self) -> frozenset:
        """Return all mesh topologies associated with the variational problem.

        These are used as 'heavy' caches.

        """
        # TODO: This breaks for certain inputs (e.g. FormSum) but this
        # is a very heavy-handed way to fix that
        try:
            return op3.collections.OrderedFrozenSet([d.topology for d in extract_domains(self.F)])
        except:  # noqa: E722
            return ()

    def rediscretise(self,
                     F: ufl.BaseForm | slate.TensorBase | None = None,
                     u: Function | None = None,
                     bcs: list[DirichletBC | EquationBC] | None = None,
                     J: ufl.BaseForm | slate.TensorBase | None = None,
                     Jp: ufl.BaseForm | slate.TensorBase | None = None,
                     objective: ufl.BaseForm | slate.TensorBase | None = None,
                     form_compiler_parameters: dict | None = None,
                     is_linear: bool | None = None,
                     coefficient_mapping: dict | None = None,
                     form_transform: Callable | None = None,
                     homogenize_bcs: bool = False) -> NonlinearVariationalProblem:
        r"""Reconstruct this problem, optionally on a new function space.

        Any explicitly supplied keyword argument is used as-is; every other
        piece of the problem is rebuilt from the original one, replacing
        coefficients according to `coefficient_mapping` and moving the
        test and trial functions onto `u.function_space()`.

        Parameters
        ----------
        F
            The new residual form, defaults to the reconstructed original residual.
        u
            The new solution :class:`firedrake.function.Function`, defaults to the mapped original solution.
        bcs
            The new boundary conditions, defaults to the reconstructed original bcs.
        J
            The new Jacobian, defaults to the reconstructed original Jacobian.
        Jp
            The new preconditioning form, defaults to the reconstructed original one.
        objective
            The new objective form, defaults to the reconstructed original objective.
        form_compiler_parameters
            The new form compiler parameters, defaults to the original parameters.
        is_linear
            Whether the reconstructed forms are given in 'a == L' style,
            defaults to the original problem's style.
        coefficient_mapping
            A dict mapping coefficients of the original problem into those
            of the reconstructed problem. This is used to update a fresh new dict with
            the replacement rules for the solution and form arguments.
        form_transform
            An optional callable ``form_transform(form, coefficient_mapping)``
            used instead of `ufl.replace` to reconstruct each UFL form.
        homogenize_bcs
            Whether to homogenize the :class:`.DirichletBC` values.

        Returns
        -------
        NonlinearVariationalProblem
            The reconstructed problem.
        """
        if coefficient_mapping is None:
            coefficient_mapping = {}
        else:
            coefficient_mapping = dict(coefficient_mapping)

        if u is None:
            u = self.u_restrict
            u = coefficient_mapping.get(u, u)
        else:
            coefficient_mapping[self.u_restrict] = u

        function_space = u.function_space()
        for arg in self.J.arguments():
            coefficient_mapping[arg] = arg.reconstruct(function_space=function_space)

        if form_transform is None:
            form_transform = replace

        def _reconstruct_form(form):
            if isinstance(form, ufl.BaseForm):
                return form_transform(form, coefficient_mapping)
            return form

        def _reconstruct_bc(bc):
            if isinstance(bc, DirichletBC):
                g = 0 if homogenize_bcs else replace(as_ufl(bc._original_arg), coefficient_mapping)
                return bc.reconstruct(V=function_space, indices=bc._indices, g=g)
            elif isinstance(bc, EquationBC):
                sub_domain = bc._F.sub_domain
                J = _reconstruct_form(bc._J.f)
                Jp = _reconstruct_form(bc._Jp.f)
                bcs = [_reconstruct_bc(bc) for bc in bc.dirichlet_bcs()]
                lhs = _reconstruct_form(bc.lhs)
                rhs = _reconstruct_form(bc.rhs)
                u = coefficient_mapping[bc._F.u]
                return type(bc)(lhs == rhs, u, sub_domain, V=function_space, bcs=bcs, J=J, Jp=Jp)
            else:
                raise TypeError(f"Not expecting a BC of type {type(bc).__name__}")

        if is_linear is None:
            is_linear = self.is_linear
        if form_compiler_parameters is None:
            form_compiler_parameters = self.form_compiler_parameters
        if bcs is None:
            bcs = [_reconstruct_bc(bc) for bc in self.bcs]
        if objective is None:
            objective = _reconstruct_form(self.E)
        if F is None:
            F = _reconstruct_form(self.F)
        if J is None:
            J = _reconstruct_form(self.J)
        if Jp is None:
            Jp = _reconstruct_form(self.Jp)

        return NonlinearVariationalProblem(F, u, bcs=bcs, J=J, Jp=Jp, objective=objective,
                                           is_linear=is_linear,
                                           form_compiler_parameters=form_compiler_parameters)

    @staticmethod
    def compute_bc_lifting(J: ufl.BaseForm | slate.TensorBase,
                           u: Function,
                           L: ufl.BaseForm | slate.TensorBase | Literal[0] = 0):
        """Compute the residual after lifting DirichletBCs.

        Parameters
        ----------
        J
            The Jacobian bilinear form.
        u
            The Function on which DirichletBCs are applied.
        L
            The unlifted residual linear form.

        Returns
        -------
        F : ufl.BaseForm | slate.TensorBase
            The residual J*u-L after lifting DirichletBCs.
        """
        if isinstance(J, MatrixBase) and J.has_bcs:
            # Extract the full form without bcs
            if not isinstance(J.a, (ufl.BaseForm, slate.slate.TensorBase)):
                raise TypeError(f"Could not remove bcs from {type(J).__name__}.")
            J = J.a
        F = ufl_expr.action(J, u)
        if (
            isinstance(F, slate.slate.TensorBase)
            and L != 0
            and not isinstance(L, (ufl.Form, slate.slate.TensorBase))
        ):
            # Slate expressions should not combine with assembled Cofunctions
            # because assemble(AssembledVector(L)) repeats element summation on L
            F = ufl.FormSum((F, 1), (L, -1))
        elif L != 0:
            F = F - L
        return F


class NonlinearVariationalSolver(OptionsManager, NonlinearVariationalSolverMixin):
    r"""Solves a :class:`NonlinearVariationalProblem`.

    Parameters
    ----------
    problem : NonlinearVariationalProblem
        A :class:`NonlinearVariationalProblem` to solve.
    nullspace : firedrake.nullspace.VectorSpaceBasis | firedrake.nullspace.MixedVectorSpaceBasis | None
        An optional :class:`.VectorSpaceBasis` (or :class:`.MixedVectorSpaceBasis`)
        spanning the null space of the operator.
    transpose_nullspace : firedrake.nullspace.VectorSpaceBasis | firedrake.nullspace.MixedVectorSpaceBasis | None
        As for the nullspace, but used to make the right hand side consistent. If it
        is not given, an annotated solve takes it to be equal to the nullspace for
        the adjoint solve. For a nonsymmetric singular operator, pass it, or the
        adjoint nullspace is wrong.
    near_nullspace : firedrake.nullspace.VectorSpaceBasis | firedrake.nullspace.MixedVectorSpaceBasis | None
        As for the nullspace, but used to specify the near nullspace (for multigrid
        solvers).
    solver_parameters : dict | None
        Solver parameters to pass to PETSc. This should be a dict mapping PETSc
        options to values.
    appctx : dict | None
        A dictionary containing application context that is passed to the
        preconditioner if matrix-free.
    options_prefix : str | None
        An optional prefix used to distinguish PETSc options. If not provided a
        unique prefix will be created. Use this option if you want to pass options
        to the solver from the command line in addition to through the
        ``solver_parameters`` dict.
    pre_jacobian_callback : collections.abc.Callable | None
        A user-defined function that will be called immediately before Jacobian
        assembly. This can be used, for example, to update a coefficient function
        that has a complicated dependence on the unknown solution.
    post_jacobian_callback : collections.abc.Callable | None
        As above, but called after the Jacobian has been assembled.
    pre_function_callback : collections.abc.Callable | None
        As above, but called immediately before residual assembly.
    post_function_callback : collections.abc.Callable | None
        As above, but called immediately after residual assembly.
    pre_apply_bcs : bool
        If True, the bcs are applied before the solve. Otherwise, the problem is
        linearised around the initial guess before imposing bcs, and the bcs are
        appended to the nonlinear system.
    marking_callback : collections.abc.Callable | None
        An optional callable of the form ``callback(ctx, u)`` for PETSc-driven
        adaptive refinement. The callback receives the `_SNESContext` and the
        current Firedrake solution, and must return a DG0
        :class:`firedrake.function.Function` or :class:`.Cofunction` with positive
        values on cells to refine and negative values on cells to coarsen.
        If the callback returns ``None``, grid sequencing stops and keeps the
        current mesh and solution.

    Examples
    --------
    Example usage of the ``solver_parameters`` option: to set the
    nonlinear solver type to just use a linear solver, use

    .. code-block:: python

        {'snes_type': 'ksponly'}

    PETSc flag options (where the presence of the option means something) should
    be specified with ``None``.
    For example:

    .. code-block:: python

        {'snes_monitor': None}

    To use the ``pre_jacobian_callback`` or ``pre_function_callback``
    functionality, the user-defined function must accept the current
    solution as a petsc4py Vec. Example usage is given below:

    .. code-block:: python

        def update_diffusivity(current_solution):
            with cursol.dat.vec_wo as v:
                current_solution.copy(v)
            solve(trial*test*dx == dot(grad(cursol), grad(test))*dx, diffusivity)

        solver = NonlinearVariationalSolver(problem,
                                            pre_jacobian_callback=update_diffusivity)
    """

    DEFAULT_SNES_PARAMETERS = DEFAULT_SNES_PARAMETERS

    # Looser default tolerance for KSP inside SNES.
    # TODO: When we drop Python 3.8 replace this mess with
    # DEFAULT_KSP_PARAMETERS = MappingProxyType(DEFAULT_KSP_PARAMETERS | {'ksp_rtol': 1e-5})
    DEFAULT_KSP_PARAMETERS = MappingProxyType({
        k: v
        if k != 'ksp_rtol' else 1e-5
        for k, v in DEFAULT_KSP_PARAMETERS.items()
    })

    @PETSc.Log.EventDecorator()
    @NonlinearVariationalSolverMixin._ad_annotate_init
    def __init__(self, problem, *, solver_parameters=None,
                 options_prefix=None,
                 nullspace=None,
                 transpose_nullspace=None,
                 near_nullspace=None,
                 appctx=None,
                 pre_jacobian_callback=None,
                 post_jacobian_callback=None,
                 pre_function_callback=None,
                 post_function_callback=None,
                 pre_apply_bcs=True,
                 marking_callback=None):
        assert isinstance(problem, NonlinearVariationalProblem)

        solver_parameters = flatten_parameters(solver_parameters or {})

        if isinstance(problem.J, MatrixBase):
            solver_parameters.setdefault("mat_type", problem.J.mat_type)
            if solver_parameters["mat_type"] != problem.J.mat_type:
                raise ValueError("Cannot change the mat_type of an already assembled matrix.")

        if isinstance(problem.Jp, MatrixBase):
            solver_parameters.setdefault("pmat_type", problem.Jp.mat_type)
            if solver_parameters["pmat_type"] != problem.Jp.mat_type:
                raise ValueError("Cannot change the mat_type of an already assembled matrix.")

        solver_parameters = solving_utils.set_defaults(solver_parameters,
                                                       problem.J.arguments(),
                                                       ksp_defaults=self.DEFAULT_KSP_PARAMETERS,
                                                       snes_defaults=self.DEFAULT_SNES_PARAMETERS)
        super().__init__(solver_parameters, options_prefix,
                         default_prefix="firedrake")
        # Now the correct parameters live in self.parameters (via the
        # OptionsManager mixin)
        mat_type = self.parameters.get("mat_type")
        pmat_type = self.parameters.get("pmat_type")
        sub_mat_type = self.parameters.get("sub_mat_type")
        sub_pmat_type = self.parameters.get("sub_pmat_type")
        ctx = solving_utils._SNESContext(problem,
                                         mat_type=mat_type,
                                         pmat_type=pmat_type,
                                         sub_mat_type=sub_mat_type,
                                         sub_pmat_type=sub_pmat_type,
                                         appctx=appctx,
                                         pre_jacobian_callback=pre_jacobian_callback,
                                         pre_function_callback=pre_function_callback,
                                         post_jacobian_callback=post_jacobian_callback,
                                         post_function_callback=post_function_callback,
                                         marking_callback=marking_callback,
                                         options_prefix=self.options_prefix,
                                         pre_apply_bcs=pre_apply_bcs)

        self.snes = PETSc.SNES().create(comm=problem.dm.comm)
        ctx.set_snes(self.snes)

        self._ctx = ctx
        self.snes.setDM(problem.dm)
        if marking_callback is not None:
            self.set_marking_callback(marking_callback)

        if problem.restrict:
            V = problem.u_restrict.function_space()
            nullspace = nullspace.rediscretise(V) if nullspace is not None else None
            transpose_nullspace = transpose_nullspace.rediscretise(V) if transpose_nullspace is not None else None
            near_nullspace = near_nullspace.rediscretise(V) if near_nullspace is not None else None

        ctx.set_objective(self.snes)
        ctx.set_function(self.snes)
        ctx.set_jacobian(self.snes)
        ctx.set_nullspace(nullspace, problem.J.arguments()[0].function_space().field_ises,
                          transpose=False, near=False)
        ctx.set_nullspace(transpose_nullspace, problem.J.arguments()[1].function_space().field_ises,
                          transpose=True, near=False)
        ctx.set_nullspace(near_nullspace, problem.J.arguments()[0].function_space().field_ises,
                          transpose=False, near=True)
        ctx._nullspace = nullspace
        ctx._nullspace_T = transpose_nullspace
        ctx._near_nullspace = near_nullspace

        # Set from options now, so that people who want to noodle with
        # the snes object directly (mostly Patrick), can.  We need the
        # DM with an app context in place so that if the DM is active
        # on a subKSP the context is available.
        dm = self.snes.getDM()
        with dmhooks.add_hooks(dm, self, appctx=self._ctx, save=False):
            self.set_from_options(self.snes)

    @property
    def _problem(self):
        """Return the :class:`NonlinearVariationalProblem` to solve."""
        return self._ctx._problem

    def set_marking_callback(self, callback):
        r"""Set the callback used by PETSc-driven adaptive refinement.

        The callback is called as ``callback(ctx, u)`` when PETSc asks the
        solution DM to refine, where ``ctx`` is the current
        `_SNESContext`. It must return a DG0
        :class:`firedrake.function.Function` or :class:`.Cofunction` on the
        current solution mesh, with positive values on cells to refine and
        negative values on cells to coarsen. If the
        callback returns ``None``, grid sequencing stops and keeps the current
        mesh and solution.
        """
        if not callable(callback):
            raise TypeError(f"marking callback must be callable, not a {type(callback).__name__}")
        self._ctx._marking_callback = callback

    def get_solution(self):
        r"""Return the current (possibly adapted) solution."""
        return self._ctx._problem.u

    @contextmanager
    def _adaptor_references(self, dm, solution):
        """Keep our references to the DM and the solution when ``-snes_adapt_sequence`` adapts the mesh."""
        steps = PETSc.Options(self.snes.getOptionsPrefix()).getInt("snes_adapt_sequence", 0)
        if steps == 0:
            yield
            return
        # DMAdaptorAdapt() destroys the DM and the solution that it adapts,
        # and SNESSolve() does not release the ones that it returns.
        dm.incRef()
        solution.incRef()
        try:
            yield
        finally:
            self.snes.getDM().decRef()
            self.snes.getSolution().decRef()

    def set_transfer_manager(self, manager):
        r"""Set the object that manages transfer between grid levels.
        Typically a :class:`~.TransferManager` object.

        Parameters
        ----------
        manager : firedrake.mg.embedded.TransferManager
            Transfer manager, should conform to the TransferManager interface.

        Raises
        ------
        ValueError
            if called after the transfer manager is setup.
        """
        self._ctx.transfer_manager = manager

    @PETSc.Log.EventDecorator()
    @NonlinearVariationalSolverMixin._ad_annotate_solve
    @with_heavy_caches(lambda self, *a, **kw: self._problem._mesh_topologies)
    def solve(self, bounds=None):
        r"""Solve the variational problem.

        Parameters
        ----------
        bounds : tuple of firedrake.function.Function
            Optional bounds on the solution, given as ``(lower, upper)``.
            ``lower`` and ``upper`` must both be :class:`firedrake.function.Function`\s.

        Returns
        -------
        firedrake.function.Function
            The (possibly adapted) solution. If the solver performed
            mesh adaptation during the solve, this is the solution
            :class:`firedrake.function.Function` on the adapted mesh, which may differ
            from the ``u`` that was passed in to the
            :class:`.NonlinearVariationalProblem`.

        Notes
        -----
        If bounds are provided the ``snes_type`` must be set to
        ``vinewtonssls`` or ``vinewtonrsls``.
        """
        # Make sure the DM has this solver's callback functions
        self._ctx.set_objective(self.snes)
        self._ctx.set_function(self.snes)
        self._ctx.set_jacobian(self.snes)

        problem = self._problem
        if problem.restrict:
            # Transfer the initial guess into the RestrictedFunctionSpace
            problem.u_restrict.assign(problem.u)

        if self._ctx.pre_apply_bcs:
            for bc in problem.dirichlet_bcs():
                bc.apply(problem.u_restrict)

        if bounds is not None:
            lower, upper = bounds
            with lower.dat.vec_ro as lb, upper.dat.vec_ro as ub:
                self.snes.setVariableBounds(lb, ub)

        work = self.snes.getSolution()
        with problem.u_restrict.dat.vec_ro as u:
            u.copy(work)

        solution_dm = self.snes.getDM()
        with ExitStack() as stack:
            stack.enter_context(self.inserted_options())
            stack.enter_context(self._ctx.problem_hooks(solution_dm, include_coefficient_dms=True))
            stack.enter_context(self._adaptor_references(solution_dm, work))

            self.snes.solve(None, work)

            # Adaptivity changes the DM, keep the _SNESContext up to date
            self._ctx = dmhooks.get_appctx(self.snes.getDM())

        problem = self._ctx._problem
        solution = self.snes.getSolution()
        with problem.u_restrict.dat.vec_wo as u:
            solution.copy(u)
        if problem.restrict:
            problem.u.assign(problem.u_restrict)
        solving_utils.check_convergence(self.snes)

        # Grab the comm associated with the `_problem` and call PETSc's garbage cleanup routine
        comm = problem.u_restrict.function_space().mesh().comm
        PETSc.garbage_cleanup(comm)
        return self.get_solution()


class LinearVariationalProblem(NonlinearVariationalProblem):
    r"""Linear variational problem a(u, v) = L(v).

    Parameters
    ----------
    a : ufl.BaseForm | firedrake.slate.slate.TensorBase
        The bilinear form.
    L : ufl.BaseForm | firedrake.slate.slate.TensorBase | int
        The linear form.
    u : firedrake.function.Function
        The :class:`firedrake.function.Function` to which the solution will be
        assigned.
    bcs : firedrake.bcs.BCBase | firedrake.bcs.EquationBC | list | tuple | None
        The boundary conditions (optional).
    aP : ufl.BaseForm | firedrake.slate.slate.TensorBase | None
        An optional operator to assemble to precondition the system (if not provided
        a preconditioner may be computed from ``a``).
    form_compiler_parameters : dict | None
        Parameters to pass to the form compiler (optional).
    constant_jacobian : bool
        (optional) flag indicating that the Jacobian is constant (i.e. does not
        depend on varying fields). If your Jacobian does not change, set this flag
        to ``True``.
    restrict : bool
        (optional) If `True`, use restricted function spaces, that exclude Dirichlet
        boundary condition nodes, internally for the test and trial spaces.
    """

    @PETSc.Log.EventDecorator()
    def __init__(self, a, L, u, bcs=None, aP=None,
                 form_compiler_parameters=None,
                 constant_jacobian=False, restrict=False):
        # In the linear case, the Jacobian is the equation LHS (J=a).
        # Jacobian is checked in superclass, but let's check L here.
        if isinstance(L, (ufl.BaseForm, slate.slate.TensorBase)):
            if len(L.arguments()) != 1 and not L.empty():
                raise ValueError("Provided RHS is not a linear form")
        elif L != 0:
            raise TypeError(f"Provided RHS is a '{type(L).__name__}', not a Form or Slate Tensor")
        F = self.compute_bc_lifting(a, u, L=L)

        super(LinearVariationalProblem, self).__init__(F, u, bcs=bcs, J=a, Jp=aP,
                                                       form_compiler_parameters=form_compiler_parameters,
                                                       is_linear=True, restrict=restrict)
        self._constant_jacobian = constant_jacobian


class LinearVariationalSolver(NonlinearVariationalSolver):
    r"""Solves a :class:`LinearVariationalProblem`.

    Parameters
    ----------
    problem : LinearVariationalProblem
        A :class:`LinearVariationalProblem` to solve.
    solver_parameters : dict | None
        Solver parameters to pass to PETSc. This should be a dict mapping PETSc options
        to values.
    nullspace : firedrake.nullspace.VectorSpaceBasis | firedrake.nullspace.MixedVectorSpaceBasis | None
        An optional :class:`.VectorSpaceBasis` (or :class:`.MixedVectorSpaceBasis`)
        spanning the null space of the operator.
    transpose_nullspace : firedrake.nullspace.VectorSpaceBasis | firedrake.nullspace.MixedVectorSpaceBasis | None
        As for the nullspace, but used to make the right hand side consistent. If it is
        not given, an annotated solve takes it to be equal to the nullspace for the
        adjoint solve. For a nonsymmetric singular operator, pass it, or the adjoint
        nullspace is wrong.
    options_prefix : str | None
        An optional prefix used to distinguish PETSc options. If not provided a unique
        prefix will be created. Use this option if you want to pass options to the
        solver from the command line in addition to through the ``solver_parameters``
        dict.
    appctx : dict | None
        A dictionary containing application context that is passed to the preconditioner
        if matrix-free.
    pre_jacobian_callback : collections.abc.Callable | None
        A user-defined function that will be called immediately before Jacobian
        assembly. This can be used, for example, to update a coefficient function that
        has a complicated dependence on the unknown solution.
    post_jacobian_callback : collections.abc.Callable | None
        As above, but called after the Jacobian has been assembled.
    pre_function_callback : collections.abc.Callable | None
        As above, but called immediately before residual assembly.
    post_function_callback : collections.abc.Callable | None
        As above, but called immediately after residual assembly.
    pre_apply_bcs : bool
        If `True`, the bcs are applied before the solve. Otherwise, the bcs are included
        as part of the linear system.

    See Also
    --------
    NonlinearVariationalSolver : Solver for nonlinear variational problems.
    """

    DEFAULT_SNES_PARAMETERS = {"snes_type": "ksponly"}

    # Tighter default tolerance for KSP only.
    DEFAULT_KSP_PARAMETERS = DEFAULT_KSP_PARAMETERS

    def invalidate_jacobian(self):
        r"""
        Force the matrix to be reassembled next time it is required.
        """
        self._ctx._jacobian_assembled = False
