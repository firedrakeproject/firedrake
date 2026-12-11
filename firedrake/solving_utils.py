import typing
import weakref
from contextlib import ExitStack, contextmanager
from itertools import chain

import numpy

from firedrake import dmhooks, parameters, utils
from firedrake.bcs import DirichletBC
from firedrake.constant import Constant
from firedrake.function import Function
from firedrake.functionspace import FunctionSpace
from firedrake.cofunction import Cofunction
from firedrake.matrix import MatrixBase
from firedrake.exceptions import ConvergenceError
from firedrake.petsc import PETSc, DEFAULT_KSP_PARAMETERS
from functools import cached_property

from firedrake.formmanipulation import ExtractSubBlock
from firedrake.logging import warning
from ufl import BaseForm, as_vector, replace, split, zero
from ufl.algorithms import extract_coefficients
from ufl.classes import Expr

if typing.TYPE_CHECKING:
    from firedrake.eigensolver import LinearEigenproblem
    from firedrake.variational_solver import NonlinearVariationalProblem
    from slepc4py import SLEPc


def _make_reasons(reasons):
    return {entry.value: entry.name for entry in reasons}


KSPReasons = _make_reasons(PETSc.KSP.ConvergedReason)
SNESReasons = _make_reasons(PETSc.SNES.ConvergedReason)


def set_defaults(solver_parameters, arguments, *, ksp_defaults=None, snes_defaults=None):
    """Set defaults for solver parameters.

    :arg solver_parameters: dict of user solver parameters to override/extend defaults
    :arg arguments: arguments for the bilinear form (need to know if we have a Real block).
    :arg ksp_defaults: Default KSP parameters.
    :arg snes_defaults: Default SNES parameters."""
    if ksp_defaults is None:
        ksp_defaults = {}
    if snes_defaults is None:
        snes_defaults = {}
    if solver_parameters:
        # User configured something, try and set sensible direct solve
        # defaults for missing bits.
        parameters = solver_parameters.copy()
        for k, v in snes_defaults.items():
            parameters.setdefault(k, v)
        keys = frozenset(parameters.keys())
        ksp_defaults = ksp_defaults.copy()
        skip = set()
        if "pc_type" in keys:
            # Might reasonably expect to get petsc defaults
            skip.update({"pc_factor_mat_solver_type", "ksp_type"})
        if parameters.get("mat_type") in {"matfree", "nest", "denserow", "densecol", "denseblock"}:
            # Non-LU defaults.
            ksp_defaults["ksp_type"] = "gmres"
            ksp_defaults["pc_type"] = "jacobi"
        for k, v in ksp_defaults.items():
            if k not in skip:
                parameters.setdefault(k, v)
        return parameters

    # OK, we're in full defaults mode now.
    parameters = dict(chain.from_iterable(
        d.items() for d in (ksp_defaults, snes_defaults)))

    if any(V.ufl_element().family() == "Real"
           for a in arguments for V in a.function_space()):

        test, trial = arguments
        if test.function_space() != trial.function_space():
            # Don't know what to do here. How did it happen?
            raise ValueError("Can't generate defaults for non-square problems with real blocks")

        fields = []
        reals = []
        for i, V_ in enumerate(test.function_space()):
            if V_.ufl_element().family() == "Real":
                reals.append(i)
            else:
                fields.append(i)
        if len(fields) == 0:
            # Just reals, GMRES
            opts = {"mat_type": "denseblock",
                    "ksp_type": "gmres",
                    "pc_type": "none"}
            parameters.update(opts)
        else:
            warning("Real block detected, generating Schur complement elimination PC")
            # Full Schur complement eliminating onto Real blocks.
            opts = {"mat_type": "matfree",
                    "ksp_type": "fgmres",
                    "pc_type": "fieldsplit",
                    "pc_fieldsplit_type": "schur",
                    "pc_fieldsplit_schur_fact_type": "full",
                    "pc_fieldsplit_0_fields": ",".join(map(str, fields)),
                    "pc_fieldsplit_1_fields": ",".join(map(str, reals)),
                    "fieldsplit_0": {
                        "ksp_type": "preonly",
                        "pc_type": "python",
                        "pc_python_type": "firedrake.AssembledPC",
                        "assembled": DEFAULT_KSP_PARAMETERS,
                    },
                    "fieldsplit_1": {
                        "ksp_type": "gmres",
                        "pc_type": "none",
                    }}
            parameters.update(opts)
        return parameters
    else:
        # We can assemble an AIJ matrix, factor it with a sparse
        # direct method.
        return parameters


def check_convergence(solver: PETSc.SNES | PETSc.KSP) -> None:
    """Raise an error if a nonlinear or a linear solve does not converge.

    Parameters
    ----------
    solver
        The `PETSc.SNES` or `PETSc.KSP` that has just solved.

    Raises
    ------
    ConvergenceError
        If the solver reports a negative converged reason. If the KSP of a
        failed SNES also failed, its error is the cause of the SNES error.
    """
    r = solver.getConvergedReason()
    if r < 0:
        is_snes = isinstance(solver, PETSc.SNES)
        kind, reasons = ("Nonlinear", SNESReasons) if is_snes else ("Linear", KSPReasons)
        reason = reasons.get(r, "unknown reason (petsc4py enum incomplete?), "
                                "try with -snes_converged_reason and -ksp_converged_reason")
        error = ConvergenceError(f"{kind} solve failed to converge after "
                                 f"{solver.getIterationNumber()} iterations.\nReason:\n   {reason}")
        if is_snes:
            try:
                check_convergence(solver.getKSP())
            except ConvergenceError as cause:
                raise error from cause
        raise error


class _SNESContext:
    """Context holding information for SNES callbacks.

    Parameters
    ----------
    problem
        The variational problem or linear eigenproblem.
    mat_type
        Indicates whether the Jacobian is assembled
        monolithically ('aij'), as a block sparse matrix ('nest') or
        matrix-free (as :class:`~.ImplicitMatrix`, 'matfree').
    pmat_type
        Indicates whether the preconditioner (if present) is assembled
        monolithically ('aij'), as a block sparse matrix ('nest') or
        matrix-free (as :class:`~.ImplicitMatrix`, 'matfree').
    sub_mat_type
        Indicates the matrix type for the sparse blocks in the Jacobian
        if mat_type='nest', ignored otherwise.
    sub_pmat_type
        Indicates the matrix type for the sparse blocks in the preconditioner
        if pmat_type='nest', ignored otherwise.
    appctx
        Any extra information used in the assembler.  For the
        matrix-free case this will contain the Newton state in ``"state"``.
    pre_jacobian_callback
        User-defined function called immediately before Jacobian assembly.
    post_jacobian_callback
        User-defined function called immediately after Jacobian assembly.
    pre_function_callback
        User-defined function called immediately before residual assembly.
    post_function_callback
        User-defined function called immediately after residual assembly.
    marking_callback
        User-defined function ``callback(ctx, u)`` for a nonlinear problem,
        or ``callback(ctx, eigenpairs)`` for an eigenproblem, see
        :class:`~.LinearEigensolver`. ``ctx`` is this :class:`_SNESContext`
        and ``u`` is the current solution. The callback returns a DG0 Function
        with the cells marked for adaptive refinement.
    options_prefix
        The options prefix of the SNES.
    transfer_manager
        Object that can transfer functions between levels,
        typically a :class:`~.TransferManager`.
    pre_apply_bcs
        If `False`, the problem is linearised around the initial guess before
        imposing the boundary conditions.

    The idea here is that the SNES holds a shell DM which contains
    this object as "user context".  When the SNES calls back to the
    user form_function code, we pull the DM out of the SNES and then
    get the context (which is one of these objects) to find the
    Firedrake level information.

    """
    @PETSc.Log.EventDecorator()
    def __init__(self, problem,
                 mat_type: str, pmat_type: str,
                 sub_mat_type: str | None = None,
                 sub_pmat_type: str | None = None,
                 appctx: dict | None = None,
                 pre_jacobian_callback=None, pre_function_callback=None,
                 post_jacobian_callback=None, post_function_callback=None,
                 marking_callback=None,
                 options_prefix: str | None = None,
                 transfer_manager=None,
                 pre_apply_bcs: bool = True):
        from firedrake.assemble import get_assembler
        from firedrake.eigensolver import LinearEigenproblem

        if pmat_type is None:
            pmat_type = mat_type
        if sub_pmat_type is None:
            sub_pmat_type = sub_mat_type
        self.mat_type = mat_type
        self.pmat_type = pmat_type
        self.sub_mat_type = sub_mat_type
        self.sub_pmat_type = sub_pmat_type
        self.options_prefix = options_prefix
        self.pre_apply_bcs = pre_apply_bcs

        matfree = mat_type == 'matfree'
        pmatfree = pmat_type == 'matfree'

        self._problem = problem
        self._pre_jacobian_callback = pre_jacobian_callback
        self._pre_function_callback = pre_function_callback
        self._post_jacobian_callback = post_jacobian_callback
        self._post_function_callback = post_function_callback
        self._marking_callback = marking_callback
        # The solver creates the SNES or the EPS, and sets it with set_snes or set_eps.
        self.snes = None
        self.eps = None

        is_eigenproblem = isinstance(problem, LinearEigenproblem)
        self.fcp = problem.form_compiler_parameters
        if appctx is None:
            appctx = {}
        if is_eigenproblem:
            self._x = None
            self.F = None
            self.E = None
            self._shift = Constant(0)
            self.J = problem.A - self._shift * problem.M
            Jp = None
        else:
            self._shift = None
            # Function to hold current guess
            self._x = problem.u_restrict
            self.F = problem.F
            self.E = problem.E
            self.J = problem.J
            Jp = problem.Jp
            # A split context will already get the full state.
            # TODO, a better way of doing this.
            # Now we don't have a temporary state inside the snes
            # context we could just require the user to pass in the
            # full state on the outside.
            appctx.setdefault("state", self._x)
        appctx.setdefault("form_compiler_parameters", self.fcp)

        self.appctx = appctx
        self.matfree = matfree
        self.pmatfree = pmatfree

        # For Jp to equal J, bc.Jp must equal bc.J for all EquationBC objects.
        Jp_eq_J = Jp is None and all(bc.Jp_eq_J for bc in problem.bcs)
        self._separate_pmat = mat_type != pmat_type or Jp is not None
        if mat_type != pmat_type or not Jp_eq_J:
            # Need separate pmat if either Jp is different or we want
            # a different pmat type to the mat type.
            self.Jp = self.J if Jp is None else Jp
        else:
            # pmat_type == mat_type and Jp_eq_J
            self.Jp = None

        # In assembly we exclude DirichletBCs with nonempty boundary sets
        # A nonempty boundary set means we have a restricted space with these DOFs already excluded
        assembly_bcs = tuple(bc for bc in problem.bcs if
                             not (isinstance(bc, DirichletBC) and bc.function_space().boundary_set))
        self.bcs_F = tuple(bc.extract_form('F') for bc in assembly_bcs)
        self.bcs_J = tuple(bc.extract_form('J') for bc in assembly_bcs)
        self.bcs_Jp = tuple(bc.extract_form('Jp') for bc in assembly_bcs)

        self._bc_residual = None
        if not is_eigenproblem and not pre_apply_bcs and next(problem.dirichlet_bcs(), None) is not None:
            # Delayed lifting of DirichletBCs
            self._bc_residual = Function(self._x.function_space())
            if problem.is_linear:
                # Drop existing lifting term from the residual
                self.F = replace(self.F, {self._x: zero(self._x.ufl_shape)})

            self.F -= problem.compute_bc_lifting(self.J, self._bc_residual)

            # Lift the residual of each EquationBC with its own Jacobian, because
            # the EquationBC rows eliminate the same DirichletBC columns as the
            # domain rows.
            def lift(bc_F, bc_J):
                if isinstance(bc_F, DirichletBC):
                    return bc_F
                form = bc_F.f
                if problem.is_linear:
                    form = replace(form, {self._x: zero(self._x.ufl_shape)})
                return bc_F.reconstruct(
                    form=form - problem.compute_bc_lifting(bc_J.f, self._bc_residual),
                    bcs=[lift(*pair) for pair in zip(bc_F.bcs, bc_J.bcs, strict=True)],
                )

            self.bcs_F = tuple(lift(*pair) for pair in zip(self.bcs_F, self.bcs_J, strict=True))

        self._assemble_objective = lambda *args, **kwargs: args
        if self.E:
            self._assemble_objective = get_assembler(self.E,
                                                     form_compiler_parameters=self.fcp,
                                                     ).assemble

        self._assemble_residual = None
        if not is_eigenproblem:
            self._assemble_residual = get_assembler(self.F, bcs=self.bcs_F,
                                                    form_compiler_parameters=self.fcp,
                                                    zero_bc_nodes=pre_apply_bcs,
                                                    ).assemble

        self._jacobian_assembled = False
        self._splits = {}
        self._coarse = None
        self._fine = None

        self._nullspace = None
        self._nullspace_T = None
        self._near_nullspace = None
        self._coefficient_mapping = None
        self._transfer_manager = transfer_manager

    def set_snes(self, snes: "PETSc.SNES | weakref.ProxyType") -> None:
        """Stash a weakref to the SNES wrapping this _SNESContext.

        Parameters
        ----------
        snes
            The SNES associated with this context, or a ``weakref.proxy`` to it.

        Raises
        ------
        RuntimeError
            If an SNES is already associated with this context.
        """
        if self.snes is not None:
            raise RuntimeError("This _SNESContext already has an SNES.")
        if not isinstance(snes, weakref.ProxyTypes):
            snes = weakref.proxy(snes)
        self.snes = snes

    def set_eps(self, eps: "SLEPc.EPS | weakref.ProxyType") -> None:
        """Stash a weakref to the EPS that solves the eigenproblem of this _SNESContext.

        Parameters
        ----------
        eps
            The EPS associated with this context, or a ``weakref.proxy`` to it.

        Raises
        ------
        RuntimeError
            If an EPS is already associated with this context.
        """
        if self.eps is not None:
            raise RuntimeError("This _SNESContext already has an EPS.")
        if not isinstance(eps, weakref.ProxyTypes):
            eps = weakref.proxy(eps)
        self.eps = eps

    def compute_markers(self) -> "Function | Cofunction | None":
        """Mark the cells to refine on the mesh of the current solution.

        Pass the converged eigenpairs of the EPS, or the SNES solution, to the
        marking callback. Mark all cells if there is no marking callback.

        Returns
        -------
        firedrake.function.Function | firedrake.cofunction.Cofunction | None
            The DG0 markers of the cells to refine, or `None` to stop the refinement.
        """
        if self.eps is not None:
            from firedrake.eigensolver import _get_eigenfunction
            solution = [(self.eps.getEigenvalue(i), _get_eigenfunction(self.eps, self._problem, i))
                        for i in range(self.eps.getConverged())]
        else:
            # During a solve, the SNES holds the final iterate. The residual may have
            # been evaluated at an earlier iterate, so mark the cells of the SNES solution.
            snes_solution = self.snes.getSolution()
            if snes_solution:
                with self._x.dat.vec_wo as x:
                    snes_solution.copy(x)
            solution = self._x
        if self._marking_callback is None:
            mesh = dmhooks.get_function_space(self._problem.dm).mesh().unique()
            M = FunctionSpace(mesh, "DG", 0)
            return Function(M).assign(1)
        return self._marking_callback(self, solution)

    def reconstruct(self,
                    problem: "NonlinearVariationalProblem | LinearEigenproblem | None" = None,
                    mat_type: str | None = None,
                    pmat_type: str | None = None,
                    **kwargs) -> "_SNESContext":
        """Reconstruct this _SNESContext instance with new arguments.

        Parameters
        ----------
        problem
            The new problem. Defaults to the original problem.
        mat_type
            The new Jacobian matrix type, defaults to `self.mat_type`.
        pmat_type
            The new preconditioner matrix type, defaults to `self.pmat_type`.
        **kwargs
            Any other constructor argument accepted by `_SNESContext`, defaulting
            to the corresponding attribute (or callback) of this instance.

        Returns
        -------
        _SNESContext
            The reconstructed context.
        """
        problem = problem or self._problem
        mat_type = mat_type or self.mat_type
        pmat_type = pmat_type or self.pmat_type

        default_options = dict(
            sub_mat_type=self.sub_mat_type,
            sub_pmat_type=self.sub_pmat_type,
            appctx=self.appctx,
            options_prefix=self.options_prefix,
            transfer_manager=self.transfer_manager,
            pre_jacobian_callback=self._pre_jacobian_callback,
            pre_function_callback=self._pre_function_callback,
            post_jacobian_callback=self._post_jacobian_callback,
            post_function_callback=self._post_function_callback,
            pre_apply_bcs=self.pre_apply_bcs,
            marking_callback=self._marking_callback,
        )
        for k, v in default_options.items():
            if kwargs.get(k) is None:
                kwargs[k] = v
        ctx = _SNESContext(problem, mat_type, pmat_type, **kwargs)
        # The new context needs the EPS to read the shift and to mark cells.
        if self.eps is not None:
            ctx.set_eps(self.eps)
        return ctx

    @cached_property
    def coefficient_dms(self) -> tuple[PETSc.DM, ...]:
        """Return the unique DMs of the coefficients of the forms, bcs and the appctx.

        The forms are F, J, Jp and E for a nonlinear problem, and A and M for an eigenproblem.
        """
        from firedrake.eigensolver import LinearEigenproblem

        problem = self._problem
        if isinstance(problem, LinearEigenproblem):
            forms = (problem.A, problem.M)
        else:
            forms = (problem.F, problem.J, problem.Jp, problem.E)
        objs = (*forms, *problem.bcs)
        problem_coefficients = chain.from_iterable(f.coefficients() for f in objs if f is not None)
        appctx_objs = (v for v in self.appctx.values() if isinstance(v, (Expr, BaseForm)))
        appctx_coefficients = chain.from_iterable(map(extract_coefficients, appctx_objs))
        coefficients = utils.unique(chain(problem_coefficients, appctx_coefficients))
        dms = []
        for coefficient in coefficients:
            dm = coefficient.function_space().dm
            if dm not in dms:
                dms.append(dm)
        return tuple(dms)

    @contextmanager
    def problem_hooks(self, solution_dm: PETSc.DM, *, include_coefficient_dms: bool):
        """Attach this context to the solution DM and, optionally, to the coefficient DMs.

        Parameters
        ----------
        solution_dm : petsc4py.PETSc.DM
            The DM of the solution space.
        include_coefficient_dms : bool
            Whether to also attach this context to the DMs of the coefficients.
        """
        with ExitStack() as stack:
            if include_coefficient_dms:
                # The coefficient DMs only need the appctx to find the transfer manager.
                for dm in self.coefficient_dms:
                    if dm != solution_dm:
                        dmhooks.push_appctx(dm, self)
                        stack.callback(dmhooks.pop_appctx, dm, self)
            # Entered last, so that the fieldsplit contexts on a subspace DM are popped first.
            stack.enter_context(dmhooks.add_hooks(solution_dm, self, appctx=self))
            yield

    def solve_jacobian(self, b: Cofunction, x: Function, *,
                       adjoint: bool = False) -> None:
        """Solve with the current Jacobian and preconditioner.

        If a previous solve has already assembled the Jacobian, its operators
        and KSP setup are reused. Otherwise, the Jacobian is assembled at the
        current solution before the KSP is set up.

        Parameters
        ----------
        b
            The dual right-hand side.
        x
            The Function in which to store the solution.
        adjoint
            If `True`, solve with the Hermitian transpose of the Jacobian.
            The preconditioner must then implement ``applyTranspose``.

        Raises
        ------
        RuntimeError
            If this context has no SNES.
        ConvergenceError
            If the linear solve fails to converge.
        """
        snes = self.snes
        if snes is None:
            raise RuntimeError("This context is not attached to a SNES")
        ksp = snes.getKSP()
        ksp_solve = ksp.solveTranspose if adjoint else ksp.solve
        conjugate = adjoint and utils.complex_mode
        if conjugate:
            # KSP has no Hermitian transpose solve, so solve
            # A^T conj(x) = conj(b), which is A^H x = b.
            b = b.copy(deepcopy=True)
            with b.dat.vec_rw as bvec:
                bvec.conjugate()
        needs_assembly = not self._jacobian_assembled
        with self.problem_hooks(snes.getDM(), include_coefficient_dms=needs_assembly):
            if needs_assembly:
                snes.computeJacobian(self._x.dat._work_vec,
                                     self._jac.petscmat,
                                     self._pjac.petscmat)
                snes.setUp()

            with b.dat.vec_ro as bvec, x.dat.vec_wo as xvec:
                ksp_solve(bvec, xvec)
        if conjugate:
            with x.dat.vec_rw as xvec:
                xvec.conjugate()
        check_convergence(ksp)

    @property
    def transfer_manager(self):
        """This allows the transfer manager to be set from options, e.g.

        solver_parameters = {"ksp_type": "cg",
                             "pc_type": "mg",
                             "mg_transfer_manager": __name__ + ".manager"}

        The value for "mg_transfer_manager" can either be a specific instantiated
        object, or a function or class name. In the latter case it will be invoked
        with no arguments to instantiate the object.

        If "snes_type": "fas" is used, the relevant option is "fas_transfer_manager",
        with the same semantics.
        """
        if self._transfer_manager is None:
            prefix = self.options_prefix or ""
            opts = PETSc.Options(prefix)
            # We cannot attach a single mg_ or fas_ prefix to a TransferManager,
            # as it can be shared across distinct _SNESContext instances arising
            # when composing fas with mg. Therefore, we need to read both options.
            # However the TransferManager should behave differently if options clash.
            # TODO, a better way of doing this (issue #5283).

            def get_transfer_option(mg_name, fas_name, default=None):
                has_mg = opts.hasName(mg_name)
                has_fas = opts.hasName(fas_name)
                if has_mg and has_fas:
                    warning(f"Both '{mg_name}' and '{fas_name}' options were supplied; "
                            f"ignoring '{fas_name}'.")
                if has_mg:
                    return opts[mg_name]
                elif has_fas:
                    return opts[fas_name]
                else:
                    return default

            managername = get_transfer_option("mg_transfer_manager", "fas_transfer_manager")
            if managername is None:
                from firedrake import TransferManager
                mat_type = get_transfer_option("mg_transfer_mat_type", "fas_transfer_mat_type",
                                               default="matfree")
                transfer = TransferManager(use_averaging=True, mat_type=mat_type)
            else:
                (modname, objname) = managername.rsplit('.', 1)
                mod = __import__(modname)
                obj = getattr(mod, objname)
                if isinstance(obj, type):
                    transfer = obj()
                else:
                    transfer = obj

            self._transfer_manager = transfer
        return self._transfer_manager

    @transfer_manager.setter
    def transfer_manager(self, manager):
        if self._transfer_manager is not None:
            raise ValueError("Must set transfer manager before first use.")
        self._transfer_manager = manager

    def set_objective(self, snes):
        if self.E:
            snes.setObjective(self.form_objective)
        else:
            snes.setObjective(None)

    def set_function(self, snes):
        r"""Set the residual evaluation function"""
        # Pass the vec from self._F here. We don't use a context because
        # setting state flags does not make sense (we call this function
        # before we do any compute).
        snes.setFunction(self.form_function, self._F.dat._work_vec)

    def set_jacobian(self, snes):
        snes.setJacobian(self.form_jacobian, J=self._jac.petscmat,
                         P=self._pjac.petscmat)

    def set_nullspace(self, nullspace, ises=None, transpose=False, near=False):
        if nullspace is None:
            return
        nullspace._apply(self._jac, transpose=transpose, near=near)
        if self.Jp is not None:
            nullspace._apply(self._pjac, transpose=transpose, near=near)
        if ises is not None:
            nullspace._apply(ises, transpose=transpose, near=near)

    @PETSc.Log.EventDecorator()
    def split(self, fields):
        from firedrake import NonlinearVariationalProblem as NLVP
        from firedrake.bcs import DirichletBC, EquationBC
        from firedrake.eigensolver import LinearEigenproblem
        fields = tuple(tuple(f) for f in fields)
        splits = self._splits.get(fields)
        if splits is not None:
            return splits

        splits = []
        problem = self._problem
        splitter = ExtractSubBlock()
        for field_num, field in enumerate(fields):
            J = splitter.split(self.J, argument_indices=(field, field))
            V = J.arguments()[-1].function_space()
            if isinstance(problem, LinearEigenproblem):
                A = splitter.split(problem.A, argument_indices=(field, field))
                M = splitter.split(problem.M, argument_indices=(field, field))
                bcs = []
                for bc in problem.dirichlet_bcs():
                    sub_bc = bc.reconstruct(field=field, V=V)
                    if sub_bc is not None:
                        bcs.append(sub_bc)
                new_problem = LinearEigenproblem(
                    A, M, bcs=bcs, bc_shift=problem.bc_shift, restrict=False,
                    form_compiler_parameters=problem.form_compiler_parameters,
                )
            else:
                F = splitter.split(problem.F, argument_indices=(field,))
                # Exposition:
                # We are going to make a new solution Function on the sub
                # mixed space defined by the relevant fields.
                # But the form may refer to the rest of the solution
                # anyway.
                # So we pull it apart and will make a new function on the
                # subspace that shares data.
                if len(field) == 1:
                    # result unmixed
                    i, = field
                    slice_ = problem.u_restrict.function_space()._labels[i]
                else:
                    # result remains mixed
                    slice_ = [problem.u_restrict.function_space()._labels[i] for i in field]
                val = problem.u_restrict.dat[slice_]
                subu = Function(V, val=val)
                if len(field) == 1:
                    subsplit = (subu,)
                else:
                    # Split it apart to shove in the form.
                    subsplit = split(subu)
                vec = []
                for i, ui in enumerate(problem.u.subfunctions):
                    if i in field:
                        # If this is a field we're keeping, get it from
                        # the new function. Otherwise just point to the
                        # old data.
                        ui = subsplit[field.index(i)]
                    vec.extend(ui[idx] for idx in numpy.ndindex(ui.ufl_shape))

                # So now we have a new representation for the solution
                # vector in the old problem. For the fields we're going
                # to solve for, it points to a new Function (which wraps
                # the original pieces). For the rest, it points to the
                # pieces from the original Function.
                # IOW, we've reinterpreted our original mixed solution
                # function as being made up of some spaces we're still
                # solving for, and some spaces that have just become
                # coefficients in the new form.
                u = as_vector(vec)
                J = replace(J, {problem.u_restrict: u})
                if problem.is_linear and isinstance(J, MatrixBase):
                    # The BC lifting term is action(MatrixBase, u).
                    # We cannot replace u with the split solution, as action expects a Function.
                    # We drop the existing lifting term from the residual
                    # and compute a fully decoupled lifting term with the split J.
                    F = replace(F, {problem.u_restrict: zero(problem.u_restrict.ufl_shape)})
                    F += problem.compute_bc_lifting(J, subu)
                else:
                    F = replace(F, {problem.u_restrict: u})
                if problem.Jp is not None:
                    Jp = splitter.split(problem.Jp, argument_indices=(field, field))
                    Jp = replace(Jp, {problem.u_restrict: u})
                else:
                    Jp = None
                # A preassembled Jacobian already encodes the boundary conditions
                orig_bcs = [] if isinstance(J, MatrixBase) else problem.bcs
                bcs = []
                for bc in orig_bcs:
                    if isinstance(bc, DirichletBC):
                        bc_temp = bc.reconstruct(field=field, V=V, g=bc.function_arg, sub_domain=bc.sub_domain)
                    elif isinstance(bc, EquationBC):
                        bc_temp = bc.reconstruct(V, subu, u, field, problem.is_linear)
                    if bc_temp is not None:
                        bcs.append(bc_temp)
                new_problem = NLVP(F, subu, bcs=bcs, J=J, Jp=Jp, is_linear=problem.is_linear,
                                   form_compiler_parameters=problem.form_compiler_parameters)
                new_problem._constant_jacobian = problem._constant_jacobian
            name = V.name if len(V) == 1 else None
            field_prefix = f"fieldsplit_{name or field_num}_"
            options_prefix = f"{self.options_prefix}{field_prefix}"

            default_sub_mat_type = parameters.parameters["default_sub_matrix_type"]
            if self.mat_type == "nest":
                mat_type = self.sub_mat_type or default_sub_mat_type
                sub_mat_type = default_sub_mat_type
            else:
                mat_type = self.mat_type
                sub_mat_type = self.sub_mat_type
            if self.pmat_type == "nest":
                pmat_type = self.sub_pmat_type or default_sub_mat_type
                sub_pmat_type = default_sub_mat_type
            else:
                pmat_type = self.pmat_type
                sub_pmat_type = self.sub_pmat_type

            splits.append(self.reconstruct(
                new_problem,
                mat_type=mat_type,
                sub_mat_type=sub_mat_type,
                pmat_type=pmat_type,
                sub_pmat_type=sub_pmat_type,
                options_prefix=options_prefix,
            ))
        return self._splits.setdefault(fields, splits)

    @staticmethod
    def form_objective(snes, X):
        r"""Form the objective for this problem

        :arg snes: a PETSc SNES object
        :arg X: the current guess (a Vec)
        """
        dm = snes.getDM()
        ctx = dmhooks.get_appctx(dm)
        # X may not be the same vector as the vec behind self._x, so
        # copy guess in from X.
        with ctx._x.dat.vec_wo as v:
            X.copy(v)

        # Apply DirichletBC on the solution
        if not ctx._problem.restrict:
            for bc in ctx._problem.dirichlet_bcs():
                bc.apply(ctx._x)

        return ctx._assemble_objective()

    @staticmethod
    def form_function(snes, X, F):
        r"""Form the residual for this problem

        :arg snes: a PETSc SNES object
        :arg X: the current guess (a Vec)
        :arg F: the residual at X (a Vec)
        """
        dm = snes.getDM()
        ctx = dmhooks.get_appctx(dm)

        # X may not be the same vector as the vec behind self._x, so
        # copy guess in from X.
        # NOTE: I think we may have to set 'leaves_valid' to false here, as I
        # don't think ctx._x.dat knows enough about changes. This could be
        # done according to the vec state.
        if ctx._x.dat._work_vec.handle != X.handle:
            ctx._x.dat.data_wo[...] = X.array_r.reshape((-1, *ctx._x.dat.axes.block_shape))

        if ctx._pre_function_callback is not None:
            ctx._pre_function_callback(X)

        if not ctx.pre_apply_bcs:
            # Compute DirichletBC residual
            for bc in ctx._problem.dirichlet_bcs():
                bc.apply(ctx._bc_residual, u=ctx._x)

        ctx._assemble_residual(tensor=ctx._F, current_state=ctx._x)

        if ctx._post_function_callback is not None:
            with ctx._F.dat.vec_rw as F_:
                ctx._post_function_callback(X, F_)

        # Make sure all owned values are fully updated before yielding to PETSc
        ctx._F.dat.buffer.sync_roots()

        # F may not be the same vector as self._F, so copy
        # residual out to F.
        if ctx._F.dat._work_vec.handle != F.handle:
            F.array_w[...] = ctx._F.dat.data_ro.flatten()

    @staticmethod
    def form_jacobian(snes, X, J, P):
        r"""Form the Jacobian for this problem

        :arg snes: a PETSc SNES object
        :arg X: the current guess (a Vec)
        :arg J: the Jacobian (a Mat)
        :arg P: the preconditioner matrix (a Mat)
        """
        dm = snes.getDM()
        ctx = dmhooks.get_appctx(dm)
        problem = ctx._problem

        assert J.handle == ctx._jac.petscmat.handle
        if problem._constant_jacobian and ctx._jacobian_assembled:
            # Don't need to do any work with a constant jacobian
            # that's already assembled
            return
        ctx._jacobian_assembled = True

        # X may not be the same vector as the vec behind self._x, so
        # copy guess in from X.
        with ctx._x.dat.vec_wo as v:
            X.copy(v)

        if ctx._pre_jacobian_callback is not None:
            ctx._pre_jacobian_callback(X)
        ctx._assemble_jac(ctx._jac)

        if ctx._post_jacobian_callback is not None:
            ctx._post_jacobian_callback(X, J)

        if ctx.Jp is not None:
            assert P.handle == ctx._pjac.petscmat.handle
            ctx._assemble_pjac(ctx._pjac)

        ises = problem.J.arguments()[0].function_space().field_ises
        ctx.set_nullspace(ctx._nullspace, ises, transpose=False, near=False)
        ctx.set_nullspace(ctx._nullspace_T, ises, transpose=True, near=False)
        ctx.set_nullspace(ctx._near_nullspace, ises, transpose=False, near=True)

    @staticmethod
    def create_operators(ksp):
        dm = ksp.getDM()
        ctx = dmhooks.get_appctx(dm)
        A = ctx._jac.petscmat
        if ctx.Jp is None:
            return A

        P = ctx._pjac.petscmat
        return A, P

    @staticmethod
    def compute_operators(ksp, J, P):
        r"""Form the Jacobian for this problem

        :arg ksp: a PETSc KSP object
        :arg J: the Jacobian (a Mat)
        :arg P: the preconditioner matrix (a Mat)
        """
        from firedrake.assemble import get_assembler
        from firedrake.eigensolver import SLEPc
        from firedrake.variational_solver import NonlinearVariationalProblem

        dm = ksp.getDM()
        ctx = dmhooks.get_appctx(dm)
        problem = ctx._problem

        if (isinstance(problem, NonlinearVariationalProblem)
                and problem._constant_jacobian and ctx._jacobian_assembled):
            # Don't need to do any work with a constant jacobian
            # that's already assembled
            return
        ctx._jacobian_assembled = True

        if ctx.eps is not None:
            # The KSP of the shift-and-invert, Cayley and preconditioner
            # transformations solves with A - σM. Read the shift σ here, because
            # SLEPc can set it from the target when it sets up the transformation.
            st = ctx.eps.getST()
            shift = 0
            if st.getType() in {SLEPc.ST.Type.SINVERT, SLEPc.ST.Type.CAYLEY, SLEPc.ST.Type.PRECOND}:
                shift = st.getShift()
            ctx._shift.assign(shift)

            # The boundary rows of A and M have the diagonal entries 1 and w,
            # see _create_operators.
            w = problem.bc_shift and 1./problem.bc_shift
            weight = 1 - shift * w
            operators = [(ctx._jac, ctx.J, ctx.bcs_J, ctx.mat_type, ctx.sub_mat_type)]
            if ctx.Jp is not None:
                operators.append((ctx._pjac, ctx.Jp, ctx.bcs_Jp, ctx.pmat_type, ctx.sub_pmat_type))
            for tensor, form, bcs, mat_type, sub_mat_type in operators:
                assembler = get_assembler(form, bcs=bcs, form_compiler_parameters=ctx.fcp,
                                          mat_type=mat_type, sub_mat_type=sub_mat_type,
                                          options_prefix=ctx.options_prefix, appctx=ctx.appctx,
                                          weight=weight)
                assembler.assemble(tensor=tensor)
            return

        if ctx.Jp is not None and (J.handle == ctx._pjac.petscmat.handle):
            # Assemble the preconditioner only
            assert P.handle == ctx._pjac.petscmat.handle
            ctx._assemble_pjac(ctx._pjac)
            return

        assert J.handle == ctx._jac.petscmat.handle
        ctx._assemble_jac(ctx._jac)
        if ctx.Jp is not None:
            assert P.handle == ctx._pjac.petscmat.handle
            ctx._assemble_pjac(ctx._pjac)

    @cached_property
    def _assembler_jac(self):
        from firedrake.assemble import get_assembler
        return get_assembler(self.J, bcs=self.bcs_J, form_compiler_parameters=self.fcp,
                             mat_type=self.mat_type, sub_mat_type=self.sub_mat_type,
                             options_prefix=self.options_prefix, appctx=self.appctx)

    @cached_property
    def _jac(self):
        return self._assembler_jac.allocate()

    @cached_property
    def _assemble_jac(self):
        return self._assembler_jac.assemble

    @cached_property
    def is_mixed(self):
        return self._jac.block_shape != (1, 1)

    @cached_property
    def _assembler_pjac(self):
        from firedrake.assemble import get_assembler
        if self._separate_pmat:
            return get_assembler(self.Jp, bcs=self.bcs_Jp, form_compiler_parameters=self.fcp,
                                 mat_type=self.pmat_type, sub_mat_type=self.sub_pmat_type,
                                 options_prefix=self.options_prefix, appctx=self.appctx)
        else:
            return self._assembler_jac

    @cached_property
    def _pjac(self):
        if self._separate_pmat:
            return self._assembler_pjac.allocate()
        else:
            return self._jac

    @cached_property
    def _assemble_pjac(self):
        return self._assembler_pjac.assemble

    @cached_property
    def _F(self):
        return Cofunction(self.F.arguments()[0].function_space().dual())
