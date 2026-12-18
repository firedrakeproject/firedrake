"""Specify and solve finite element eigenproblems."""
from collections.abc import Callable

from petsctools import OptionsManager, flatten_parameters
from firedrake import dmhooks
from firedrake.assemble import assemble, make_mat_spec
from firedrake.bcs import extract_subdomain_ids, restricted_function_space
from firedrake.constant import Constant
from firedrake.function import Function
from firedrake.ufl_expr import TrialFunction, TestFunction
from firedrake.exceptions import ConvergenceError
from firedrake.petsc import PETSc
from firedrake.solving import _extract_bcs
from firedrake.solving_utils import _SNESContext
from firedrake.variational_solver import LinearVariationalProblem
from ufl import replace, inner, dx
try:
    from slepc4py import SLEPc
except ImportError:
    SLEPc = None
__all__ = ["LinearEigenproblem",
           "LinearEigensolver"]


class LinearEigenproblem(LinearVariationalProblem):
    """Generalised linear eigenvalue problem.

    The problem has the form, find ``u``, ``λ`` such that::

        A(u, v) = λM(u, v)    ∀ v ∈ V

    Parameters
    ----------
    A : ufl.Form
        The bilinear form A(u, v).
    M : ufl.Form | None
        The mass form M(u, v). Defaults to ``inner(u, v) * dx``.
    bcs : firedrake.bcs.DirichletBC | collections.abc.Sequence[firedrake.bcs.DirichletBC] | None
        The boundary conditions.
    bc_shift : float
        The value to shift the boundary condition eigenvalues by. This value
        will be ignored if ``restrict == True``.
    restrict : bool
        If True, replace the function spaces of u and v with their restricted
        version. The output space remains unchanged.
    Jp : ufl.Form | None
        The bilinear form that is assembled into the preconditioner matrix of
        the spectral transformation. If `None`, the preconditioner matrix is
        the operator ``A - sigma M`` of the spectral transformation, where ``sigma`` is
        the shift.
    form_compiler_parameters : dict | None
        The form compiler parameters of the operator and mass forms.

    Notes
    -----
    If ``restrict == True``, the arguments of A and M will be replaced, such that
    their function space is replaced by the equivalent RestrictedFunctionSpace
    class. This avoids the computation of eigenvalues associated with the
    Dirichlet boundary conditions. This in turn prevents convergence failures,
    and allows only the non-boundary eigenvalues to be returned. The
    eigenvectors will be in the original, non-restricted space.

    The KSP of the spectral transformation solves linear systems with the
    operator ``J = A - shift M``. Inherited methods such as
    :meth:`~.NonlinearVariationalProblem.rediscretise` act on the linear
    variational problem with this operator.

    If ``restrict == False`` and Dirichlet boundary conditions are supplied, then
    these conditions will result in the eigenproblem having a nullspace spanned
    by the basis functions with support on the boundary. To facilitate
    solution, this is shifted by the specified amount. It is the user's
    responsibility to ensure that the shift is not close to an actual
    eigenvalue of the system.
    """
    def __init__(self, A, M=None, bcs=None, bc_shift=0.0, restrict=True, *,
                 Jp=None, form_compiler_parameters: dict | None = None):
        if not SLEPc:
            raise ImportError(
                "Unable to import SLEPc, eigenvalue computation not possible "
                "(see https://www.firedrakeproject.org/install.html#slepc)"
            )

        v, u = A.arguments()
        output_space = u.function_space()
        restrict = restrict and bcs
        bcs = _extract_bcs(bcs)

        if not M:
            M = inner(u, v) * dx

        if restrict:  # assumed u and v are in the same space here
            V_res = restricted_function_space(output_space, extract_subdomain_ids(bcs))
            u_res = TrialFunction(V_res)
            v_res = TestFunction(V_res)
            M = replace(M, {u: u_res, v: v_res})
            A = replace(A, {u: u_res, v: v_res})
            if Jp is not None:
                Jp = replace(Jp, {u: u_res, v: v_res})
            bcs = [bc.reconstruct(V=V_res, indices=bc._indices) for bc in bcs]
            self.restricted_space = V_res

        # The KSP of the spectral transformation uses J = A - shift M.
        # LinearEigensolver sets the shift before the KSP is set up.
        # _SNESContext and the preconditioners derive linear problems on
        # coarser meshes, lower degrees, and fields from J, so these problems
        # share the shift.
        self.shift = Constant(0)
        J = A - self.shift * M
        u_restrict = Function(A.arguments()[1].function_space())
        super().__init__(J, 0, u_restrict, bcs=bcs, aP=Jp,
                         form_compiler_parameters=form_compiler_parameters)
        self.A = A
        self.M = M
        self.bc_shift = bc_shift
        # The eigenfunctions are in the space of the arguments of A, not in the
        # restricted space of u.
        self.output_space = output_space
        self.restrict = restrict


class LinearEigensolver(OptionsManager):
    r"""A solver for a LinearEigenproblem.

    Parameters
    ----------
    problem : firedrake.eigensolver.LinearEigenproblem
        The eigenproblem to solve.
    n_evals : int
        The number of eigenvalues to compute.
    options_prefix : str | None
        The options prefix to use for the eigensolver.
    solver_parameters : dict | None
        PETSc options for the eigenvalue problem.
    ncv : int | None
        Maximum dimension of the subspace to be used by the solver. See
        `SLEPc.EPS.setDimensions`.
    mpd : int | None
        Maximum dimension allowed for the projected problem. See
        `SLEPc.EPS.setDimensions`.
    marking_callback : collections.abc.Callable | None
        The marking function ``callback(ctx, eigenpairs)`` for adaptive
        refinement with ``eps_grid_sequence``. ``ctx`` is the `_SNESContext`
        on the current mesh, and ``eigenpairs`` is the list of converged
        eigenpairs ``(eigenvalue, (real_part, imaginary_part))``. The callback
        returns a DG0 :class:`~firedrake.function.Function`, which is positive
        on the cells to refine, or ``None`` to stop the refinement. If
        ``marking_callback`` is ``None``, all cells are refined.

    Notes
    -----
    Users will typically wish to set solver parameters specifying the symmetry
    of the eigenproblem and which eigenvalues to search for first.

    The former is set using the options available for `EPSSetProblemType
    <https://slepc.upv.es/documentation/current/docs/manualpages/EPS/EPSSetProblemType.html>`__.

    For example if the bilinear form is symmetric (Hermitian in complex mode),
    one would add this entry to `solver_options`::

        "eps_gen_hermitian": None

    As always when specifying PETSc options, `None` indicates that the option
    in question is a flag and hence doesn't take an argument.

    The eigenvalues to search for first are specified using the options for
    `EPSSetWhichEigenPairs <https://slepc.upv.es/documentation/current/docs/manualpages/EPS/EPSSetWhichEigenpairs.html>`__.

    For example, to look for the eigenvalues with largest real part, one
    would add this entry to `solver_options`::

        "eps_largest_real": None

    Set ``eps_grid_sequence`` to the number of refinements to solve the
    eigenproblem on a sequence of refined meshes. The eigenvectors on each
    mesh are interpolated to the next mesh and used as the initial space.
    `eigenvalue` and `eigenfunction` return the eigenpairs on the finest
    mesh.
    """

    DEFAULT_EPS_PARAMETERS = {
        "eps_type": "krylovschur",
        "eps_tol": 1e-10,
    }

    def __init__(self, problem, n_evals, *, options_prefix=None,
                 solver_parameters=None, ncv=None, mpd=None,
                 marking_callback: Callable | None = None):
        if marking_callback is not None and not callable(marking_callback):
            raise TypeError(f"marking callback must be callable, not a {type(marking_callback).__name__}")

        self.es = SLEPc.EPS().create(comm=problem.dm.comm)
        # The EPS passes the DM to the KSP of the spectral transformation
        # and refines it for grid sequencing.
        self.es.setDM(problem.dm)
        self.es.setCreateOperators(_create_operators)
        self.n_evals = n_evals
        self.ncv = ncv
        self.mpd = mpd
        solver_parameters = flatten_parameters(solver_parameters or {})
        for key in self.DEFAULT_EPS_PARAMETERS:
            value = self.DEFAULT_EPS_PARAMETERS[key]
            solver_parameters.setdefault(key, value)
        super().__init__(solver_parameters, options_prefix)

        # The spectral transformation sets the shift of the eigenproblem on
        # the current mesh before it sets up its KSP.
        self.es.getST().setShiftCallback(_set_shift)

        # Attach an appctx so we can use Python PCs.
        mat_type = make_mat_spec(None, None, problem.A.arguments()).mat_type
        self._ctx = _SNESContext(problem, mat_type=mat_type, pmat_type=mat_type,
                                 marking_callback=marking_callback,
                                 options_prefix=self.options_prefix + "st_")
        self._ctx.set_eps(self.es)
        with dmhooks.add_hooks(problem.dm, self, save=False, appctx=self._ctx):
            self.set_from_options(self.es)

    @property
    def _problem(self):
        """Return the :class:`LinearEigenproblem` on the current mesh."""
        return self._ctx._problem

    def check_es_convergence(self):
        r"""Check the convergence of the eigenvalue problem."""
        r = self.es.getConvergedReason()
        try:
            reason = SLEPc.EPS.ConvergedReasons[r]
        except KeyError:
            reason = ("unknown reason (petsc4py enum incomplete?), "
                      "try with -eps_converged_reason")
        if r < 0:
            raise ConvergenceError(
                f"""Eigenproblem failed to converge after {self.es.getIterationNumber()} iterations.
        Reason:
        {reason}"""
            )

    def solve(self):
        r"""Solve the eigenproblem.

        Returns
        -------
        int
            The number of eigenvalues found.
        """
        self.es.setDimensions(nev=self.n_evals, ncv=self.ncv, mpd=self.mpd)
        with dmhooks.add_hooks(self._problem.dm, self, appctx=self._ctx), self.inserted_options():
            # Reassemble the operators, so that each solve starts from the
            # current mesh and coefficients.
            self.es.setOperators(*_create_operators(self.es))
            self.es.solve()
            # After grid sequencing, the EPS holds the finest DM.
            self._ctx = dmhooks.get_appctx(self.es.getDM())
        self.A_mat, self.M_mat = self.es.getOperators()
        nconv = self.es.getConverged()
        if nconv == 0:
            raise ConvergenceError("Did not converge any eigenvalues.")
        return nconv

    def eigenvalue(self, i):
        r"""Return the i-th eigenvalue of the solved problem.

        Parameters
        ----------
        i : int
            The eigenvalue index.
        """
        return self.es.getEigenvalue(i)

    def eigenfunction(self, i):
        r"""Return the i-th eigenfunction of the solved problem.

        Parameters
        ----------
        i : int
            The eigenfunction index.

        Returns
        -------
        tuple[firedrake.function.Function, firedrake.function.Function]
            The real and imaginary parts of the eigenfunction.
        """
        return _get_eigenfunction(self.es, self._problem, i)


def _create_operators(eps: "SLEPc.EPS") -> tuple[PETSc.Mat, PETSc.Mat]:
    """Assemble the operator and mass matrices of the eigenproblem on the DM of an EPS.

    If the eigenproblem has a preconditioning form ``Jp``, also assemble it and
    set it as the preconditioner matrix of the spectral transformation. Do this
    on each grid, because `EPSSolve` resets the spectral transformation when it
    refines the DM.

    Parameters
    ----------
    eps
        The eigensolver whose DM holds the `_SNESContext` of the eigenproblem.

    Returns
    -------
    tuple[PETSc.Mat, PETSc.Mat]
        The operator and mass matrices.
    """
    problem = dmhooks.get_appctx(eps.getDM())._problem
    A = assemble(
        problem.A, bcs=problem.bcs,
        form_compiler_parameters=problem.form_compiler_parameters,
    )
    M = assemble(
        problem.M, bcs=problem.bcs,
        form_compiler_parameters=problem.form_compiler_parameters,
        weight=problem.bc_shift and 1./problem.bc_shift
    )
    if problem.Jp is not None:
        P = assemble(
            problem.Jp, bcs=problem.bcs,
            form_compiler_parameters=problem.form_compiler_parameters,
        )
        eps.getST().setPreconditionerMat(P.petscmat)
    return A.petscmat, M.petscmat


def _set_shift(st: "SLEPc.ST", sigma: PETSc.ScalarType) -> None:
    """Set the shift of the eigenproblem on the DM of the KSP of a spectral transformation.

    Parameters
    ----------
    st
        The spectral transformation whose KSP holds the DM of the eigenproblem.
    sigma
        The shift of the spectral transformation.
    """
    problem = dmhooks.get_appctx(st.getKSP().getDM())._problem
    problem.shift.assign(sigma)


def _get_eigenfunction(eps: "SLEPc.EPS", problem: LinearEigenproblem,
                       i: int) -> tuple[Function, Function]:
    """Return the i-th eigenfunction computed by an EPS.

    Parameters
    ----------
    eps
        The solved eigensolver.
    problem
        The eigenproblem on the mesh of the last solve.
    i
        The index of the eigenpair.

    Returns
    -------
    tuple[firedrake.function.Function, firedrake.function.Function]
        The real and imaginary parts of the eigenfunction in the output space.
    """
    if problem.restrict:
        eigenmodes_real = Function(problem.restricted_space)
        eigenmodes_imag = Function(problem.restricted_space)
    else:
        eigenmodes_real = Function(problem.output_space)
        eigenmodes_imag = Function(problem.output_space)
    with eigenmodes_real.dat.vec_wo as vr:
        with eigenmodes_imag.dat.vec_wo as vi:
            eps.getEigenvector(i, vr, vi)
    if problem.restrict:
        eigenmodes_real = Function(problem.output_space).assign(eigenmodes_real)
        eigenmodes_imag = Function(problem.output_space).assign(eigenmodes_imag)
    return eigenmodes_real, eigenmodes_imag
