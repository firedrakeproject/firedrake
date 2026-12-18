from __future__ import annotations

from typing import TYPE_CHECKING
from dataclasses import dataclass

import numpy as np
import petsctools
import ufl
from finat.ufl import BrokenElement, FiniteElement
from petsctools.options import DefaultOptionSet, get_default_options
from ufl import avg, dS, ds, dx, inner, replace

from firedrake.assemble import assemble
from firedrake.cofunction import Cofunction
from firedrake.cython import dmcommon
from firedrake.cython import mgimpl as impl
from firedrake.eigensolver import LinearEigenproblem, LinearEigensolver, _get_eigenfunction
from firedrake.utils import IntType
from firedrake.function import Function
from firedrake.functionspace import FunctionSpace, TensorFunctionSpace
from firedrake.logging import RED, warning
from firedrake.mesh import Mesh, DISTRIBUTION_PARAMETERS_NOOP
from firedrake.netgen import _snap_to_netgen, _curve_netgen_mesh
from firedrake.petsc import PETSc
from firedrake.solving_utils import _SNESContext
from firedrake.ufl_expr import TestFunction, TrialFunction, action, adjoint, derivative
from firedrake.variational_solver import (LinearVariationalProblem,
                                          LinearVariationalSolver,
                                          NonlinearVariationalSolver)

if TYPE_CHECKING:
    from pyop3.types import *


# PETSc's DMAdaptFlag value requesting refinement, for the adapt label.
DM_ADAPT_REFINE = 1

ADAPT_LABEL = "_adaptive_dmplex_adapt"


def _adapt_marked_cells(mesh, cell_marker):
    """Refine the cells of ``mesh`` marked by ``cell_marker`` and return the refined DMPlex."""
    dm = mesh.topology_dm
    ncoarse = mesh.cells.owned.local_size

    # Save the transform, so that the refined DMPlex can tell which of its
    # points came from which point of ``dm``.
    dm.setSaveTransform()

    with PETSc.Log.Event("AdaptiveRefine: mark cells"):
        dm.createLabel(ADAPT_LABEL)
        adapt_label = dm.getLabel(ADAPT_LABEL)
        adapt_indicator = np.zeros(cell_marker.dat.data_ro_with_halos.shape, dtype=IntType)
        adapt_indicator[:ncoarse] = cell_marker.dat.data_ro.real > 0
        dmcommon.mark_points_with_function_array(
            dm, cell_marker.function_space().dm.getLocalSection(), 0,
            adapt_indicator, adapt_label, DM_ADAPT_REFINE,
        )

    parameters = {"dm_plex_transform_type": "refine_sbr"}
    try:
        # options_prefix="" is essential
        with petsctools.inserted_options(parameters=parameters, options_prefix=""):
            with PETSc.Log.Event("AdaptiveRefine: adaptLabel"):
                new_dm = dm.adaptLabel(ADAPT_LABEL)
    finally:
        # Ensure the temporary label is removed even if adaptation fails
        dm.removeLabel(ADAPT_LABEL)

    # The transform propagates every label, including the temporary adapt
    # label and the coarse mesh's stale ghost point
    # classification. Mesh() skips recomputing that classification if it's
    # already present, so it must be dropped here to force a fresh one for
    # the new mesh's own point count and distribution.
    for label in ("firedrake_is_ghost", ADAPT_LABEL):
        if new_dm.hasLabel(label):
            new_dm.removeLabel(label)

    return new_dm


def _copy_adaptive_refinement_metadata(source_mesh, target_mesh):
    """Copy mesh-construction metadata from a mesh onto its adaptively-derived successor."""
    target_mesh._distribution_parameters = dict(source_mesh._distribution_parameters)
    target_mesh._did_reordering = source_mesh._did_reordering
    target_mesh._tolerance = source_mesh.tolerance


def refine_marked_elements(mesh, cell_marker):
    """Adaptively refine a mesh using a DG0 marking function.

    Positive integer marker values request repeated refinement of the
    corresponding cells. The vertices of a Netgen mesh are snapped onto its
    geometry after each round, and the coordinates are curved to their
    original degree at the end.

    Parameters
    ----------
    mesh : firedrake.mesh.geometry.MeshGeometry
        The mesh to refine.
    cell_marker : firedrake.function.Function
        A DG0 :class:`~firedrake.function.Function` on ``mesh``: cells with a
        positive value ``n`` are refined ``n`` times.

    Returns
    -------
    firedrake.mesh.geometry.MeshGeometry
        The adaptively refined mesh, with ``_adaptive_parent`` set to
        ``mesh`` and ``_adaptive_fine_to_coarse_points`` set to the DMPlex
        point of ``mesh`` that each of its DMPlex points was refined from.
    """
    with cell_marker.dat.vec_ro as v:
        _, num_refinements = v.max()
    # Always run at least one adaptation pass, even when no cell is marked,
    # so that a fresh mesh (with its own cell maps) is produced uniformly.
    num_refinements = max(int(np.rint(num_refinements)), 1)

    current_mesh = mesh
    current_mark = cell_marker
    fine_to_coarse_points = np.arange(*mesh.topology_dm.getChart(), dtype=IntType)
    is_netgen = hasattr(mesh, "netgen_mesh")
    for ref in range(num_refinements):
        new_dm = _adapt_marked_cells(current_mesh, current_mark)
        if is_netgen:
            ngmesh = _snap_to_netgen(new_dm, mesh.netgen_mesh)
        fine_to_coarse_points = impl.compose_points(
            fine_to_coarse_points, impl.transform_source_points(new_dm))
        with PETSc.Log.Event("AdaptiveRefine: Mesh()"):
            current_mesh = Mesh(
                new_dm,
                dim=mesh.geometric_dimension,
                reorder=False,
                distribution_parameters=DISTRIBUTION_PARAMETERS_NOOP,
                comm=mesh.comm,
                tolerance=mesh.tolerance,
            )
        if is_netgen:
            current_mesh.netgen_mesh = ngmesh
            current_mesh.netgen_flags = mesh.netgen_flags
        if ref < num_refinements - 1:
            with PETSc.Log.Event("AdaptiveRefine: re-mark"):
                # A cell asking for n refinements stays marked until n rounds
                # have happened, so its descendants inherit n minus the number
                # of rounds so far.
                _, fine_to_coarse = impl.coarse_to_fine_cells(mesh, current_mesh, fine_to_coarse_points)
                ancestor = fine_to_coarse[:, 0]
                refined = ancestor >= 0
                current_mark = Function(FunctionSpace(current_mesh, "DG", 0))
                current_mark.dat.data_wo[refined] = \
                    cell_marker.dat.data_ro[ancestor[refined]] - (ref + 1)

    final_mesh = current_mesh
    if is_netgen:
        coordinates = mesh.coordinates.function_space()
        with PETSc.Log.Event("AdaptiveRefine: recurve netgen coords"):
            final_mesh = _curve_netgen_mesh(final_mesh, coordinates.ufl_element().degree(),
                                            cg_field=not coordinates.finat_element.is_dg())

    final_mesh._adaptive_parent = mesh
    final_mesh._adaptive_fine_to_coarse_points = fine_to_coarse_points
    _copy_adaptive_refinement_metadata(mesh, final_mesh)
    return final_mesh


def _replace_arguments(form, *arguments):
    return replace(form, dict(zip(form.arguments(), arguments)))


def _both(expr):
    return expr("+") + expr("-")


def _residual_indicators(F, weight, residual_degree, options_prefix):
    """Compute the cellwise contributions of a weighted residual.

    The residual ``F`` is written as a sum of cell and facet integrals

    .. math::

        F(v) = \\sum_K (R_K, v)_K + (R_{\\partial K}, v)_{\\partial K},

    where ``R_K`` is a polynomial on the cell ``K`` and ``R_dK`` is a
    polynomial on each facet of ``K``. This representation is computed
    from the form ``F``, so the strong form of the equation is not needed.
    Two sets of local problems give the residuals. Test functions that are
    a cell bubble times a polynomial vanish on all facets, so testing ``F``
    against them gives ``R_K``. Test functions that are a facet bubble
    times a polynomial then give ``R_dK`` from the remainder
    ``F(v) - (R_K, v)_K``. The contribution of a cell ``K`` with weight ``w`` is

    .. math::

        \\eta_K = (R_K, w)_K + (R_{\\partial K}, w)_{\\partial K},

    where the contribution of an interior facet is the average of the
    contributions from its two sides.

    Parameters
    ----------
    F : ufl.Form
        A residual 1-form, such as the residual form of the primal problem.
    weight : ufl.core.expr.Expr
        The weight ``w``, such as the dual error representative ``z - z_h``.
    residual_degree : int
        The number of degrees that the localization spaces add to the primal
        space.
    options_prefix : str
        The options prefix of the solver that calls the marker.

    Returns
    -------
    firedrake.function.Function
        A DG0 :class:`~firedrake.function.Function` with the signed cellwise contributions.

    References
    ----------
    Rognes, M. E. and Logg, A., 2013: "Automated goal-oriented error control
    I: Stationary variational problems". https://doi.org/10.1137/10081962X
    """
    v, = F.arguments()
    V = v.function_space()
    mesh = V.mesh().unique()
    dim = mesh.topological_dimension
    degree = V.ufl_element().degree() + residual_degree
    variant = "integral"

    cell_prefix = options_prefix + "goal_cell_"
    facet_prefix = options_prefix + "goal_facet_"

    # Testing F against cell bubbles isolates the cell residual.
    bubble_space = FunctionSpace(mesh, "B", dim + 1, variant=variant)
    bubble = Function(bubble_space).assign(1)
    if V.value_shape == ():
        cell_space = FunctionSpace(mesh, "DG", degree, variant=variant)
    else:
        cell_space = TensorFunctionSpace(mesh, "DG", degree,
                                         shape=V.value_shape, variant=variant)
    cell_trial = TrialFunction(cell_space)
    cell_test = TestFunction(cell_space)
    cell_residual = Function(cell_space)
    cell_lhs = inner(cell_trial, bubble * cell_test) * dx
    cell_rhs = _replace_arguments(F, bubble * cell_test)
    cell_problem = LinearVariationalProblem(cell_lhs, cell_rhs, cell_residual)
    cell_solver = LinearVariationalSolver(cell_problem, options_prefix=cell_prefix)
    cell_solver.solve()

    # Testing the remainder against facet bubbles isolates the facet residual.
    cone_space = FunctionSpace(mesh, "FB", dim, variant=variant)
    cone = Function(cone_space).assign(1)
    cell = mesh.ufl_cell()
    element = BrokenElement(FiniteElement("FB", cell=cell,
                                          degree=degree + dim, variant=variant))
    if V.value_shape == ():
        facet_space = FunctionSpace(mesh, element)
    else:
        facet_space = TensorFunctionSpace(mesh, element, shape=V.value_shape)
    facet_trial = TrialFunction(facet_space)
    facet_test = TestFunction(facet_space)
    facet_residual_hat = Function(facet_space)
    facet_rhs = _replace_arguments(F, facet_test) - inner(cell_residual, facet_test) * dx
    facet_lhs = (_both(inner(facet_trial / cone, facet_test)) * dS
                 + inner(facet_trial / cone, facet_test) * ds)
    facet_problem = LinearVariationalProblem(facet_lhs, facet_rhs, facet_residual_hat)
    facet_solver = LinearVariationalSolver(facet_problem, options_prefix=facet_prefix)
    facet_solver.solve()
    facet_residual = facet_residual_hat / cone

    indicator_space = FunctionSpace(mesh, "DG", 0)
    indicator_test = TestFunction(indicator_space)
    return assemble(
        inner(inner(cell_residual, weight), indicator_test) * dx
        + inner(avg(inner(facet_residual, weight)), _both(indicator_test)) * dS
        + inner(inner(facet_residual, weight), indicator_test) * ds
    )


def _compute_markers(ctx: _SNESContext) -> Function | Cofunction | None:
    """Mark the cells to refine on the mesh of the current solution.

    Call the marking callback of ``ctx`` with the converged eigenpairs of its
    EPS, or with its current solution. Mark all cells if there is no marking
    callback.

    Parameters
    ----------
    ctx
        The `_SNESContext` on the current mesh.

    Returns
    -------
    firedrake.function.Function | firedrake.cofunction.Cofunction | None
        The DG0 markers of the cells to refine, or `None` to stop the refinement.
    """
    if ctx.eps is not None:
        solution = [(ctx.eps.getEigenvalue(i), _get_eigenfunction(ctx.eps, ctx._problem, i))
                    for i in range(ctx.eps.getConverged())]
    else:
        # During a solve, the SNES holds the final iterate. The residual may have
        # been evaluated at an earlier iterate, so mark the cells of the SNES solution.
        snes_solution = ctx.snes.getSolution()
        if snes_solution:
            with ctx._x.dat.vec_wo as x:
                snes_solution.copy(x)
        solution = ctx._x
    if ctx._marking_callback is None:
        mesh = ctx._x.function_space().mesh().unique()
        M = FunctionSpace(mesh, "DG", 0)
        return Function(M).assign(1)
    return ctx._marking_callback(ctx, solution)


def _dorfler_mark(indicators: Function, fraction: float) -> Function:
    """Mark cells whose error indicators are at least a fraction of the maximum in magnitude.

    Parameters
    ----------
    indicators : firedrake.function.Function
        A DG0 :class:`~firedrake.function.Function` with the cellwise error indicators.
    fraction : float
        The fraction of the maximum indicator magnitude across the mesh, in ``[0, 1]``.
        All cells are marked if the fraction is 0.

    Returns
    -------
    firedrake.function.Function
        A DG0 :class:`~firedrake.function.Function` with value 1 on marked cells and 0 elsewhere.
    """
    if not 0 <= fraction <= 1:
        raise ValueError("marking_fraction must lie in [0, 1]")
    with indicators.dat.vec_ro as vec:
        eta_max = vec.norm(PETSc.NormType.NORM_INFINITY)
    markers = Function(indicators.function_space())
    markers.dat.data_wo[:] = abs(indicators.dat.data_ro) >= fraction * eta_max
    return markers


@dataclass(frozen=True)
class GoalEstimate:
    """Goal value and error estimates at a given refinement level.

    Let ``u`` and ``u_h`` denote the exact and discrete primal solutions.
    Let ``z`` and ``z_h`` denote the dual solutions in the enriched and
    primal spaces, respectively. The goal functional is ``J``, and
    ``rho(u_h; v) = -conj(F(u_h; v))``, where ``F`` is the residual form
    evaluated at ``u_h`` with test function ``v``. The adjoint residual is
    ``rho*(u_h, z_h; v) = J'(u_h)[v] - conj(F'(u_h)[v, z_h])``.
    `EigenvalueAdaptiveMarker` uses the eigenvalue ``lambda_h`` as the goal.
    """

    #: The number of degrees of freedom in the primal space.
    num_dofs: int
    #: The goal value ``J(u_h)``.
    goal: NumberT
    #: The discretisation error estimate selected by ``goal_estimate_type``.
    discretisation_error: NumberT
    #: The solver error estimate ``rho(u_h; z_h)``, or zero for the
    #: ``objective`` estimate, which includes the solver error.
    solver_error: NumberT
    #: The true error ``J(u) - J(u_h)``, or `None` if the exact solution is unknown.
    true_error: NumberT | None = None

    @property
    def error_estimate(self) -> NumberT:
        """Return the estimate of ``J(u) - J(u_h)``."""
        return self.discretisation_error + self.solver_error

    @property
    def effectivity_index(self) -> NumberT | None:
        """Return the ratio of the estimate to the true error.

        Return `None` if the true error is zero or unknown.
        """
        if not self.true_error:
            return None
        return self.error_estimate / self.true_error


class GoalOrientedMarker:
    """A cell marker for goal-oriented adaptive refinement.

    The marker estimates the error ``J(u) - J(u_h)`` in a scalar goal
    functional ``J`` with the dual-weighted residual method. The estimate
    is computed from the residual form, so it does not need a derivation
    for each problem. The ``goal_estimate_type`` option selects the
    estimate:

    ``primal``
        ``rho(u_h; z - z_h)`` (Rognes and Logg, 2013). The remainder is
        quadratic in the errors.
    ``primal_adjoint`` (default)
        ``(rho(u_h; z - z_h) + rho*(u_h, z_h; u - u_h)) / 2`` (Becker and
        Rannacher, 2001). The remainder is cubic in the errors.
    ``objective``
        ``F(u_h; u - u_h) / 2``. This is the ``primal_adjoint`` estimate
        for a goal ``J`` with ``J' = F``, such as the energy of a
        minimisation problem, because the dual solutions ``z=z_h=0``. The
        marker does not solve the dual problems and does not check that
        ``J' = F``.

    The ``primal`` and ``primal_adjoint`` estimates add the solver error
    estimate ``rho(u_h; z_h)`` (Rannacher and Vihharev, 2013). The
    ``objective`` estimate includes the solver error, because it is
    evaluated at the inexact ``u_h``.

    Pass the marker as the ``marking_callback`` of a
    `NonlinearVariationalSolver` and set ``snes_grid_sequence``. On each
    mesh of the sequence, the marker adds a `GoalEstimate` to
    ``estimates`` and returns the cells to refine. When the estimate meets
    the tolerances, the marker returns `None`, and the adaptation stops.

    Parameters
    ----------
    goal_functional : ufl.Form
        A scalar UFL 0-form that depends on the solution of the problem.
    exact_solution : ufl.core.expr.Expr | None
        An optional UFL expression for the exact solution, which gives the
        true error and the effectivity index of each estimate.

    Notes
    -----
    The marker reads these options from the options prefix of the solver
    that calls it:

    ``goal_estimate_type`` (default ``primal_adjoint``)
        The estimate of the error in the goal: ``primal``,
        ``primal_adjoint`` or ``objective``.
    ``goal_atol`` (default 1e-50) and ``goal_rtol`` (default 0)
        Adaptation stops once
        ``|error_estimate| < max(goal_atol, goal_rtol * |J(u_h)|)``. With the
        default tolerances, adaptation runs for the whole
        ``snes_grid_sequence``.
    ``goal_marking_fraction`` (default 0.5)
        The marker refines each cell whose error indicator is at least this
        fraction of the largest error indicator. Smaller values refine more
        cells at each step.
    ``goal_enrichment_degree`` (default 1) and ``goal_residual_degree`` (default 1)
        The increases in polynomial degree that the error estimate uses.
        Larger values give a more accurate estimate at a higher cost.
    ``goal_monitor`` (default off)
        Print each estimate.

    The marker solves the problem again in a space of higher degree,
    with the options of the solver and the ``goal_enriched_`` options, which
    take precedence. The ``goal_cell_`` and ``goal_facet_`` options configure
    the local solves that distribute the estimate over the cells. The error
    estimate uses the Hermitian transpose of the Jacobian. The dual solve
    uses a transpose solve, so the preconditioners of the solver and of the
    ``goal_enriched_`` solver must implement ``applyTranspose``.

    Examples
    --------
    Refine at most three times, or until the estimate is below 0.1% of the
    goal::

        marker = GoalOrientedMarker(u * dx)
        solver = NonlinearVariationalSolver(
            problem,
            marking_callback=marker,
            solver_parameters={"snes_grid_sequence": 3,
                               "goal_rtol": 1e-3},
        )
        u_adapted = solver.solve()
        for estimate in marker.estimates:
            print(estimate.num_dofs, estimate.error_estimate)

    References
    ----------
    Rognes, M. E. and Logg, A., 2013: "Automated goal-oriented error control
    I: Stationary variational problems". https://doi.org/10.1137/10081962X

    Becker, R. and Rannacher, R., 2001: "An optimal control approach to a
    posteriori error estimation in finite element methods".
    https://doi.org/10.1017/S0962492901000010

    Rannacher, R. and Vihharev, J., 2013: "Adaptive finite element analysis of
    nonlinear problems: balancing of discretization and iteration errors".
    https://doi.org/10.1515/jnum-2013-0002
    """

    def __init__(self, goal_functional: ufl.Form,
                 exact_solution: ufl.classes.Expr | None = None):
        if not isinstance(goal_functional, ufl.Form) or goal_functional.arguments():
            raise ValueError("goal_functional must be a 0-form")
        #: The goal functional. The marker transfers it to each new
        #: mesh that it evaluates.
        self.goal_functional = goal_functional
        #: The exact solution on the same mesh as the goal functional,
        #: or `None` if the exact solution is unknown.
        self.exact_solution = exact_solution
        #: A list of :class:`GoalEstimate` objects, ordered by refinement level.
        self.estimates: list[GoalEstimate] = []

    def _estimate_error(self, current_solution: Function,
                        discretisation_error: NumberT, solver_error: NumberT,
                        options_prefix: str) -> GoalEstimate:
        """Record the estimate of ``J(u) - J(u_h)`` and print it if ``goal_monitor`` is set.

        Parameters
        ----------
        current_solution : firedrake.function.Function
            The primal solution ``u_h``.
        discretisation_error : numbers.Number
            The discretisation error estimate.
        solver_error : numbers.Number
            The solver error estimate.
        options_prefix : str
            The PETSc options prefix of the active solver.

        Returns
        -------
        firedrake.adapt.GoalEstimate
            The error estimate on the current mesh.
        """
        goal = assemble(self.goal_functional)
        true_error = None
        if self.exact_solution is not None:
            exact_goal = assemble(replace(self.goal_functional,
                                          {current_solution: self.exact_solution}))
            true_error = exact_goal - goal
        num_dofs = current_solution.function_space().dim()
        estimate = GoalEstimate(
            num_dofs=num_dofs,
            goal=goal,
            discretisation_error=discretisation_error,
            solver_error=solver_error,
            true_error=true_error,
        )

        if abs(estimate.solver_error) > abs(estimate.discretisation_error):
            warning(RED % ("DWR: the solver error exceeds the discretisation error. "
                           "Tighten the solver tolerances."))

        if PETSc.Options(options_prefix).getBool("goal_monitor", False):
            report = [("degrees of freedom", estimate.num_dofs),
                      ("goal J(u_h)", estimate.goal),
                      ("discretisation error", estimate.discretisation_error),
                      ("solver error rho(u_h; z_h)", estimate.solver_error),
                      ("error estimate eta", estimate.error_estimate),
                      ("true error J(u) - J(u_h)", estimate.true_error),
                      ("effectivity index", estimate.effectivity_index)]
            for label, value in report:
                if value is not None:
                    PETSc.Sys.Print(f"    DWR {label:<38s}{value: 15.8e}",
                                    comm=current_solution.comm)
        return estimate

    def __call__(self, ctx: _SNESContext, current_solution: Function) -> Function | None:
        """Estimate the error on the current mesh and mark the cells to refine.

        Parameters
        ----------
        ctx : firedrake.solving_utils._SNESContext
            The `_SNESContext` of the solver on the current mesh.
        current_solution : firedrake.function.Function
            The primal solution ``u_h`` on the current mesh.

        Returns
        -------
        firedrake.function.Function | None
            A DG0 :class:`~firedrake.function.Function` that is 1 on the cells to refine,
            or `None` if the estimate meets the tolerances.
        """
        from firedrake.mg.ufl_utils import refine

        problem = ctx._problem
        V = current_solution.function_space()
        if self.goal_functional.ufl_domain() is not V.mesh():
            # The solver has refined the mesh since the previous call.
            mapping = ctx._coefficient_mapping
            self.goal_functional = refine(self.goal_functional, refine, coefficient_mapping=mapping)
            self.exact_solution = refine(self.exact_solution, refine, coefficient_mapping=mapping)
        # Each refined context has a prefix for its level. The SNES has the
        # same prefix on all levels, so read the options from the SNES.
        prefix = ctx.snes.getOptionsPrefix() or ""
        options = PETSc.Options(prefix)
        enrichment_degree = options.getInt("goal_enrichment_degree", 1)
        residual_degree = options.getInt("goal_residual_degree", 1)
        marking_fraction = options.getReal("goal_marking_fraction", 0.5)
        estimate_type = options.getString("goal_estimate_type", "primal_adjoint")
        if estimate_type not in {"primal", "primal_adjoint", "objective"}:
            raise ValueError(f"goal_estimate_type must be 'primal', 'primal_adjoint' "
                             f"or 'objective', not '{estimate_type}'")
        high_degree = V.ufl_element().degree() + enrichment_degree
        high_space = V.reconstruct(degree=high_degree)

        primal_high = Function(high_space, name="primal_high")
        primal_high.interpolate(current_solution)
        high_problem = problem.rediscretise(u=primal_high)

        nullspace = None if ctx._nullspace is None else ctx._nullspace.rediscretise(high_space)
        transpose_nullspace = None if ctx._nullspace_T is None else ctx._nullspace_T.rediscretise(high_space)
        near_nullspace = None if ctx._near_nullspace is None else ctx._near_nullspace.rediscretise(high_space)

        # The goal_enriched_ solver takes the options of the outer solver as
        # defaults, but drops the snes_grid_ and snes_adapt_ options.
        parameters = get_default_options(DefaultOptionSet(prefix, ("snes_grid_", "snes_adapt_")))

        high_solver = NonlinearVariationalSolver(
            high_problem,
            options_prefix=prefix + "goal_enriched_",
            solver_parameters=parameters,
            nullspace=nullspace,
            transpose_nullspace=transpose_nullspace,
            near_nullspace=near_nullspace,
        )
        high_solver_dm = high_solver.snes.getDM()
        high_solver.solve()
        assert high_solver.snes.getDM() == high_solver_dm

        primal_error = primal_high - current_solution
        primal_weight = 0.5 * primal_error
        adjoint_residual = None
        solver_error = 0
        if estimate_type != "objective":
            dual_low = Function(V, name="dual_low")
            goal_derivative = derivative(self.goal_functional, current_solution)
            rhs = assemble(goal_derivative, bcs=problem.bcs)
            ctx.solve_jacobian(rhs, dual_low, adjoint=True)

            goal_high = replace(self.goal_functional, {current_solution: primal_high})
            dual_high = Function(high_space, name="dual_high")
            rhs_high = assemble(derivative(goal_high, primal_high), bcs=high_problem.bcs)
            high_solver._ctx.solve_jacobian(rhs_high, dual_high, adjoint=True)

            # F = -conj(rho), so the weight -(z - z_h) and a conjugate give
            # rho(u_h; z - z_h).
            primal_weight = dual_low - dual_high
            solver_error = -assemble(_replace_arguments(problem.F, dual_low)).conjugate()
            if estimate_type == "primal_adjoint":
                primal_weight = 0.5 * primal_weight
                v, _ = problem.J.arguments()
                adjoint_residual = (derivative(self.goal_functional, current_solution, v)
                                    - action(adjoint(problem.J), dual_low))

        discretisation_error = assemble(_replace_arguments(problem.F, primal_weight)).conjugate()
        if adjoint_residual is not None:
            discretisation_error += 0.5 * assemble(_replace_arguments(adjoint_residual, primal_error))
        estimate = self._estimate_error(
            current_solution, discretisation_error, solver_error, prefix
        )
        self.estimates.append(estimate)
        atol = options.getReal("goal_atol", 1e-50)
        rtol = options.getReal("goal_rtol", 0.0)
        if abs(estimate.error_estimate) < max(atol, rtol * abs(estimate.goal)):
            # Returning None tells PETSc to stop adapting.
            return None

        indicators = _residual_indicators(problem.F, primal_weight, residual_degree, prefix)
        with indicators.dat.vec_rw as vec:
            vec.conjugate()
        if adjoint_residual is not None:
            indicators += _residual_indicators(adjoint_residual, 0.5 * primal_error,
                                               residual_degree, prefix)
        return _dorfler_mark(indicators, marking_fraction)


class EigenvalueAdaptiveMarker:
    """Mark cells for adaptive refinement of an eigenvalue.

    Estimate the error ``lambda - lambda_h`` in the first converged eigenvalue
    of a real symmetric problem ``A(u, v) = lambda M(u, v)``. The discrete
    eigenfunction satisfies ``M(u_h, u_h) = 1`` under mass normalisation.
    Define the residual of the eigenvalue equation by

    .. math::

        F(u_h, \\lambda_h; v) = A(u_h, v) - \\lambda_h M(u_h, v).

    By symmetry, the exact eigenfunction also solves the dual problem.
    Scale it to give ``w`` such that ``M(u_h, w) = M(u_h, u_h)``. Testing
    the exact equation with ``u_h`` and splitting ``w = (w - u_h) + u_h``
    gives

    .. math::

        \\lambda - \\lambda_h =
        \\frac{F(u_h, \\lambda_h; w - u_h) + F(u_h, \\lambda_h; u_h)}{M(u_h, u_h)}.

    Approximate ``w`` by solving the same eigenproblem in a space of higher
    degree and scaling the result. Distribute the first term over the cells
    to estimate the discretisation error. The second term is the solver
    error, which vanishes when ``lambda_h`` is the Rayleigh quotient of ``u_h``.

    Pass the marker as the ``marking_callback`` of a `~.LinearEigensolver`
    and set ``eps_grid_sequence``. The marker appends a `GoalEstimate` to
    ``estimates`` on each mesh and returns the cells to refine. It returns
    `None` to stop the refinement if the estimate is within the tolerances.

    Parameters
    ----------
    exact_eigenvalue
        The exact eigenvalue, used to compute the true error and the
        effectivity index of each estimate.

    Notes
    -----
    The options are read from the options prefix of the eigensolver:

    ``goal_atol`` (default 1e-50) and ``goal_rtol`` (default 0)
        Stop the refinement when
        ``|error_estimate| < max(goal_atol, goal_rtol * |lambda_h|)``.
        All the cycles of ``eps_grid_sequence`` are run with the default tolerances.
    ``goal_marking_fraction`` (default 0.5)
        Refine the cells whose error indicator is at least this fraction of
        the largest error indicator. All cells are refined if the fraction is 0.
    ``goal_enrichment_degree`` (default 1) and ``goal_residual_degree`` (default 1)
        The increases in polynomial degree of the enriched eigenfunction
        and of the residual indicators.
    ``goal_monitor`` (default off)
        Print each estimate.

    The enriched eigenproblem is solved with the options of the eigensolver,
    overridden by the ``goal_enriched_`` options. The local solves for the
    cell indicators are configured with the ``goal_cell_`` and
    ``goal_facet_`` options.

    Examples
    --------
    Refine at most ten times, or until the estimate is below ``1e-4``::

        marker = EigenvalueAdaptiveMarker()
        solver = LinearEigensolver(
            problem, 1,
            marking_callback=marker,
            solver_parameters={"eps_grid_sequence": 10,
                               "goal_atol": 1e-4},
        )
        solver.solve()
        for estimate in marker.estimates:
            print(estimate.num_dofs, estimate.error_estimate)

    References
    ----------
    Bangerth, W. and Rannacher, R., 2003. Adaptive Finite Element Methods
    for Differential Equations, equations (7.3) and (7.10).
    https://doi.org/10.1007/978-3-0348-7605-6

    Heuveline, V. and Rannacher, R., 2001: "A posteriori error control for
    finite element approximations of elliptic eigenvalue problems".
    https://doi.org/10.1023/A:1014291224961
    """

    def __init__(self, exact_eigenvalue: Number | None = None):
        #: The exact eigenvalue, or `None` if it is unknown.
        self.exact_eigenvalue = exact_eigenvalue
        #: A list of :class:`GoalEstimate` objects, ordered by refinement level.
        self.estimates: list[GoalEstimate] = []

    def __call__(self, ctx: _SNESContext,
                 eigenpairs: list[tuple[Number, tuple[Function, Function]]]) -> Function | None:
        """Estimate the eigenvalue error on the current mesh and mark the cells to refine.

        Parameters
        ----------
        ctx
            The `_SNESContext` of the eigensolver on the current mesh.
        eigenpairs
            The converged eigenpairs ``(lambda_h, (real_part, imaginary_part))``
            on the current mesh.

        Returns
        -------
        The DG0 `~firedrake.function.Function` markers, equal to 1 on the cells
        to refine, or `None` if the estimate is within the tolerances.
        """
        problem = ctx._problem
        eigenvalue, (current_solution, _) = eigenpairs[0]
        # Read the options from the EPS, because the prefix of a refined
        # context depends on its level.
        prefix = ctx.eps.getOptionsPrefix() or ""
        options = PETSc.Options(prefix)
        enrichment_degree = options.getInt("goal_enrichment_degree", 1)
        residual_degree = options.getInt("goal_residual_degree", 1)
        marking_fraction = options.getReal("goal_marking_fraction", 0.5)
        V = current_solution.function_space()
        high_degree = V.ufl_element().degree() + enrichment_degree
        high_space = V.reconstruct(degree=high_degree)
        arguments = {arg: arg.reconstruct(function_space=high_space) for arg in problem.A.arguments()}
        bcs = [bc.reconstruct(V=high_space, indices=bc._indices) for bc in problem.dirichlet_bcs()]
        Jp = None if problem.Jp is None else replace(problem.Jp, arguments)
        high_problem = LinearEigenproblem(
            replace(problem.A, arguments), replace(problem.M, arguments), bcs=bcs,
            bc_shift=problem.bc_shift, restrict=False, Jp=Jp,
            form_compiler_parameters=problem.form_compiler_parameters,
        )

        # Use the options of the outer solver as defaults, except the eps_grid_ options.
        parameters = get_default_options(DefaultOptionSet(prefix, ("eps_grid_",)))
        high_solver = LinearEigensolver(
            high_problem, 1,
            options_prefix=prefix + "goal_enriched_",
            solver_parameters=parameters,
        )
        high_solver.solve()
        primal_high, _ = high_solver.eigenfunction(0)

        # Scale u_+ such that M(u_+, u_h) = M(u_h, u_h).
        mass = assemble(_replace_arguments(problem.M, current_solution, current_solution))
        scale = mass / assemble(_replace_arguments(problem.M, primal_high, current_solution))
        primal_error = Function(high_space).interpolate(scale * primal_high - current_solution)

        # Divide the residual by M(u_h, u_h) to allow for any scale of u_h.
        v, _ = problem.A.arguments()
        F = (1 / mass) * (_replace_arguments(problem.A, v, current_solution)
                          - eigenvalue * _replace_arguments(problem.M, v, current_solution))
        true_error = None
        if self.exact_eigenvalue is not None:
            true_error = self.exact_eigenvalue - eigenvalue
        estimate = GoalEstimate(
            num_dofs=V.dim(),
            goal=eigenvalue,
            discretisation_error=assemble(_replace_arguments(F, primal_error)),
            solver_error=assemble(_replace_arguments(F, current_solution)),
            true_error=true_error,
        )
        self.estimates.append(estimate)

        if options.getBool("goal_monitor", False):
            report = [("degrees of freedom", estimate.num_dofs),
                      ("eigenvalue", estimate.goal),
                      ("discretisation error", estimate.discretisation_error),
                      ("solver error", estimate.solver_error),
                      ("error estimate eta", estimate.error_estimate),
                      ("true error", estimate.true_error),
                      ("effectivity index", estimate.effectivity_index)]
            for label, value in report:
                if value is not None:
                    PETSc.Sys.Print(f"    Eigenvalue {label:<31s}{value: 15.8e}",
                                    comm=current_solution.comm)

        atol = options.getReal("goal_atol", 1e-50)
        rtol = options.getReal("goal_rtol", 0.0)
        if abs(estimate.error_estimate) < max(atol, rtol * abs(estimate.goal)):
            return None

        indicators = _residual_indicators(F, primal_error, residual_degree, prefix)
        return _dorfler_mark(indicators, marking_fraction)
