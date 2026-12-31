# Copyright (C) 2011 Anders Logg
# Copyright (C) 2012 Graham Markall, Florian Rathgeber
# Copyright (C) 2013 Imperial College London and others.
#
# This file is part of Firedrake, modified from the corresponding file in DOLFIN
#
# Firedrake is free software: you can redistribute it and/or modify
# it under the terms of the GNU Lesser General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# Firedrake is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU Lesser General Public License for more details.
#
# You should have received a copy of the GNU Lesser General Public License
# along with DOLFIN. If not, see <http://www.gnu.org/licenses/>.

import warnings

import ufl

import firedrake.linear_solver as ls
import firedrake.variational_solver as vs
from firedrake.function import Function
from firedrake.adjoint_utils import annotate_solve
from firedrake.petsc import PETSc
from firedrake.utils import ScalarType


@PETSc.Log.EventDecorator()
@annotate_solve
def solve(*args, **kwargs):
    r"""Solve linear system Ax = b or variational problem a == L or F == 0.

    The Firedrake solve() function can be used to solve either linear
    systems or variational problems. The following list explains the
    various ways in which the solve() function can be used.

    Returns
    -------
    firedrake.function.Function | None
        For a variational problem (cases 2 and 3 below), the (possibly
        adapted) solution :class:`firedrake.function.Function`. This may differ from the
        ``u`` that was passed in if the solver performed mesh adaptation
        during the solve. `None` is returned when solving a pre-assembled
        linear system (case 1 below).

    Examples
    --------
    *1. Solving linear systems*

    A linear system Ax = b may be solved by calling

    .. code-block:: python

        solve(A, x, b, bcs=bcs, solver_parameters={...})

    where ``A`` is a :class:`.Matrix` and ``x`` and ``b`` are
    :class:`firedrake.function.Function`\s.
    If present, ``bcs`` should be a list of :class:`.DirichletBC`\s and
    :class:`.EquationBC`\s specifying, respectively, the strong boundary conditions
    to apply and PDEs to solve on the boundaries.
    For the format of ``solver_parameters`` see below.

    Optionally, an argument ``P`` of type :class:`MatrixBase <firedrake.MatrixBase>` can be passed to
    construct any preconditioner from; if none is supplied ``A`` is used to
    construct the preconditioner.

    .. code-block:: python

        solve(A, x, b, P=P, bcs=bcs, solver_parameters={...})

    User data for Python-type preconditioners is passed with the ``appctx``
    keyword argument, as it is for the variational cases below.

    .. code-block:: python3

        solve(A, x, b, appctx={"mu": mu}, solver_parameters={...})

    *2. Solving linear variational problems*

    A linear variational problem a(u, v) = L(v) for all v may be
    solved by calling solve(a == L, u, ...), where a is a bilinear
    form, L is a linear form, u is a :class:`firedrake.function.Function` (the
    solution). Optional arguments may be supplied to specify boundary
    conditions or solver parameters. Some examples are given below:

    .. code-block:: python

        solve(a == L, u)
        solve(a == L, u, bcs=bc)
        solve(a == L, u, bcs=[bc1, bc2])

        solve(a == L, u, bcs=bcs,
              solver_parameters={"ksp_type": "gmres"})

    The linear solver uses PETSc under the hood and accepts all PETSc
    options as solver parameters.  For example, to solve the system
    using direct factorisation use:

    .. code-block:: python

       solve(a == L, u, bcs=bcs,
             solver_parameters={"ksp_type": "preonly", "pc_type": "lu"})

    *3. Solving nonlinear variational problems*

    A nonlinear variational problem F(u; v) = 0 for all v may be
    solved by calling solve(F == 0, u, ...), where the residual F is a
    linear form (linear in the test function v but possibly nonlinear
    in the unknown u) and u is a :class:`firedrake.function.Function` (the
    solution). Optional arguments may be supplied to specify boundary
    conditions, the Jacobian form or solver parameters. If the
    Jacobian is not supplied, it will be computed by automatic
    differentiation of the residual form. Some examples are given
    below:

    The nonlinear solver uses a PETSc SNES object under the hood. To
    pass options to it, use the same options names as you would for
    pure PETSc code.  See :class:`.NonlinearVariationalSolver` for more
    details.

    .. code-block:: python

        solve(F == 0, u)
        solve(F == 0, u, bcs=bc)
        solve(F == 0, u, bcs=[bc1, bc2])

        solve(F == 0, u, bcs, J=J,
              # Use Newton-Krylov iterations to solve the nonlinear
              # system, using direct factorisation to solve the linear system.
              solver_parameters={"snes_type": "newtonls",
                                 "ksp_type" : "preonly",
                                 "pc_type" : "lu"})

    In all three cases, if the operator is singular you can pass a
    :class:`.VectorSpaceBasis` (or :class:`.MixedVectorSpaceBasis`)
    spanning the null space of the operator to the solve call using
    the ``nullspace`` keyword argument.

    If you need to project the transpose nullspace out of the right
    hand side, you can do so by using the ``transpose_nullspace``
    keyword argument.

    If the solve is annotated for the adjoint, the adjoint solve uses
    ``transpose_nullspace`` as its nullspace and ``nullspace`` as its
    transpose nullspace. If ``transpose_nullspace`` is not given, an
    annotated solve takes it to be equal to ``nullspace`` for the adjoint
    solve, which is correct for a symmetric operator. For a nonsymmetric
    singular operator, pass ``transpose_nullspace``, or the adjoint
    nullspace is wrong.

    In the same fashion you can add the near nullspace using the
    ``near_nullspace`` keyword argument.

    Set ``restrict=True`` to exclude Dirichlet boundary nodes from the
    system with a :class:`.RestrictedFunctionSpace`.

    With ``restrict=False``, the solver linearises around the initial guess
    before imposing Dirichlet boundary conditions, including those nested
    inside an :class:`.EquationBC`. The deprecated option ``pre_apply_bcs=True``
    applies these conditions to the initial guess before linearisation.
    """

    assert len(args) > 0
    # Call variational problem solver if we get an equation
    if isinstance(args[0], ufl.classes.Equation):
        return _solve_varproblem(*args, **kwargs)
    else:
        # Solve pre-assembled system
        return _la_solve(*args, **kwargs)


def _solve_varproblem(*args, **kwargs):
    "Solve variational problem a == L or F == 0"

    # Extract arguments
    eq, u, bcs, J, Jp, objective, form_compiler_parameters, \
        solver_parameters, nullspace, nullspace_T, \
        near_nullspace, \
        options_prefix, restrict, pre_apply_bcs, marking_callback = _extract_args(*args, **kwargs)

    # Check whether solution is valid
    if not isinstance(u, Function):
        raise TypeError(f"Provided solution is a '{type(u).__name__}', not a Function")

    if form_compiler_parameters is None:
        form_compiler_parameters = {}
    form_compiler_parameters['scalar_type'] = ScalarType

    appctx = kwargs.get("appctx", {})
    if not isinstance(eq.lhs, ufl.BaseForm):
        raise TypeError(f"Equation LHS must be a ufl.BaseForm, not a {type(eq.lhs).__name__}")

    if len(eq.lhs.arguments()) == 2:
        if objective is not None:
            raise ValueError("The objective functional only makes sense for nonlinear problems.")
        # Create linear variational problem
        problem = vs.LinearVariationalProblem(eq.lhs, eq.rhs, u, bcs, Jp,
                                              form_compiler_parameters=form_compiler_parameters,
                                              restrict=restrict)
        create_solver = vs.LinearVariationalSolver
    else:
        # Create nonlinear variational problem
        if eq.rhs != 0:
            raise ValueError(f"RHS of nonlinear Equation must be `0`, not {eq.rhs}")
        problem = vs.NonlinearVariationalProblem(eq.lhs, u, bcs, J, Jp,
                                                 objective=objective,
                                                 form_compiler_parameters=form_compiler_parameters,
                                                 restrict=restrict)
        create_solver = vs.NonlinearVariationalSolver

    # Create solver and call solve
    solver = create_solver(problem, solver_parameters=solver_parameters,
                           nullspace=nullspace,
                           transpose_nullspace=nullspace_T,
                           near_nullspace=near_nullspace,
                           options_prefix=options_prefix,
                           appctx=appctx,
                           pre_apply_bcs=pre_apply_bcs,
                           marking_callback=marking_callback)
    return solver.solve()


def _la_solve(A, x, b, **kwargs):
    r"""Solve a linear algebra problem.

    Parameters
    ----------
    A : firedrake.matrix.Matrix
        The assembled bilinear form.
    x : firedrake.function.Function
        The Function to write the solution into.
    b : firedrake.cofunction.Cofunction
        The Cofunction defining the right hand side values.
    P : firedrake.matrix.MatrixBase
        An optional operator to construct any preconditioner from; if none is
        supplied ``A`` is used to construct the preconditioner.
    solver_parameters : dict
        Optional solver parameters to pass to PETSc.
    nullspace : firedrake.nullspace.VectorSpaceBasis or firedrake.nullspace.MixedVectorSpaceBasis
        An optional basis spanning the null space of the operator.
    transpose_nullspace : firedrake.nullspace.VectorSpaceBasis or firedrake.nullspace.MixedVectorSpaceBasis
        As for the nullspace, but used to make the right hand side consistent.
        If it is not given, an annotated solve takes it to be equal to the
        nullspace for the adjoint solve. For a nonsymmetric singular operator,
        pass it, or the adjoint nullspace is wrong.
    near_nullspace : firedrake.nullspace.VectorSpaceBasis or firedrake.nullspace.MixedVectorSpaceBasis
        As for the nullspace, but used to add the near nullspace.
    options_prefix : str
        An optional prefix used to distinguish PETSc options. If not provided a
        unique prefix will be created. Use this option if you want to pass
        options to the solver from the command line in addition to through the
        ``solver_parameters`` dict.
    appctx : dict
        An optional dictionary of user data made available to Python-type
        preconditioners and to matrix-free operators.
    pre_apply_bcs : bool
        Whether to apply Dirichlet boundary conditions to the initial guess
        before the solve. The default is ``False``. Setting ``True`` is deprecated.

    .. note::

        This function no longer accepts :class:`.DirichletBC`\s or
        :class:`.EquationBC`\s as arguments.
        Any boundary conditions must be applied when assembling the
        bilinear form as:

        .. code-block:: python

           A = assemble(a, bcs=[bc1])
           solve(A, x, b)

    Examples
    --------
    Example usage:

    .. code-block:: python

        _la_solve(A, x, b, solver_parameters=parameters_dict).
    """

    (P, bcs, solver_parameters, nullspace, nullspace_T, near_nullspace,
     options_prefix, appctx, pre_apply_bcs,
     ) = _extract_linear_solver_args(A, x, b, **kwargs)

    if bcs is not None:
        raise RuntimeError("It is no longer possible to apply or change boundary conditions after assembling the matrix `A`; pass any necessary boundary conditions to `assemble` when assembling `A`.")

    solver = ls.LinearSolver(A=A, P=P, solver_parameters=solver_parameters,
                             nullspace=nullspace,
                             transpose_nullspace=nullspace_T,
                             near_nullspace=near_nullspace,
                             options_prefix=options_prefix,
                             appctx=appctx,
                             pre_apply_bcs=pre_apply_bcs)
    solver.solve(x, b)


def _extract_linear_solver_args(*args, **kwargs):
    valid_kwargs = ["P", "bcs", "solver_parameters", "nullspace",
                    "transpose_nullspace", "near_nullspace", "options_prefix",
                    "appctx", "pre_apply_bcs"]
    if len(args) != 3:
        raise RuntimeError("Missing required arguments, expecting solve(A, x, b, **kwargs)")

    for kwarg in kwargs.keys():
        if kwarg not in valid_kwargs:
            valid_kwargs_string = ", ".join(repr(kw) for kw in valid_kwargs)
            raise RuntimeError(f"Illegal keyword argument '{kwarg}'; valid keywords are {valid_kwargs_string}")

    P = kwargs.get("P", None)
    bcs = kwargs.get("bcs", None)
    solver_parameters = kwargs.get("solver_parameters", {}) or {}
    nullspace = kwargs.get("nullspace", None)
    nullspace_T = kwargs.get("transpose_nullspace", None)
    near_nullspace = kwargs.get("near_nullspace", None)
    options_prefix = kwargs.get("options_prefix", None)
    pre_apply_bcs = kwargs.get("pre_apply_bcs", False)

    appctx = kwargs.get("appctx", None)
    if "appctx" in solver_parameters:
        if appctx is not None:
            raise ValueError(
                "appctx was given both as a keyword argument and as an 'appctx' "
                "entry of solver_parameters; pass it as the keyword argument only"
            )
        # For backwards compatibility. The entry is removed from a copy of the
        # dict so that the parameters handed to PETSc hold solver options only,
        # and the caller's own dict is left as it was.
        warnings.warn(
            "Passing the appctx inside solver_parameters is deprecated and will "
            "be removed, please pass it as the 'appctx' keyword argument instead",
            FutureWarning
        )
        solver_parameters = dict(solver_parameters)
        appctx = solver_parameters.pop("appctx")
    if appctx is None:
        appctx = {}

    return (P, bcs, solver_parameters, nullspace, nullspace_T, near_nullspace,
            options_prefix, appctx, pre_apply_bcs)


def _extract_args(*args, **kwargs):
    "Extract arguments for _solve_varproblem."

    # Check for use of valid kwargs
    valid_kwargs = ["bcs", "J", "Jp", "objective",
                    "form_compiler_parameters", "solver_parameters",
                    "nullspace", "transpose_nullspace", "near_nullspace",
                    "options_prefix", "appctx", "restrict", "pre_apply_bcs",
                    "marking_callback"]
    for kwarg in kwargs.keys():
        if kwarg not in valid_kwargs:
            valid_kwargs_string = ", ".join(repr(kw) for kw in valid_kwargs)
            raise RuntimeError(f"Illegal keyword argument '{kwarg}'; valid keywords "
                               f"are {valid_kwargs_string}")

    # Extract equation
    if not len(args) >= 2:
        raise TypeError("Missing arguments, expecting solve(lhs == rhs, u, bcs=bcs), where bcs is optional")
    if len(args) > 3:
        raise TypeError("Too many arguments, expecting solve(lhs == rhs, u, bcs=bcs), where bcs is optional")

    # Most argument checking happens in NonlinearVariationalProblem,
    # since otherwise we have to repeat it here and in the direct
    # constructor.

    # Extract equation
    # If we got here, args[0] must be an Equation (via solve call)
    eq = args[0]

    # Extract solution function
    u = args[1]

    # Extract boundary conditions
    bcs = _extract_bcs(args[2] if len(args) > 2 else kwargs.get("bcs"))

    # Extract Jacobian
    J = kwargs.get("J", None)
    Jp = kwargs.get("Jp", None)

    # Extract functional
    objective = kwargs.get("objective", None)

    nullspace = kwargs.get("nullspace", None)
    nullspace_T = kwargs.get("transpose_nullspace", None)
    near_nullspace = kwargs.get("near_nullspace", None)
    # Extract parameters
    form_compiler_parameters = kwargs.get("form_compiler_parameters", {})
    solver_parameters = kwargs.get("solver_parameters", {})
    options_prefix = kwargs.get("options_prefix", None)
    restrict = kwargs.get("restrict", False)
    pre_apply_bcs = kwargs.get("pre_apply_bcs", False)
    marking_callback = kwargs.get("marking_callback", None)

    return eq, u, bcs, J, Jp, objective, form_compiler_parameters, \
        solver_parameters, nullspace, nullspace_T, near_nullspace, \
        options_prefix, restrict, pre_apply_bcs, marking_callback


def _extract_bcs(bcs):
    """Extract and check argument bcs."""
    from firedrake.bcs import BCBase, EquationBC
    if bcs is None:
        return ()
    if isinstance(bcs, (BCBase, EquationBC)):
        return (bcs, )
    else:
        if not isinstance(bcs, (tuple, list)):
            raise TypeError(f"bcs must be BCBase, EquationBC, tuple, or list, not '{type(bcs).__name__}'.")
    for bc in bcs:
        if not isinstance(bc, (BCBase, EquationBC)):
            raise TypeError(f"Provided boundary condition is a '{type(bc).__name__}', not a BCBase")
    return bcs
