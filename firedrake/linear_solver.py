from pyadjoint.tape import annotate_tape

from firedrake.function import Function
from firedrake.cofunction import Cofunction
from firedrake.petsc import PETSc
from firedrake.variational_solver import LinearVariationalProblem, LinearVariationalSolver

__all__ = ["LinearSolver"]


class LinearSolver(LinearVariationalSolver):

    r"""A linear solver for assembled systems (Ax = b) with constant A.

    Parameters
    ----------
    A : firedrake.matrix.MatrixBase
        A :class:`MatrixBase <firedrake.MatrixBase>` (the operator).
    P : firedrake.matrix.MatrixBase | None
        An optional :class:`MatrixBase <firedrake.MatrixBase>` to construct any
        preconditioner from. If none is supplied, ``A`` is
        used to construct the preconditioner.
    solver_parameters : dict | None
        (Optional) dict of solver parameters.
    nullspace : firedrake.nullspace.VectorSpaceBasis | firedrake.nullspace.MixedVectorSpaceBasis | None
        An optional :class:`~.VectorSpaceBasis` (or
        :class:`~.MixedVectorSpaceBasis`) spanning the null space
        of the operator.
    transpose_nullspace : firedrake.nullspace.VectorSpaceBasis | firedrake.nullspace.MixedVectorSpaceBasis | None
        As for the nullspace, but used to make the right hand side consistent.
    near_nullspace : firedrake.nullspace.VectorSpaceBasis | firedrake.nullspace.MixedVectorSpaceBasis | None
        As for the nullspace, but used to set the near nullspace.
    options_prefix : str | None
        An optional prefix used to distinguish PETSc options.
        If not provided, a unique prefix will be created.
        Use this option if you want to pass options to the solver from the
        command line in addition to through the ``solver_parameters`` dict.
    pre_apply_bcs : bool
        If ``True``, the bcs are applied before the solve.
        Otherwise, the bcs are included as part of the linear system.
    **kwargs
        Additional keyword arguments passed to :class:`~firedrake.variational_solver.LinearVariationalSolver`.

    Notes
    -----
    .. note::

        Any boundary conditions for this solve *must* have been
        applied when assembling the operator.
    """

    @PETSc.Log.EventDecorator()
    def __init__(self, A, *, P=None, **kwargs):
        from firedrake.matrix import MatrixBase
        if not isinstance(A, MatrixBase):
            raise TypeError(f"Provided operator is a '{type(A).__name__}', not a MatrixBase")
        if P is not None and not isinstance(P, MatrixBase):
            raise TypeError(f"Provided preconditioner is a '{type(P).__name__}', not a MatrixBase")

        test, trial = A.arguments()
        self.x = Function(trial.function_space())
        self.b = Cofunction(test.function_space().dual())

        problem = LinearVariationalProblem(A, self.b, self.x, aP=P,
                                           form_compiler_parameters=A.form_compiler_parameters,
                                           constant_jacobian=True)
        super().__init__(problem, **kwargs)

        self.A = A
        self.comm = A.comm
        self.P = P if P is not None else A

        self.ksp = self.snes.ksp

    @PETSc.Log.EventDecorator()
    def solve(self, x, b):
        """Solve the linear system with RHS ``b`` and store the solution in ``x``.

        Parameters
        ----------
        x : firedrake.function.Function
            A Function to place the solution to the linear system in.
        b : firedrake.cofunction.Cofunction
            A Cofunction with the right-hand side of the linear system.
        """
        if not isinstance(x, Function):
            raise TypeError(f"Provided solution is a '{type(x).__name__}', not a Function")
        if not isinstance(b, Cofunction):
            raise TypeError(f"Provided RHS is a '{type(b).__name__}', not a Cofunction")

        # When solving `Ax = b`, with A: V x U -> R, or equivalently A: V -> U*,
        # we need to make sure that x and b belong to V and U*, respectively.
        if x.function_space() != self.x.function_space():
            raise ValueError(f"x must be a Function in {self.x.function_space()}.")
        if b.function_space() != self.b.function_space():
            raise ValueError(f"b must be a Cofunction in {self.b.function_space()}.")

        if annotate_tape():
            raise NotImplementedError("Cannot annotate a solve with an assembled matrix. "
                                      "Use solve(a == L, x, bcs=bcs) instead.")

        self.x.assign(x)
        self.b.assign(b)
        super().solve()
        x.assign(self.x)

    @staticmethod
    def _ad_forward_solver_type(self):
        return LinearVariationalSolver
