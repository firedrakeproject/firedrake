import firedrake
from functools import wraps
from pyadjoint.tape import annotate_tape, stop_annotating, get_working_tape
from firedrake.adjoint_utils.blocks import ProjectBlock, SupermeshProjectBlock
from firedrake.adjoint_utils.variational_solver import NonlinearVariationalSolverMixin


def annotate_project(project):
    """A wrapper for the bare project() call to handle switching annotation
    on/off without dispatching into all the types of projectors.
    """

    @wraps(project)
    def wrapper(*args, **kwargs):
        """Annotate the project call, which performs an equation solve, so that the
        adjoint and tangent linear models may be constructed automatically by pyadjoint.

        To disable the annotation of this function, just pass ``annotate=False``. This is useful in
        cases where the solve is known to be irrelevant or diagnostic for the purposes of the adjoint
        computation (such as projecting fields to other function spaces for the purposes of
        visualisation).
        """
        annotate = annotate_tape(kwargs)
        if annotate:
            # annotation enabled: let the Projector or Assigner record
            # its own block through the ProjectorMixin path
            return project(*args, **kwargs)

        with stop_annotating():
            # if global annotation was enabled, but annotation=False
            # was passed to this call: take the same path, but ensuring
            # all nested annotation is disabled
            return project(*args, **kwargs)

    return wrapper


def annotate_super_project(project):
    """A wrapper for SupermeshProjector.project(), only handles
    the code path that leads to the creation of a SupermeshProjectBlock.
    """

    @wraps(project)
    def wrapper(self, **kwargs):
        annotate = annotate_tape(kwargs)
        V = self.target.function_space()
        if annotate:
            bcs = kwargs.get("bcs", [])
            sb_kwargs = {
                "solver_parameters": self.solver_parameters,
            }
            if self._target_is_function:
                # block should be created before project because output
                # might also be an input that needs checkpointing
                block = SupermeshProjectBlock(
                    self.source,
                    V,
                    self.target,
                    bcs,
                    ad_block_tag=self.ad_block_tag,
                    **sb_kwargs,
                )

        with stop_annotating():
            output = project(self, **kwargs)

        if annotate:
            tape = get_working_tape()
            if not self._target_is_function:
                block = SupermeshProjectBlock(
                    self.source,
                    V,
                    output,
                    bcs,
                    ad_block_tag=self.ad_block_tag,
                    **sb_kwargs,
                )

            tape.add_block(block)
            block.add_output(output.create_block_variable())

        return output

    return wrapper


class ProjectorMixin(NonlinearVariationalSolverMixin):
    """A wrapper over the nonlinear variational solver mixin for projectors.

    This establishes the form used for adjoint evaluation of the projector."""

    def __init__(self, ad_block_tag=None):
        V = self.target.function_space()
        mesh = V.mesh()
        ad_target = firedrake.Function(V)

        dx = firedrake.dx(mesh)
        w = firedrake.TestFunction(V)
        Pv = firedrake.TrialFunction(V)
        a = firedrake.inner(Pv, w) * dx
        L = firedrake.inner(self.source, w) * dx
        p = firedrake.LinearVariationalProblem(
            a,
            L,
            ad_target,
            bcs=self.bcs,
            form_compiler_parameters=self.form_compiler_parameters,
        )

        # If we project from an expression containing u (e.g. u + c) onto u, the
        # resulting form looks nonlinear. However, the projection is in effect a
        # solve onto a temporary function (here ad_target), followed by an implicit
        # assignment. Instead of representing this as an explicit solve and assign
        # block, we solve for a temporary function and modify _ad_u on the problem.
        # This is used for creating the output variable (and thus the dependency
        # resolution), in effect merging the implicit assignment into the block
        # output phase.
        p._ad_u = self.target

        solver_params = firedrake.LinearVariationalSolver.DEFAULT_SNES_PARAMETERS | self.solver_parameters

        self._init_as_solver(
            p,
            forward_kwargs={"solver_parameters": solver_params},
            ad_block_tag=ad_block_tag,
        )

    @NonlinearVariationalSolverMixin._ad_annotate_init
    def _init_as_solver(self, problem, **kwargs):
        return

    @staticmethod
    def _ad_block_type():
        return ProjectBlock

    @staticmethod
    def _ad_forward_solver_type(self):
        return firedrake.LinearVariationalSolver

    @staticmethod
    def _ad_annotate_project(project):
        """Annotate the projection performed by a (possibly reused)
        Projector, so that repeatedly calling ``project`` tapes one
        ProjectBlock per call against the current value of the source.

        To disable the annotation, just pass ``annotate=False``.
        """
        return NonlinearVariationalSolverMixin._ad_annotate_solve(project)
