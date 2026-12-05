from __future__ import annotations

from collections.abc import Iterable
import itertools
from typing import Any, TYPE_CHECKING

import pyop3 as op3
from pyop3.pyop2_utils import as_tuple
import ufl
from firedrake.petsc import PETSc
from firedrake.slate import slate
from firedrake.ufl_expr import Coargument

if TYPE_CHECKING:
    from firedrake.bcs import DirichletBC
    from firedrake.matrix_free import ImplicitMatrixContext

__all__ = ("MatrixBase", "Matrix", "ImplicitMatrix", "AssembledMatrix", "DiagonalInverseMatrix")


class DummyOP2Mat:
    """A hashable implementation of M.handle"""
    def __init__(self, handle):
        self.handle = handle


def _get_mat_type(petscmat: PETSc.Mat) -> str:
    """Maps PETSc matrix types to Firedrake notation"""
    from firedrake.interpolation import VomOntoVomMatContext
    from firedrake.matrix_free import ImplicitMatrixContext

    mat_type = petscmat.getType()
    if mat_type == "python":
        ctx = petscmat.getPythonContext()
        if isinstance(ctx, ImplicitMatrixContext):
            return "matfree"
        elif isinstance(ctx, op3.DenseRowPythonMatContext):
            return "denserow"
        elif isinstance(ctx, op3.DenseColumnPythonMatContext):
            return "densecol"
        elif isinstance(ctx, op3.DenseBlockPythonMatContext):
            return "denseblock"
        elif isinstance(ctx, VomOntoVomMatContext):
            return "vomtovom"
        else:
            raise NotImplementedError(
                f"Python matrix context type '{type(ctx).__name__}' not recognised"
            )
    elif mat_type.startswith("seq") or mat_type.startswith("mpi"):
        return mat_type[3:]
    else:
        return mat_type


class MatrixBase(ufl.Matrix):
    """A representation of the linear operator associated with a bilinear form and bcs.
    Explicitly assembled matrices and matrix-free .matrix classes will derive from this.

    Parameters
    ----------
    a
        A UFL BaseForm (with two arguments) that this MatrixBase represents,
        or a tuple of the arguments it represents, or a slate TensorBase.
    bcs
        An optional iterable of boundary conditions to apply to this :class:`MatrixBase`.
        Empty tuple by default.
    fc_params
        A dictionary of form compiler parameters for this matrix.
    """

    def __init__(
        self,
        a: ufl.BaseForm | slate.TensorBase | tuple[ufl.Argument | ufl.Coargument, ufl.Argument | ufl.Coargument],
        bcs: Iterable[DirichletBC] = (),
        fc_params: dict[str, Any] | None = None,
    ):
        """Initialise a :class:`MatrixBase`."""
        if isinstance(a, tuple):
            self.a = None
            test, trial = a
            arguments = a
        elif isinstance(a, ufl.BaseForm | slate.TensorBase):
            self.a = a
            test, trial = a.arguments()
            arguments = None
        else:
            raise TypeError(f"'a' must be a UFL BaseForm, slate TensorBase, or tuple of arguments, not {type(a).__name__}.")
        # Iteration over bcs must be in a parallel consistent order
        # (so we can't use a set, since the iteration order may differ
        # on different processes)

        super().__init__(test.function_space(), trial.function_space())

        # ufl.Matrix._analyze_form_arguments sets the _arguments attribute to
        # non-Firedrake objects, which breaks things. To avoid this we overwrite
        # this property after the fact.
        self._analyze_form_arguments()
        self._arguments = arguments

        self.comm = test.function_space().comm
        self.block_shape = (len(test.function_space()),
                            len(trial.function_space()))

        self.bcs = bcs
        self.form_compiler_parameters = {} if fc_params is None else fc_params

    def arguments(self):
        if self.a:
            return self.a.arguments()
        else:
            return self._arguments

    @property
    def has_bcs(self):
        """Return True if this :class:`MatrixBase` has any boundary
        conditions attached to it."""
        return self._bcs != ()

    @property
    def bcs(self):
        """The set of boundary conditions attached to this
        :class:`.MatrixBase` (may be empty)."""
        return self._bcs

    @bcs.setter
    def bcs(self, bcs):
        """Attach some boundary conditions to this :class:`MatrixBase`.

        :arg bcs: a boundary condition (of type
            :class:`.DirichletBC`), or an iterable of boundary
            conditions.  If bcs is None, erase all boundary conditions
            on the :class:`.MatrixBase`.
        """
        if bcs is not None:
            self._bcs = tuple(itertools.chain(*(as_tuple(bc) for bc in bcs)))
        else:
            self._bcs = ()

    def __repr__(self):
        return f"{type(self).__name__}(a={self.a!r}, bcs={self.bcs!r})"

    def __str__(self):
        return f"assembled {type(self).__name__}(a={self.a}, bcs={self.bcs})"

    def assign(self, val):
        """Set matrix entries."""
        if isinstance(val, MatrixBase):
            val.petscmat.copy(self.petscmat)
        else:
            raise TypeError(f"Cannot assign a {type(val).__name__} to a {type(self).__name__}.")
        return self

    def zero(self):
        """Set all matrix entries to zero."""
        self.petscmat.zeroEntries()
        return self


class Matrix(MatrixBase):
    """A representation of an assembled bilinear form.

    Parameters
    ----------
    a
        The bilinear form this :class:`Matrix` represents.
    mat
        The underlying matrix object. Either a PyOP2 Mat or a PETSc Mat.
    bcs
        An iterable of boundary conditions to apply to this :class:`Matrix`.
        Empty tuple by default.
    fc_params
        A dictionary of form compiler parameters for this matrix, by default None.
    options_prefix
        PETSc options prefix to apply, by default None.
    """

    def __init__(
        self,
        a: ufl.BaseForm,
        mat: op3.Mat | PETSc.Mat,
        bcs: Iterable[DirichletBC] = (),
        fc_params: dict[str, Any] | None = None,
        options_prefix: str | None = None,
    ):
        """Initialise a :class:`Matrix`."""
        super().__init__(a, bcs=bcs, fc_params=fc_params)
        if isinstance(mat, op3.Mat):
            self.M = mat
        elif isinstance(mat, PETSc.Mat):
            self.M = DummyOP2Mat(mat)
        else:
            raise TypeError(f"'mat' must be a PyOP2 Mat or PETSc Mat, not {type(mat).__name__}.")
        self.petscmat = self.M.handle
        if options_prefix is not None:
            self.petscmat.setOptionsPrefix(options_prefix)
        self.mat_type = _get_mat_type(self.petscmat)


class ImplicitMatrix(MatrixBase):
    """A representation of the action of bilinear form operating without
    explicitly assembling the associated matrix. This class wraps the
    relevant information for Python PETSc matrix.

    Parameters
    ----------
    a
        The bilinear form this :class:`ImplicitMatrix` represents.
    ctx
        An :class:`firedrake.matrix_free.operators.ImplicitMatrixContext` that
        defines the operations of the matrix.
    bcs
        An iterable of boundary conditions to apply to this :class:`Matrix`.
        May be `None` if there are no boundary conditions to apply.
        Empty tuple by default.
    fc_params
        A dictionary of form compiler parameters for this matrix, by default None.
    options_prefix
        PETSc options prefix to apply, by default None.
    """

    def __init__(
        self,
        a: ufl.BaseForm,
        ctx: ImplicitMatrixContext,
        bcs: Iterable[DirichletBC] = (),
        fc_params: dict[str, Any] | None = None,
        options_prefix: str | None = None,
    ):
        """Initialise a :class:`ImplicitMatrix`."""
        super().__init__(a, bcs=bcs, fc_params=fc_params)

        self.petscmat = PETSc.Mat().create(comm=self.comm)
        self.petscmat.setType("python")
        self.petscmat.setSizes((ctx.row_sizes, ctx.col_sizes),
                               bsize=ctx.block_size)
        self.petscmat.setPythonContext(ctx)
        if options_prefix is not None:
            self.petscmat.setOptionsPrefix(options_prefix)
        self.petscmat.setUp()
        self.petscmat.assemble()
        self.mat_type = "matfree"

    def assemble(self):
        # Bump petsc matrix state by assembling it.
        # Ensures that if the matrix changed, the preconditioner is
        # updated if necessary.
        self.petscmat.assemble()


class AssembledMatrix(MatrixBase):
    """A representation of a matrix that doesn't require knowing the underlying form.

    Parameters
    ----------
    args
        A tuple of the arguments the matrix represents.
    petscmat
        The PETSc matrix this object wraps.
    bcs
        an iterable of boundary conditions to apply to this :class:`Matrix`.
        May be `None` if there are no boundary conditions to apply.
        Empty tuple by default.
    options_prefix
        PETSc options prefix to apply, by default None.
    """

    def __init__(
        self,
        args: tuple[ufl.Argument | ufl.Coargument, ufl.Argument | ufl.Coargument],
        petscmat: PETSc.Mat,
        bcs: Iterable[DirichletBC] = (),
        options_prefix: str | None = None,
    ):
        """Initialise an :class:`AssembledMatrix`."""
        super().__init__(args, bcs=bcs)

        self.petscmat = petscmat
        if options_prefix is not None:
            self.petscmat.setOptionsPrefix(options_prefix)
        self.mat_type = _get_mat_type(self.petscmat)

        # this mimics op2.Mat.handle
        self.M = DummyOP2Mat(self.petscmat)


class DiagonalInverseMatrix(ufl.BaseForm):
    """A representation of the pseudoinverse of the diagonal associated with a form.

    For a bilinear form, use its matrix diagonal or, with ``lumped=True``,
    its row sums over unconstrained columns. For a linear form, use its
    assembled entries. Take the reciprocal of each nonzero entry and set
    the entries at boundary condition nodes to zero.

    The matrix maps the dual of the test space to the test space, so it has
    two :class:`~firedrake.ufl_expr.Coargument` objects as arguments.
    Assembly with ``mat_type="matfree"`` stores the inverted diagonal in a vector.

    Parameters
    ----------
    a
        A bilinear form with equal test and trial spaces, or a linear form.
    bcs
        An optional iterable of Dirichlet boundary conditions on the test space.
        Empty tuple by default.
    lumped
        Whether to use the row sums of a bilinear form, by default False.
    """

    def __init__(
        self,
        a: ufl.BaseForm,
        bcs: Iterable[DirichletBC] = (),
        lumped: bool = False,
    ):
        """Initialise a :class:`DiagonalInverseMatrix`."""
        super().__init__()
        arguments = a.arguments()
        if len(arguments) not in {1, 2}:
            raise ValueError(f"Expecting a linear or a bilinear form, not a form with {len(arguments)} arguments.")
        if len(arguments) == 2:
            test, trial = arguments
            if test.function_space() != trial.function_space():
                raise ValueError("The test and trial spaces of the bilinear form must be equal.")
        elif lumped:
            raise ValueError("Only a bilinear form can be lumped.")
        self.a = a
        # Iteration over bcs must be in a parallel consistent order
        # (so we can't use a set, since the iteration order may differ
        # on different processes)
        self.bcs = tuple(itertools.chain(*(as_tuple(bc) for bc in bcs)))
        self.lumped = lumped
        self.ufl_operands = (a,)
        self._hash = None

    def _ufl_expr_reconstruct_(self, a: ufl.BaseForm) -> DiagonalInverseMatrix:
        """Return the diagonal inverse of another form with the same boundary conditions."""
        return type(self)(a, bcs=self.bcs, lumped=self.lumped)

    def function_space(self):
        """Return the space of the diagonal."""
        return self.a.arguments()[0].function_space()

    def _analyze_form_arguments(self):
        """Define the arguments as two coarguments on the dual space."""
        dual = self.function_space().dual()
        self._arguments = (Coargument(dual, 0), Coargument(dual, 1))
        self._coefficients = self.a.coefficients()

    def ufl_domains(self):
        """Return the domains of the form."""
        return self.a.ufl_domains()

    def equals(self, other) -> bool:
        """Return whether ``other`` inverts the diagonal of the same form."""
        if type(other) is not type(self):
            return False
        if self is other:
            return True
        return bool(self.a == other.a) and self.bcs == other.bcs and self.lumped == other.lumped

    def __hash__(self) -> int:
        """Return a hash of the form, the boundary conditions and the lumping."""
        if self._hash is None:
            self._hash = hash((type(self).__name__, self.a, self.bcs, self.lumped))
        return self._hash

    def __repr__(self):
        return f"{type(self).__name__}(a={self.a!r}, bcs={self.bcs!r}, lumped={self.lumped!r})"

    def __str__(self):
        return f"{type(self).__name__}(a={self.a}, bcs={self.bcs}, lumped={self.lumped})"
