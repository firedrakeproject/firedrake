"""The diagonal inverse of a form, as a symbolic operator in a :class:`ufl.BaseForm`."""

from collections.abc import Iterable
import itertools
from typing import TYPE_CHECKING

import ufl
from pyop3.pyop2_utils import as_tuple

from firedrake.ufl_expr import Coargument

if TYPE_CHECKING:
    from firedrake.bcs import DirichletBC

__all__ = ("DiagonalInverseMatrix",)


class DiagonalInverseMatrix(ufl.BaseForm):
    """A diagonal matrix whose entries are the reciprocals of a diagonal or a lumped diagonal.

    The operand and ``lumped`` select how the diagonal :math:`d` is computed:

    * A bilinear form :math:`a(v, u)` on :math:`V \\times V` with matrix :math:`A`
      gives the point Jacobi diagonal :math:`d_i = A_{ii}`.
    * With ``lumped=True``, a bilinear form gives the row sums
      :math:`d_i = \\sum_j A_{ij}` over the columns :math:`j` that are not
      boundary condition nodes, that is, the lumped matrix.
    * A linear form :math:`\\ell(v)` on :math:`V` gives the diagonal
      :math:`d_i = \\ell(\\phi_i)`, where :math:`\\phi_i` are the basis functions
      of :math:`V`.

    Multigrid coarsens the coefficients of the form as functions. Thus use
    ``lumped=True`` for row sums, not the action of :math:`a` on a function
    whose degrees of freedom are all one: in an :math:`H(\\mathrm{div})` space
    that function does not have degrees of freedom equal to one on a coarser mesh.

    The matrix :math:`D` has the entries :math:`D_{ii} = 1 / d_i` where
    :math:`d_i \\neq 0`, and :math:`D_{ii} = 0` where :math:`d_i = 0`. This is
    the Moore-Penrose pseudoinverse of :math:`\\operatorname{diag}(d)`. Thus the
    inverse of a form that is zero outside one block of a mixed space is also
    zero outside that block. The nodes of the boundary conditions ``bcs``
    also get zero, so that :math:`D` acts on the subspace without them. A
    product :math:`C D B` then does not couple through those nodes, whatever
    boundary conditions are applied to :math:`C` and :math:`B`.

    :math:`D` maps :math:`V^*` to :math:`V`, so both of its arguments are
    :class:`~.Coargument` objects on :math:`V^*`. For example, the
    approximate Schur complement :math:`E - C D B` of the block matrix
    :math:`[[A, B], [C, E]]` is

    .. code-block:: python3

        S = E - action(C, action(DiagonalInverseMatrix(A), B))

    Parameters
    ----------
    form
        A bilinear form whose test and trial spaces are equal, or a linear form.
    bcs
        Boundary conditions on the space of ``form`` whose nodes get zero.
    lumped
        Whether to invert the row sums of a bilinear form instead of its diagonal.
    """

    def __init__(self, form: ufl.BaseForm, bcs: Iterable["DirichletBC"] = (), lumped: bool = False):
        """Initialise a :class:`DiagonalInverseMatrix`."""
        super().__init__()
        arguments = form.arguments()
        if len(arguments) not in {1, 2}:
            raise ValueError(f"Expecting a linear or a bilinear form, not a form with {len(arguments)} arguments.")
        if len(arguments) == 2:
            test, trial = arguments
            if test.function_space() != trial.function_space():
                raise ValueError("The test and trial spaces of the bilinear form must be equal.")
        elif lumped:
            raise ValueError("Only a bilinear form can be lumped.")
        self._form = form
        self.bcs = tuple(itertools.chain(*(as_tuple(bc) for bc in bcs)))
        self.lumped = lumped
        self.ufl_operands = (form,)
        self._hash = None

    def form(self) -> ufl.BaseForm:
        """Return the form whose diagonal this matrix inverts."""
        return self._form

    def _ufl_expr_reconstruct_(self, form):
        """Return the diagonal inverse of another form with the same boundary conditions."""
        return type(self)(form, bcs=self.bcs, lumped=self.lumped)

    def function_space(self):
        """Return the space :math:`V` of the diagonal."""
        return self._form.arguments()[0].function_space()

    def _analyze_form_arguments(self):
        """Define the arguments as two coarguments on the dual space."""
        dual = self.function_space().dual()
        self._arguments = (Coargument(dual, 0), Coargument(dual, 1))
        self._coefficients = self._form.coefficients()

    def ufl_domains(self):
        """Return the domains of the form."""
        return self._form.ufl_domains()

    def equals(self, other):
        """Return whether ``other`` inverts the diagonal of the same form."""
        if type(other) is not type(self):
            return False
        return self is other or (bool(self._form == other._form) and self.bcs == other.bcs and self.lumped == other.lumped)

    def __hash__(self):
        """Return a hash of the form."""
        if self._hash is None:
            self._hash = hash((type(self).__name__, hash(self._form), self.lumped))
        return self._hash

    def __repr__(self):
        return f"{type(self).__name__}({self._form!r}, bcs={self.bcs!r}, lumped={self.lumped!r})"

    def __str__(self):
        return f"{type(self).__name__}({self._form})"
