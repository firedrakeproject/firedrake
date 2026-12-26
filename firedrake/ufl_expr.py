import ufl
import ufl.argument
from ufl.duals import is_dual
from ufl.core.base_form_operator import BaseFormOperator
from ufl.split_functions import split
from ufl.algorithms import extract_arguments, extract_coefficients
from ufl.algorithms.analysis import has_type
from ufl.domain import as_domain
import firedrake
from firedrake.constant import Constant
from firedrake.petsc import PETSc
from functools import cached_property


__all__ = ['Argument', 'Coargument', 'TestFunction', 'TrialFunction',
           'TestFunctions', 'TrialFunctions',
           'derivative', 'adjoint',
           'action', 'CellSize', 'FacetNormal', 'ds_tb']


ds_tb = ufl.ds_b + ufl.ds_t
"""Measure over the bottom and top exterior facets of an extruded mesh."""


class Argument(ufl.argument.Argument):
    """Representation of the argument to a form.

    Parameters
    ----------
    function_space : firedrake.functionspaceimpl.WithGeometryBase
        The :class:`.FunctionSpace` the argument corresponds to.
    number : int
        The number of the argument being constructed.
    part : int | None
        Optional index (mostly ignored).

    Notes
    -----
    An :class:`Argument` with a number of ``0`` is used as a
    :func:`TestFunction`, with a number of ``1`` it is used as
    a :func:`TrialFunction`.
    """

    def __new__(cls, *args, **kwargs):
        if args[0] and is_dual(args[0]):
            return Coargument(*args, **kwargs)
        return super().__new__(cls, *args, **kwargs)

    def __init__(self, function_space, number, part=None):
        if function_space.ufl_element().family() == "Real" and function_space.shape != ():
            raise NotImplementedError(f"{type(self).__name__} on a vector-valued Real space is not supported.")
        super(Argument, self).__init__(function_space.ufl_function_space(),
                                       number, part=part)
        self._function_space = function_space

    def arguments(self):
        return (self,)

    def coefficients(self):
        return ()

    @cached_property
    def cell_node_map(self):
        return self.function_space().cell_node_map

    @cached_property
    def interior_facet_node_map(self):
        return self.function_space().interior_facet_node_map

    @cached_property
    def exterior_facet_node_map(self):
        return self.function_space().exterior_facet_node_map

    def function_space(self):
        return self._function_space

    def make_dat(self):
        return self.function_space().make_dat()

    def reconstruct(self, function_space=None,
                    number=None, part=None):
        if function_space is None or function_space == self.function_space():
            function_space = self.function_space()
        if number is None or number == self._number:
            number = self._number
        if part is None or part == self._part:
            part = self._part
        if number is self._number and part is self._part \
           and function_space is self.function_space():
            return self
        if not isinstance(number, int):
            raise TypeError(f"Expecting an int, not {number}")
        return Argument(function_space, number, part=part)


class Coargument(ufl.argument.Coargument):
    """Representation of an argument to a form in a dual space.

    Parameters
    ----------
    function_space : firedrake.functionspaceimpl.WithGeometryBase
        The :class:`.FunctionSpace` the argument corresponds to.
    number : int
        The number of the argument being constructed.
    part : int | None
        Optional index (mostly ignored).
    """

    def __init__(self, function_space, number, part=None):
        if function_space.ufl_element().family() == "Real" and function_space.shape != ():
            raise NotImplementedError(f"{type(self).__name__} on a vector-valued Real space is not supported.")
        super(Coargument, self).__init__(function_space.ufl_function_space(),
                                         number, part=part)
        self._function_space = function_space

    @cached_property
    def cell_node_map(self):
        return self.function_space().cell_node_map

    @cached_property
    def interior_facet_node_map(self):
        return self.function_space().interior_facet_node_map

    @cached_property
    def exterior_facet_node_map(self):
        return self.function_space().exterior_facet_node_map

    def function_space(self):
        return self._function_space

    def make_dat(self):
        return self.function_space().make_dat()

    def _analyze_form_arguments(self):
        super()._analyze_form_arguments()
        self._arguments = tuple(
            a if a is self else Argument(a.ufl_function_space(), a.number(), part=a.part())
            for a in self._arguments
        )

    def reconstruct(self, function_space=None,
                    number=None, part=None):
        if function_space is None or function_space == self.function_space():
            function_space = self.function_space()
        if number is None or number == self._number:
            number = self._number
        if part is None or part == self._part:
            part = self._part
        if number is self._number and part is self._part \
           and function_space is self.function_space():
            return self
        if not isinstance(number, int):
            raise TypeError(f"Expecting an int, not {number}")
        return Argument(function_space, number, part=part)

    def equals(self, other):
        if type(other) is not Coargument:
            return False
        if self is other:
            return True
        return (self._function_space == other._function_space
                and self._number == other._number and self._part == other._part)


@PETSc.Log.EventDecorator()
def TestFunction(function_space, part=None):
    """Build a test function on the specified function space.

    Parameters
    ----------
    function_space : firedrake.functionspaceimpl.WithGeometryBase
        The :class:`.FunctionSpace` to build the test function on.
    part : int | None
        Optional index (mostly ignored).
    """
    return Argument(function_space, 0, part=part)


@PETSc.Log.EventDecorator()
def TrialFunction(function_space, part=None):
    """Build a trial function on the specified function space.

    Parameters
    ----------
    function_space : firedrake.functionspaceimpl.WithGeometryBase
        The :class:`.FunctionSpace` to build the trial function on.
    part : int | None
        Optional index (mostly ignored).
    """
    return Argument(function_space, 1, part=None)


def TestFunctions(function_space):
    """Return a tuple of test functions on the specified function space.

    Parameters
    ----------
    function_space : firedrake.functionspaceimpl.WithGeometryBase
        The :class:`.FunctionSpace` to build the test functions on.

    Notes
    -----
    This returns ``len(function_space)`` test functions, which, if the
    function space is a :class:`.MixedFunctionSpace`, are indexed
    appropriately.
    """
    return split(TestFunction(function_space))


def TrialFunctions(function_space):
    """Return a tuple of trial functions on the specified function space.

    Parameters
    ----------
    function_space : firedrake.functionspaceimpl.WithGeometryBase
        The :class:`.FunctionSpace` to build the trial functions on.

    Notes
    -----
    This returns ``len(function_space)`` trial functions, which, if the
    function space is a :class:`.MixedFunctionSpace`, are indexed
    appropriately.
    """
    return split(TrialFunction(function_space))


@PETSc.Log.EventDecorator()
def derivative(form, u, du=None, coefficient_derivatives=None):
    """Compute the derivative of a form.

    Given a form, this computes its linearization with respect to the
    provided :class:`firedrake.function.Function`.  The resulting form has one
    additional :class:`Argument` in the same finite element space as
    the Function.

    Parameters
    ----------
    form : ufl.BaseForm
        A :class:`~ufl.classes.Form` to compute the derivative of.
    u : firedrake.function.Function | firedrake.constant.Constant
        A :class:`firedrake.function.Function` to compute the derivative with respect
        to.
    du : ufl.argument.BaseArgument | None
        An optional :class:`Argument` to use as the replacement in the new form
        (constructed automatically if not provided).
    coefficient_derivatives : dict | None
        An optional :class:`dict` to provide the derivative of a coefficient function.

    Raises
    ------
    ValueError
        If any of the coefficients in ``form`` were obtained from ``u.subfunctions``.
        UFL doesn't notice that these are related to ``u`` and so therefore the
        derivative is wrong (instead one should have written ``split(u)``).

    See Also
    --------
    ufl.derivative
    """
    if has_type(form, firedrake.slate.TensorBase):
        raise NotImplementedError("Cannot take the derivative of a form containing Slate tensors")
    try:
        args = form.arguments()
    except AttributeError:
        args = extract_arguments(form)
    # UFL arguments need unique indices within a form
    n = max(a.number() for a in args) if args else -1
    set_internal_coord_derivatives = False
    all_meshes = extract_domains(form)
    if isinstance(u, ufl.SpatialCoordinate):
        uc = u
        coords_mesh, = extract_unique_domain(u)
        coords = coords_mesh.coordinates
        V = coords.function_space()
        set_internal_coord_derivatives = True
    elif any(u is m.coordinates for m in all_meshes):
        uc = u
        coords = u
        coord_mesh = u.function_space().mesh()
        u = ufl.SpatialCoordinate(coord_mesh)
        V = coords.function_space()
        set_internal_coord_derivatives = True
    elif isinstance(u, BaseFormOperator):
        uc = u
        V = uc.function_space()
    elif isinstance(u, Constant):
        uc = u
        if uc.ufl_shape != ():
            raise ValueError("Real function space of vector elements not supported")
        # Replace instances of the constant with a new argument ``x``
        # and differentiate wrt ``x``.
        mesh = as_domain(form)  # integration domain
        V = firedrake.FunctionSpace(mesh, "Real", 0)
        x = ufl.Coefficient(V)
        # TODO: Update this line when https://github.com/FEniCS/ufl/issues/171 is fixed
        form = ufl.replace(form, {u: x})
        u_orig, u = u, x
    else:
        uc, = extract_coefficients(u)
        if not isinstance(uc, (firedrake.Function, firedrake.Cofunction)):
            raise RuntimeError(f"Can't compute derivative for form w.r.t {u}")
        if len(uc.subfunctions) > 1 and set(extract_coefficients(form)) & set(uc.subfunctions):
            raise ValueError("Taking derivative of form wrt u, but form contains coefficients from u.subfunctions."
                             "\nYou probably meant to write split(u) when defining your form.")
        V = uc.function_space()
    if du is None:
        du = Argument(V, n + 1)
    if set_internal_coord_derivatives:
        internal_coefficient_derivatives = {coords: du}
    else:
        internal_coefficient_derivatives = {}
    if coefficient_derivatives:
        internal_coefficient_derivatives.update(coefficient_derivatives)
    if u.ufl_shape != du.ufl_shape:
        raise ValueError("Shapes of u and du do not match.\n"
                         "If you passed an indexed part of split(u) into "
                         "derivative, you need to provide an appropriate du as well.")
    dform = ufl.derivative(form, u, du, internal_coefficient_derivatives)
    if isinstance(uc, Constant):
        # If we replaced constants with ``x`` to differentiate,
        # replace them back to the original symbolic constant
        dform = ufl.replace(dform, {u: u_orig})
    return dform


@PETSc.Log.EventDecorator()
def action(form, coefficient, derivatives_expanded=None):
    """Compute the action of a form on a coefficient.

    Parameters
    ----------
    form : ufl.BaseForm | firedrake.slate.TensorBase
        A UFL form, or a Slate tensor.
    coefficient : firedrake.function.Function
        The :class:`firedrake.function.Function` to act on.

    Returns
    -------
    ufl.BaseForm | firedrake.slate.TensorBase
        A symbolic expression for the action.
    """
    if isinstance(form, firedrake.slate.TensorBase):
        if form.rank == 0:
            raise ValueError("Can't take action of rank-0 tensor")
        return form * coefficient
    else:
        return ufl.action(form, coefficient, derivatives_expanded=derivatives_expanded)


@PETSc.Log.EventDecorator()
def adjoint(form, reordered_arguments=None, derivatives_expanded=None):
    """Compute the adjoint of a form.

    Parameters
    ----------
    form : ufl.BaseForm | firedrake.slate.TensorBase
        A UFL form, or a Slate tensor.
    reordered_arguments : tuple[ufl.argument.BaseArgument, ufl.argument.BaseArgument] | None
        Arguments to use when creating the adjoint.  Ignored if form is a Slate tensor.

    Notes
    -----
    If the form is a slate tensor, this just returns its transpose.
    Otherwise, given a bilinear form, compute the adjoint form by
    changing the ordering (number) of the test and trial functions.

    By default, new Argument objects will be created with opposite
    ordering. However, if the adjoint form is to be added to other
    forms later, their arguments must match.  In that case, the user
    must provide a tuple reordered_arguments=(u2,v2).
    """
    if isinstance(form, firedrake.slate.TensorBase):
        if reordered_arguments is not None:
            firedrake.warning("Ignoring arguments for adjoint of Slate tensor.")
        if form.rank != 2:
            raise ValueError("Expecting rank-2 tensor")
        return form.T
    else:
        if len(form.arguments()) != 2:
            raise ValueError("Expecting bilinear form")
        # ufl.adjoint creates new Arguments if no reordered_arguments is
        # given.  To avoid that, always pass reordered_arguments with
        # firedrake.Argument objects.
        if reordered_arguments is None:
            v, u = form.arguments()
            reordered_arguments = (u.reconstruct(number=v.number()),
                                   v.reconstruct(number=u.number()))
        return ufl.adjoint(form, reordered_arguments, derivatives_expanded=derivatives_expanded)


@PETSc.Log.EventDecorator()
def CellSize(mesh):
    """Return a symbolic representation of the cell size of a mesh.

    Parameters
    ----------
    mesh : firedrake.mesh.geometry.MeshGeometry
        The mesh for which to calculate the cell size.
    """
    return ufl.CellDiameter(mesh)


@PETSc.Log.EventDecorator()
def FacetNormal(mesh):
    """Return a symbolic representation of the facet normal on a cell in a mesh.

    Parameters
    ----------
    mesh : firedrake.mesh.geometry.MeshGeometry
        The mesh over which the normal should be represented.
    """
    return ufl.FacetNormal(mesh)


def extract_domains(f):
    """Extract the domain from `f`.

    Parameters
    ----------
    f : ufl.form.Form or firedrake.slate.TensorBase or firedrake.function.Function or firedrake.cofunction.Cofunction or firedrake.constant.Constant
        The form, tensor, or function to extract the domain from.

    Returns
    -------
    list of firedrake.mesh.geometry.MeshGeometry
        Extracted domains.
    """
    from firedrake import Cofunction
    from firedrake.mesh import MeshSequenceGeometry

    if isinstance(f, firedrake.slate.TensorBase):
        return f.ufl_domains()
    elif isinstance(f, (Cofunction, Coargument)):
        # ufl.domain.extract_domains does not work.
        mesh = f.function_space().mesh()
        if isinstance(mesh, MeshSequenceGeometry):
            return list(set(mesh._meshes))
        else:
            return [mesh]
    elif isinstance(f, ufl.core.base_form_operator.BaseFormOperator):
        return f.ufl_domains()
    elif isinstance(f, (ufl.form.FormSum, ufl.Action)):
        # ufl.domain.extract_domains does not work.
        if f._domains is None:
            f._analyze_domains()
        return f._domains
    else:
        return ufl.domain.extract_domains(f)


def extract_unique_domain(func):
    """Extract the single unique domain `func` is defined on.

    Parameters
    ----------
    func : firedrake.function.Function, firedrake.cofunction.Cofunction, or firedrake.constant.Constant
        The function to extract the domain from.

    Returns
    -------
    list of firedrake.mesh.geometry.MeshGeometry
        Extracted domains.
    """
    from firedrake import Function, Cofunction

    if isinstance(func, (Function, Cofunction, Argument, Coargument)):
        return func.function_space().mesh().unique()
    else:
        return ufl.domain.extract_unique_domain(func)
