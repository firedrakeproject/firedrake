import math

import loopy as lp
import numpy as np
import pytest
import ufl
import finat.ufl
from finat.element_factory import create_element
from tsfc import compile_expression_dual_evaluation, compile_form
from tsfc.kernel_args import OutputKernelArg


def test_ufl_only_simple():
    mesh = ufl.Mesh(finat.ufl.VectorElement("P", ufl.triangle, 1))
    V = ufl.FunctionSpace(mesh, finat.ufl.FiniteElement("P", ufl.triangle, 2))
    v = ufl.Coefficient(V)
    expr = ufl.inner(v, v)
    W = V
    kernel = compile_expression_dual_evaluation(expr, W.ufl_element())
    assert kernel.needs_external_coords is False


def test_ufl_only_spatialcoordinate():
    mesh = ufl.Mesh(finat.ufl.VectorElement("P", ufl.triangle, 1))
    V = ufl.FunctionSpace(mesh, finat.ufl.FiniteElement("P", ufl.triangle, 2))
    x, y = ufl.SpatialCoordinate(mesh)
    expr = x*y - y**2 + x
    W = V
    kernel = compile_expression_dual_evaluation(expr, W.ufl_element())
    assert kernel.needs_external_coords is True


def test_ufl_only_from_contravariant_piola():
    mesh = ufl.Mesh(finat.ufl.VectorElement("P", ufl.triangle, 1))
    V = ufl.FunctionSpace(mesh, finat.ufl.FiniteElement("RT", ufl.triangle, 1))
    v = ufl.Coefficient(V)
    expr = ufl.inner(v, v)
    W = ufl.FunctionSpace(mesh, finat.ufl.FiniteElement("P", ufl.triangle, 2))
    kernel = compile_expression_dual_evaluation(expr, W.ufl_element())
    assert kernel.needs_external_coords is True


def test_ufl_only_to_contravariant_piola():
    mesh = ufl.Mesh(finat.ufl.VectorElement("P", ufl.triangle, 1))
    V = ufl.FunctionSpace(mesh, finat.ufl.FiniteElement("P", ufl.triangle, 2))
    v = ufl.Coefficient(V)
    expr = ufl.as_vector([v, v])
    W = ufl.FunctionSpace(mesh, finat.ufl.FiniteElement("RT", ufl.triangle, 1))
    kernel = compile_expression_dual_evaluation(expr, W.ufl_element())
    assert kernel.needs_external_coords is True


def test_ufl_only_shape_mismatch():
    mesh = ufl.Mesh(finat.ufl.VectorElement("P", ufl.triangle, 1))
    V = ufl.FunctionSpace(mesh, finat.ufl.FiniteElement("RT", ufl.triangle, 1))
    v = ufl.Coefficient(V)
    expr = ufl.inner(v, v)
    assert expr.ufl_shape == ()
    W = V
    to_element = create_element(W.ufl_element())
    assert to_element.value_shape == (2,)
    with pytest.raises(ValueError):
        compile_expression_dual_evaluation(expr, W.ufl_element())


def dual_argument_kernel(cell, degree, restriction=None, dual="cofunction"):
    """Compile a degree-lowering interpolation against a dual argument.

    Parameters
    ----------
    cell
        The UFL cell to interpolate on.
    degree
        The polynomial degree to interpolate from.
    restriction
        An optional restriction, such as ``"facet"``, to apply to both elements.
    dual
        ``"cofunction"`` contracts an Argument against a Cofunction, so the
        dual basis is summed in the kernel. ``"argument"`` interpolates a
        Coefficient against a dual Argument, so the dual basis indexes the
        return variable.

    Returns
    -------
    Kernel
        The compiled dual evaluation kernel.
    """
    mesh = ufl.Mesh(finat.ufl.VectorElement("Q", cell, 1))
    source = finat.ufl.FiniteElement("Q", cell, degree)
    target = source.reconstruct(degree=degree - 1)
    if restriction:
        source, target = source[restriction], target[restriction]
    V = ufl.FunctionSpace(mesh, source)
    W = ufl.FunctionSpace(mesh, target)
    if dual == "cofunction":
        expr = ufl.Interpolate(ufl.Argument(V, 0), ufl.Cofunction(W.dual()))
    else:
        expr = ufl.Interpolate(ufl.Coefficient(V), ufl.Argument(W.dual(), 0))
    return compile_expression_dual_evaluation(expr, target)


def test_dual_argument_on_concatenated_dual_basis():
    """The dual basis of a facet-restricted element is a Concatenate.

    A Cofunction dual argument sums over the concatenated index, so the
    contraction has to be split along the Concatenate before it is formed.
    """
    element = finat.ufl.FiniteElement("Q", ufl.quadrilateral, 3)["facet"]
    kernel = dual_argument_kernel(ufl.quadrilateral, 3, restriction="facet")
    # The dual index is summed away, leaving the argument's own nodes.
    output, = (arg for arg in kernel.arguments if isinstance(arg, OutputKernelArg))
    assert output.loopy_arg.shape == (create_element(element).space_dimension(),)


@pytest.mark.parametrize("dual", ["cofunction", "argument"])
@pytest.mark.parametrize("restriction", [None, "facet"])
@pytest.mark.parametrize("cell", [ufl.quadrilateral, ufl.hexahedron])
def test_dual_argument_is_sum_factorised(cell, restriction, dual):
    """Contracting a dual argument against the dual basis must sum factorise.

    Interpolation on a tensor product cell costs O(degree^(dim + 1)) flops when
    the contraction is sum factorised, and O(degree^(2 * dim)) when it is not.
    """
    # A facet restriction has one fewer dimension of nodes, and so costs one
    # power less.
    dim = cell.topological_dimension - (restriction is not None)
    degrees = [8, 16]
    flops = [dual_argument_kernel(cell, degree, restriction=restriction, dual=dual).flop_count
             for degree in degrees]
    rate = math.log(flops[1] / flops[0]) / math.log(degrees[1] / degrees[0])
    # Lower order terms move the measured rate to either side of dim + 1.
    assert rate < dim + 1.5


@pytest.mark.parametrize("degree", [1, 2])
@pytest.mark.parametrize("cell", [ufl.quadrilateral, ufl.hexahedron])
def test_boundary_quadrature_in_facet_integral(cell, degree):
    """Facet quadrature values enter a facet integral on a runtime facet.

    On a hexahedron the quadrature points of a facet integral are permuted by
    the facet orientation, including the axes with a single point.
    """
    mesh = ufl.Mesh(finat.ufl.VectorElement("Q", cell, 1))
    u = ufl.Coefficient(ufl.FunctionSpace(mesh, finat.ufl.FiniteElement("Q", cell, 2)))
    V = ufl.FunctionSpace(mesh, finat.ufl.FiniteElement("Boundary Quadrature", cell, degree))
    for f in [ufl.Coefficient(V), ufl.Interpolate(u, V)]:
        kernel, = compile_form(f * u * ufl.ds)
        assert kernel.flop_count > 0


def vector_interpolation(make_operand):
    """Return an interpolation from vector Q3 into vector Q2 and its target element."""
    mesh = ufl.Mesh(finat.ufl.VectorElement("Q", ufl.quadrilateral, 1))
    source = finat.ufl.VectorElement("Q", ufl.quadrilateral, 3)
    target = finat.ufl.VectorElement("Q", ufl.quadrilateral, 2)
    V = ufl.FunctionSpace(mesh, source)
    f = ufl.Coefficient(V)
    return make_operand(f), target


def quadrature_identity_matrix():
    """Return the interpolation matrix from a quadrature space into itself and its target element."""
    mesh = ufl.Mesh(finat.ufl.VectorElement("P", ufl.triangle, 1))
    element = finat.ufl.FiniteElement("Quadrature", ufl.triangle, 2, quad_scheme="default")
    V = ufl.FunctionSpace(mesh, element)
    u = ufl.TrialFunction(V)
    v = ufl.TestFunction(V.dual())
    return ufl.Interpolate(u, v), element


interpolations = [
    pytest.param(lambda: vector_interpolation(lambda f: f), id="nonzero"),
    pytest.param(lambda: vector_interpolation(lambda f: ufl.as_vector([f[0], 0])), id="zero_component"),
    pytest.param(quadrature_identity_matrix, id="identity_matrix"),
]


def evaluate_dual_kernel(make_interpolation, return_increments, initial_value):
    """Return the output of a dual evaluation kernel on one cell."""
    expr, target = make_interpolation()
    kernel = compile_expression_dual_evaluation(expr, target, return_increments=return_increments)
    output_arg, *coefficient_args = kernel.ast.default_entrypoint.args
    output = np.full(output_arg.shape, initial_value)
    values = {arg.name: np.linspace(-1, 1, math.prod(arg.shape)) for arg in coefficient_args}
    executor = kernel.ast.copy(target=lp.ExecutableCTarget()).executor()
    executor(**{output_arg.name: output}, **values)
    return output


@pytest.mark.parametrize("make_interpolation", interpolations)
def test_dual_evaluation_assigns_output(make_interpolation):
    """An assignment must not depend on the output values on entry."""
    expected = evaluate_dual_kernel(make_interpolation, False, 0.0)
    result = evaluate_dual_kernel(make_interpolation, False, 2.0)
    assert np.allclose(result, expected)


@pytest.mark.parametrize("make_interpolation", interpolations)
def test_dual_evaluation_increments_output(make_interpolation):
    """An increment must add to the output values on entry."""
    expected = evaluate_dual_kernel(make_interpolation, True, 0.0) + 2.0
    result = evaluate_dual_kernel(make_interpolation, True, 2.0)
    assert np.allclose(result, expected)
