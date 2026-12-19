import loopy as lp
import numpy
import pytest

from ufl import (Coefficient, Mesh, MeshSequence, FunctionSpace,
                 TestFunction, TestFunctions, TrialFunction,
                 TensorProductCell, dx, action, interval, triangle,
                 quadrilateral, hexahedron, curl, dot, div,
                 grad, inner, Interpolate)
from finat.element_factory import create_element
from finat.ufl import (FiniteElement, MixedElement, VectorElement, EnrichedElement,
                       TensorProductElement, HCurlElement, HDivElement)

from tsfc import compile_form


def helmholtz(cell, degree):
    m = Mesh(VectorElement('CG', cell, 1))
    V = FunctionSpace(m, FiniteElement('CG', cell, degree))
    u = TrialFunction(V)
    v = TestFunction(V)
    return (u*v + dot(grad(u), grad(v)))*dx


def split_mixed_poisson(cell, degree):
    m = Mesh(VectorElement('CG', cell, 1))
    if cell.cellname in ['interval * interval', 'quadrilateral']:
        hdiv_element = FiniteElement('RTCF', cell, degree)
    elif cell.cellname == 'triangle * interval':
        U0 = FiniteElement('RT', triangle, degree)
        U1 = FiniteElement('DG', triangle, degree - 1)
        V0 = FiniteElement('CG', interval, degree)
        V1 = FiniteElement('DG', interval, degree - 1)
        Wa = HDivElement(TensorProductElement(U0, V1))
        Wb = HDivElement(TensorProductElement(U1, V0))
        hdiv_element = EnrichedElement(Wa, Wb)
    elif cell.cellname == 'quadrilateral * interval':
        hdiv_element = FiniteElement('NCF', cell, degree)
    RT = FunctionSpace(m, hdiv_element)
    DG = FunctionSpace(m, FiniteElement('DQ', cell, degree - 1))
    sigma = TrialFunction(RT)
    u = TrialFunction(DG)
    tau = TestFunction(RT)
    v = TestFunction(DG)
    return [dot(sigma, tau) * dx, div(tau) * u * dx, div(sigma) * v * dx]


def split_vector_laplace(cell, degree):
    m = Mesh(VectorElement('CG', cell, 1))
    if cell.cellname in ['interval * interval', 'quadrilateral']:
        hcurl_element = FiniteElement('RTCE', cell, degree)
    elif cell.cellname == 'triangle * interval':
        U0 = FiniteElement('RT', triangle, degree)
        U1 = FiniteElement('CG', triangle, degree)
        V0 = FiniteElement('CG', interval, degree)
        V1 = FiniteElement('DG', interval, degree - 1)
        Wa = HCurlElement(TensorProductElement(U0, V0))
        Wb = HCurlElement(TensorProductElement(U1, V1))
        hcurl_element = EnrichedElement(Wa, Wb)
    elif cell.cellname == 'quadrilateral * interval':
        hcurl_element = FiniteElement('NCE', cell, degree)
    RT = FunctionSpace(m, hcurl_element)
    CG = FunctionSpace(m, FiniteElement('Q', cell, degree))
    sigma = TrialFunction(CG)
    u = TrialFunction(RT)
    tau = TestFunction(CG)
    v = TestFunction(RT)
    return [dot(u, grad(tau))*dx, dot(grad(sigma), v)*dx, dot(curl(u), curl(v))*dx]


def interpolated_vector_laplace(cell, degree):
    m = Mesh(VectorElement('CG', cell, 1))
    Q = FunctionSpace(m, FiniteElement('Q', cell, degree))
    NCE = FunctionSpace(m, FiniteElement('NCE', cell, degree))
    dtest = Interpolate(grad(TestFunction(Q)), NCE)
    dtrial = TrialFunction(NCE)
    return inner(dtrial, dtest) * dx


def count_flops(form):
    kernel, = compile_form(form, parameters=dict(mode='spectral'))
    flops = kernel.flop_count
    return flops


def count_storage(form):
    kernel, = compile_form(form, parameters=dict(mode='spectral'))
    temporaries = kernel.ast.default_entrypoint.temporary_variables
    return sum(numpy.prod(temporary.shape, dtype=int)
               for temporary in temporaries.values()
               if temporary.shape and not (temporary.read_only
                                           and temporary.initializer is not None))


@pytest.mark.parametrize(('cell', 'order'),
                         [(quadrilateral, 5),
                          (TensorProductCell(interval, interval), 5),
                          (TensorProductCell(triangle, interval), 7),
                          (TensorProductCell(quadrilateral, interval), 7)])
def test_lhs(cell, order):
    degrees = list(range(3, 8))
    if cell == TensorProductCell(triangle, interval):
        degrees = list(range(3, 6))
    flops = [count_flops(helmholtz(cell, degree))
             for degree in degrees]
    rates = numpy.diff(numpy.log(flops)) / numpy.diff(numpy.log(degrees))
    assert (rates < order).all()


@pytest.mark.parametrize(('cell', 'order'),
                         [(quadrilateral, 1),
                          (TensorProductCell(interval, interval), 1),
                          (TensorProductCell(triangle, interval), 1),
                          (TensorProductCell(quadrilateral, interval), 2)])
def test_contraction_storage_rate(cell, order):
    degrees = list(range(3, 8))
    storage = [count_storage(action(helmholtz(cell, degree)))
               for degree in degrees]
    rates = numpy.diff(numpy.log(storage)) / numpy.diff(numpy.log(degrees))
    assert (rates < order).all()


@pytest.mark.parametrize(('cell', 'order'),
                         [(quadrilateral, 3),
                          (TensorProductCell(interval, interval), 3),
                          (TensorProductCell(triangle, interval), 5),
                          (TensorProductCell(quadrilateral, interval), 4)])
def test_rhs(cell, order):
    degrees = list(range(3, 8))
    if cell == TensorProductCell(triangle, interval):
        degrees = list(range(3, 6))
    flops = [count_flops(action(helmholtz(cell, degree)))
             for degree in degrees]
    rates = numpy.diff(numpy.log(flops)) / numpy.diff(numpy.log(degrees))
    assert (rates < order).all()


@pytest.mark.parametrize(('cell', 'order'),
                         [(quadrilateral, 5),
                          (TensorProductCell(interval, interval), 5),
                          (TensorProductCell(triangle, interval), 7),
                          (TensorProductCell(quadrilateral, interval), 7)
                          ])
def test_mixed_poisson(cell, order):
    degrees = numpy.arange(3, 8)
    if cell == TensorProductCell(triangle, interval):
        degrees = numpy.arange(3, 6)
    flops = [[count_flops(form)
              for form in split_mixed_poisson(cell, int(degree))]
             for degree in degrees]
    rates = numpy.diff(numpy.log(flops).T) / numpy.diff(numpy.log(degrees))
    assert (rates < order).all()


@pytest.mark.parametrize(('cell', 'order'),
                         [(quadrilateral, 3),
                          (TensorProductCell(interval, interval), 3),
                          (TensorProductCell(triangle, interval), 5),
                          (TensorProductCell(quadrilateral, interval), 4)
                          ])
def test_mixed_poisson_action(cell, order):
    degrees = numpy.arange(3, 8)
    if cell == TensorProductCell(triangle, interval):
        degrees = numpy.arange(3, 6)
    flops = [[count_flops(action(form))
              for form in split_mixed_poisson(cell, int(degree))]
             for degree in degrees]
    rates = numpy.diff(numpy.log(flops).T) / numpy.diff(numpy.log(degrees))
    assert (rates < order).all()


@pytest.mark.parametrize(('cell', 'order'),
                         [(quadrilateral, 5),
                          (TensorProductCell(interval, interval), 5),
                          (TensorProductCell(triangle, interval), 7),
                          (TensorProductCell(quadrilateral, interval), 7)
                          ])
def test_vector_laplace(cell, order):
    degrees = numpy.arange(3, 8)
    if cell == TensorProductCell(triangle, interval):
        degrees = numpy.arange(3, 6)
    flops = [[count_flops(form)
              for form in split_vector_laplace(cell, int(degree))]
             for degree in degrees]
    rates = numpy.diff(numpy.log(flops).T) / numpy.diff(numpy.log(degrees))
    assert (rates < order).all()


@pytest.mark.parametrize(('cell', 'order'),
                         [(quadrilateral, 3),
                          (TensorProductCell(interval, interval), 3),
                          (TensorProductCell(triangle, interval), 5),
                          (TensorProductCell(quadrilateral, interval), 4)
                          ])
def test_vector_laplace_action(cell, order):
    degrees = numpy.arange(3, 8)
    if cell == TensorProductCell(triangle, interval):
        degrees = numpy.arange(3, 6)
    flops = [[count_flops(action(form))
              for form in split_vector_laplace(cell, int(degree))]
             for degree in degrees]
    rates = numpy.diff(numpy.log(flops).T) / numpy.diff(numpy.log(degrees))
    assert (rates < order).all()


@pytest.mark.parametrize(('cell', 'order'),
                         [(TensorProductCell(quadrilateral, interval), 7)])
def test_interpolated_vector_laplace(cell, order):
    degrees = numpy.arange(3, 8)
    flops = [count_flops(interpolated_vector_laplace(cell, int(degree)))
             for degree in degrees]
    rates = numpy.diff(numpy.log(flops)) / numpy.diff(numpy.log(degrees))
    assert (rates < order).all()


@pytest.mark.parametrize(('cell', 'equivalent_cell'),
                         [(quadrilateral, TensorProductCell(interval, interval)),
                          (hexahedron, TensorProductCell(quadrilateral, interval)),
                          (hexahedron, TensorProductCell(interval, interval, interval))])
@pytest.mark.parametrize('degree', [3, 5])
def test_equivalent_cells(cell, equivalent_cell, degree):
    """A form is compiled the same way on cells that hold the same space."""
    a = helmholtz(cell, degree)
    b = helmholtz(equivalent_cell, degree)
    assert count_flops(a) == count_flops(b)
    assert count_flops(action(a)) == count_flops(action(b))


def assemble_on_triangle(form, result, mode="spectral", **coefficients):
    kernel, = compile_form(form, parameters={"mode": mode})
    run = kernel.ast.copy(target=lp.ExecutableCTarget()).executor()
    coords = numpy.array([0., 0., 1., 0., 0., 1.])
    run(A=result, coords_0=coords, **coefficients)


def test_collapsed_mixed_helmholtz_action():
    coordinates = VectorElement("CG", triangle, 1)
    mesh = Mesh(coordinates)
    domain = MeshSequence([mesh, mesh])
    cubic = FiniteElement("CG", triangle, 3, variant="integral")
    quadratic = FiniteElement("CG", triangle, 2, variant="integral")
    element = MixedElement(cubic, quadratic)
    V = FunctionSpace(domain, element)
    u = Coefficient(V)
    v = TestFunction(V)
    integrand = inner(u, v) + inner(grad(u), grad(v))

    # Supply one array per field to the unsplit kernel.
    n = create_element(cubic).space_dimension()
    m = create_element(quadratic).space_dimension()
    x = numpy.arange(n, dtype=float)
    y = numpy.arange(m, dtype=float)
    expected = numpy.zeros(n + m)
    result = numpy.zeros_like(expected)
    assemble_on_triangle(integrand * dx(scheme="canonical"), expected, w_0=x, w_1=y)
    assemble_on_triangle(integrand * dx(scheme="collapsed"), result, w_0=x, w_1=y)
    numpy.testing.assert_allclose(result, expected, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("mode", ["spectral", "coffee"])
def test_collapsed_and_lumped_quadrature(mode):
    # Compile both integrals in one kernel. Firedrake splits the form by field.
    coordinates = VectorElement("CG", triangle, 1)
    mesh = Mesh(coordinates)
    domain = MeshSequence([mesh, mesh])
    cg = FiniteElement("CG", triangle, 1, variant="integral")
    kmv = FiniteElement("KMV", triangle, 1)
    element = MixedElement(cg, kmv)
    V = FunctionSpace(domain, element)
    W = FunctionSpace(mesh, kmv)
    u, v = TestFunctions(V)
    c = Coefficient(W)
    form = u * dx(scheme="collapsed") + v / c * dx(scheme="KMV", degree=1)

    values = numpy.array([2., 3., 4.])
    result = numpy.zeros(6)
    assemble_on_triangle(form, result, mode, w_0=values)

    # Each linear basis function integrates to one third of the area.
    expected = numpy.concatenate((numpy.ones(3), 1 / values)) / 6
    numpy.testing.assert_allclose(result, expected)


if __name__ == "__main__":
    import os
    import sys
    pytest.main(args=[os.path.abspath(__file__)] + sys.argv[1:])
