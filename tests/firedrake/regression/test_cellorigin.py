import pytest
import numpy as np
from ufl.geometry import CellOrigin
from firedrake import *


@pytest.fixture(params=["interval", "triangle", "quadrilateral", "tetrahedron"])
def cell(request):
    return request.param


@pytest.fixture
def mesh(cell):
    if cell == "interval":
        return UnitIntervalMesh(10)
    if cell == "triangle":
        return UnitSquareMesh(5, 5)
    if cell == "quadrilateral":
        return UnitSquareMesh(5, 5, quadrilateral=True)
    if cell == "tetrahedron":
        return UnitCubeMesh(2, 2, 2)


def test_cell_origin(mesh):
    V = VectorFunctionSpace(mesh, "DG", 0)
    f = assemble(interpolate(CellOrigin(mesh), V))

    coords = mesh.coordinates
    expected = coords.dat.data_ro[coords.function_space().cell_node_list[:, 0]]
    assert np.allclose(expected, f.dat.data_ro)


def test_cell_origin_cell_integral(mesh):
    V = VectorFunctionSpace(mesh, "DG", 0)
    f = assemble(interpolate(CellOrigin(mesh), V))

    expected = assemble(f[0]*dx)
    actual = assemble(CellOrigin(mesh)[0]*dx)
    assert np.isclose(expected, actual)


def test_cell_origin_exterior_facet_integral(mesh):
    V = VectorFunctionSpace(mesh, "DG", 0)
    f = assemble(interpolate(CellOrigin(mesh), V))

    expected = assemble(f[0]*ds)
    actual = assemble(CellOrigin(mesh)[0]*ds)
    assert np.isclose(expected, actual)


@pytest.mark.parametrize("restriction", ["+", "-"])
def test_cell_origin_interior_facet_integral(mesh, restriction):
    V = VectorFunctionSpace(mesh, "DG", 0)
    f = assemble(interpolate(CellOrigin(mesh), V))

    expected = assemble(f(restriction)[0]*dS)
    actual = assemble(CellOrigin(mesh)(restriction)[0]*dS)
    assert np.isclose(expected, actual)
