import pytest
import numpy as np
from firedrake import *
from functools import reduce
from operator import mul


def warp(x, p):
    return p * x * (2 * x - 1)


@pytest.fixture(scope="module", params=[False, True])
def meshdata(request):
    extruded = request.param
    if extruded:
        m = ExtrudedMesh(UnitIntervalMesh(3), 3)
    else:
        m = UnitSquareMesh(3, 3, quadrilateral=True)
    V = FunctionSpace(m, 'DG', 0)
    f = Function(V)
    x = SpatialCoordinate(m)
    f.interpolate(3*x[0] + 9*x[1] - 1)
    return m, f


@pytest.mark.parametrize(('point', 'value'),
                         [((0.2, 0.1), 1),
                          ((0.4, 0.2), 2),
                          ((0.7, 0.1), 3),
                          ((0.2, 0.4), 4),
                          ((0.4, 0.4), 5),
                          ((0.8, 0.6), 6),
                          ((0.1, 0.7), 7),
                          ((0.6, 0.9), 8),
                          ((0.9, 0.8), 9)])
def test_locate_cell(meshdata, point, value):
    m, f = meshdata

    def value_at(p, cell_ignore=None):
        cell = m.locate_cell(p, cell_ignore=cell_ignore)
        return f.dat.data[cell]

    def value_at_and_dist(p, cell_ignore=None):
        if cell_ignore is not None:
            cell_ignore = [[cell_ignore]]
        cells, _, l1_dists = m.locate_cells_ref_coords_and_dists([p], cells_ignore=cell_ignore)
        return f.dat.data[cells[0]], l1_dists[0]

    assert np.allclose(value, value_at(point))
    cell = m.locate_cell(point)
    assert not np.allclose(value, value_at(point, cell_ignore=cell))
    value_at, l1_dist = value_at_and_dist(point)
    assert np.allclose(value, value_at)
    assert np.isclose(l1_dist, 0.0)
    value_at, l1_dist = value_at_and_dist(point, cell_ignore=cell)
    assert not np.allclose(value, value_at)
    assert l1_dist > 0.0


def test_locate_cell_not_found(meshdata):
    m, f = meshdata

    assert m.locate_cell((0.2, -0.4)) is None


def test_locate_cell_tolerance_does_not_change_later_calls():
    mesh = UnitSquareMesh(1, 1)
    new_mesh = UnitSquareMesh(1, 1)
    point = [1.1, 0.5]
    mesh.locate_cell(point, tolerance=0.01)
    assert mesh.locate_cell(point) == new_mesh.locate_cell(point)


def test_locate_cells_ref_coords_and_dists(meshdata):
    m, f = meshdata

    points = [(0.2, 0.1), (0.5, 0.2), (0.7, 0.1), (0.2, 0.4), (0.4, 0.4), (0.8, 0.5), (0.1, 0.7), (0.5, 0.9), (0.9, 0.8)]
    cells, ref_coords, l1_dists = m.locate_cells_ref_coords_and_dists(points)
    assert np.allclose(f.dat.data[cells], [1, 2, 3, 4, 5, 6, 7, 8, 9])
    assert np.allclose(l1_dists, 0.0)
    fcells, ref_coords, l1_dists = m.locate_cells_ref_coords_and_dists(points[:2], cells_ignore=np.array([cells[:1], cells[1:2]]))
    assert fcells[0] == -1 or fcells[0] in cells[1:]
    assert fcells[1] == -1 or fcells[1] in cells[2:] or fcells[1] in cells[:1]
    fcells, ref_coords, l1_dists = m.locate_cells_ref_coords_and_dists(points[:2], cells_ignore=np.array([cells[:2], cells[1:3]]))
    assert fcells[0] == -1 or fcells[0] in cells[2:]
    assert fcells[1] == -1 or fcells[1] in cells[3:] or fcells[1] in cells[:1]
    fcells, ref_coords, l1_dists = m.locate_cells_ref_coords_and_dists(points[:2], cells_ignore=np.array([cells[:3], cells[1:4]]))
    assert fcells[0] == -1 or fcells[0] in cells[3:]
    assert fcells[1] == -1 or fcells[1] in cells[4:] or fcells[1] in cells[:1]
    fcells, ref_coords, l1_dists = m.locate_cells_ref_coords_and_dists(points[:2], cells_ignore=np.array([cells[:4], cells[1:5]]))
    assert fcells[0] == -1 or fcells[0] in cells[4:]
    assert fcells[1] == -1 or fcells[1] in cells[5:] or fcells[1] in cells[:1]


def test_high_order_location():
    mesh = UnitSquareMesh(2, 2)
    V = VectorFunctionSpace(mesh, "CG", 3, variant="equispaced")
    f = Function(V)
    f.interpolate(mesh.coordinates)

    warp_indices = np.where((f.dat.data[:, 0] > 0.0) & (f.dat.data[:, 0] < 0.5) & (f.dat.data[:, 1] == 0.0))[0]
    f.dat.data[warp_indices, 1] = warp(f.dat.data[warp_indices, 0], 5.0)
    mesh = Mesh(f)

    # The point (0.25, -0.6) *is* in the mesh, but falls outside the Lagrange bounding box
    # The below used to return (None, None), but projecting to Bernstein coordinates
    # allows us to locate the cell.
    assert mesh.locate_cell([0.25, -0.6], tolerance=0.001) is not None
    # The point (0.25, -0.7) is outside the mesh, but inside the Bernstein bounding box.
    # This should return (None, None).
    assert mesh.locate_cell([0.25, -0.7], tolerance=0.001) is None

    # Change mesh coordinates to check that the bounding box is recalculated
    mesh.coordinates.dat.data_wo[warp_indices, 1] = warp(mesh.coordinates.dat.data_ro[warp_indices, 0], 8.0)
    assert mesh.locate_cell([0.25, -0.6], tolerance=0.0001) is not None
    assert mesh.locate_cell([0.25, -0.7], tolerance=0.0001) is not None
    assert mesh.locate_cell([0.25, -0.95], tolerance=0.0001) is not None
    assert mesh.locate_cell([0.25, -1.05], tolerance=0.0001) is None


def test_high_order_location_warped_interior_facet():
    # Here we bend an interior facet and check the right cell is located.
    mesh = RectangleMesh(1, 2, 1.0, 1.0, 0.0, -1.0, quadrilateral=True)
    V = VectorFunctionSpace(mesh, "CG", 3, variant="equispaced")
    f = Function(V)
    f.interpolate(mesh.coordinates)

    coords = f.dat.data_ro
    warp_indices = np.where((coords[:, 0] > 0.0) & (coords[:, 0] < 1.0) & np.isclose(coords[:, 1], 0.0))[0]
    f.dat.data[warp_indices, 1] += 0.1

    mesh = Mesh(f)
    mesh.tolerance = 1e-05

    upper_point = [0.5, 0.15]
    upper_point_cell = mesh.locate_cell(upper_point)
    lower_point = [0.5, 0.05]
    lower_point_cell = mesh.locate_cell(lower_point)

    assert upper_point_cell != lower_point_cell

    # Check no other cell is found when ignoring the correct cell
    assert mesh.locate_cell(upper_point, cell_ignore=upper_point_cell) is None
    assert mesh.locate_cell(lower_point, cell_ignore=lower_point_cell) is None

    # Try point outside of Lagrange bounding box of lower cell
    lower_point = [0.5, 0.105]
    assert mesh.locate_cell(lower_point) == lower_point_cell

    mesh.tolerance = 0.01
    lower_point = [0.5, 0.11]
    # Lower point is now inside the bounding box of the upper cell, but outside the cell itself
    # It is within mesh.tolerance of the upper cell, however, so should be assigned
    # to the upper cell if we ignore the lower cell, with a non-zero L^1 distance.
    lower_point_closer_cell = mesh.locate_cell(lower_point)
    assert lower_point_closer_cell == lower_point_cell
    cells, ref_coords, dists = mesh.locate_cells_ref_coords_and_dists([lower_point], cells_ignore=[[lower_point_cell]])
    assert cells[0] == upper_point_cell
    assert not np.isclose(dists[0], 0.0)


@pytest.mark.parallel([1, 3])
def test_parallel_high_order_location():
    mesh = UnitSquareMesh(2, 2)
    V = VectorFunctionSpace(mesh, "CG", 3, variant="equispaced")
    f = Function(V)
    f.interpolate(mesh.coordinates)

    warp_indices = np.where((f.dat.data[:, 0] > 0.0) & (f.dat.data[:, 0] < 0.5) & (f.dat.data[:, 1] == 0.0))[0]
    f.dat.data[warp_indices, 1] = warp(f.dat.data[warp_indices, 0], 5.0)

    mesh = Mesh(f)
    V = FunctionSpace(mesh, "CG", 3)
    f = Function(V).interpolate(reduce(mul, SpatialCoordinate(mesh)))

    vom = VertexOnlyMesh(mesh, [[0.25, -0.6]], tolerance=0.0001, redundant=False)
    P0DG = FunctionSpace(vom, "DG", 0)
    P0DG_io = FunctionSpace(vom.input_ordering, "DG", 0)
    f_at = assemble(interpolate(f, P0DG))
    f_at_correct_order = assemble(interpolate(f_at, P0DG_io))

    assert np.allclose(f_at_correct_order.dat.data_ro, [-0.6 * 0.25], atol=0.002)


@pytest.mark.parallel([1, 3])
def test_high_order_location_quad():
    mesh = UnitSquareMesh(2, 2, quadrilateral=True)
    V = VectorFunctionSpace(mesh, "CG", 3, variant="equispaced")
    f = Function(V)
    f.interpolate(mesh.coordinates)

    warp_indices = np.where((f.dat.data[:, 0] > 0.0) & (f.dat.data[:, 0] < 0.5) & (f.dat.data[:, 1] == 0.0))[0]
    f.dat.data[warp_indices, 1] = warp(f.dat.data[warp_indices, 0], 5.0)

    mesh = Mesh(f)
    cells = mesh.comm.allgather(mesh.locate_cell([0.25, -0.6], tolerance=0.001))
    assert any(c is not None for c in cells)


@pytest.mark.parallel([1, 3])
def test_high_order_location_extruded():
    if COMM_WORLD.size > 1:
        pytest.skip("Issue https://github.com/firedrakeproject/firedrake/issues/4621")
    m = UnitSquareMesh(2, 2)
    mesh = ExtrudedMesh(m, 3)
    V = VectorFunctionSpace(mesh, "CG", 3, variant="equispaced")
    f = Function(V)
    f.interpolate(mesh.coordinates)

    warp_indices = np.where((f.dat.data[:, 0] > 0.0) & (f.dat.data[:, 0] < 0.5) & (f.dat.data[:, 1] == 0.0))[0]
    f.dat.data[warp_indices, 1] = warp(f.dat.data[warp_indices, 0], 5.0)

    mesh = Mesh(f)
    cells = mesh.comm.allgather(mesh.locate_cell([0.25, -0.6, 0.1], tolerance=0.001))
    assert any(c is not None for c in cells)


def test_mesh_from_coordinates_uses_tolerance():
    base = UnitSquareMesh(1, 1)
    V = base.coordinates.function_space()
    x = Function(V).interpolate(SpatialCoordinate(base))
    mesh = Mesh(x, tolerance=0.01)

    assert mesh.locate_cell([1.1, 0.5]) is None
