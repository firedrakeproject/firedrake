from math import pi

from firedrake import *
from firedrake.petsc import PETSc
import numpy as np
import pytest
from os.path import abspath, dirname, join
from pathlib import Path


path = join(abspath(dirname(__file__)), '..', 'meshes')


def load_mesh(filename, use_path_object):
    if use_path_object:
        return Mesh(Path(path) / filename)

    return Mesh(join(path, filename))


@pytest.mark.parametrize(
    'filename', [
        'square.msh',
        'square_binary.msh',
    ])
@pytest.mark.parametrize('use_path_object', [False, True])
def test_load_mesh(filename, use_path_object):
    m = load_mesh(filename, use_path_object)
    v = assemble(1*dx(domain=m))
    assert np.allclose(v, 1)


# --- Triangle meshes ---


@pytest.fixture
def triangle_mesh_files(tmp_path):
    # Split the unit square into two triangles.
    (tmp_path / "square.node").write_text("4 2 0 0\n1 0 0\n2 1 0\n3 1 1\n4 0 1\n")
    (tmp_path / "square.ele").write_text("2 3 0\n1 1 2 3\n2 1 3 4\n")
    return tmp_path / "square.node"


@pytest.fixture
def triangle_mesh(triangle_mesh_files):
    # Mark side k of the square with boundary id k, counterclockwise from the
    # side on y = 0.
    triangle_mesh_files.with_suffix(".edge").write_text("4 1\n1 1 2 1\n2 2 3 2\n3 3 4 3\n4 4 1 4\n")
    return Mesh(triangle_mesh_files)


def test_load_triangle_mesh_volume(triangle_mesh):
    assert np.isclose(assemble(1*dx(domain=triangle_mesh)), 1)


def test_load_triangle_mesh_without_edge_file(triangle_mesh_files):
    mesh = Mesh(triangle_mesh_files)
    assert np.isclose(assemble(1*dx(domain=mesh)), 1)


@pytest.mark.parametrize("subdomain_id", [1, 2, 3, 4])
def test_load_triangle_mesh_boundary_ids(triangle_mesh, subdomain_id):
    assert np.isclose(assemble(1*ds(subdomain_id, domain=triangle_mesh)), 1)


# --- TetGen meshes ---


@pytest.fixture
def tetgen_mesh_files(tmp_path):
    # Write one tetrahedron with vertices at the origin and at the unit
    # vectors.
    (tmp_path / "tet.node").write_text("4 3 0 0\n1 0 0 0\n2 1 0 0\n3 0 1 0\n4 0 0 1\n")
    (tmp_path / "tet.ele").write_text("1 4 0\n1 1 2 3 4\n")
    return tmp_path / "tet.node"


@pytest.fixture
def tetgen_mesh(tetgen_mesh_files):
    # Mark the face opposite vertex k with boundary id k.
    tetgen_mesh_files.with_suffix(".face").write_text("4 1\n1 2 3 4 1\n2 1 3 4 2\n3 1 2 4 3\n4 1 2 3 4\n")
    return Mesh(tetgen_mesh_files)


def test_load_tetgen_mesh_volume(tetgen_mesh):
    assert np.isclose(assemble(1*dx(domain=tetgen_mesh)), 1/6)


def test_load_tetgen_mesh_without_face_file(tetgen_mesh_files):
    mesh = Mesh(tetgen_mesh_files)
    assert np.isclose(assemble(1*dx(domain=mesh)), 1/6)


@pytest.mark.parametrize("subdomain_id, area", [(1, np.sqrt(3)/2), (2, 1/2), (3, 1/2), (4, 1/2)])
def test_load_tetgen_mesh_boundary_ids(tetgen_mesh, subdomain_id, area):
    assert np.isclose(assemble(1*ds(subdomain_id, domain=tetgen_mesh)), area)


# --- CGNS meshes ---


@pytest.mark.skipcgns
def test_load_cgns_mesh_volume(tmp_path):
    # Write the two triangles of the unit square in a single CGNS section.
    filename = str(tmp_path / "square.cgns")
    cells = [[0, 1, 2], [0, 2, 3]]
    coordinates = [[0, 0], [1, 0], [1, 1], [0, 1]]
    plex = PETSc.DMPlex().createFromCellList(2, cells, coordinates)
    viewer = PETSc.Viewer().create()
    viewer.setType("cgns")
    viewer.setFileMode("w")
    viewer.setFileName(filename)
    plex.view(viewer)
    viewer.destroy()

    mesh = Mesh(filename)
    assert np.isclose(assemble(1*dx(domain=mesh)), 1)


# --- Periodic Gmsh meshes ---


@pytest.fixture(params=["p2d", "p2d_xy"])
def periodic_2d_mesh(request):
    return Mesh(join(path, f"{request.param}.msh"))


def test_periodic_2d_coordinates(periodic_2d_mesh):
    """Mesh uses a DG coordinate element after loading."""
    elem = periodic_2d_mesh.ufl_coordinate_element()
    assert elem.family() == "Discontinuous Lagrange"


@pytest.mark.parallel([1, 2])
def test_periodic_helmholtz_2d_x():
    """Helmholtz on x-periodic rectangle [0,0.6]x[0,0.5].

    Manufactured solution u_exact = cos(2*pi*x/0.6) * y*(0.5 - y).
    Periodic in x with non-constant boundary data, zero on y boundaries.
    """
    mesh = Mesh(join(path, "p2d.msh"))
    V = FunctionSpace(mesh, "CG", 1)
    x = SpatialCoordinate(mesh)

    Lx = 0.6
    u_exact_expr = cos(2 * pi * x[0] / Lx) * x[1] * (0.5 - x[1])

    u = TrialFunction(V)
    v = TestFunction(V)
    a = (inner(grad(u), grad(v)) + inner(u, v)) * dx
    L = a(v, u_exact_expr)

    uh = Function(V)
    bc = DirichletBC(V, Constant(0), [1, 3])
    solve(a == L, uh, bcs=bc, solver_parameters={"ksp_type": "cg"})

    assert errornorm(u_exact_expr, uh, "L2") < 0.005


@pytest.mark.parallel([1, 2])
def test_periodic_2d_xy_solve():
    """Helmholtz on doubly-periodic rectangle [0,0.6]x[0,0.5].

    Trigonometric manufactured solution
    u_exact = cos(2*pi*x/0.6) * cos(2*pi*y/0.5), periodic in both
    x and y with non-constant boundary data.  No boundary conditions
    needed.

    Uses a wider tolerance than the other tests because the
    trigonometric solution requires fine resolution per wavelength.
    """
    mesh = Mesh(join(path, "p2d_xy.msh"))
    V = FunctionSpace(mesh, "CG", 1)
    x = SpatialCoordinate(mesh)

    Lx, Ly = 0.6, 0.5
    u_exact_expr = cos(2 * pi * x[0] / Lx) * cos(2 * pi * x[1] / Ly)

    u = TrialFunction(V)
    v = TestFunction(V)
    a = (inner(grad(u), grad(v)) + inner(u, v)) * dx
    L = a(v, u_exact_expr)

    uh = Function(V)
    solve(a == L, uh)

    assert errornorm(u_exact_expr, uh, "L2") / norm(u_exact_expr, "L2") < 0.15


@pytest.mark.parallel([1, 2])
def test_periodic_3d_solve():
    """Helmholtz on x-periodic box [0,1]^3.

    Manufactured polynomial solution
    u_exact = 42 + y*(1-y)*z*(1-z), periodic in x (constant in x),
    zero on y/z boundaries.  CG4 reproduces the polynomial exactly.
    """
    mesh = Mesh(join(path, "p3d.msh"))
    V = FunctionSpace(mesh, "CG", 4)
    x = SpatialCoordinate(mesh)

    u_exact_expr = 42 + x[1] * (1 - x[1]) * x[2] * (1 - x[2])

    u = TrialFunction(V)
    v = TestFunction(V)
    a = (inner(grad(u), grad(v)) + inner(u, v)) * dx
    L = a(v, u_exact_expr)

    uh = Function(V)
    bc = DirichletBC(V, u_exact_expr, [3, 4, 5, 6])
    solve(a == L, uh, bcs=bc, solver_parameters={"ksp_type": "cg"})

    assert errornorm(u_exact_expr, uh, "L2") < 1e-12
