from math import pi

from firedrake import *
from firedrake.petsc import PETSc
import numpy as np
import pytest
from os.path import abspath, dirname, join
from pathlib import Path
from tempfile import TemporaryDirectory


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
def triangle_mesh(tmp_path):
    # Split the unit square into two triangles. Mark side k of the square
    # with boundary id k, counterclockwise from the side on y = 0.
    (tmp_path / "square.node").write_text("4 2 0 0\n1 0 0\n2 1 0\n3 1 1\n4 0 1\n")
    (tmp_path / "square.ele").write_text("2 3 0\n1 1 2 3\n2 1 3 4\n")
    (tmp_path / "square.edge").write_text("4 1\n1 1 2 1\n2 2 3 2\n3 3 4 3\n4 4 1 4\n")
    return Mesh(tmp_path / "square.node")


def test_load_triangle_mesh_volume(triangle_mesh):
    assert np.isclose(assemble(1*dx(domain=triangle_mesh)), 1)


@pytest.mark.parametrize("subdomain_id", [1, 2, 3, 4])
def test_load_triangle_mesh_boundary_ids(triangle_mesh, subdomain_id):
    assert np.isclose(assemble(1*ds(subdomain_id, domain=triangle_mesh)), 1)


# --- CGNS meshes ---


@pytest.mark.skipcgns
def test_load_cgns_mesh_volume(tmp_path):
    # Write a DMPlex of the unit square with the CGNS viewer of PETSc.
    filename = str(tmp_path / "square.cgns")
    plex = PETSc.DMPlex().createBoxMesh((2, 2), simplex=True)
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


@pytest.mark.parallel([1, 2])
@pytest.mark.parametrize("use_path_object", [False, True])
def test_gmsh_subdomain_names_are_loaded(use_path_object: bool) -> None:
    with TemporaryDirectory() as directory:
        filename = None
        if COMM_WORLD.rank == 0:
            source = (Path(path) / "square.msh").read_text()
            physical_names = (
                "$PhysicalNames\n3\n"
                "1 1 \"left wall\"\n"
                "1 2 \"firedrake_is_ghost\"\n"
                "2 1 \"left wall\"\n"
                "$EndPhysicalNames\n"
            )
            filename = Path(directory) / "named_square.msh"
            filename.write_text(source.replace("$EndMeshFormat\n", "$EndMeshFormat\n" + physical_names))
        filename = COMM_WORLD.bcast(filename, root=0)
        mesh = Mesh(filename if use_path_object else str(filename))

    assert mesh.topology.subdomain_names == {
        1: {"left wall": [1], "firedrake_is_ghost": [2]},
        2: {"left wall": [1]},
    }
    for subdomain_id in ("left wall", "firedrake_is_ghost", 1, 2):
        assert assemble(Constant(1) * ds(subdomain_id, domain=mesh)) == pytest.approx(1.0)
    for subdomain_id in ("left wall", 1):
        assert assemble(Constant(1) * dx(subdomain_id, domain=mesh)) == pytest.approx(1.0)


@pytest.mark.parallel([1, 2])
def test_cell_subdomain_names_name_cell_subdomain_ids() -> None:
    mesh = Mesh(join(path, "square.msh"), cell_subdomain_names={"interior": 1})

    assert assemble(Constant(1) * dx("interior", domain=mesh)) == pytest.approx(1.0)


@pytest.mark.parallel([1, 2])
def test_facet_subdomain_names_name_facet_subdomain_ids() -> None:
    mesh = Mesh(join(path, "square.msh"), facet_subdomain_names={"walls": [1, 2]})

    assert assemble(Constant(1) * ds("walls", domain=mesh)) == pytest.approx(2.0)
