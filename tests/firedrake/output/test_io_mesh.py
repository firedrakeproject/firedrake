import gc
import os

import pytest
from petsc4py import PETSc

from firedrake import *
from pyop3.mpi import COMM_WORLD
from pytest_mpi.parallel_assert import parallel_assert
import numpy as np


mesh_name = "m"


@pytest.fixture(params=["interval", "square", "quad-square"])
def base_mesh(request):
    if request.param == "interval":
        return UnitIntervalMesh(4, name=mesh_name)
    elif request.param == "square":
        return UnitSquareMesh(5, 4, name=mesh_name)
    elif request.param == "quad-square":
        return UnitSquareMesh(4, 6, quadrilateral=True, name=mesh_name)


@pytest.fixture(params=["interval", "square", "quad-square"])
def uniform_mesh(request):
    if request.param == "interval":
        base = UnitIntervalMesh(4)
    elif request.param == "square":
        base = UnitSquareMesh(5, 4)
    elif request.param == "quad-square":
        base = UnitSquareMesh(4, 6, quadrilateral=True)
    return ExtrudedMesh(base, layers=10, layer_height=0.1,
                        extrusion_type="uniform", name=mesh_name)


@pytest.fixture(params=[
    "circlemanifold",
    "icosahedron",
    "cubedsphere"
])
def radial_mesh(request):
    if request.param == "circlemanifold":
        # Circumference of 1
        base = CircleManifoldMesh(ncells=3, radius=1/np.sqrt(27))
    elif request.param == "icosahedron":
        # Surface area of 1
        base = IcosahedralSphereMesh(np.sin(2*np.pi/5) * np.sqrt(1/(5*np.sqrt(3))), refinement_level=0)
    elif request.param == "cubedsphere":
        # Surface area of 1
        base = CubedSphereMesh(radius=1/(2*np.sqrt(2)), refinement_level=0)
    return ExtrudedMesh(base, layers=4, layer_height=[0.2, 0.3, 0.5, 0.7], extrusion_type="radial", name=mesh_name)


@pytest.fixture(params=["circlemanifold",
                        "icosahedron",
                        "cubedsphere"])
def radial_hedgehog_mesh(request):
    if request.param == "circlemanifold":
        # Circumference of 1
        base = CircleManifoldMesh(ncells=3, radius=1/np.sqrt(27))
    elif request.param == "icosahedron":
        # Surface area of 1
        base = IcosahedralSphereMesh(np.sin(2*np.pi/5) * np.sqrt(1/(5*np.sqrt(3))), refinement_level=3)
    elif request.param == "cubedsphere":
        # Surface area of 1
        base = CubedSphereMesh(radius=1/(2*np.sqrt(2)), refinement_level=2)
    return ExtrudedMesh(base, layers=4, layer_height=[0.2, 0.3, 0.5, 0.7], extrusion_type="radial_hedgehog", name=mesh_name)


def _compute_integral(mesh):
    x = SpatialCoordinate(mesh)
    return assemble(inner(x, x) * dx)


def _test_io_mesh_extrusion(mesh, tmpdir, change_coords=False):
    if change_coords:
        # For extruded meshes this will discard the '_base_mesh' attribute
        # for the mesh geometry (but not the topology)
        new_coords = mesh.coordinates.copy(deepcopy=True)
        new_coords *= 2
        mesh = Mesh(new_coords, name=mesh_name)
        assert mesh._base_mesh is None

    # Parameters
    fname = os.path.join(str(tmpdir), "test_io_mesh_extrusion_dump.h5")
    fname = COMM_WORLD.bcast(fname, root=0)
    # Save mesh.
    v = _compute_integral(mesh)
    with CheckpointFile(fname, "w", comm=COMM_WORLD) as afile:
        afile.save_mesh(mesh)
    # Load -> Save -> Load ...
    ntimes = COMM_WORLD.size
    grank = COMM_WORLD.rank
    for i in range(ntimes):
        mycolor = (grank > ntimes - i)
        comm = COMM_WORLD.Split(color=mycolor, key=grank)
        if mycolor == 0:
            # Load.
            with CheckpointFile(fname, "r", comm=comm) as afile:
                mesh = afile.load_mesh(name=mesh_name)
            v1 = _compute_integral(mesh)
            assert abs(v1 - v) < 5.e-13
            if isinstance(mesh.topology, ExtrudedMeshTopology) and not change_coords:
                assert mesh.topology._base_mesh is mesh._base_mesh.topology
            # Save.
            with CheckpointFile(fname, "w", comm=comm) as afile:
                afile.save_mesh(mesh)
        comm.Free()


@pytest.mark.parallel(nprocs=3)
def test_io_mesh_base(base_mesh, tmpdir):
    _test_io_mesh_extrusion(base_mesh, tmpdir)


@pytest.mark.parallel(nprocs=3)
@pytest.mark.parametrize("change_coords", [False, True])
def test_io_mesh_uniform_extrusion(uniform_mesh, change_coords, tmpdir):
    _test_io_mesh_extrusion(uniform_mesh, tmpdir, change_coords=change_coords)


@pytest.mark.parallel(nprocs=3)
def test_io_mesh_radial_extrusion(radial_mesh, tmpdir):
    _test_io_mesh_extrusion(radial_mesh, tmpdir)


@pytest.mark.parallel(nprocs=3)
def test_io_mesh_radial_hedgehog_extrusion(radial_hedgehog_mesh, tmpdir):
    _test_io_mesh_extrusion(radial_hedgehog_mesh, tmpdir)


@pytest.mark.parallel(nprocs=3)
def test_io_mesh_default_mesh_name(tmpdir):
    # Parameters
    fname = os.path.join(str(tmpdir), "test_io_mesh_default_mesh_name_dump.h5")
    fname = COMM_WORLD.bcast(fname, root=0)
    # Save mesh.
    mesh = UnitSquareMesh(20, 20)
    with CheckpointFile(fname, "w", comm=COMM_WORLD) as afile:
        afile.save_mesh(mesh)
    v = _compute_integral(mesh)
    # Load -> Save -> Load ...
    ntimes = COMM_WORLD.size
    grank = COMM_WORLD.rank
    for i in range(ntimes):
        mycolor = (grank > ntimes - i)
        comm = COMM_WORLD.Split(color=mycolor, key=grank)
        if mycolor == 0:
            # Load.
            with CheckpointFile(fname, "r", comm=comm) as afile:
                mesh = afile.load_mesh()
            v1 = _compute_integral(mesh)
            assert abs(v1 - v) < 5.e-14
            # Save.
            with CheckpointFile(fname, "w", comm=comm) as afile:
                afile.save_mesh(mesh)
        gc.collect()
        PETSc.garbage_cleanup(comm)
        comm.Free()


def _save_and_load_cube_face(tmpdir, distribution_parameters, load_distribution_parameters=None):
    fname = os.path.join(str(tmpdir), "test_io_mesh_cube_face_dump.h5")
    fname = COMM_WORLD.bcast(fname, root=0)
    mesh = UnitCubeMesh(4, 4, 4, distribution_parameters=distribution_parameters, name=mesh_name)
    with CheckpointFile(fname, "w", comm=COMM_WORLD) as afile:
        afile.save_mesh(mesh)
    with CheckpointFile(fname, "r", comm=COMM_WORLD) as afile:
        mesh = afile.load_mesh(name=mesh_name, distribution_parameters=load_distribution_parameters)
    # The y = 1 face as a codim-1 submesh.
    subm = Submesh(mesh, mesh.topological_dimension - 1, 4)
    x, y, z = SpatialCoordinate(subm)
    V = FunctionSpace(subm, "DG", 1)
    f = Function(V)
    f.interpolate(1 + x + 2*y + 3*z)
    return f


@pytest.mark.parallel(nprocs=2)
def test_io_mesh_ridge_overlap_submesh_interior_facet(tmpdir):
    # The mesh is loaded with its saved distribution, so it keeps the saved RIDGE overlap.
    distribution_parameters = {
        "partitioner_type": "simple",
        "overlap_type": (DistributedMeshOverlapType.RIDGE, 1),
    }
    f = _save_and_load_cube_face(tmpdir, distribution_parameters)
    # Interior edges of the face: grid lines and diagonals.
    assert np.isclose(assemble(f('-') * dS), 30. + 20. * np.sqrt(2.))


@pytest.mark.parallel(nprocs=2)
def test_io_mesh_default_overlap_submesh_interior_facet_raises(tmpdir):
    f = _save_and_load_cube_face(tmpdir, {"partitioner_type": "simple"})
    try:
        assemble(f('-') * dS)
    except InvalidMeshOverlapError:
        raised = True
    else:
        raised = False
    parallel_assert(raised)


@pytest.mark.parallel(nprocs=2)
def test_io_mesh_load_with_ridge_overlap_submesh_interior_facet(tmpdir):
    # Distribution parameters given to load_mesh make a new partition with their overlap.
    load_distribution_parameters = {
        "partitioner_type": "simple",
        "overlap_type": (DistributedMeshOverlapType.RIDGE, 1),
    }
    f = _save_and_load_cube_face(tmpdir, {"partitioner_type": "simple"}, load_distribution_parameters)
    assert np.isclose(assemble(f('-') * dS), 30. + 20. * np.sqrt(2.))
