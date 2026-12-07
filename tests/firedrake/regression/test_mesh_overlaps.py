from firedrake import *
from firedrake.mesh import DistributedMeshOverlapSpec
from firedrake.petsc import PETSc
from pyop3.mpi import COMM_WORLD
from pytest_mpi.parallel_assert import parallel_assert
import numpy as np
import pytest


@pytest.fixture(params=["NONE", "FACET", "VERTEX"])
def overlap_type(request):
    return getattr(DistributedMeshOverlapType, request.param)


@pytest.fixture
def overlap(overlap_type):
    if overlap_type == DistributedMeshOverlapType.NONE:
        return (overlap_type, 0)
    else:
        return (overlap_type, 1)


@pytest.fixture
def num_cells(overlap_type):
    if overlap_type == DistributedMeshOverlapType.NONE:
        return 4
    elif overlap_type == DistributedMeshOverlapType.FACET:
        return 6
    elif overlap_type == DistributedMeshOverlapType.VERTEX:
        return 7


@pytest.fixture(params=["flat", "refined"])
def mesh(request, overlap):
    if COMM_WORLD.rank == 0:
        if request.param == "refined":
            # Zero overlap distribution
            # +---+
            # |\ 1|
            # | \ |
            # |0 \|
            # +---+
            partition = ([1, 1], [0, 1])
        else:
            # Zero overlap distribution
            # +---+---+
            # |\ 1|\ 1|
            # | \ | \ |
            # |0 \|1 \|
            # +---+---+
            # |\ 0|\ 1|
            # | \ | \ |
            # |0 \|0 \|
            # +---+---+
            partition = ([4, 4], [0, 1, 2, 4, 3, 5, 6, 7])
    else:
        partition = (None, None)

    params = {"partition": partition,
              "overlap_type": overlap}
    if request.param == "refined":
        mesh = UnitSquareMesh(1, 1, reorder=False,
                              distribution_parameters=params)
        # Mesh hierarchy should inherit from mesh if no distribution
        # parameters are provided.
        mesh = MeshHierarchy(mesh, 1)[-1]
    else:
        mesh = UnitSquareMesh(2, 2, reorder=False,
                              distribution_parameters=params)
    return mesh


@pytest.mark.parallel(2)
def test_overlap(mesh, num_cells):
    assert mesh.num_cells() == num_cells


@pytest.mark.parallel(2)
def test_override_distribution_parameters(overlap):
    if COMM_WORLD.rank == 0:
        # Zero overlap distribution
        # +---+
        # |\ 1|
        # | \ |
        # |0 \|
        # +---+
        partition = ([1, 1], [0, 1])
    else:
        partition = (None, None)

    params = {"partition": partition,
              "overlap_type": overlap}
    mesh = UnitSquareMesh(1, 1, reorder=False,
                          distribution_parameters=params)
    # Mesh hierarchy should override distribution parameters from
    # coarse mesh if given.
    params = {"overlap_type": (DistributedMeshOverlapType.NONE, 0)}
    fine_mesh = MeshHierarchy(mesh, 1, distribution_parameters=params)[-1]

    if overlap[0] == DistributedMeshOverlapType.NONE:
        assert mesh.num_cells() == 1
    else:
        assert mesh.num_cells() == 2

    assert fine_mesh.num_cells() == 4


@pytest.mark.parallel(nprocs=2)
@pytest.mark.parametrize("reorder", [False, True])
def test_submesh_distribution_parameters(overlap, reorder):
    # Test that mesh._distribution_parameters and mesh._did_reordering
    # are propagated
    partition = True
    params = {"partition": partition,
              "overlap_type": overlap}
    mesh = UnitSquareMesh(2, 2, reorder=reorder,
                          distribution_parameters=params)
    orig_params = mesh._distribution_parameters
    did_reordering = mesh._did_reordering
    assert did_reordering == reorder

    x, *_ = SpatialCoordinate(mesh)
    DG0 = FunctionSpace(mesh, "DG", 0)
    ind = Function(DG0).interpolate(conditional(lt(x, 0.5), 1, 0))
    label = 111
    rmesh = RelabeledMesh(mesh, [ind], [label])
    assert rmesh._distribution_parameters == orig_params
    assert rmesh._did_reordering == did_reordering

    dim = mesh.topological_dimension
    submesh = Submesh(rmesh, dim, label)
    assert submesh._distribution_parameters == orig_params
    assert submesh._did_reordering == did_reordering


NONE = DistributedMeshOverlapType.NONE
FACET = DistributedMeshOverlapType.FACET
RIDGE = DistributedMeshOverlapType.RIDGE
VERTEX = DistributedMeshOverlapType.VERTEX
MANUAL = DistributedMeshOverlapType.MANUAL


@pytest.mark.parametrize("overlap,codim,expected", [
    ((NONE, 0), 0, (NONE, 0)),
    ((NONE, 0), 1, (NONE, 0)),
    ((NONE, 0), 2, (NONE, 0)),
    ((FACET, 1), 0, (FACET, 1)),
    ((FACET, 1), 1, (NONE, 0)),
    ((FACET, 1), 2, (NONE, 0)),
    ((RIDGE, 1), 0, (RIDGE, 1)),
    ((RIDGE, 1), 1, (FACET, 1)),
    ((RIDGE, 1), 2, (NONE, 0)),
    ((VERTEX, 1), 0, (VERTEX, 1)),
    ((VERTEX, 1), 1, (VERTEX, 1)),
    ((VERTEX, 1), 2, (VERTEX, 1)),
    ((MANUAL, 0), 0, (MANUAL, 0)),
    ((MANUAL, 0), 1, (MANUAL, 0)),
    ((MANUAL, 0), 2, (MANUAL, 0)),
])
def test_overlap_spec_for_codim(overlap, codim, expected):
    assert DistributedMeshOverlapSpec(*overlap).for_codim(codim) == DistributedMeshOverlapSpec(*expected)


@pytest.mark.parametrize("overlap,expected", [
    ((NONE, 0), False),
    ((FACET, 0), False),
    ((RIDGE, 0), False),
    ((FACET, 1), True),
    ((RIDGE, 1), True),
    ((VERTEX, 1), True),
    ((FACET, 2), True),
    ((MANUAL, 0), False),
])
def test_overlap_spec_at_least_facet(overlap, expected):
    assert (DistributedMeshOverlapSpec(FACET, 1) <= DistributedMeshOverlapSpec(*overlap)) == expected


@pytest.mark.parametrize("overlap", [(RIDGE, 1), DistributedMeshOverlapSpec(RIDGE, 1)])
def test_partition_overlap_from_distribution_parameters(overlap):
    mesh = UnitSquareMesh(2, 2, distribution_parameters={"overlap_type": overlap})
    assert mesh.partition_overlap == DistributedMeshOverlapSpec(RIDGE, 1)


@pytest.mark.parallel([1, 2])
def test_asm_star_with_ridge_overlap():
    mesh = UnitSquareMesh(8, 8, distribution_parameters={"overlap_type": (RIDGE, 1)})
    V = FunctionSpace(mesh, "CG", 1)
    u, v = TrialFunction(V), TestFunction(V)
    a = inner(grad(u), grad(v)) * dx
    L = v * dx
    bcs = DirichletBC(V, 0, "on_boundary")
    u_lu = Function(V)
    solve(a == L, u_lu, bcs=bcs, solver_parameters={"ksp_type": "preonly", "pc_type": "lu"})
    u_asm = Function(V)
    solve(a == L, u_asm, bcs=bcs, solver_parameters={
        "ksp_type": "cg",
        "ksp_rtol": 1e-12,
        "pc_type": "python",
        "pc_python_type": "firedrake.ASMStarPC",
    })
    assert errornorm(u_lu, u_asm) < 1e-8


@pytest.mark.parallel([2, 3])
def test_interior_facet_none_overlap_raises():
    mesh = UnitSquareMesh(4, 4, distribution_parameters={"overlap_type": (NONE, 0)})
    try:
        assemble(Constant(1) * dS(domain=mesh))
    except InvalidMeshOverlapError:
        raised = True
    else:
        raised = False
    parallel_assert(raised)


def _overlapped_square_mesh(overlap):
    # A 4 x 4 quadrilateral mesh of the unit square that PETSc distributes and
    # overlaps before Firedrake gets it.
    plex = PETSc.DMPlex().createBoxMesh((4, 4), simplex=False, comm=COMM_WORLD)
    plex.distribute()
    plex.distributeOverlap(1)
    return Mesh(plex, distribution_parameters={"partition": False, "overlap_type": overlap})


def _interior_edge_integral(mesh):
    x, y = SpatialCoordinate(mesh)
    f = Function(FunctionSpace(mesh, "DG", 1)).interpolate(1 + x + 2*y)
    return assemble(f('-') * dS)


@pytest.mark.parallel([1, 2, 3])
def test_manual_overlap_interior_facet():
    mesh = _overlapped_square_mesh((MANUAL, 0))
    # The integral of 1 + x + 2y over the lines x = a and y = a, for a = 1/4, 1/2, 3/4.
    assert np.isclose(_interior_edge_integral(mesh), 15.)


@pytest.mark.parallel([2, 3])
def test_none_overlap_on_overlapped_plex_raises():
    mesh = _overlapped_square_mesh((NONE, 0))
    try:
        _interior_edge_integral(mesh)
    except InvalidMeshOverlapError:
        raised = True
    else:
        raised = False
    parallel_assert(raised)


@pytest.mark.parallel([1, 2])
def test_manual_overlap_mesh_hierarchy_interior_facet():
    mesh = _overlapped_square_mesh((MANUAL, 0))
    fine = MeshHierarchy(mesh, 1)[-1]
    # The integral of 1 + x + 2y over the lines x = a and y = a, for a = 1/8, ..., 7/8.
    assert np.isclose(_interior_edge_integral(fine), 35.)


@pytest.mark.parametrize("distribution_parameters", [
    {"partition": False, "overlap_type": (MANUAL, 1)},
    {"overlap_type": (MANUAL, 0)},
])
def test_manual_overlap_invalid_parameters_raise(distribution_parameters):
    with pytest.raises(ValueError):
        UnitSquareMesh(2, 2, distribution_parameters=distribution_parameters)


def test_manual_overlap_mesh_hierarchy_raises():
    mesh = UnitSquareMesh(2, 2)
    with pytest.raises(ValueError):
        MeshHierarchy(mesh, 1, distribution_parameters={"overlap_type": (MANUAL, 0)})
