import numpy as np
import pytest

from firedrake import *


@pytest.mark.parallel(2)
@pytest.mark.parametrize("redistribute", [True, False])
def test_redistributed_hierarchy(redistribute):
    mesh = UnitIntervalMesh(1)
    mh = MeshHierarchy(mesh, 1, redistribute=redistribute)
    assert mh[1].has_empty_rank == (not redistribute)


def _check_transfers(coarse, fine):
    Vc = FunctionSpace(coarse, "CG", 1)
    Vf = FunctionSpace(fine, "CG", 1)

    def affine(mesh):
        return sum(i*x for i, x in enumerate(SpatialCoordinate(mesh), 1))

    u = Function(Vc).interpolate(affine(coarse))
    v = Function(Vf)
    prolong(u, v)
    assert errornorm(affine(fine), v) < 1e-12

    w = TestFunction(Vf)
    r = assemble(conj(w) * dx)
    s = Cofunction(Vc.dual())
    restrict(r, s)
    assert np.isclose(assemble(action(s, u)), assemble(action(r, v)), rtol=1e-12, atol=1e-12)

    injected = Function(Vc)
    inject(v, injected)
    assert errornorm(u, injected) < 1e-12


@pytest.mark.parallel(4)
def test_uniform_hierarchy_no_empty_ranks():
    params = {"overlap_type": (DistributedMeshOverlapType.VERTEX, 1)}
    base = UnitSquareMesh(1, 1, distribution_parameters=params)
    mh = MeshHierarchy(base, 2)
    for coarse, fine in zip(mh[:-1], mh[1:]):
        assert not fine.has_empty_rank
        assert fine._distribution_parameters["overlap_type"] == params["overlap_type"]
        _check_transfers(coarse, fine)

        # The average of an affine field on the children equals its value
        # at the centroid of the coarse cell, including on a partition boundary.
        Qc = FunctionSpace(coarse, "DG", 0)
        Qf = FunctionSpace(fine, "DG", 0)
        u = Function(Qc).interpolate(SpatialCoordinate(coarse)[0])
        v = Function(Qf).interpolate(SpatialCoordinate(fine)[0])
        injected = Function(Qc)
        inject(v, injected)
        assert norm(u - injected) < 1e-12


@pytest.mark.parallel(3)
def test_adaptive_hierarchy_redistributes_empty_ranks():
    params = {"overlap_type": (DistributedMeshOverlapType.VERTEX, 1), "partitioner_type": "simple"}
    mesh = UnitSquareMesh(1, 1, distribution_parameters=params)
    assert mesh.has_empty_rank
    mh = MeshHierarchy(mesh)
    M = FunctionSpace(mesh, "DG", 0)
    eta = Function(M).interpolate(SpatialCoordinate(mesh)[0])
    fine = mh.adapt(eta, 0.75)
    assert not fine.has_empty_rank
    _check_transfers(mesh, fine)


@pytest.mark.parallel(4)
def test_redistribution_preserves_multigrid_levels():
    # The first refinement still has fewer cells than ranks. Both
    # refinements require redistribution within one multigrid level.
    mesh = UnitIntervalMesh(1)
    hierarchy = MeshHierarchy(mesh, 1, refinements_per_level=2)
    coarse, fine = hierarchy
    V = FunctionSpace(fine, "DG", 0)
    assert V.dim() == 4


@pytest.mark.parallel(4)
def test_transfers_across_redistributions():
    # Redistribute the first two refinements, then refine twice on the same partition.
    mesh = UnitIntervalMesh(1)
    hierarchy = MeshHierarchy(mesh, 1, refinements_per_level=4)
    coarse, fine = hierarchy
    _check_transfers(coarse, fine)


@pytest.mark.parallel(2)
def test_transfers_with_new_coordinates():
    mesh = UnitIntervalMesh(1)
    coarse, fine = MeshHierarchy(mesh, 1)
    coarse_coords = coarse.coordinates.copy(deepcopy=True)
    fine_coords = fine.coordinates.copy(deepcopy=True)
    coarse = Mesh(coarse_coords)
    fine = Mesh(fine_coords)
    _check_transfers(coarse, fine)
