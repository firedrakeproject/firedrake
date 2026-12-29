from os.path import abspath, dirname, join

import numpy as np
import pytest

import finat
import pyop3 as op3

from firedrake import *


cwd = abspath(dirname(__file__))


@pytest.mark.parallel(2)
def test_submesh_assign_function_3_quads_2_processes():
    # mesh
    # rank 0:
    # 4---12----6---15---(8)-(18)-(10)
    # |         |         |         |
    # 11   0   13    1  (17)  (2) (19)
    # |         |         |         |
    # 3---14----5---16---(7)-(20)--(9)
    # rank 1:
    #          (7)-(13)---3----9----5
    #           |         |         |
    #          (12) (1)   8    0   10
    #           |         |         |    plex points
    #          (6)-(14)---2---11----4    () = ghost
    left = 111
    right = 222
    middle = 111222
    mesh = RectangleMesh(
        3, 1, 3., 1., quadrilateral=True, distribution_parameters={"partitioner_type": "simple"},
    )
    dim = mesh.topological_dimension
    x, _ = SpatialCoordinate(mesh)
    DG0 = FunctionSpace(mesh, "DG", 0)
    f_l = Function(DG0).interpolate(conditional(x < 2.0, 1, 0))
    f_r = Function(DG0).interpolate(conditional(x > 1.0, 1, 0))
    f_m = Function(DG0).interpolate(conditional(And(x < 2.0, x > 1.0), 1, 0))
    mesh = RelabeledMesh(mesh, [f_l, f_r, f_m], [left, right, middle])
    mesh_l = Submesh(mesh, dim, left)
    mesh_r = Submesh(mesh, dim, right)
    V = VectorFunctionSpace(mesh, "CG", 1)
    V_l = VectorFunctionSpace(mesh_l, "CG", 1)
    V_r = VectorFunctionSpace(mesh_r, "CG", 1)
    # Test various combinations.
    x = SpatialCoordinate(mesh)
    f = Function(V).assign(mesh_l.coordinates, allow_missing_dofs=True)
    e = sqrt(assemble(inner(f - x, f - x) * dx(left)))
    assert abs(e) < 1.e-15
    x = SpatialCoordinate(mesh)
    f = Function(V).assign(mesh_r.coordinates, allow_missing_dofs=True)
    e = sqrt(assemble(inner(f - x, f - x) * dx(right)))
    assert abs(e) < 1.e-15
    x = SpatialCoordinate(mesh_l)
    f = Function(V_l).assign(mesh.coordinates)
    e = sqrt(assemble(inner(f - x, f - x) * dx(left)))
    assert abs(e) < 1.e-15
    x = SpatialCoordinate(mesh_r)
    f = Function(V_r).assign(mesh.coordinates)
    e = sqrt(assemble(inner(f - x, f - x) * dx(right)))
    assert abs(e) < 1.e-15
    x = SpatialCoordinate(mesh_r)
    f = Function(V_r).assign(mesh_l.coordinates, allow_missing_dofs=True)
    e = sqrt(assemble(inner(f - x, f - x) * dx(middle)))
    assert abs(e) < 1.e-15
    x = SpatialCoordinate(mesh_l)
    f = Function(V_l).assign(mesh_r.coordinates, allow_missing_dofs=True)
    e = sqrt(assemble(inner(f - x, f - x) * dx(middle)))
    assert abs(e) < 1.e-15


@pytest.mark.parallel(2)
def test_submesh_assign_function_2_quads_2_processes_no_overlap():
    # mesh
    # rank 0:
    # 2----6---(4)
    # |         |
    # 5    0   (7)
    # |         |
    # 1----8---(3)
    # rank 1:
    #           2----6----4
    #           |         |
    #           5    0    7
    #           |         |    plex points
    #           1----8----3    () = ghost
    left = 111
    right = 222
    distribution_parameters = {
        "overlap_type": (DistributedMeshOverlapType.NONE, 0),
        "partitioner_type": "simple",
    }
    mesh = RectangleMesh(
        2, 1, 2., 1., quadrilateral=True, distribution_parameters=distribution_parameters,
    )
    dim = mesh.topological_dimension
    x, _ = SpatialCoordinate(mesh)
    DG0 = FunctionSpace(mesh, "DG", 0)
    f_l = Function(DG0).interpolate(conditional(x < 1.0, 1, 0))
    f_r = Function(DG0).interpolate(conditional(x > 1.0, 1, 0))
    mesh = RelabeledMesh(mesh, [f_l, f_r], [left, right])
    mesh_l = Submesh(mesh, dim, left)
    mesh_r = Submesh(mesh, dim, right)
    elem = mesh.ufl_coordinate_element()
    V = FunctionSpace(mesh, elem)
    # Test various combinations.
    x = SpatialCoordinate(mesh)
    f = Function(V).assign(mesh_r.coordinates, allow_missing_dofs=True)
    e = sqrt(assemble(inner(f - x, f - x) * dx(right)))
    assert abs(e) < 1.e-15
    x = SpatialCoordinate(mesh)
    f = Function(V).assign(mesh_l.coordinates, allow_missing_dofs=True)
    e = sqrt(assemble(inner(f - x, f - x) * dx(left)))
    assert abs(e) < 1.e-15


@pytest.mark.parallel(8)
@pytest.mark.parametrize('simplex', [True, False])
@pytest.mark.parametrize('distribution_parameters', [None, {"overlap_type": (DistributedMeshOverlapType.NONE, 0)}])
def test_submesh_assign_function_unstructured_8_processes(simplex, distribution_parameters):
    if not simplex and distribution_parameters == {"overlap_type": (DistributedMeshOverlapType.NONE, 0)}:
        pytest.skip(reason="quad orientation bug; see https://github.com/firedrakeproject/firedrake/issues/4476")
    left = 111
    right = 222
    middle = 111222
    if simplex:
        mesh_file = join(cwd, "..", "..", "..", "docs", "notebooks/stokes-control.msh")
        mesh = Mesh(mesh_file, distribution_parameters=distribution_parameters)
        x, _ = SpatialCoordinate(mesh)
        DG0 = FunctionSpace(mesh, "DP", 0)
        f_l = Function(DG0).interpolate(conditional(x < 15., 1, 0))
        f_r = Function(DG0).interpolate(conditional(x > 7., 1, 0))
        f_m = Function(DG0).interpolate(conditional(And(x < 15., x > 7.), 1, 0))
        mesh = RelabeledMesh(mesh, [f_l, f_r, f_m], [left, right, middle])
        elem = finat.ufl.FiniteElement("RT", mesh.ufl_cell(), 2)
    else:
        mesh = Mesh(join(cwd, "..", "meshes", "unitsquare_unstructured_quadrilaterals.msh"), distribution_parameters=distribution_parameters)
        x, _ = SpatialCoordinate(mesh)
        DG0 = FunctionSpace(mesh, "DQ", 0)
        f_l = Function(DG0).interpolate(conditional(x < .75, 1, 0))
        f_r = Function(DG0).interpolate(conditional(x > .50, 1, 0))
        f_m = Function(DG0).interpolate(conditional(And(x < .75, x > .50), 1, 0))
        mesh = RelabeledMesh(mesh, [f_l, f_r, f_m], [left, right, middle])
        elem = finat.ufl.FiniteElement("RTCF", mesh.ufl_cell(), 2)
    dim = mesh.topological_dimension
    mesh_l = Submesh(mesh, dim, left)
    mesh_r = Submesh(mesh, dim, right)
    V = FunctionSpace(mesh, elem)
    V_l = FunctionSpace(mesh_l, elem)
    V_r = FunctionSpace(mesh_r, elem)
    f = Function(V).project(mesh.coordinates, solver_parameters={"ksp_rtol": 1.e-16})
    f_l = Function(V_l).project(mesh_l.coordinates, solver_parameters={"ksp_rtol": 1.e-16})
    f_r = Function(V_r).project(mesh_r.coordinates, solver_parameters={"ksp_rtol": 1.e-16})
    A_l = assemble(Constant(1.) * dx(domain=mesh_l))
    A_r = assemble(Constant(1.) * dx(domain=mesh_r))
    A_m = assemble(Constant(1.) * dx(domain=mesh, subdomain_id=middle))
    # Test various combinations.
    x = SpatialCoordinate(mesh)
    f_ = Function(V).assign(f_l, allow_missing_dofs=True)
    e = sqrt(assemble(inner(f_ - x, f_ - x) * dx(left)))
    assert abs(e) / A_l < 1.e-14
    x = SpatialCoordinate(mesh)
    f_ = Function(V).assign(f_r, allow_missing_dofs=True)
    e = sqrt(assemble(inner(f_ - x, f_ - x) * dx(right)))
    assert abs(e) / A_r < 1.e-14
    x = SpatialCoordinate(mesh_l)
    f_ = Function(V_l).assign(f)
    e = sqrt(assemble(inner(f_ - x, f_ - x) * dx(left)))
    assert abs(e) / A_l < 1.e-14
    x = SpatialCoordinate(mesh_r)
    f_ = Function(V_r).assign(f)
    e = sqrt(assemble(inner(f_ - x, f_ - x) * dx(right)))
    assert abs(e) / A_r < 1.e-14
    x = SpatialCoordinate(mesh_l)
    f_ = Function(V_l).assign(f_r, allow_missing_dofs=True)
    e = sqrt(assemble(inner(f_ - x, f_ - x) * dx(middle)))
    assert abs(e) / A_m < 1.e-14
    x = SpatialCoordinate(mesh_r)
    f_ = Function(V_r).assign(f_l, allow_missing_dofs=True)
    e = sqrt(assemble(inner(f_ - x, f_ - x) * dx(middle)))
    assert abs(e) / A_m < 1.e-14


@pytest.mark.parallel(2)
def test_submesh_assign_function_subset_3_quads_2_processes():
    left = 111
    right = 222
    middle = 111222
    leftleft = 111111
    rightright = 222222
    mesh = RectangleMesh(
        3, 1, 3., 1., quadrilateral=True, distribution_parameters={"partitioner_type": "simple"},
    )
    dim = mesh.topological_dimension
    x, _ = SpatialCoordinate(mesh)
    DG0 = FunctionSpace(mesh, "DG", 0)
    f_l = Function(DG0).interpolate(conditional(x < 2.0, 1, 0))
    f_r = Function(DG0).interpolate(conditional(x > 1.0, 1, 0))
    f_m = Function(DG0).interpolate(conditional(And(x < 2.0, x > 1.0), 1, 0))
    f_ll = Function(DG0).interpolate(conditional(x < 1.0, 1, 0))
    f_rr = Function(DG0).interpolate(conditional(x > 2.0, 1, 0))
    mesh = RelabeledMesh(mesh, [f_l, f_r, f_m, f_ll, f_rr], [left, right, middle, leftleft, rightright])
    mesh_l = Submesh(mesh, dim, left)
    mesh_r = Submesh(mesh, dim, right)
    V = VectorFunctionSpace(mesh, "CG", 3)
    V_l = VectorFunctionSpace(mesh_l, "CG", 3)
    V_r = VectorFunctionSpace(mesh_r, "CG", 3)
    f = Function(V).interpolate(SpatialCoordinate(mesh))
    f_l = Function(V_l).interpolate(SpatialCoordinate(mesh_l))
    f_r = Function(V_r).interpolate(SpatialCoordinate(mesh_r))
    # Test assign on the left two cells.
    # -- mesh_l -> mesh
    subset_indices = np.flatnonzero(f.dat.data_ro_with_halos[:, 0] < 1.001)
    subset = op3.Slice("nodes", {None: subset_indices})
    x = SpatialCoordinate(mesh)
    f_ = Function(V).interpolate(2 * x)
    f_.assign(f_l, subset=subset)
    e = sqrt(assemble(inner(f_ - 2 * x, f_ - 2 * x) * dx(rightright)))
    assert abs(e) < 1.e-14
    e = sqrt(assemble(inner(f_ - x, f_ - x) * dx(leftleft)))
    assert abs(e) < 1.e-14
    # -- mesh -> mesh_l
    subset_indices = np.flatnonzero(f_l.dat.data_ro_with_halos[:, 0] < 1.001)
    subset = op3.Slice("nodes", {None: subset_indices})
    x = SpatialCoordinate(mesh_l)
    f_ = Function(V_l).interpolate(2 * x)
    f_.assign(f, subset=subset)
    e = sqrt(assemble(inner(f_ - x, f_ - x) * dx(leftleft)))
    assert abs(e) < 1.e-14
    # Test assign on the right two cells.
    # -- mesh_r -> mesh
    subset_indices = np.flatnonzero(f.dat.data_ro_with_halos[:, 0] > 1.999)
    subset = op3.Slice("nodes", {None: subset_indices})
    x = SpatialCoordinate(mesh)
    f_ = Function(V).interpolate(2 * x)
    f_.assign(f_r, subset=subset)
    e = sqrt(assemble(inner(f_ - 2 * x, f_ - 2 * x) * dx(leftleft)))
    assert abs(e) < 1.e-14
    e = sqrt(assemble(inner(f_ - x, f_ - x) * dx(rightright)))
    assert abs(e) < 1.e-14
    # -- mesh -> mesh_r
    subset_indices = np.flatnonzero(f_r.dat.data_ro_with_halos[:, 0] > 1.999)
    subset = op3.Slice("nodes", {None: subset_indices})
    x = SpatialCoordinate(mesh_r)
    f_ = Function(V_r).interpolate(2 * x)
    f_.assign(f, subset=subset)
    e = sqrt(assemble(inner(f_ - x, f_ - x) * dx(rightright)))
    assert abs(e) < 1.e-14


@pytest.mark.parallel(2)
def test_submesh_assign_cofunction_3_quads_2_processes():
    # mesh
    # rank 0:
    # 4---12----6---15---(8)-(18)-(10)
    # |         |         |         |
    # 11   0   13    1  (17)  (2) (19)
    # |         |         |         |
    # 3---14----5---16---(7)-(20)--(9)
    # rank 1:
    #          (7)-(13)---3----9----5
    #           |         |         |
    #          (12) (1)   8    0   10
    #           |         |         |    plex points
    #          (6)-(14)---2---11----4    () = ghost
    left = 111
    right = 222
    middle = 111222
    mesh = RectangleMesh(
        3, 1, 3., 1., quadrilateral=True, distribution_parameters={"partitioner_type": "simple"},
    )
    dim = mesh.topological_dimension
    x, _ = SpatialCoordinate(mesh)
    DG0 = FunctionSpace(mesh, "DG", 0)
    f_l = Function(DG0).interpolate(conditional(x < 2.0, 1, 0))
    f_r = Function(DG0).interpolate(conditional(x > 1.0, 1, 0))
    f_m = Function(DG0).interpolate(conditional(And(x < 2.0, x > 1.0), 1, 0))
    mesh = RelabeledMesh(mesh, [f_l, f_r, f_m], [left, right, middle])
    mesh_l = Submesh(mesh, dim, left)
    mesh_r = Submesh(mesh, dim, right)
    V = VectorFunctionSpace(mesh, "CG", 1)
    V_l = VectorFunctionSpace(mesh_l, "CG", 1)
    V_r = VectorFunctionSpace(mesh_r, "CG", 1)
    v = TestFunction(V)
    v_l = TestFunction(V_l)
    v_r = TestFunction(V_r)
    coords = Function(V).interpolate(SpatialCoordinate(mesh))
    coords_l = Function(V_l).interpolate(SpatialCoordinate(mesh_l))
    coords_r = Function(V_r).interpolate(SpatialCoordinate(mesh_r))
    cof = assemble(inner(SpatialCoordinate(mesh), v) * dx)
    cof_l = assemble(inner(SpatialCoordinate(mesh_l), v_l) * dx)
    cof_r = assemble(inner(SpatialCoordinate(mesh_r), v_r) * dx)
    # Test assign on the left two cells.
    # -- mesh_l -> mesh
    cof_ = Cofunction(V.dual()).assign(cof_l, allow_missing_dofs=True)
    subset_indices = np.where(coords.dat.data_ro_with_halos[:, 0] < 1.001)
    assert np.allclose(cof_.dat.data_ro_with_halos[subset_indices], cof.dat.data_ro_with_halos[subset_indices])
    # -- mesh -> mesh_l
    cof_ = Cofunction(V_l.dual()).assign(cof)
    subset_indices = np.where(coords_l.dat.data_ro_with_halos[:, 0] < 1.001)
    assert np.allclose(cof_.dat.data_ro_with_halos[subset_indices], cof_l.dat.data_ro_with_halos[subset_indices])
    # Test assign on the right two cells.
    # -- mesh_r -> mesh
    cof_ = Cofunction(V.dual()).assign(cof_r, allow_missing_dofs=True)
    subset_indices = np.where(coords.dat.data_ro_with_halos[:, 0] > 1.999)
    assert np.allclose(cof_.dat.data_ro_with_halos[subset_indices], cof.dat.data_ro_with_halos[subset_indices])
    # -- mesh -> mesh_r
    cof_ = Cofunction(V_r.dual()).assign(cof)
    subset_indices = np.where(coords_r.dat.data_ro_with_halos[:, 0] > 1.999)
    assert np.allclose(cof_.dat.data_ro_with_halos[subset_indices], cof_r.dat.data_ro_with_halos[subset_indices])


@pytest.mark.parametrize("quadrilateral,family,degree", [
    (False, "CG", 3),
    (False, "RT", 2),
    (False, "N1curl", 1),
    (True, "CG", 2),
    (True, "RTCF", 1),
])
@pytest.mark.parallel([1, 3])
def test_submesh_assign_function_redistributed(quadrilateral, family, degree):
    mesh = UnitSquareMesh(4, 4, quadrilateral=quadrilateral)
    submesh = Submesh(mesh, redistribute=True)
    V = FunctionSpace(mesh, family, degree)
    W = FunctionSpace(submesh, family, degree)

    def field(domain):
        x, y = SpatialCoordinate(domain)
        return as_vector([sin(x), cos(3*y)]) if V.value_size > 1 else sin(x)*cos(3*y)

    # Independent interpolation detects orientation errors that a round
    # trip through two inverse permutations would hide.
    f = Function(V).interpolate(field(mesh))
    g = Function(W).assign(f)
    assert norm(g - Function(W).interpolate(field(submesh))) < 1e-12
    assert norm(Function(V).assign(g) - f) < 1e-12
    v = TestFunction(W)
    r = assemble(inner(field(submesh), v) * dx)
    s = Cofunction(V.dual()).assign(r)
    assert np.isclose(assemble(action(s, f)), assemble(action(r, g)))


@pytest.fixture
def marked_mesh():
    mesh = UnitSquareMesh(4, 2)
    x, _ = SpatialCoordinate(mesh)
    DG0 = FunctionSpace(mesh, "DG", 0)
    marker = Function(DG0).interpolate(conditional(x < 0.5, 1, 0))
    mesh.mark_entities(marker, 7)
    return mesh


@pytest.mark.parallel([1, 3])
@pytest.mark.parametrize("family,degree", [("CG", 2), ("RT", 1)])
def test_submesh_assign_function_redistributed_subdomain(marked_mesh, family, degree):
    mesh = marked_mesh
    x, y = SpatialCoordinate(mesh)
    submesh = Submesh(mesh, subdomain_id=7, redistribute=True)
    V = FunctionSpace(mesh, family, degree)
    W = FunctionSpace(submesh, family, degree)
    f = Function(V).interpolate(as_vector([x, y]) if V.value_size > 1 else x + y)
    g = Function(W).assign(2*f)
    with pytest.raises(ValueError, match="allow_missing_dofs"):
        Function(V).assign(g)
    h = Function(V).assign(f)
    h.assign(g, allow_missing_dofs=True)
    assert abs(assemble(inner(h - 2*f, h - 2*f) * dx(7))) < 1e-12
    # Assigning the original values must restore the entire field, including
    # the nodes outside the submesh that neither assignment can change.
    h.assign(Function(W).assign(f), allow_missing_dofs=True)
    assert norm(h - f) < 1e-12


@pytest.mark.parallel([1, 3])
def test_redistributed_subset_assignment():
    mesh = UnitSquareMesh(3, 3)
    submesh = Submesh(mesh, redistribute=True)
    W = VectorFunctionSpace(submesh, "CG", 1)
    x = SpatialCoordinate(submesh)
    g = Function(W).interpolate(x)
    subset = np.flatnonzero(g.dat.data_ro_with_halos[:, 0] < 0.5)
    g.assign(2 * mesh.coordinates, subset=subset)
    expected = Function(W).interpolate(conditional(x[0] < 0.5, 2*x, x))
    assert norm(g - expected) < 1e-12


@pytest.mark.parallel([1, 3])
@pytest.mark.parametrize("redistribute", [False, True])
def test_submesh_assign_composed_restrictions(marked_mesh, redistribute):
    mesh = marked_mesh
    x, y = SpatialCoordinate(mesh)
    submesh = Submesh(mesh, subdomain_id=7, redistribute=redistribute)
    V = FunctionSpace(mesh, "CG", 3)
    F = FunctionSpace(submesh, V.ufl_element()["facet"])
    W = RestrictedFunctionSpace(F, boundary_set={1})
    f = Function(V).interpolate(x + 2*y)
    g = Function(W).assign(f)
    u, v = SpatialCoordinate(submesh)
    expected = Function(W).interpolate(u + 2*v)
    assert norm(g - expected) < 1e-12


@pytest.mark.parallel([1, 3])
def test_submesh_assign_complementary_restrictions(marked_mesh):
    mesh = marked_mesh
    x, y = SpatialCoordinate(mesh)
    submesh = Submesh(mesh, subdomain_id=7, redistribute=True)
    u, v = SpatialCoordinate(submesh)
    V = FunctionSpace(mesh, "CG", 3)
    I = FunctionSpace(submesh, V.ufl_element()["interior"])
    F = FunctionSpace(submesh, V.ufl_element()["facet"])
    interior = Function(I).interpolate(3 * (u + v))
    facet = Function(F).interpolate(2 * (u + v))
    target = Function(V).assign(-1)
    target.assign(2 * interior + 3 * facet + Constant(1), allow_missing_dofs=True)
    expected = Function(V).interpolate(conditional(x <= 0.5, 6 * (x + y) + 1, -1))
    assert norm(target - expected) < 1e-12


@pytest.mark.parallel([1, 3])
def test_submesh_assign_cell_subset_redistributed(marked_mesh):
    mesh = marked_mesh
    x, y = SpatialCoordinate(mesh)
    submesh = Submesh(mesh, subdomain_id=7, redistribute=True)
    V = FunctionSpace(mesh, "CG", 2)
    W = FunctionSpace(submesh, "CG", 2)
    u, v = SpatialCoordinate(submesh)
    source = Function(W).interpolate(u + v)
    target = Function(V).assign(-1)
    target.assign(2 * source, subset=mesh.iter("cell", 7))
    expected = Function(V).interpolate(conditional(x <= 0.5, 2 * (x + y), -1))
    assert norm(target - expected) < 1e-12
