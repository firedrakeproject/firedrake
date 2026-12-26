import pytest
import numpy as np
from mpi4py import MPI
from firedrake import *
from firedrake.cython import mgimpl
from firedrake.mg.utils import split_unrefined_nodes


def corner_adaptive_hierarchy(base, nlevels):
    mh = MeshHierarchy(base)
    for l in range(nlevels):
        mesh = mh[-1]
        x = SpatialCoordinate(mesh)
        M = FunctionSpace(mesh, "DG", 0)
        m = Function(M, name="marker")
        m.interpolate(conditional(sum(x) < 2**(-l+1), 1, 0))
        mh.add_mesh(mesh.refine_marked_elements(m))
    return mh


def _linear_expr(mesh):
    """A linear expression in the mesh's spatial coordinates, generalizing
    ``x + 2*y`` to any dimension (``x + 2*y + 3*z`` in 3D, etc.)."""
    x = SpatialCoordinate(mesh)
    weights = Constant(list(range(1, mesh.geometric_dimension + 1)))
    return dot(weights, x)


@pytest.fixture(params=[
    "firedrake-square",
    "firedrake-cube",
    pytest.param("netgen-square", marks=pytest.mark.skipnetgen),
    pytest.param("netgen-cube", marks=pytest.mark.skipnetgen),
])
def coarse_mesh(request):
    dparams = {"overlap_type": (DistributedMeshOverlapType.VERTEX, 1)}
    mesher = request.param
    # Big enough that refining part of it leaves untouched cells behind, and
    # that a coarse cell's child count varies widely across the mesh.
    if mesher == "firedrake-square":
        return UnitSquareMesh(4, 4, distribution_parameters=dparams)
    elif mesher == "firedrake-cube":
        return UnitCubeMesh(2, 2, 2, distribution_parameters=dparams)
    elif mesher == "netgen-square":
        from netgen.occ import WorkPlane, OCCGeometry
        wp = WorkPlane()
        wp.Rectangle(1, 1)
        face = wp.Face()
        geo = OCCGeometry(face, dim=2)
        ngmesh = geo.GenerateMesh(maxh=0.5)
        return Mesh(ngmesh, distribution_parameters=dparams)
    elif mesher == "netgen-cube":
        from netgen.occ import Box, OCCGeometry, Pnt
        cube = Box(Pnt(0, 0, 0), Pnt(1, 1, 1))
        geo = OCCGeometry(cube, dim=3)
        ngmesh = geo.GenerateMesh(maxh=0.5)
        return Mesh(ngmesh, distribution_parameters=dparams)
    else:
        raise NotImplementedError(f"Unrecognized mesher {mesher}")


@pytest.fixture
def mh(coarse_mesh):
    return corner_adaptive_hierarchy(coarse_mesh, nlevels=2)


def test_refine_marked_elements_populates_cell_maps(coarse_mesh):
    mesh = coarse_mesh
    mh = MeshHierarchy(mesh)

    M = FunctionSpace(mesh, "DG", 0)
    markers = Function(M)
    markers.dat.data_wo[0] = 1

    refined_mesh = mesh.refine_marked_elements(markers)
    mh.add_mesh(refined_mesh)

    coarse_to_fine = mh.coarse_to_fine_cells[0]
    fine_to_coarse = mh.fine_to_coarse_cells[1]

    assert coarse_to_fine.shape[0] == mesh.cells.owned.local_size
    assert fine_to_coarse.shape == (refined_mesh.cells.owned.local_size, 1)
    assert (fine_to_coarse >= -1).all()
    assert (fine_to_coarse >= 0).any()
    assert (coarse_to_fine >= 0).any()
    for coarse_cell, fine_cells in enumerate(coarse_to_fine):
        fine_cells = fine_cells[(fine_cells >= 0) & (fine_cells < fine_to_coarse.shape[0])]
        if fine_cells.size:
            assert (fine_to_coarse[fine_cells, 0] == coarse_cell).all()


def test_refine_marked_elements_is_local():
    # Regression test: dm_plex_transform_type=refine_sbr must actually reach
    # PETSc's options database. If it doesn't, dm.adaptLabel() silently
    # falls back to unconditional uniform refinement of every cell,
    # regardless of marking.
    nx = 8
    mesh = UnitSquareMesh(nx, nx)
    ncoarse = mesh.cells.owned.local_size

    M = FunctionSpace(mesh, "DG", 0)
    markers = Function(M)
    markers.dat.data_wo[0] = 1

    refined_mesh = mesh.refine_marked_elements(markers)
    mh = MeshHierarchy(mesh)
    mh.add_mesh(refined_mesh)
    coarse_to_fine = mh.coarse_to_fine_cells[0]

    n_children = (coarse_to_fine >= 0).sum(axis=1)
    unmarked = np.ones(ncoarse, dtype=bool)
    unmarked[0] = False

    # refine_sbr's conforming closure may also split a handful of
    # neighbouring cells (to avoid hanging nodes), but with a marked region
    # this small, most of the mesh must be left untouched.
    assert (n_children[unmarked] == 1).sum() >= 0.5 * unmarked.sum()


@pytest.mark.parallel([1, 2])
def test_refine_marked_elements_repeats(coarse_mesh):
    """A marker value of n refines the marked cells n times, and the cell maps
    reach all the way from the original mesh to the n-times-refined one."""
    mesh = coarse_mesh
    ncells = {}
    max_children = {}
    for n in (1, 2):
        M = FunctionSpace(mesh, "DG", 0)
        markers = Function(M)
        markers.dat.data_wo[:1] = n

        refined_mesh = mesh.refine_marked_elements(markers)
        mh = MeshHierarchy(mesh)
        mh.add_mesh(refined_mesh)
        coarse_to_fine = mh.coarse_to_fine_cells[0]
        fine_to_coarse = mh.fine_to_coarse_cells[1]

        assert coarse_to_fine.shape[0] == mesh.cells.owned.local_size
        assert fine_to_coarse.shape == (refined_mesh.cells.owned.local_size, 1)
        for coarse_cell, fine_cells in enumerate(coarse_to_fine):
            fine_cells = fine_cells[(fine_cells >= 0) & (fine_cells < fine_to_coarse.shape[0])]
            assert (fine_to_coarse[fine_cells, 0] == coarse_cell).all()
        assert np.allclose(assemble(1*dx(refined_mesh)), assemble(1*dx(mesh)))

        ncells[n] = mesh.comm.allreduce(refined_mesh.cells.owned.local_size)
        max_children[n] = mesh.comm.allreduce(
            (coarse_to_fine >= 0).sum(axis=1).max(initial=0), op=MPI.MAX)

    # Each extra round bisects the marked cells again, so they gain both cells
    # overall and descendants of the cell they came from.
    assert ncells[2] > ncells[1]
    assert max_children[2] > max_children[1]


@pytest.mark.parallel([1, 2])
@pytest.mark.parametrize("right", [0, 1, 2])
def test_refine_marked_elements_coarsens_left_half(right):
    """Compare local coarsening with direct refinement of the other half."""
    mesh = UnitSquareMesh(4, 4)
    M = FunctionSpace(mesh, "DG", 0)
    fine = mesh.refine_marked_elements(Function(M).assign(1))
    x = SpatialCoordinate(fine)
    F = FunctionSpace(fine, "DG", 0)
    markers = Function(F).interpolate(conditional(x[0] < 0.5, -1, right))
    adapted = fine.refine_marked_elements(markers)

    x = SpatialCoordinate(mesh)
    markers = Function(M).interpolate(conditional(x[0] < 0.5, 0, 1 + min(right, 1)))
    expected = mesh.refine_marked_elements(markers)

    def cell_moment(m):
        # Sum the x-coordinates of the cell centroids to distinguish the two halves.
        x = SpatialCoordinate(m)
        return assemble(x[0] / CellVolume(m) * dx)

    assert np.isclose(cell_moment(adapted), cell_moment(expected))


@pytest.mark.parallel([1, 2])
def test_refine_marked_elements_undo_last_step(coarse_mesh):
    """Coarsening after two refinements in one call removes only the second."""
    M = FunctionSpace(coarse_mesh, "DG", 0)
    fine = coarse_mesh.refine_marked_elements(Function(M).assign(2))
    F = FunctionSpace(fine, "DG", 0)
    adapted = fine.refine_marked_elements(Function(F).assign(-1))
    expected = coarse_mesh.refine_marked_elements(Function(M).assign(1))
    A = FunctionSpace(adapted, "DG", 0)
    E = FunctionSpace(expected, "DG", 0)
    assert A.dim() == E.dim()


@pytest.mark.parallel([1, 2])
@pytest.mark.parametrize("family, degree", [("CG", 1), ("CG", 2), ("DG", 1), ("RT", 1), ("N1curl", 1)])
def test_transfer_to_coarsened_mesh(family, degree):
    """Transfers are exact in the space on both the coarsened and the refined cells."""
    def mark(mesh, expr):
        x, _ = SpatialCoordinate(mesh)
        return Function(FunctionSpace(mesh, "DG", 0)).interpolate(expr(x))

    base = UnitSquareMesh(6, 6)
    source = base.refine_marked_elements(mark(base, lambda x: conditional(lt(x, 0.6), 1, 0)))
    target = source.refine_marked_elements(
        mark(source, lambda x: conditional(lt(x, 0.3), -1, conditional(gt(x, 0.7), 1, 0))))
    hierarchy = MeshHierarchy(source)
    hierarchy.add_mesh(target)

    def exact(mesh):
        x, y = SpatialCoordinate(mesh)
        if family == "RT":
            expr = as_vector([1 + x, y])
        elif family == "N1curl":
            expr = as_vector([1 - y, x])
        else:
            expr = 1 + x - 2*y
        V = FunctionSpace(mesh, family, degree)
        return Function(V).project(expr, solver_parameters={"ksp_rtol": 1e-14})

    coarse = exact(source)
    fine = exact(target)
    prolonged = Function(fine.function_space())
    prolong(coarse, prolonged)
    assert errornorm(fine, prolonged) < 1e-10

    # Restriction is the adjoint of prolongation.
    residual = assemble(inner(fine, TestFunction(fine.function_space()))*dx)
    restricted = Cofunction(coarse.function_space().dual())
    restrict(residual, restricted)
    assert np.isclose(assemble(action(restricted, coarse)), assemble(action(residual, prolonged)), rtol=1e-10)

    injected = Function(coarse.function_space())
    if family == "DG":
        with pytest.raises(NotImplementedError):
            inject(fine, injected)
    else:
        inject(fine, injected)
        assert errornorm(coarse, injected) < 1e-10


def test_add_mesh_rejects_unrelated_mesh():
    """Cell maps are only meaningful relative to the mesh they were built
    against, so a mesh refined from anything but the finest level is refused
    rather than silently recorded with somebody else's maps."""
    mh = MeshHierarchy(UnitSquareMesh(2, 2))

    other = UnitSquareMesh(4, 4)
    assert other._adaptive_parent is None
    with pytest.raises(ValueError):
        mh.add_mesh(other)

    markers = Function(FunctionSpace(other, "DG", 0))
    markers.dat.data_wo[:1] = 1
    foreign = other.refine_marked_elements(markers)
    assert foreign._adaptive_parent is other
    with pytest.raises(ValueError):
        mh.add_mesh(foreign)


def test_hierarchy_rejects_partial_cell_maps():
    mesh = UnitSquareMesh(1, 1)
    with pytest.raises(ValueError, match="must be provided together"):
        HierarchyBase((mesh,), coarse_to_fine_cells={}, fine_to_coarse_cells=None)


@pytest.mark.parallel([1, 2])
def test_mesh_hierarchy_without_overlap_uses_local_point_maps():
    dparams = {"overlap_type": (DistributedMeshOverlapType.NONE, 0)}
    transformed = []
    mh = MeshHierarchy(
        UnitSquareMesh(4, 4, distribution_parameters=dparams),
        refinement_levels=1,
        distribution_parameters=dparams,
        callbacks=(lambda dm, level: None, lambda dm, level: transformed.append(dm)),
    )

    assert np.array_equal(
        mh.fine_to_coarse_points[1],
        mgimpl.transform_source_points(transformed[0]),
    )


@pytest.mark.parallel([1, 2, 4])
def test_adapt_basic():
    nx = 1
    base = UnitCubeMesh(nx, nx, nx)

    mh = corner_adaptive_hierarchy(base, nlevels=6)

    mesh = mh[-1]
    assert np.allclose(assemble(1*dx(mesh)), assemble(1*dx(base)))


def test_CG1_native_transfers(coarse_mesh):
    mesh = coarse_mesh
    mh = MeshHierarchy(mesh)

    M = FunctionSpace(mesh, "DG", 0)
    markers = Function(M)
    markers.dat.data_wo[0] = 1
    refined_mesh = mesh.refine_marked_elements(markers)
    mh.add_mesh(refined_mesh)

    assert (mh.coarse_to_fine_cells[0] < 0).any()

    V_coarse = FunctionSpace(mesh, "CG", 1)
    V_fine = FunctionSpace(refined_mesh, "CG", 1)
    expr_coarse = _linear_expr(mesh)
    expr_fine = _linear_expr(refined_mesh)

    u_coarse = Function(V_coarse).interpolate(expr_coarse)
    u_fine = Function(V_fine)
    prolong(u_coarse, u_fine)
    assert errornorm(expr_fine, u_fine) <= 1e-12

    u_fine_exact = Function(V_fine).interpolate(expr_fine)
    u_coarse_injected = Function(V_coarse)
    inject(u_fine_exact, u_coarse_injected)
    assert errornorm(expr_coarse, u_coarse_injected) <= 1e-12

    r_fine = assemble(conj(TestFunction(V_fine)) * dx)
    r_coarse = Cofunction(V_coarse.dual())
    restrict(r_fine, r_coarse)
    assert np.allclose(
        assemble(action(r_coarse, u_coarse)),
        assemble(action(r_fine, u_fine)),
        rtol=1e-12,
        atol=1e-12,
    )


def _assert_adapt_after_uniform_refinement(mh):
    """Adaptively refine the finest level of the uniformly-refined hierarchy
    ``mh`` by marking a single cell, and check that the cell maps of the level
    this adds are sane. Shared by the ``test_adapt_after_uniform_*refinement``
    tests, which only differ in how ``mh`` itself was built.
    """
    mesh = mh[-1]
    level = len(mh)

    M = FunctionSpace(mesh, "DG", 0)
    markers = Function(M)
    # Slice rather than index: with more ranks than coarse cells, some ranks
    # legitimately own zero local cells, and an unconditional [0] = 1 would
    # raise IndexError there, desynchronizing the collectives inside
    # refine_marked_elements and hanging the surviving ranks.
    markers.dat.data_wo[:1] = 1

    refined_mesh = mh.add_mesh(mesh.refine_marked_elements(markers))
    assert len(mh) == level + 1
    assert mh[-1] is refined_mesh

    coarse_to_fine = mh.coarse_to_fine_cells[level - 1]
    fine_to_coarse = mh.fine_to_coarse_cells[level]

    assert coarse_to_fine.shape[0] == mesh.cells.owned.local_size
    assert fine_to_coarse.shape == (refined_mesh.cells.owned.local_size, 1)
    # A rank may legitimately own zero local cells (e.g. more ranks than
    # coarse cells), leaving these arrays empty on that rank alone, so the
    # "some entry is valid" check must be collective, not per-rank.
    assert mesh.comm.allreduce((fine_to_coarse >= 0).any(), op=MPI.LOR)
    assert mesh.comm.allreduce((coarse_to_fine >= 0).any(), op=MPI.LOR)


@pytest.mark.skipnetgen
@pytest.mark.parallel([1, 2, 4])
def test_adapt_after_uniform_netgen_refinement():
    from netgen.geom2d import SplineGeometry

    geo = SplineGeometry()
    geo.AddRectangle((0, 0), (1, 1), bc="boundary")
    netgen_mesh = geo.GenerateMesh(maxh=0.5)
    netgen_mesh.Refine()
    mesh = Mesh(netgen_mesh)
    _assert_adapt_after_uniform_refinement(MeshHierarchy(mesh))


@pytest.mark.skipnetgen
@pytest.mark.parallel([1, 2])
@pytest.mark.parametrize("degree", [1, 2])
def test_adapt_preserves_mesh_metadata(degree):
    """Adaptive refinement carries the Netgen geometry and flags, and the mesh
    construction parameters, over to the refined mesh, so that the refined
    mesh can itself be refined again."""
    from netgen.geom2d import CSG2d, Circle
    geo = CSG2d()
    geo.Add(Circle(center=(0, 0), radius=1.0, bc="circle"))
    ngmesh = geo.GenerateMesh(maxh=0.75)
    dparams = {"overlap_type": (DistributedMeshOverlapType.VERTEX, 2)}
    mesh = Mesh(ngmesh, netgen_flags={"degree": degree},
                distribution_parameters=dparams)

    markers = Function(FunctionSpace(mesh, "DG", 0)).assign(1)
    refined = mesh.refine_marked_elements(markers)

    assert refined.netgen_mesh is not None
    assert refined.netgen_flags == mesh.netgen_flags
    assert refined._distribution_parameters == mesh._distribution_parameters
    assert refined.tolerance == mesh.tolerance
    assert refined.coordinates.function_space().ufl_element().degree() == degree

    markers = Function(FunctionSpace(refined, "DG", 0)).assign(1)
    twice_refined = refined.refine_marked_elements(markers)
    assert twice_refined.netgen_flags == mesh.netgen_flags
    assert twice_refined._distribution_parameters == mesh._distribution_parameters
    assert twice_refined.coordinates.function_space().ufl_element().degree() == degree


@pytest.mark.parallel([1, 2, 4])
@pytest.mark.parametrize("refine", [1, 2])
def test_adapt_after_uniform_refinement(coarse_mesh, refine):
    """A hierarchy built by uniform refinement can be adaptively refined."""
    mh = MeshHierarchy(coarse_mesh, refine)
    _assert_adapt_after_uniform_refinement(mh)


@pytest.mark.parallel([1, 2, 4])
@pytest.mark.parametrize("refine", [1, 2])
def test_adapt_before_uniform_refinement(coarse_mesh, refine):
    """An adaptively refined mesh can be uniformly refined into a hierarchy.
    Its plex numbers cells by refinement case, so its owned cells are
    interleaved with its halo cells, which the cell maps must not assume away.
    """
    M = FunctionSpace(coarse_mesh, "DG", 0)
    markers = Function(M)
    markers.dat.data_wo[:1] = 1
    mesh = coarse_mesh.refine_marked_elements(markers)

    mh = MeshHierarchy(mesh, refine)
    assert len(mh) == refine + 1
    assert np.allclose(assemble(1*dx(mh[-1])), assemble(1*dx(coarse_mesh)))

    nref = 2 ** mesh.topological_dimension
    for level in range(refine):
        coarse_to_fine = mh.coarse_to_fine_cells[level]
        fine_to_coarse = mh.fine_to_coarse_cells[level + 1]
        assert coarse_to_fine.shape == (mh[level].cells.owned.local_size, nref)
        assert fine_to_coarse.shape == (mh[level + 1].cells.owned.local_size, 1)
        # Uniform refinement splits every owned coarse cell into nref owned
        # fine cells, each of which points back at the cell it came from.
        assert (coarse_to_fine >= 0).all()
        assert (fine_to_coarse >= 0).all()
        parents = np.arange(coarse_to_fine.shape[0]).reshape(-1, 1)
        assert (fine_to_coarse[coarse_to_fine, 0] == parents).all()


@pytest.mark.parallel([1, 2, 4])
@pytest.mark.parametrize("family, degree", [("DG", 0), ("DG", 1), ("DG", 2)])
def test_dg_injection_conserves_mass(mh, family, degree):
    """Test that DG injection conserves mass locally on every coarse cell."""
    rg = RandomGenerator(PCG64(seed=0))
    padded = False
    for level in range(len(mh) - 1):
        coarse_mesh = mh[level]
        fine_mesh = mh[level + 1]
        children = mh.coarse_to_fine_cells[level][:coarse_mesh.cells.owned.local_size]
        valid = children >= 0
        assert (children[valid] < fine_mesh.cells.owned.local_size).all()
        # Adaptive refinement gives rows different child counts, so the map
        # should be padded with -1.
        padded |= bool((children < 0).any())

        u_fine = rg.uniform(FunctionSpace(fine_mesh, family, degree))
        u_coarse = Function(FunctionSpace(coarse_mesh, family, degree))
        inject(u_fine, u_coarse)

        # Compute mass on each coarse cell
        W_coarse = FunctionSpace(coarse_mesh, "DG", 0)
        mass_coarse = assemble(inner(u_coarse, TestFunction(W_coarse)) * dx).dat.data_ro
        mass_coarse = mass_coarse[:coarse_mesh.cells.owned.local_size]

        W_fine = FunctionSpace(fine_mesh, "DG", 0)
        mass_per_child = assemble(inner(u_fine, TestFunction(W_fine)) * dx).dat.data_ro
        mass_fine = np.where(valid, mass_per_child[children], 0).sum(axis=1)
        assert np.allclose(mass_coarse, mass_fine, rtol=1e-12, atol=1e-14)

    # Require at least one padded child row in the hierarchy.
    assert mh[0].comm.allreduce(padded, MPI.LOR)


@pytest.mark.parallel([1, 2, 4])
@pytest.mark.parametrize("degree", [0, 1])
def test_dg_injection_conserves_mass_extruded(degree):
    """Test that DG injection should conserves mass globally on an extruded adaptive hierarchy."""
    dparams = {"overlap_type": (DistributedMeshOverlapType.VERTEX, 1)}
    base = corner_adaptive_hierarchy(UnitSquareMesh(4, 4, distribution_parameters=dparams), nlevels=2)
    mh = ExtrudedMeshHierarchy(base, height=1, base_layer=2, refinement_ratio=2)
    assert mh[0].comm.allreduce(bool((mh.coarse_to_fine_cells[1] < 0).any()), MPI.LOR)

    rg = RandomGenerator(PCG64(seed=0))
    for level in range(len(mh) - 1):
        u_fine = rg.uniform(FunctionSpace(mh[level + 1], "DG", degree))
        u_coarse = Function(FunctionSpace(mh[level], "DG", degree))
        inject(u_fine, u_coarse)
        assert np.isclose(assemble(u_coarse * dx), assemble(u_fine * dx), rtol=1e-12, atol=1e-14)


def _representable_expr(mesh, degree):
    """Return an expression that can be represented exactly by spaces of the given degree."""
    x = SpatialCoordinate(mesh)
    if degree == 0:
        # DG0 spaces on all meshes of the hierarchy can only represent
        # expressions that are constant on the coarsest cells.
        return conditional(ge(x[0], 0), 1, 0)
    return sum(xi ** degree for xi in x)


@pytest.mark.parallel([1, 2])
def test_uniform_refinement_has_no_unrefined_nodes():
    mh = MeshHierarchy(UnitSquareMesh(2, 2), 1)
    V_coarse = FunctionSpace(mh[0], "CG", 1)
    V_fine = FunctionSpace(mh[1], "CG", 1)

    assert split_unrefined_nodes(V_coarse, V_fine) == (Ellipsis, None, None)


@pytest.mark.parallel([1, 2, 4])
@pytest.mark.parametrize("family, degree", [("DG", 0), ("CG", 1), ("CG", 2), ("CG", 3)])
def test_transfers(mh, family, degree):
    """Test prolongation, restriction and injection on an adaptive hierarchy.

    Degree 3 places two nodes on each edge. These nodes would be swapped if the
    values at unrefined nodes were copied in the wrong order.
    """
    V_coarse = FunctionSpace(mh[0], family, degree)
    V_fine = FunctionSpace(mh[-1], family, degree)
    expr_coarse = _representable_expr(mh[0], degree)
    expr_fine = _representable_expr(mh[-1], degree)

    # Check that some values will be copied. Hierarchies in which every cell
    # was refined would not test these copies.
    assert any(split_unrefined_nodes(V_coarse.reconstruct(mesh=c), V_coarse.reconstruct(mesh=f))[1] is not None
               for c, f in zip(mh, mh[1:]))

    u_coarse = Function(V_coarse).interpolate(expr_coarse)
    u_fine = Function(V_fine)
    prolong(u_coarse, u_fine)
    assert errornorm(expr_fine, u_fine) <= 1e-12

    # Check that restriction is the transpose of prolongation. This check would
    # fail if the values at unrefined nodes were also added by the kernel.
    r_fine = assemble(conj(TestFunction(V_fine)) * dx)
    r_coarse = Cofunction(V_coarse.dual())
    restrict(r_fine, r_coarse)
    assert np.allclose(
        assemble(action(r_coarse, u_coarse)),
        assemble(action(r_fine, u_fine)),
        rtol=1e-12
    )

    # Check injection.
    u_fine = Function(V_fine).interpolate(expr_fine)
    u_injected = Function(V_coarse)
    inject(u_fine, u_injected)
    assert errornorm(expr_coarse, u_injected) <= 1e-12


@pytest.mark.parallel([1, 2])
@pytest.mark.parametrize("restrict", [False, True])
def test_mg_jacobi(mh, restrict):
    """Test multigrid with jacobi smoothers"""
    V = FunctionSpace(mh[-1], "CG", 1)
    x = SpatialCoordinate(mh[-1])
    u_ex = Function(V).interpolate(sin(2 * pi * x[0]) * sin(2 * pi * x[1]))
    u = Function(V)
    v = TestFunction(V)
    bc = DirichletBC(V, u_ex, "on_boundary")
    F = inner(grad(u - u_ex), grad(v)) * dx

    params = {
        "snes_type": "ksponly",
        "ksp_max_it": 20,
        "ksp_type": "cg",
        "ksp_norm_type": "unpreconditioned",
        "ksp_rtol": 1e-8,
        "ksp_atol": 1e-8,
        "pc_type": "mg",
        "mg_levels_pc_type": "jacobi",
        "mg_levels_ksp_type": "chebyshev",
        "mg_levels_ksp_max_it": 2,
        "mg_coarse_ksp_type": "preonly",
        "mg_coarse_pc_type": "lu",
        "mg_coarse_pc_factor_mat_solver_type": "mumps",
    }

    problem = NonlinearVariationalProblem(F, u, bc, restrict=restrict)
    solver = NonlinearVariationalSolver(problem, solver_parameters=params)
    solver.solve()
    assert errornorm(u_ex, u) <= 1e-8


@pytest.mark.parallel([1, 2])
@pytest.mark.parametrize("backend", ["jacobi", "patch", "tinyasm"])
def test_mg_patch(mh, backend):
    """Test multigrid with patch relaxation"""
    if backend == "jacobi":
        solver_params = {
            "mat_type": "matfree",
            "ksp_type": "cg",
            "pc_type": "mg",
            "mg_levels": {
                "ksp_type": "chebyshev",
                "ksp_max_it": 1,
                "pc_type": "jacobi",
            },
            "mg_coarse": {
                "mat_type": "aij",
                "ksp_type": "preonly",
                "pc_type": "lu",
            },
        }
    elif backend == "patch":
        solver_params = {
            "mat_type": "matfree",
            "ksp_type": "cg",
            "pc_type": "mg",
            "mg_levels": {
                "ksp_type": "chebyshev",
                "ksp_max_it": 1,
                "pc_type": "python",
                "pc_python_type": "firedrake.PatchPC",
                "patch": {
                    "pc_patch": {
                        "construct_type": "star",
                        "construct_dim": 0,
                        "sub_mat_type": "seqdense",
                        "dense_inverse": True,
                        "save_operators": True,
                        "precompute_element_tensors": True,
                    },
                    "sub_ksp_type": "preonly",
                    "sub_pc_type": "lu",
                },
            },
            "mg_coarse": {
                "mat_type": "aij",
                "ksp_type": "preonly",
                "pc_type": "lu",
            },
        }
    else:
        solver_params = {
            "mat_type": "aij",
            "ksp_type": "cg",
            "pc_type": "mg",
            "mg_levels": {
                "ksp_type": "chebyshev",
                "ksp_max_it": 1,
                "pc_type": "python",
                "pc_python_type": "firedrake.ASMStarPC",
                "pc_star_backend": backend,
            },
            "mg_coarse": {"ksp_type": "preonly", "pc_type": "lu"},
        }

    mesh = mh[-1]
    V = FunctionSpace(mesh, "CG", 1)
    x = SpatialCoordinate(mesh)
    u_ex = Function(V).interpolate(sin(2 * pi * x[0]) * sin(2 * pi * x[1]))
    u = Function(V)
    v = TestFunction(V)
    bc = DirichletBC(V, u_ex, "on_boundary")
    F = inner(grad(u - u_ex), grad(v)) * dx

    problem = NonlinearVariationalProblem(F, u, bc)
    solver = NonlinearVariationalSolver(problem,
                                        solver_parameters=solver_params)
    solver.solve()
    pc = solver.snes.ksp.pc
    assert pc.getType() == "mg"
    assert pc.getMGLevels() == len(mh)
    assert errornorm(u_ex, u) <= 1e-8


def test_deprecated_adaptive_aliases():
    """The deprecated aliases warn, and forward their arguments."""
    mesh = UnitSquareMesh(2, 2)
    with pytest.warns(FutureWarning):
        mh = AdaptiveMeshHierarchy(mesh, nested=False)
    assert mh[-1] is mesh
    assert not mh.nested

    with pytest.warns(FutureWarning):
        assert isinstance(AdaptiveTransferManager(), TransferManager)
