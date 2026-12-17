import sys
import pytest
import numpy as np
from functools import reduce
from firedrake import *
from firedrake.petsc import DEFAULT_DIRECT_SOLVER


@pytest.fixture
def rg():
    return RandomGenerator(PCG64(seed=123456789))


def bddc_params(mat_type="is", cellwise=False, adaptive=False,
                use_divergence=None, use_gradient=None, corner_selection=None, debug=0):
    chol = {
        "pc_type": "cholesky",
        "pc_factor_mat_solver_type": DEFAULT_DIRECT_SOLVER,
    }
    sp = {
        "mat_type": mat_type,
        "pc_type": "python",
        "pc_python_type": "firedrake.BDDCPC",
        "bddc_cellwise": cellwise,
        "bddc_pc_bddc_neumann": chol,
        "bddc_pc_bddc_dirichlet": chol,
        "bddc_pc_bddc_coarse": chol,
        "bddc_debug": debug,
    }
    if use_gradient is not None:
        # defaults to True for 3D H(curl) spaces
        sp["bddc_use_discrete_gradient"] = use_gradient
    if use_divergence is not None:
        # defaults to True for 2D H(curl) and 2D/3D H(div) spaces
        sp["bddc_use_divergence_mat"] = use_divergence
    if corner_selection is not None:
        # defaults to True for H1 spaces
        sp["bddc_pc_bddc_corner_selection"] = corner_selection

    if adaptive:
        sp.update({
            "bddc_pc_bddc_use_deluxe_scaling": None,
            "bddc_pc_bddc_adaptive_userdefined": None,
            "bddc_pc_bddc_deluxe_zerorows": False,
            "bddc_pc_bddc_adaptive_threshold": 5,
        })
    # The default workspace of MUMPS can be too small to factorize the coarse matrix in parallel
    if DEFAULT_DIRECT_SOLVER == "mumps":
        sp["bddc_pc_bddc_coarse_mat_mumps_icntl_14"] = 200
    # On MacOSX the distributed right-hand side is bugged!
    if DEFAULT_DIRECT_SOLVER == "mumps" and sys.platform == "darwin":
        sp.update({"bddc_pc_bddc_coarse_mat_mumps_icntl_20": 0})

    return sp


def solver_parameters(cellwise=False, condense=False, variant=None, rtol=1E-10, atol=0, **kwargs):
    mat_type = "matfree" if cellwise and variant != "fdm" else "is"
    sp_bddc = bddc_params(mat_type=mat_type, cellwise=cellwise, **kwargs)
    if variant != "fdm":
        assert not condense
        sp = sp_bddc

    elif condense:
        sp = {
            "pc_type": "python",
            "pc_python_type": "firedrake.FacetSplitPC",
            "facet_pc_type": "python",
            "facet_pc_python_type": "firedrake.FDMPC",
            "facet_fdm_static_condensation": True,
            "facet_fdm_pc_use_amat": False,
            "facet_fdm_mat_type": "is",
            "facet_fdm_mat_is_allow_repeated": cellwise,
            "facet_fdm_pc_type": "fieldsplit",
            "facet_fdm_pc_fieldsplit_type": "symmetric_multiplicative",
            "facet_fdm_pc_fieldsplit_diag_use_amat": False,
            "facet_fdm_pc_fieldsplit_off_diag_use_amat": False,
            "facet_fdm_fieldsplit_ksp_type": "preonly",
            "facet_fdm_fieldsplit_0_pc_type": "bjacobi",
            "facet_fdm_fieldsplit_0_pc_type_sub_pc_type": "icc",
            "facet_fdm_fieldsplit_1": sp_bddc,
        }
    else:
        sp = {
            "pc_type": "python",
            "pc_python_type": "firedrake.FDMPC",
            "fdm_pc_use_amat": False,
            "fdm_mat_is_allow_repeated": cellwise,
            "fdm": sp_bddc,
        }

    sp.update({
        "ksp_type": "cg",
        "ksp_max_it": 20,
        "ksp_norm_type": "natural",
        "ksp_converged_reason": None,
        "ksp_rtol": rtol,
        "ksp_atol": atol,
    })
    if variant == "fdm":
        sp["mat_type"] = "matfree"
    return sp


def solve_riesz_map(rg, mesh, family, degree, variant, bcs, cellwise=False, condense=False, vector=False, threshold=None, elasticity=False):
    """Solve the riesz map for a random manufactured solution and return the
       square root of the estimated condition number."""
    dirichlet_ids = []
    if bcs:
        dirichlet_ids = ["on_boundary"]
        if hasattr(mesh, "extruded") and mesh.extruded:
            dirichlet_ids.extend(["bottom", "top"])

    tdim = mesh.topological_dimension
    if family.endswith("E"):
        family = "RTCE" if tdim == 2 else "NCE"
    if family.endswith("F"):
        family = "RTCF" if tdim == 2 else "NCF"

    fs = VectorFunctionSpace if vector else FunctionSpace

    V = fs(mesh, family, degree, variant=variant)
    v = TestFunction(V)
    u = TrialFunction(V)
    d = {
        H1: grad,
        HCurl: curl,
        HDiv: div,
    }[V.ufl_element().sobolev_space]
    formdegree = V.finat_element.formdegree

    if elasticity:
        gamma = Constant(1E4)
        a = (inner(grad(u) + grad(u).T, grad(v)) * dx
             + inner(div(u) * gamma, div(v)) * dx)
    elif formdegree == 0:
        a = inner(d(u), d(v)) * dx
    else:
        a = (inner(u, v) + inner(d(u), d(v))) * dx

    u_exact = rg.uniform(V, -1, 1)
    L = replace(a, {u: u_exact})
    bcs = [DirichletBC(V, u_exact, sub) for sub in dirichlet_ids]

    # Near nullspace
    nsp = None
    adaptive = False
    use_divergence = None
    if elasticity:
        adaptive = True
        use_divergence = True  # use divergence mat trick to compute no-net flux coarse space
    elif formdegree == 0:
        b = np.zeros(V.value_shape)
        expr = Constant(b)
        basis = []
        for i in np.ndindex(V.value_shape):
            b[...] = 0
            b[i] = 1
            expr.assign(b)
            basis.append(Function(V).interpolate(expr))
        nsp = VectorSpaceBasis(basis)
        nsp.orthonormalize()

    appctx = {}
    if threshold is not None:
        appctx["primal_markers"] = get_primal_markers(mesh, threshold=threshold)

    uh = Function(V, name="solution")
    problem = LinearVariationalProblem(a, L, uh, bcs=bcs)

    rtol = 1E-8
    sp = solver_parameters(cellwise=cellwise, condense=condense, variant=variant, rtol=rtol,
                           use_divergence=use_divergence, adaptive=adaptive)
    sp.setdefault("ksp_view_singularvalues", None)
    solver = LinearVariationalSolver(problem, near_nullspace=nsp,
                                     solver_parameters=sp, appctx=appctx)
    solver.solve()
    uerr = Function(V).assign(uh - u_exact)
    assert (assemble(a(uerr, uerr)) / assemble(a(u_exact, u_exact))) ** 0.5 < rtol

    ew = solver.snes.ksp.computeEigenvalues().real
    kappa = 1.0
    if len(ew):
        assert np.isclose(min(ew), 1.0, rtol=1.e-2)
        kappa = max(abs(ew)) / min(abs(ew))
    return kappa ** 0.5


def tensor_mesh(x, extruded=False, **kwargs):
    base = TensorRectangleMesh(x, x, quadrilateral=True, **kwargs)
    if extruded:
        mesh = ExtrudedMesh(base, len(x)-1, layer_height=np.diff(x))
    else:
        mesh = base
    return mesh


def corner_refined_mesh(nx, ratio=0.5, extruded=False, **kwargs):
    t = 1-np.logspace(-nx, -1, nx, base=1/ratio)
    t /= t[0]
    x = np.concatenate([-t, [0], np.flip(t)])
    return tensor_mesh(x, extruded=extruded, **kwargs)


def cell_aspect_ratio(mesh):
    """Compute the aspect ratio of each cell"""
    J = Jacobian(mesh)
    G = J.T * J
    hs = tuple(abs(G[i, i]**0.5) for i in range(G.ufl_shape[0]))
    hmax = reduce(max_value, hs)
    hmin = reduce(min_value, hs)

    DG0 = FunctionSpace(mesh, "DG", 0)
    ratio = Function(DG0).interpolate(hmax / hmin)
    return ratio


def get_primal_markers(mesh, threshold=2**15):
    """Cell marker for cells with high aspect ratio"""
    threshold = Constant(threshold)
    marker = cell_aspect_ratio(mesh)
    marker.interpolate(conditional(ge(marker, threshold), 1, 0))
    return marker


@pytest.fixture(params=(2, 3), ids=("square", "cube"))
def mh(request):
    dim = request.param
    nx = 4
    base = UnitSquareMesh(nx, nx, quadrilateral=True)
    mh = MeshHierarchy(base, 1)
    if dim == 3:
        mh = ExtrudedMeshHierarchy(mh, height=1, base_layer=nx)
    return mh


@pytest.mark.parallel
@pytest.mark.parametrize("degree", range(1, 3))
@pytest.mark.parametrize("variant", ("spectral", "fdm"))
def test_vertex_dofs(mh, variant, degree):
    """Check that we extract the right number of vertex dofs from a high order Lagrange space."""
    from firedrake.preconditioners.bddc import get_restricted_dofs
    mesh = mh[-1]
    P1 = FunctionSpace(mesh, "Lagrange", 1, variant=variant)
    V0 = FunctionSpace(mesh, "Lagrange", degree, variant=variant)
    v = get_restricted_dofs(V0, "vertex")
    assert v.getSizes() == P1.template_vec.getSizes()


@pytest.mark.parallel([1, 3])
@pytest.mark.parametrize("family,degree", [("Q", 4), ("E", 3), ("F", 3)])
@pytest.mark.parametrize("condense", (False, True))
def test_bddc_cellwise_fdm(rg, mh, family, degree, condense):
    """Test h-independence of condition number by measuring iteration counts"""
    variant = "fdm"
    bcs = True
    sqrt_kappa = [solve_riesz_map(rg, m, family, degree, variant, bcs, cellwise=True, condense=condense) for m in mh]
    assert (np.diff(sqrt_kappa) <= 0.1).all(), str(sqrt_kappa)


@pytest.mark.skipcomplex  # max_value does not work in complex mode
@pytest.mark.parallel([1, 3])
@pytest.mark.parametrize("family,degree", [("Q", 4)])
def test_bddc_cellwise_high_aspect_ratio(rg, family, degree):
    """Test that marking high aspect ratio cells leads to robust iteration counts"""
    variant = "fdm"
    bcs = True
    mh = [corner_refined_mesh(nx) for nx in (10, 12)]
    # For these meshes it is better to set adaptive BDDC parameters,
    # but here we just test the appctx["primal_markers"] interface
    sqrt_kappa = [solve_riesz_map(rg, m, family, degree, variant, bcs, cellwise=True, threshold=2**6) for m in mh]
    assert (np.diff(sqrt_kappa) <= 0.1).all(), str(sqrt_kappa)


@pytest.mark.parallel
@pytest.mark.parametrize("family,degree", [("Q", 4)])
@pytest.mark.parametrize("vector", (False, True), ids=("scalar", "vector"))
def test_bddc_aij_quad(rg, mh, family, degree, vector):
    """Test h-dependence of condition number by measuring iteration counts"""
    variant = None
    bcs = True
    sqrt_kappa = [solve_riesz_map(rg, m, family, degree, variant, bcs, vector=vector) for m in mh]
    assert (np.diff(sqrt_kappa) <= 0.5).all(), str(sqrt_kappa)


@pytest.mark.parallel
@pytest.mark.parametrize("family,degree,cellwise", [("CG", 3, False), ("CG", 3, True), ("N1curl", 3, False), ("N1div", 3, False)])
def test_bddc_aij_simplex(rg, family, degree, cellwise):
    """Test h-dependence of condition number by measuring iteration counts"""
    variant = None
    bcs = True
    base = UnitCubeMesh(2, 2, 2)
    meshes = MeshHierarchy(base, 2)
    sqrt_kappa = [solve_riesz_map(rg, m, family, degree, variant, bcs, cellwise=cellwise) for m in meshes]
    assert (np.diff(sqrt_kappa) <= 0.5).all(), str(sqrt_kappa)


@pytest.mark.skipcomplex(
    reason="Adaptive BDDC's sub-Schur factorization assumes SPD matrices, unsupported for complex Hermitian systems"
)
@pytest.mark.parallel(3)
@pytest.mark.parametrize("family,degree,cellwise", [("CG", 2, False), ("GN", 1, False), ("MTW", 1, False)])
def test_bddc_elasticity_aij_simplex(rg, family, degree, cellwise):
    """Test h-dependence of condition number by measuring iteration counts"""
    base = UnitSquareMesh(2, 2)
    meshes = MeshHierarchy(base, 2)
    dim = base.topological_dimension
    vector = (family == "CG")
    variant = "alfeld" if family == "CG" and degree < 2*dim else None
    bcs = True
    sqrt_kappa = [solve_riesz_map(rg, m, family, degree, variant, bcs, cellwise=cellwise, vector=vector, elasticity=True) for m in meshes]
    assert (np.diff(sqrt_kappa) <= 1.0).all(), str(sqrt_kappa)


@pytest.mark.parallel([1, 3])
@pytest.mark.parametrize("cellwise", (True, False))
@pytest.mark.parametrize("local_mat_type", ("aij", "matfree"))
def test_create_matis(local_mat_type, cellwise):
    from firedrake.preconditioners.bddc import create_matis
    mesh = UnitSquareMesh(4, 4)
    V = FunctionSpace(mesh, "CG", 1)
    a = inner(grad(TrialFunction(V)), grad(TestFunction(V)))*dx
    A = assemble(a, mat_type="matfree").petscmat

    A, assembler = create_matis(A, local_mat_type, cellwise=cellwise)
    B = assemble(a, mat_type=local_mat_type).petscmat
    if local_mat_type == "matfree":
        Ax, x = A.createVecs()
        Bx, _ = B.createVecs()
        x.setRandom()
        A.mult(x, Ax)
        B.mult(x, Bx)
        assert np.allclose(Ax.array, Bx.array)
    else:
        A.convert("aij")
        B.axpy(-1, A)
        assert np.isclose(B.norm(PETSc.NormType.FROBENIUS), 0)


@pytest.mark.parallel([1, 3])
@pytest.mark.parametrize("cellwise", (True, False))
@pytest.mark.parametrize("local_mat_type", ("aij", "matfree"))
def test_create_matis_dirichlet_bc(rg, local_mat_type, cellwise):
    """Test that the MatIS and the assembled matrix agree on a function that vanishes on the boundary."""
    from firedrake.preconditioners.bddc import create_matis
    mesh = UnitSquareMesh(4, 4)
    V = FunctionSpace(mesh, "CG", 1)
    u = TrialFunction(V)
    v = TestFunction(V)
    a = inner(grad(u), grad(v))*dx
    bc = DirichletBC(V, 0, "on_boundary")
    A = assemble(a, bcs=bc, mat_type="matfree").petscmat
    B = assemble(a, bcs=bc, mat_type="aij").petscmat
    A, assembler = create_matis(A, local_mat_type, cellwise=cellwise)

    x = rg.uniform(V, -1, 1)
    bc.zero(x)
    Ax = A.createVecLeft()
    Bx = B.createVecLeft()
    with x.dat.vec_ro as xvec:
        A.mult(xvec, Ax)
        B.mult(xvec, Bx)
    Bx.axpy(-1, Ax)
    assert np.isclose(Bx.norm(), 0)
