import numpy as np
import pytest
from pytest_mpi.parallel_assert import parallel_assert
from firedrake import *
from firedrake.bcs import restricted_function_space
from firedrake.cython.dmcommon import section_offsets
from firedrake.functionspace import DualSpace
from ufl.duals import is_dual, is_primal


@pytest.fixture(scope="module")
def mesh():
    return UnitSquareMesh(1, 1)


@pytest.fixture(scope="module")
def mesh2():
    return UnitSquareMesh(1, 1)


@pytest.fixture(scope="module")
def cg1(mesh):
    return FunctionSpace(mesh, "CG", 1)


@pytest.fixture(scope="module")
def cg2(mesh):
    return FunctionSpace(mesh, "CG", 2)


@pytest.fixture(scope="module")
def dg0(mesh):
    return VectorFunctionSpace(mesh, "DG", 0)


@pytest.fixture(scope="module")
def rt1(mesh):
    return VectorFunctionSpace(mesh, "RT", 1)


@pytest.fixture(scope='module', params=['cg1cg1', 'cg1cg2', 'cg1dg0', 'cg2dg0'])
def fs(request, cg1, cg2, dg0):
    return {'cg1cg1': cg1*cg1,
            'cg1cg2': cg1*cg2,
            'cg1dg0': cg1*dg0,
            'cg2dg0': cg2*dg0}[request.param]


@pytest.fixture(scope="module", params=["primal", "dual"])
def dual(request):
    return request.param == "dual"


def test_dm_topology(mesh, fs):
    assert fs.dm.getTopologyDM() == mesh.topology_dm


def test_dm_mixed_space_topology(mesh2, cg1):
    V = FunctionSpace(mesh2, "CG", 1)
    W = cg1 * V
    assert W.dm.getTopologyDM() is None


def test_dm_topology_with_real_space(mesh, cg1):
    V = FunctionSpace(mesh, "Real", 0)
    W = cg1 * V
    assert W.dm.getTopologyDM() == mesh.topology_dm


@pytest.mark.parametrize("make_mesh", [
    pytest.param(lambda mesh: ExtrudedMesh(mesh, 2), id="extruded"),
    pytest.param(lambda mesh: VertexOnlyMesh(mesh, np.array([[0.25, 0.5]])), id="vertex-only"),
])
def test_dm_mesh_topology(mesh, make_mesh):
    domain = make_mesh(mesh)
    V = FunctionSpace(domain, "DG", 0)
    assert V.dm.getTopologyDM() == domain.topology_dm


@pytest.mark.parallel([1, 2])
@pytest.mark.parametrize("mixed", [False, True])
@pytest.mark.parametrize("restrict", [False, True])
@pytest.mark.parametrize("extruded", [False, True])
def test_dm_field_layouts(mixed, restrict, extruded):
    if extruded:
        base = UnitIntervalMesh(4)
        mesh = ExtrudedMesh(base, 4)
    else:
        mesh = UnitSquareMesh(4, 4)
    U = VectorFunctionSpace(mesh, "CG", 1)
    if restrict:
        U = RestrictedFunctionSpace(U, (1,))
    P = FunctionSpace(mesh, "CG", 1)
    V = U * P if mixed else U
    f = Function(V)
    x, y = SpatialCoordinate(mesh)
    tag = x + 10*y
    f.subfunctions[0].interpolate(as_vector([tag, tag + 20]))
    if mixed:
        f.sub(1).interpolate(-tag - 1)
    with f.dat.vec_ro as vec:
        values = np.concatenate(mesh.comm.allgather(vec.array_r.copy()))

    plex = V.dm.getTopologyDM()
    vertices = slice(*plex.getDepthStratum(0))
    coords = plex.getCoordinatesLocal().array_r.reshape(-1, 2)
    # The extruded DMPlex and the unit square can have different heights.
    height = plex.getBoundingBox()[1][1]
    tags = coords[:, 0] + 10*coords[:, 1]/height
    expected = [np.column_stack((tags, tags + 20))]
    if mixed:
        expected.append(-tags[:, None] - 1)
    sections, lgmaps = V.dm.createFieldLayouts()
    for i, (section, lgmap, space_values) in enumerate(zip(sections, lgmaps, expected, strict=True)):
        offsets = section_offsets(section, vertices)
        if restrict and i == 0:
            free = coords[:, 0] != 0
            offsets = offsets[free]
            space_values = space_values[free]
        parallel_assert(section.getStorageSize() == lgmap.indices.size == space_values.size)
        rows = lgmap.indices[offsets[:, None] + np.arange(space_values.shape[1])]
        parallel_assert(np.all((rows >= 0) & (rows < values.size)))
        parallel_assert(np.allclose(values[rows], space_values))


def test_function_space_different_mesh_differ(mesh, mesh2):
    "FunctionSpaces defined on different meshes differ."
    assert FunctionSpace(mesh, "CG", 1) != FunctionSpace(mesh2, "CG", 1)


def test_function_space_different_degree_differ(mesh):
    "FunctionSpaces defined with different degrees differ."
    assert FunctionSpace(mesh, "CG", 1) != FunctionSpace(mesh, "CG", 2)


def test_function_space_different_family_differ(mesh):
    "FunctionSpaces defined with different element families differ."
    assert FunctionSpace(mesh, "CG", 1) != FunctionSpace(mesh, "DG", 1)


def test_function_space_different_variant_differ(mesh):
    "FunctionSpaces defined with different element variants differ."
    assert FunctionSpace(mesh, "CG", 3, variant="equispaced") != FunctionSpace(mesh, "CG", 3)


def test_function_space_vector_function_space_differ(mesh):
    """A FunctionSpace and a VectorFunctionSpace defined with the same
    family and degree differ."""
    assert FunctionSpace(mesh, "CG", 1) != VectorFunctionSpace(mesh, "CG", 1)


def test_indexed_function_space_index(fs):
    assert [s.index for s in fs] == list(range(2))
    # Create another mixed space in reverse order
    fs0, fs1 = fs.subspaces
    assert [s.index for s in (fs1 * fs0)] == list(range(2))
    # Verify the indices of the original IndexedFunctionSpaces haven't changed
    assert fs0.index == 0 and fs1.index == 1


def test_mixed_function_space_split(fs):
    assert fs.subspaces == tuple(fs)


def test_function_space_collapse(cg1):
    assert cg1 == cg1.collapse()


@pytest.mark.parametrize("restrict", [False, True])
def test_collapsed_subspace_argument_hash(restrict):
    # UFL hashes Arguments by repr, so collapsing a subspace must drop the
    # proxy metadata that FunctionSpace.__eq__ ignores. Otherwise a collapsed
    # subspace and the equal plain space carry Arguments that compare equal
    # but hash apart, and replace() silently fails to substitute.
    mesh = UnitSquareMesh(4, 4)
    V = FunctionSpace(mesh, MixedElement([FiniteElement("CG", triangle, 1),
                                          FiniteElement("DG", triangle, 0)]))
    if restrict:
        V = restricted_function_space(V, [{"on_boundary"}, frozenset()])

    for Vsub in V:
        W = Vsub.collapse()
        P = FunctionSpace(mesh, Vsub.ufl_element())
        if Vsub.boundary_set:
            P = RestrictedFunctionSpace(P, boundary_set=Vsub.boundary_set)
        assert W == P
        assert repr(W) == repr(P)
        assert hash(W) == hash(P)

        u, w = TrialFunction(P), TrialFunction(W)
        assert u == w and hash(u) == hash(w)
        # The substitution must actually reach into the form.
        a = replace(inner(u, TestFunction(P)) * dx, {u: w})
        assert a.arguments()[1] is w


@pytest.mark.parametrize("space",
                         [FunctionSpace, VectorFunctionSpace,
                          TensorFunctionSpace])
def test_function_space_variant(mesh, space):
    element = FiniteElement("DG", degree=1, variant="equispaced")
    assert space(mesh, element) == space(mesh, "DG", 1, variant="equispaced")


@pytest.mark.parametrize("modifier",
                         [HDivElement,
                          HCurlElement])
@pytest.mark.parametrize("element",
                         [FiniteElement("CG", triangle, 1),
                          EnrichedElement(FiniteElement("CG", triangle, 1),
                                          FiniteElement("B", triangle, 3)),
                          TensorProductElement(FiniteElement("CG", triangle, 1),
                                               FiniteElement("CG", interval, 3)),
                          MixedElement(FiniteElement("CG", triangle, 1),
                                       FiniteElement("DG", triangle, 2))],
                         ids=["FE", "Enriched", "TPE", "Mixed"])
def test_validation(modifier, element):
    with pytest.raises(ValueError):
        FunctionSpace(UnitSquareMesh(1, 1), modifier(VectorElement(element)))
    if type(element) is MixedElement:
        with pytest.raises(ValueError):
            FunctionSpace(UnitSquareMesh(1, 1), VectorElement(element))
        with pytest.raises(ValueError):
            FunctionSpace(UnitSquareMesh(1, 1), modifier(element))


def test_VV_ne_VVV():
    mesh = UnitSquareMesh(1, 1)
    V = FunctionSpace(mesh, "CG", 1)
    W0 = V * V
    W1 = V * V * V
    assert W0 != W1


def test_tensor_function_space_empty_tuple():
    mesh = UnitSquareMesh(1, 1)
    W = TensorFunctionSpace(mesh, "CG", 1, shape=())
    assert W.value_shape == ()


def test_function_space_dir(cg1):
    dir(cg1)


def test_mixed_dual_space_from_element(fs):
    element = fs.ufl_element()
    Vstar = DualSpace(fs.mesh(), element)
    assert is_dual(Vstar)
    assert not is_primal(Vstar)
    assert Vstar == fs.dual()
    assert Vstar.ufl_element() == element


def test_mixed_dual_space_from_subspaces(fs):
    element = fs.ufl_element()
    Vstar = MixedFunctionSpace([V.dual() for V in fs])
    assert is_dual(Vstar)
    assert not is_primal(Vstar)
    assert Vstar == fs.dual()
    assert Vstar.ufl_element() == element


@pytest.mark.xfail
def test_mixed_primal_dual(rt1, dg0):
    Z1 = rt1.dual() * dg0
    Z2 = rt1 * dg0.dual()
    assert Z2 != Z1
    assert not is_dual(Z1)
    assert not is_primal(Z1)
    assert not is_dual(Z2)
    assert not is_primal(Z2)


@pytest.fixture(scope="module", params=[
    "line-line", "line-triangle", "quad-triangle", "triangle3D-quad3D", "hex-prism"])
def meshes(request):
    if request.param == "line-line":
        return UnitIntervalMesh(1), UnitIntervalMesh(2)
    elif request.param == "line-triangle":
        return UnitIntervalMesh(2), UnitSquareMesh(1, 1)
    elif request.param == "quad-triangle":
        return UnitSquareMesh(3, 3, quadrilateral=True), UnitSquareMesh(2, 2)
    elif request.param == "triangle3D-quad3D":
        return UnitIcosahedralSphereMesh(2), UnitCubedSphereMesh(2)
    elif request.param == "hex-prism":
        return UnitCubeMesh(2, 2, 2, hexahedral=True), ExtrudedMesh(UnitSquareMesh(2, 2), 2)
    else:
        raise ValueError


def test_reconstruct_mesh(meshes, dual):
    V1 = FunctionSpace(meshes[0], "Lagrange", 1)
    V2 = FunctionSpace(meshes[1], "Lagrange", 1)
    if dual:
        V1, V2 = V1.dual(), V2.dual()
    assert V1.reconstruct(mesh=meshes[1], family="Lagrange") == V2


@pytest.mark.parametrize("family", ["CG", "DG"])
def test_reconstruct_degree(mesh, family, dual):
    V1 = FunctionSpace(mesh, family, 1)
    V2 = FunctionSpace(mesh, family, 2)
    if dual:
        V1, V2 = V1.dual(), V2.dual()
    assert V1.reconstruct(degree=2) == V2
    assert V2.reconstruct(degree=1) == V1


@pytest.mark.parametrize("family", ["CG", "DG"])
def test_reconstruct_mesh_degree(family, dual):
    m1 = UnitIntervalMesh(1)
    m2 = UnitIntervalMesh(2)
    V1 = FunctionSpace(m1, family, 1)
    V2 = FunctionSpace(m2, family, 2)
    if dual:
        V1, V2 = V1.dual(), V2.dual()
    assert V1.reconstruct(mesh=m2, degree=2) == V2
    assert V2.reconstruct(mesh=m1, degree=1) == V1


@pytest.mark.parametrize("family", ["CG", "DG"])
def test_reconstruct_variant(family, dual):
    m1 = UnitIntervalMesh(1)
    V1 = FunctionSpace(m1, family, degree=4, variant="spectral")
    V2 = FunctionSpace(m1, family, degree=4, variant="equispaced")
    if dual:
        V1, V2 = V1.dual(), V2.dual()
    assert V1.reconstruct(variant="equispaced") == V2
    assert V2.reconstruct(variant="spectral") == V1


def test_reconstruct_mixed(fs, mesh, mesh2, dual):
    W1 = fs.dual() if dual else fs
    W2 = W1.reconstruct(mesh=mesh2)
    assert W1.mesh().unique() == mesh
    assert W2.mesh().unique() == mesh2
    assert W1.ufl_element() == W2.ufl_element()
    for index, V in enumerate(W1):
        V1 = W1.sub(index)
        V2 = W2.sub(index)
        assert is_dual(V1) == is_dual(V2) == dual
        assert is_primal(V1) == is_primal(V2) != dual
        assert V1.mesh() == mesh
        assert V2.mesh() == mesh2
        assert V1.ufl_element() == V2.ufl_element()
        assert V1.index == V2.index == index


def test_reconstruct_sub(fs, mesh, mesh2, dual):
    Z = fs.dual() if dual else fs
    for index, Vsub in enumerate(Z):
        V1 = Z.sub(index)
        V2 = V1.reconstruct(mesh=mesh2)
        assert is_dual(V1) == is_dual(V2) == dual
        assert is_primal(V1) == is_primal(V2) != dual
        assert V1.mesh() == mesh
        assert V2.mesh() == mesh2
        assert V1.ufl_element() == V2.ufl_element()
        assert V1.index == V2.index == index
        assert V1.component == V2.component


@pytest.mark.parametrize("space", ["dg0", "rt1"])
def test_reconstruct_component(space, dg0, rt1, mesh, mesh2, dual):
    Z = {"dg0": dg0, "rt1": rt1}[space]
    if dual:
        Z = Z.dual()
    for component in range(len(Z)):
        V1 = Z.sub(component)
        V2 = V1.reconstruct(mesh=mesh2)
        assert is_dual(V1) == is_dual(V2) == dual
        assert is_primal(V1) == is_primal(V2) != dual
        assert V1.mesh() == mesh
        assert V2.mesh() == mesh2
        assert V1.ufl_element() == V2.ufl_element()
        assert V1.index == V2.index
        assert V1.component == V2.component == (component,)


def test_reconstruct_sub_component(dg0, rt1, mesh, mesh2, dual):
    Z = dg0 * rt1
    if dual:
        Z = Z.dual()
    for index, Vsub in enumerate(Z):
        for component in range(len(Vsub._components)):
            V1 = Z.sub(index).sub(component)
            V2 = V1.reconstruct(mesh=mesh2)
            assert is_dual(V1) == is_dual(V2) == dual
            assert is_primal(V1) == is_primal(V2) != dual
            assert V1.mesh() == mesh
            assert V2.mesh() == mesh2
            assert V1.ufl_element() == V2.ufl_element()
            assert V1.component == V2.component == (component,)
            assert V1.parent is not None and V2.parent is not None
            assert is_dual(V1.parent) == is_dual(V2.parent) == dual
            assert is_primal(V1.parent) == is_primal(V2.parent) != dual
            assert V1.parent.ufl_element() == V2.parent.ufl_element()
            assert V1.parent.index == V2.parent.index == index


# TODO
# class TestFunctionSpaceLayout:
#
#     @pytest.fixture(scope="class")
#     def mesh(self):
#         return UnitIntervalMesh(3)
#
#     @staticmethod
#     def flatten_axis_labels(axis_tree):
#         return tuple(axis.label for axis in axis_tree.nodes)
#
#     def check_space_layout(self, space, layout_labels, indexed_labels):
#         assert self.flatten_axis_labels(space.layout_axes) == layout_labels
#         assert self.flatten_axis_labels(space.axes) == indexed_labels
#
#     @pytest.mark.parametrize(
#         ["layout", "layout_labels"],
#         [
#             [(), ("mesh", "dof")],
#         ],
#     )
#     def test_scalar(self, mesh, layout, layout_labels):
#         indexed_labels = ("firedrake_default_topology", "dof1", "dof0")
#         space = FunctionSpace(mesh, "CG", 1, layout=layout)
#         self.check_space_layout(space, layout_labels, indexed_labels)
#
#     @pytest.mark.parametrize(
#         ["layout", "layout_labels"],
#         [
#             [(), ("mesh", "dof", "dim0")],
#             [("dim0",), ("dim0", "mesh", "dof")],
#         ],
#     )
#     def test_vector(self, mesh, layout, layout_labels):
#         indexed_labels = ("firedrake_default_topology", "dof1", "dim0", "dof0", "dim0")
#
#         vector_space = VectorFunctionSpace(mesh, "CG", 1, layout=layout)
#         self.check_space_layout(vector_space, layout_labels, indexed_labels)
#
#     @pytest.mark.parametrize(
#         ["layout", "layout_labels"],
#         [
#             [(), ("field", "mesh", "dof", "mesh", "dof")],
#             [("mesh",), ("mesh", "field", "dof", "dof")],
#             # This is only valid because the subspaces match
#             # FIXME: currently fails because the axes aren't quite identical
#             # TODO: Test this, should now work
#             # [("mesh", "dof"), ("mesh", "dof", "field")],
#             # Invalid configurations
#             [("dof",), None],
#             [("badlabel",), None],
#         ],
#     )
#     def test_mixed_same_subspaces(self, mesh, layout, layout_labels):
#         cg1_space = FunctionSpace(mesh, "CG", 1)
#
#         mixed_space = MixedFunctionSpace([cg1_space, cg1_space], layout=layout)
#         indexed_labels = (
#             "field",
#             "firedrake_default_topology",
#             "dof1",
#             "dof0",
#             "firedrake_default_topology",
#             "dof1",
#             "dof0",
#         )
#
#         if layout_labels is None:  # invalid configuration
#             with pytest.raises(InvalidFunctionSpaceLayoutException):
#                 self.check_space_layout(mixed_space, layout_labels, indexed_labels)
#         else:
#             self.check_space_layout(mixed_space, layout_labels, indexed_labels)
#
#     @pytest.mark.parametrize(
#         ["layout", "layout_labels"],
#         [
#             [(), ("field", "mesh", "dof", "dim0", "mesh", "dof")],
#             [("mesh",), ("mesh", "field", "dof", "dim0", "dof")],
#         ],
#     )
#     def test_mixed_with_vector_subspace(self, mesh, layout, layout_labels):
#         indexed_labels = (
#             "field",
#             "firedrake_default_topology",
#             "dof1",
#             "dim0",
#             "dof0",
#             "dim0",
#             "firedrake_default_topology",
#             "dof1",
#             "dof0",
#         )
#
#         vector_space = VectorFunctionSpace(mesh, "CG", 1)
#         scalar_space = FunctionSpace(mesh, "CG", 1)
#         mixed_space = MixedFunctionSpace([vector_space, scalar_space], layout=layout)
#         self.check_space_layout(mixed_space, layout_labels, indexed_labels)
#
#     @pytest.mark.parametrize(
#         ["layout", "layout_labels"],
#         [
#             [(), ("field", "mesh", "dof", "dof")],
#             [("mesh",), None],
#         ],
#     )
#     def test_mixed_real(self, mesh, layout, layout_labels):
#         cg1_space = FunctionSpace(mesh, "CG", 1)
#         real_space = FunctionSpace(mesh, "R", 0)
#         mixed_space = MixedFunctionSpace([cg1_space, real_space], layout=layout)
#
#         # '.axes' for Real spaces think that they are just a DG0 space
#         indexed_labels = (
#             "field",
#             "firedrake_default_topology",
#             "dof1",
#             "dof0",
#             "firedrake_default_topology",
#             "dof1",
#             "dof0",
#         )
#
#         if layout_labels is None:  # invalid configuration
#             with pytest.raises(InvalidFunctionSpaceLayoutException):
#                 self.check_space_layout(mixed_space, layout_labels, indexed_labels)
#         else:
#             self.check_space_layout(mixed_space, layout_labels, indexed_labels)


@pytest.mark.parametrize("family", ("CG", "BDM", "DG"))
@pytest.mark.parametrize("shape", (0, 2, (2, 3)), ids=("0", "2", "(2,3)"))
def test_broken_space(mesh, shape, family):
    """Check that FunctionSpace.broken_space returns the a
    FunctionSpace with the correct element.
    """
    kwargs = {"variant": "spectral"} if family == "DG" else {}

    elem = FiniteElement(family, mesh.ufl_cell(), 1, **kwargs)

    if not isinstance(shape, int):
        make_element = lambda elem: TensorElement(elem, shape=shape)
    elif shape > 0:
        make_element = lambda elem: VectorElement(elem, dim=shape)
    else:
        make_element = lambda elem: elem

    fs = FunctionSpace(mesh, make_element(elem))
    broken = fs.broken_space()
    expected = FunctionSpace(mesh, make_element(BrokenElement(elem)))

    assert broken == expected


def test_mixed_broken_space(mesh):
    """Check that MixedFunctionSpace.broken_space returns the a
    MixedFunctionSpace with the correct element.
    """

    mixed_elem = MixedElement([
        FiniteElement("CG", mesh.ufl_cell(), 1),
        VectorElement("BDM", mesh.ufl_cell(), 2, dim=2),
        TensorElement("DG", mesh.ufl_cell(), 1, shape=(2, 3), variant="spectral")
    ])
    broken_elem = MixedElement([BrokenElement(elem) for elem in mixed_elem.sub_elements])

    mfs = FunctionSpace(mesh, mixed_elem)
    broken = mfs.broken_space()
    expected = FunctionSpace(mesh, broken_elem)

    assert broken == expected


@pytest.mark.parallel([1, 3])
@pytest.mark.parametrize("element", [
    pytest.param(BrokenElement(FiniteElement("Q", hexahedron, 2)), id="broken-Q"),
    pytest.param(BrokenElement(FiniteElement("NCE", hexahedron, 2)), id="broken-NCE"),
    pytest.param(FiniteElement("DPC", hexahedron, 2), id="DPC"),
])
@pytest.mark.parametrize("wrap", [pytest.param(lambda e: e, id="unwrapped"), VectorElement, TensorElement])
def test_hexahedral_cell_local_dofs(element, wrap):
    """Each hexahedron contributes a full set of independent degrees of freedom."""
    mesh = UnitCubeMesh(2, 2, 2, hexahedral=True)
    V = FunctionSpace(mesh, wrap(element))
    dofs_per_cell = V.finat_element.space_dimension() * V.block_size
    assert V.dim() == mesh.cells.global_size * dofs_per_cell


@pytest.mark.parametrize(
    "names,expected",
    [
        (("a", "b"), ("a", "b")),
        (("a", None), ("a", "functionspace1")),
        ((None, "b"), ("functionspace0", "b")),
        ((None, None), ("functionspace0", "functionspace1")),
        (("a", "a"), ("a", "a_0")),
        (("a", "b", "a"), ("a", "b", "a_0")),
        (("a", "a", "b", "a"), ("a", "a_0", "b", "a_1")),
    ]
)
def test_mixed_space_labels_axes_with_subspace_names(names, expected):
    mesh = UnitIntervalMesh(1)
    W = None
    for name in names:
        V = FunctionSpace(mesh, "CG", 1, name=name)
        if W is None:
            W = V
        else:
            W *= V
    assert W._labels == W.field_axis.component_labels == expected
