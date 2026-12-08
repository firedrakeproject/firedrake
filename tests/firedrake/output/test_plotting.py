import pytest
import numpy as np
from firedrake import *

try:
    from firedrake.pyplot import *
    import matplotlib.pyplot as plt
    import matplotlib.colors
    from matplotlib.animation import FuncAnimation
    from mpl_toolkits.mplot3d import Axes3D
except ImportError:
    # Matplotlib is not installed, tests should be skipped
    pass


@pytest.fixture(autouse=True)
def autouse_clear_pyplot_figures(clear_pyplot_figures):
    pass


@pytest.mark.skipplot
def test_plotting_1d():
    mesh = UnitIntervalMesh(32)
    CG = FunctionSpace(mesh, "CG", 1)
    DG = FunctionSpace(mesh, "DG", 0)
    x, = SpatialCoordinate(mesh)

    u = assemble(interpolate(8 * x * (1 - x), CG))
    v = project(8 * x * (1 - x), DG)

    patches = plot(u, edgecolor='black', linestyle='--')
    assert patches is not None

    fig, axes = plt.subplots()
    plot(v, edgecolor='tab:green', label='v', axes=axes)
    legend = axes.legend(loc='upper right')
    assert len(legend.get_texts()) == 1


@pytest.mark.skipplot
def test_plotting_1d_high_degree():
    mesh = UnitIntervalMesh(2)
    V8 = FunctionSpace(mesh, "DG", 8)
    V12 = FunctionSpace(mesh, "DG", 12)
    x, = SpatialCoordinate(mesh)

    expr = conditional(x < .5, 2**17 * x**4 * (0.5 - x)**4, 1)
    u = project(expr, V8)
    v = project(expr, V12)
    fig, axes = plt.subplots()
    patches = plot(u, edgecolor='tab:blue', axes=axes)
    assert patches is not None
    patches = plot(v, linestyle='--', edgecolor='tab:orange', axes=axes)
    assert patches is not None


@pytest.mark.skipplot
def test_plot_wrong_inputs():
    mesh = UnitSquareMesh(32, 32)
    with pytest.raises(TypeError):
        plot(mesh)

    Q = FunctionSpace(mesh, family='CG', degree=1)
    x, y = SpatialCoordinate(mesh)
    q = assemble(interpolate(x - y, Q))
    with pytest.raises(ValueError):
        plot(q)


@pytest.mark.skipplot
def test_plotting_scalar_field():
    mesh = UnitSquareMesh(10, 10)
    V = FunctionSpace(mesh, "CG", 1)
    f = Function(V)
    x = SpatialCoordinate(mesh)
    f.interpolate(x[0] + x[1])

    # Plot without first creating axes
    contours = tricontour(f)

    # Create axes first then plot
    fig, axes = plt.subplots(ncols=3, sharex=True, sharey=True)
    contours = tricontour(f, axes=axes[0])
    assert contours is not None
    assert not contours.filled
    fig.colorbar(contours, ax=axes[0])

    filled_contours = tricontourf(f, axes=axes[1])
    assert filled_contours is not None
    assert filled_contours.filled
    fig.colorbar(filled_contours, ax=axes[1])


@pytest.mark.skipplot
def test_tripcolor_shading():
    mesh = UnitSquareMesh(10, 10)
    x = SpatialCoordinate(mesh)

    V0 = FunctionSpace(mesh, "DG", 0)
    f0 = Function(V0)

    V1 = FunctionSpace(mesh, "DG", 1)
    f1 = Function(V1)

    f0.project(x[0] + x[1])
    f1.project(x[0] + x[1])

    fig, axes = plt.subplots(ncols=4, sharex=True, sharey=True)

    collection = tripcolor(f0, num_sample_points=1, axes=axes[0])
    assert collection.get_array().shape[0] == 3 * mesh.num_cells()

    collection = tripcolor(f1, num_sample_points=1, axes=axes[1])
    assert collection.get_array().shape[0] == 3 * mesh.num_cells()

    collection = tripcolor(f0, num_sample_points=1, shading="flat", axes=axes[2])
    assert collection.get_array().shape[0] == mesh.num_cells()

    collection = tripcolor(f1, num_sample_points=1, shading="flat", axes=axes[3])
    assert collection.get_array().shape[0] == mesh.num_cells()


@pytest.mark.skipplot
def test_plotting_quadratic():
    mesh = UnitSquareMesh(10, 10)
    V = FunctionSpace(mesh, "CG", 2)
    f = Function(V)
    x = SpatialCoordinate(mesh)
    f.interpolate(x[0] ** 2 + x[1] ** 2)

    fig, axes = plt.subplots()
    contours = tricontour(f, axes=axes)
    assert contours is not None


@pytest.mark.skipplot
def test_tricontour_quad_mesh():
    mesh = UnitSquareMesh(10, 10, quadrilateral=True)
    V = FunctionSpace(mesh, "CG", 1)
    f = Function(V)
    x = SpatialCoordinate(mesh)
    f.interpolate(x[0] ** 2 + x[1] ** 2)

    fig, axes = plt.subplots()
    contours = tricontourf(f, axes=axes)
    colorbar = fig.colorbar(contours)
    assert contours is not None
    assert colorbar is not None


@pytest.mark.skipplot
def test_tricontour_extruded_mesh():
    nx = 12
    Lx = Constant(3.0)
    interval = IntervalMesh(nx, float(Lx))
    rectangle = ExtrudedMesh(interval, 1)
    Vc = rectangle.coordinates.function_space()
    x = SpatialCoordinate(rectangle)
    expr = as_vector((x[0], (1 - 0.5 * x[0] / Lx) * x[1] + 0.25 * x[0] / Lx))
    f = assemble(interpolate(expr, Vc))
    mesh = Mesh(f)

    V = FunctionSpace(mesh, "CG", 1, vfamily="CG", vdegree=1)
    f = Function(V)
    x = SpatialCoordinate(mesh)
    f.interpolate(x[0] + x[1])

    fig, axes = plt.subplots()
    contours = tricontourf(f, axes=axes)
    colorbar = fig.colorbar(contours)
    assert contours is not None
    assert colorbar is not None


@pytest.mark.skipplot
def test_fn_plotter_extruded_mesh_multiple_layers():
    nx, nz = 8, 4
    interval = UnitIntervalMesh(nx)
    rectangle = ExtrudedMesh(interval, nz)
    fn_plotter = FunctionPlotter(rectangle, num_sample_points=1)
    assert fn_plotter.triangulation.triangles.shape[0] == 2 * nx * nz


@pytest.mark.skipplot
@pytest.mark.parametrize("family,degree", [("CG", 2), ("DG", 1)])
def test_fn_plotter_extruded_mesh_offsets(family, degree):
    # Only spaces whose nodes are numbered consecutively up a column have a
    # vertical offset of 1; CG2 has an offset of 2 and DQ1 an offset of 4.
    mesh = ExtrudedMesh(UnitIntervalMesh(4), 3)
    x, y = SpatialCoordinate(mesh)

    fn_plotter = FunctionPlotter(mesh, num_sample_points=10)
    coords = fn_plotter(mesh.coordinates).reshape(-1, 2)

    V = FunctionSpace(mesh, family, degree)
    u = assemble(interpolate(x + 2 * y, V))

    # A linear function is in every one of these spaces, so sampling it must
    # reproduce it exactly at the sample points.
    assert np.allclose(fn_plotter(u), coords[:, 0] + 2 * coords[:, 1])


@pytest.mark.skipplot
@pytest.mark.parametrize("family,degree", [("Morley", 2), ("Hermite", 3), ("Reduced-Hermite", 3), ("RT", 1),
                                           ("Bernardi-Raugel", 1), ("Rotated-Bernardi-Raugel", 1)])
def test_fn_plotter_mapped_element(family, degree):
    # The basis functions of these elements are not the pullback of the
    # reference basis functions, so they must be mapped before sampling.
    mesh = UnitSquareMesh(3, 2)
    x, y = SpatialCoordinate(mesh)

    fn_plotter = FunctionPlotter(mesh, num_sample_points=10)

    V = FunctionSpace(mesh, family, degree)
    if V.value_shape:
        u = project(as_vector([sin(x), cos(y)]), V)
        DG = VectorFunctionSpace(mesh, "DG", V.ufl_element().embedded_superdegree)
    else:
        u = project(sin(x) * cos(y), V)
        DG = FunctionSpace(mesh, "DG", V.ufl_element().embedded_superdegree)

    # The interpolant of u in DG is exact, and DG needs no mapping, so it
    # gives the correct samples of u.
    expected = fn_plotter(assemble(interpolate(u, DG)))
    assert np.allclose(fn_plotter(u), expected)


@pytest.mark.skipplot
def test_fn_plotter_overridden_pullback():
    mesh = UnitSquareMesh(3, 2)
    element = WithMapping(FiniteElement("DG", mesh.ufl_cell(), 1), "L2 Piola")
    V = FunctionSpace(mesh, element)
    u = project(Constant(1), V)
    fn_plotter = FunctionPlotter(mesh, num_sample_points=10)
    np.testing.assert_allclose(fn_plotter(u), 1)


@pytest.mark.skipplot
def test_quiver_plot():
    mesh = UnitSquareMesh(10, 10)
    V = VectorFunctionSpace(mesh, "CG", 1)
    f = Function(V)
    x = SpatialCoordinate(mesh)
    f.interpolate(as_vector((-x[1], x[0])))

    fig, axes = plt.subplots()
    arrows = quiver(f, axes=axes)
    assert arrows is not None
    fig.colorbar(arrows)


@pytest.mark.skipplot
def test_quiver_plot_vom():
    mesh = UnitSquareMesh(10, 10)
    vom = VertexOnlyMesh(mesh, [[0.5, 0.5], [0.2, 0.8], [0.9, 0.1]])
    V = VectorFunctionSpace(vom, "DG", 0)
    f = Function(V)
    x = SpatialCoordinate(mesh)
    f.interpolate(as_vector((-x[1], x[0])))

    fig, axes = plt.subplots()
    arrows = quiver(f, axes=axes)
    assert arrows is not None
    fig.colorbar(arrows)


@pytest.mark.skipplot
def test_streamplot():
    mesh = UnitSquareMesh(10, 10)
    V = VectorFunctionSpace(mesh, "CG", 1)
    x = SpatialCoordinate(mesh)
    x0 = Constant((.5, .5))
    v = x - x0

    center = assemble(interpolate(2 * as_vector((-v[1], v[0])), V))
    saddle = assemble(interpolate(2 * as_vector((v[0], -v[1])), V))
    r = Constant(.5)
    sink = assemble(interpolate(center - r * v, V))
    zero = Function(V)

    fig, axes = plt.subplots(ncols=1, nrows=4, sharex=True, sharey=True)
    for ax in axes:
        ax.set_aspect("equal")

    color_norm = matplotlib.colors.PowerNorm(gamma=0.5)
    kwargses = [
        {'resolution': 1/48, 'tolerance': 2e-2, 'norm': color_norm, 'seed': 0},
        {'loc_tolerance': 1e-5, 'cmap': 'bone', 'vmax': 1., 'seed': 0},
        {'min_length': 1/4, 'max_time': 5., 'seed': 0},
        {}
    ]
    for ax, function, kwargs in zip(axes, [center, saddle, sink, zero], kwargses):
        lines = streamplot(function, axes=ax, **kwargs)
        colorbar = fig.colorbar(lines, ax=ax)
        assert lines is not None
        assert colorbar is not None


@pytest.mark.skipplot
def test_streamplot_line_collection_kwargs():
    mesh = UnitSquareMesh(10, 10)
    V = VectorFunctionSpace(mesh, "CG", 1)
    x = SpatialCoordinate(mesh)
    v = x - Constant((.5, .5))
    function = assemble(interpolate(2 * as_vector((-v[1], v[0])), V))

    axes = plt.subplots()[1]
    lines = streamplot(function, axes=axes, seed=0, rasterized=True, zorder=5)
    assert lines.get_rasterized()
    assert lines.get_zorder() == 5


@pytest.mark.skipplot
def test_plotting_vector_field():
    mesh = UnitSquareMesh(10, 10)
    V = VectorFunctionSpace(mesh, "CG", 1)
    f = Function(V)
    x = SpatialCoordinate(mesh)
    f.interpolate(as_vector((-x[1], x[0])))

    fig, axes = plt.subplots()
    contours = tricontourf(f, axes=axes)
    assert contours is not None
    fig.colorbar(contours)


@pytest.mark.skipplot
def test_triplot():
    mesh = UnitSquareMesh(10, 10)
    fig, axes = plt.subplots(ncols=2, sharex=True, sharey=True)
    lines = triplot(mesh, axes=axes[0])
    assert lines
    legend = axes[0].legend(loc='upper right')
    assert len(legend.get_texts()) == 4

    colors = ['tab:blue', 'tab:orange', 'tab:green', 'tab:red']
    lines = triplot(mesh, axes=axes[1], interior_kw={'linewidths': 0.5},
                    boundary_kw={'linewidths': 2.0, 'colors': colors})
    legend = axes[1].legend(loc='upper right')
    assert len(legend.get_texts()) == 4


@pytest.mark.skipplot
@pytest.mark.parametrize("boundary_kw", [
    pytest.param({}, id="default-colors"),
    pytest.param({"colors": ["red", "blue", "green", "orange"]}, id="custom-colors"),
])
def test_triplot_exterior_markers(boundary_kw):
    mesh = UnitSquareMesh(1, 1)
    V = FunctionSpace(mesh, "HDiv Trace", 0)
    x, y = SpatialCoordinate(mesh)
    marker = Function(V)
    marker.interpolate(conditional(And(eq(x, 0.5), eq(y, 0.5)), 1, 0))
    mesh.mark_entities(marker, 0)

    _, axes = plt.subplots()
    triplot(mesh, axes=axes, boundary_kw=boundary_kw)
    _, labels = axes.get_legend_handles_labels()
    assert labels == ["1", "2", "3", "4"]


@pytest.mark.skipplot
def test_triplot_quad_mesh():
    mesh = UnitSquareMesh(10, 10, quadrilateral=True)
    fig, axes = plt.subplots()
    lines = triplot(mesh, axes=axes, interior_kw={'facecolors': 'tab:blue'})
    assert lines
    legend = axes.legend(loc='upper right')
    assert len(legend.get_texts()) > 0


@pytest.mark.skipplot
def test_triplot_3d():
    fig = plt.figure()

    axes = fig.add_subplot(2, 2, 1, projection='3d')
    mesh = CylinderMesh(nr=32, nl=4)
    collections = triplot(mesh, axes=axes, boundary_kw={'colors': ['r', 'g']})
    assert collections
    legend = axes.legend()
    assert len(legend.get_texts()) == 2

    axes = fig.add_subplot(2, 2, 2, projection='3d')
    mesh = UnitIcosahedralSphereMesh(3)
    triplot(mesh, axes=axes, interior_kw={'edgecolors': 'white'})
    legend = axes.legend()
    assert len(legend.get_texts()) == 0

    axes = fig.add_subplot(2, 2, 3, projection='3d')
    mesh = UnitCubedSphereMesh(3)
    interior_kw = {'facecolors': 'tab:orange', 'alpha': 0.5}
    triplot(mesh, axes=axes, interior_kw=interior_kw)

    axes = fig.add_subplot(2, 2, 4, projection='3d')
    mesh = UnitCubeMesh(3, 3, 3)
    colors = ['red', 'green', 'blue', 'orange', 'yellow', 'purple']
    boundary_kw = {'facecolors': colors, 'alpha': 0.85, 'linewidths': 0.1}
    collections = triplot(mesh, axes=axes, boundary_kw=boundary_kw)
    assert collections
    legend = axes.legend(loc='upper right')
    assert len(legend.get_texts()) == 6


@pytest.mark.skipplot
def test_trisurf():
    mesh = UnitSquareMesh(10, 10)
    V = FunctionSpace(mesh, "CG", 2)
    f = Function(V)
    x = SpatialCoordinate(mesh)
    f.interpolate(x[0] ** 2 + x[1] ** 2)

    fig = plt.figure()
    axes = fig.add_subplot(111, projection='3d')
    assert isinstance(axes, Axes3D)
    collection = trisurf(f, axes=axes)
    assert collection is not None


@pytest.mark.skipplot
def test_trisurf3d():
    mesh = UnitIcosahedralSphereMesh(2)
    V = FunctionSpace(mesh, "CG", 2)
    f = Function(V)
    x = SpatialCoordinate(mesh)
    f.interpolate(x[0] * x[1] * x[2])

    fig = plt.figure()
    axes = fig.add_subplot(111, projection='3d')
    collection = trisurf(f, axes=axes)
    assert collection is not None


@pytest.mark.skipplot
def test_trisurf3d_quad():
    mesh = UnitCubedSphereMesh(2)
    V = FunctionSpace(mesh, "CG", 2)
    f = Function(V)
    x = SpatialCoordinate(mesh)
    f.interpolate(x[0] * x[1] * x[2])

    fig = plt.figure()
    axes = fig.add_subplot(111, projection='3d')
    collection = trisurf(f, axes=axes)
    assert collection is not None


@pytest.mark.skipplot
def test_tripcolor_movie():
    mesh = UnitSquareMesh(16, 16)
    Q = FunctionSpace(mesh, 'CG', 2)
    x = SpatialCoordinate(mesh)
    t = Constant(0)
    expr = sin(np.pi * (x[0] + 2 * x[1] + t))
    q = assemble(interpolate(expr, Q))

    fig, axes = plt.subplots()
    axes.set_aspect('equal')
    colors = tripcolor(q, num_sample_points=10, vmin=0.0, vmax=1.0, axes=axes)

    fn_plotter = FunctionPlotter(mesh, num_sample_points=10)

    def animate(time):
        t.assign(time)
        q.interpolate(expr)
        colors.set_array(fn_plotter(q).real)

    duration = 6
    fps = 24
    frames = np.linspace(0.0, duration, duration * fps)
    interval = 1e3 / fps
    movie = FuncAnimation(fig, animate, frames=frames, interval=interval)
    assert movie is not None

    # Use a method of the animation to prevent warning about it being unused
    movie.to_jshtml()


@pytest.mark.skipplot
def test_scatter():
    mesh = UnitSquareMesh(10, 10)
    vom = VertexOnlyMesh(mesh, [[0.5, 0.5], [0.2, 0.8], [0.9, 0.1]])

    fig, axes = plt.subplots()
    sc = scatter(vom, axes=axes)

    assert sc is not None
    assert len(sc.get_offsets()) == vom.num_vertices()


@pytest.mark.skipplot
def test_scatter_3d():
    mesh = UnitCubeMesh(5, 5, 5)
    coords_3d = np.random.rand(20, 3)
    vom = VertexOnlyMesh(mesh, coords_3d)

    fig = plt.figure()
    axes = fig.add_subplot(111, projection='3d')
    sc = scatter(vom, axes=axes)
    assert sc is not None
    assert len(sc.get_offsets()) == vom.num_vertices()


@pytest.mark.skipplot
def test_scatter_scalar_field():
    mesh = UnitSquareMesh(10, 10)
    vom = VertexOnlyMesh(mesh, [[0.5, 0.5], [0.2, 0.8], [0.9, 0.1]])
    V = FunctionSpace(vom, "DG", 0)
    f = Function(V)
    f.dat.data[:] = [1.0, 2.0, 3.0]

    fig, axes = plt.subplots()
    sc = scatter(f, axes=axes)
    assert np.allclose(sc.get_array(), f.dat.data_ro)


def test_triplot_manifold_mesh():
    mesh = CircleManifoldMesh(16)
    fig, axes = plt.subplots()
    collections = triplot(mesh, axes=axes)
    assert collections


def _embedded_interval_mesh(expr, dim):
    interval = UnitIntervalMesh(6)
    V = VectorFunctionSpace(interval, "CG", 1, dim=dim)
    x, = SpatialCoordinate(interval)
    return Mesh(assemble(interpolate(expr(x), V)))


@pytest.mark.skipplot
def test_triplot_manifold_mesh_with_boundary():
    # The facets of a 1D mesh are points, so the two ends of an interval
    # embedded into the plane are drawn as markers rather than as segments.
    mesh = _embedded_interval_mesh(lambda x: as_vector([x, x**2]), 2)

    fig, axes = plt.subplots()
    collections = triplot(mesh, axes=axes)
    legend = axes.legend()
    assert [text.get_text() for text in legend.get_texts()] == ["1", "2"]

    offsets = np.concatenate([c.get_offsets() for c in collections[1:]])
    assert np.allclose(np.sort(offsets, axis=0), [[0.0, 0.0], [1.0, 1.0]])
    fig.canvas.draw()


@pytest.mark.skipplot
def test_triplot_manifold_mesh_3d():
    # A curve in space is drawn like one in the plane, but its markers have to
    # be promoted to 3D so that they are sorted by depth along with everything
    # else in the axes.
    mesh = _embedded_interval_mesh(
        lambda x: as_vector([cos(6 * x), sin(6 * x), x]), 3
    )

    fig = plt.figure()
    axes = fig.add_subplot(111, projection='3d')
    collections = triplot(mesh, axes=axes)
    legend = axes.legend()
    assert [text.get_text() for text in legend.get_texts()] == ["1", "2"]

    # The offsets of the markers are projected onto the viewing plane once the
    # axes have been drawn, so read them beforehand.
    offsets = np.concatenate([c.get_offsets() for c in collections[1:]])
    endpoints = [[np.cos(6.0), np.sin(6.0)], [1.0, 0.0]]
    assert np.allclose(np.sort(offsets, axis=0), np.sort(endpoints, axis=0))
    fig.canvas.draw()


@pytest.mark.skipplot
def test_triplot_extruded():
    # The annulus is a periodic extrusion of an interval, so its inner and
    # outer boundaries are the markers of the base mesh on vertical facets.
    mesh = AnnulusMesh(2, 1, nr=4, nt=32)
    fig, axes = plt.subplots()
    collections = triplot(mesh, axes=axes)
    assert collections
    legend = axes.legend(loc='upper right')
    assert len(legend.get_texts()) == 2


@pytest.mark.skipplot
def test_triplot_extruded_horizontal_boundaries():
    # Extruding a closed base mesh leaves the bottom and top of the columns as
    # the only boundaries of the domain.
    circle = CircleManifoldMesh(32, radius=1.0)
    mesh = ExtrudedMesh(circle, layers=4, layer_height=0.15, extrusion_type="radial")

    fig, axes = plt.subplots()
    collections = triplot(mesh, axes=axes)
    assert collections
    legend = axes.legend(loc='upper right')
    assert [text.get_text() for text in legend.get_texts()] == ["bottom", "top"]


@pytest.mark.skipplot
def test_triplot_hex_mesh():
    mesh = UnitCubeMesh(2, 2, 2, hexahedral=True)
    fig = plt.figure()
    axes = fig.add_subplot(111, projection='3d')
    collections = triplot(mesh, axes=axes)
    assert collections
    legend = axes.legend(loc='upper right')
    assert len(legend.get_texts()) == 6

    # The paths of a Poly3DCollection are only populated once the polygons have
    # been projected onto the viewing plane.
    fig.canvas.draw()

    # Every facet of a hexahedron is a quadrilateral, so each of the 6 * 2 * 2
    # boundary facets must be drawn as a polygon with four distinct vertices.
    paths = [path for collection in collections for path in collection.get_paths()]
    assert len(paths) == 24
    for path in paths:
        assert len(np.unique(path.vertices, axis=0)) == 4
