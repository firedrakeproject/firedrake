import numbers

import numpy as np
import pytest
from mpi4py import MPI
from pytest_mpi import parallel_assert

import pyop3 as op3


@pytest.fixture
def dat():
    axes = op3.AxisTree.from_iterable([5, 3])
    return op3.Dat.zeros(axes)


@pytest.mark.parametrize("mode", ["buffer", "array"])
def test_passing_data_does_not_copy(dat, mode):
    if mode == "buffer":
        new_dat = op3.Dat(dat.axes, buffer=dat.buffer)
    else:
        new_dat = op3.Dat(dat.axes, data=dat.data_rw)

    dat.data_wo.ravel()[1] = 666
    assert new_dat.data_ro.ravel()[1] == 666


def test_copy(dat):
    new_dat = dat.copy()
    dat.assign(1, eager=True)

    assert new_dat.axes == dat.axes
    assert np.allclose(new_dat.data_ro, 0)
    assert np.allclose(dat.data_ro, 1)


def test_eager_zero(dat):
    dat.assign(1, eager=True)
    assert np.allclose(dat.data_ro, 1)

    expr = dat.zero(eager=True)
    assert np.allclose(dat.data_ro, 0)
    assert expr is None, "Eager assignment returns 'None'"


def test_lazy_zero(dat):
    dat.assign(1, eager=True)
    assert np.allclose(dat.data_ro, 1)

    expr = dat.zero()
    assert np.allclose(dat.data_ro, 1)

    expr()
    assert np.allclose(dat.data_ro, 0)


def test_eager_assign(dat):
    expr = dat.assign(1, eager=True)
    assert np.allclose(dat.data_ro, 1)
    assert expr is None, "Eager assignment returns 'None'"


def test_lazy_assign(dat):
    expr = dat.assign(1)
    assert np.allclose(dat.data_ro, 0)

    expr()
    assert np.allclose(dat.data_ro, 1)


@pytest.mark.parametrize("mode", ["max", "min"])
@pytest.mark.parametrize("eager_strategy", ["array", "compile"])
@pytest.mark.parallel(nprocs=[1, 2])
def test_eager_assign_modes(mode, eager_strategy):
    axis = op3.Axis(10)
    initial = 4.5
    dat = op3.Dat(axis, data=np.full(10, initial, dtype=np.float64))
    other = op3.Dat(axis, data=np.arange(10, dtype=np.float64))

    dat.assign(other, mode, eager=True, eager_strategy=eager_strategy)

    reduction = {"max": np.maximum, "min": np.minimum}[mode]
    assert np.allclose(dat.data_ro, reduction(other.data_ro, initial))


def test_assign_subset(dat):
    dat[::2, 1].assign(1, eager=True)
    assert np.allclose(dat.data_ro.reshape((5, 3))[::2, 1], 1)
    assert dat.data_ro.sum() == 3


def test_axpy(dat):
    dat2 = dat.copy()
    dat2.assign(2, eager=True)

    dat.axpy(3, dat2)
    assert np.allclose(dat.data_ro, 3*2)


@pytest.mark.parallel(nprocs=[1, 2])
def test_reordered_view_axpy_uses_buffer_order() -> None:
    axis = op3.Axis(
        [op3.AxisComponent(2, label="a"), op3.AxisComponent(2, label="b")],
        label="field",
    )
    dat = op3.Dat(axis, data=np.array([10, 20, 30, 40], dtype=op3.ScalarType))
    other = op3.Dat(axis, data=np.array([1, 2, 3, 4], dtype=op3.ScalarType))

    dat[["b", "a"]].axpy(1, other)

    assert np.array_equal(dat.data_ro, [11, 22, 33, 44])


@pytest.mark.parallel(nprocs=[1, 2])
@pytest.mark.parametrize(
    ("sizes", "selected"),
    [((1, 1), ("b", "a")),
     ((2, 3), ("b", "a")),
     ((1, 2, 3), ("c", "a"))],
)
def test_reordered_view_vec(sizes: tuple[int, ...], selected: tuple[str, ...]) -> None:
    labels = ("a", "b", "c")[:len(sizes)]
    axis = op3.Axis(
        [op3.AxisComponent(size, label=label) for label, size in zip(labels, sizes)],
        label="field",
    )
    dat = op3.Dat(axis, data=np.arange(sum(sizes), dtype=op3.ScalarType))
    view = dat[list(selected)]
    offsets = dict(zip(labels, np.cumsum((0, *sizes[:-1]))))
    ordered = np.concatenate([
        np.arange(offsets[label], offsets[label] + sizes[labels.index(label)])
        for label in selected
    ])
    original = dat.data_ro.copy()

    assert view.buffer is dat.buffer
    assert np.array_equal(view.data_ro, original[np.sort(ordered)])
    with dat.vec_ro as vec:
        assert np.shares_memory(vec.array_r, dat.data_ro)
    with view.vec_ro as vec:
        assert np.array_equal(vec.array_r, original[ordered])

    with view.vec_wo as vec:
        vec.array_w[...] = np.arange(ordered.size) + 10
    expected = original.copy()
    expected[ordered] = np.arange(ordered.size) + 10
    assert np.array_equal(dat.data_ro, expected)

    with view.vec_rw as vec:
        assert np.array_equal(vec.array_r, expected[ordered])
        vec.array_w[...] += 1
    expected[ordered] += 1
    assert np.array_equal(dat.data_ro, expected)
    with view.vec_ro as vec:
        assert np.array_equal(vec.array_r, expected[ordered])


def test_maxpy(dat):
    dat2 = dat.copy()
    dat3 = dat.copy()
    dat2.assign(2, eager=True)
    dat3.assign(3, eager=True)

    dat.maxpy((2, 3), (dat2, dat3))
    assert np.allclose(dat.data_ro, 2*2 + 3*3)


def test_dat_state_tracking(dat):
    d1 = dat
    d2 = op3.Dat.zeros_like(dat)

    assert d1.dat_version == 0
    assert d2.dat_version == 0

    # Access data_ro property
    d1.data_ro
    assert d1.dat_version == 0
    assert d2.dat_version == 0

    # Access data_rw property
    d1.data_rw
    assert d1.dat_version == 1
    assert d2.dat_version == 0

    # Access data_wo property
    d2.data_wo[...] += 1
    assert d1.dat_version == 1
    assert d2.dat_version == 1

    # Access zero property
    d1.zero(eager=True)
    assert d1.dat_version == 2
    assert d2.dat_version == 1

    # Copy d2 into d1
    d1.assign(d2, eager=True)
    assert d1.dat_version == 3
    assert d2.dat_version == 1

    # Context managers (modify d1 and d2)
    with d1.vec_wo:
        pass

    with d2.vec_rw:
        pass

    assert d1.dat_version == 4
    assert d2.dat_version == 2

    # parloop
    d3 = op3.Dat.zeros_like(d1)
    assert d3.dat_version == 0
    k = op3.Function.from_c_string(
        "write",
        "*v = 1;",
        [("v", d3.dtype, op3.WRITE)],
    )
    op3.loop(op3.Axis(1).iter(), k(d3), eager=True)
    assert d3.dat_version == 1


def test_accessing_data_with_halos_increments_dat_version(dat):
    assert dat.dat_version == 0
    dat.data_ro_with_halos
    assert dat.dat_version == 0
    dat.data_rw_with_halos
    assert dat.dat_version == 1


def test_nested_vec_context_raises(dat):
    with dat.vec_ro:
        with pytest.raises(op3.exceptions.NestedVecContextException):
            with dat.vec_ro:
                pass


def test_data_write_inside_vec_context_raises(dat):
    with dat.vec_rw:
        with pytest.raises(op3.exceptions.FrozenBufferException):
            dat.data_wo[...] = 1


class TestDatLinalg:

    @pytest.fixture(params=[np.float64, np.complex128])
    def scalar_type(self, request):
        return request.param

    @pytest.fixture
    def axes(self):
        return op3.AxisTree.from_iterable([5, 3])

    @pytest.fixture
    def x(self, axes, scalar_type):
        return op3.Dat.zeros(axes, dtype=scalar_type)

    @pytest.fixture
    def y(self, axes, scalar_type):
        return op3.Dat(axes, data=np.arange(1, 16, dtype=scalar_type))

    @pytest.fixture
    def x2(self, scalar_type):
        return op3.Dat.from_sequence([1, 2, 3], dtype=scalar_type)

    @pytest.fixture
    def y2(self, scalar_type):
        return op3.Dat.from_sequence([6, 7], dtype=scalar_type)

    @pytest.fixture
    def z(self, x):
        return op3.Dat.zeros_like(x)

    def test_add(self, x, y, z):
        x.data_wo[...] = 2 * y.data_ro
        z.assign(x+y, eager=True)
        assert (z.data_ro == 3 * y.data_ro).all()

    def test_sub(self, x, y, z):
        x.data_wo[...] = 2 * y.data_ro
        z.assign(x-y, eager=True)
        assert (z.data_ro == y.data_ro).all()

    def test_mul(self, x, y, z):
        x.data_wo[...] = 2 * y.data_ro
        z.assign(x*y, eager=True)
        assert (z.data_ro == 2 * y.data_ro * y.data_ro).all()

    def test_div(self, x, y, z):
        x.data_wo[...] = 2 * y.data_ro
        z.assign(x/y, eager=True)
        assert (z.data_ro == 2.0).all()

    def test_add_shape_mismatch(self, x2, y2, z):
        with pytest.raises(ValueError):
            z.assign(x2+y2, eager=True)

    def test_sub_shape_mismatch(self, x2, y2, z):
        with pytest.raises(ValueError):
            z.assign(x2-y2, eager=True)

    def test_mul_shape_mismatch(self, x2, y2, z):
        with pytest.raises(ValueError):
            z.assign(x2*y2, eager=True)

    def test_div_shape_mismatch(self, x2, y2, z):
        with pytest.raises(ValueError):
            z.assign(x2/y2, eager=True)

    def test_add_scalar(self, x, y, z):
        x.data_wo[...] = y.data_ro + 1.0
        z.assign(y+1, eager=True)
        assert (z.data_ro == x.data_ro).all()

    def test_radd_scalar(self, x, y, z):
        x.data_wo[...] = y.data_ro + 1.0
        z.assign(1+y, eager=True)
        assert (z.data_ro == x.data_ro).all()

    def test_sub_scalar(self, x, y, z):
        x.data_wo[...] = y.data_ro - 1.0
        z.assign(y-1, eager=True)
        assert (z.data_ro == x.data_ro).all()

    def test_rsub_scalar(self, x, y, z):
        x.data_wo[...] = 1. - y.data_ro
        z.assign(1-y, eager=True)
        assert (z.data_ro == x.data_ro).all()

    def test_mul_scalar(self, x, y, z):
        x.data_wo[...] = 2 * y.data_ro
        z.assign(y*2., eager=True)
        assert (z.data_ro == x.data_ro).all()

    def test_rmul_scalar(self, x, y, z):
        x.data_wo[...] = 2 * y.data_ro
        z.assign(2.*y, eager=True)
        assert (z.data_ro == x.data_ro).all()

    def test_div_scalar(self, x, y, z):
        x.data_wo[...] = 2 * y.data_ro
        z.assign(x/2., eager=True)
        assert (z.data_ro == y.data_ro).all()

    def test_iadd(self, x, y):
        x.data_wo[...] = 2 * y.data_ro
        x += y
        assert (x.data == 3 * y.data).all()

    def test_isub(self, x, y):
        x.data_wo[...] = 2 * y.data_ro
        x -= y
        assert (x.data == y.data).all()

    def test_imul(self, x, y):
        x.data_wo[...] = 2 * y.data_ro
        x *= y
        assert (x.data == 2 * y.data * y.data).all()

    def test_iadd_shape_mismatch(self, x2, y2):
        with pytest.raises(ValueError):
            x2 += y2

    def test_isub_shape_mismatch(self, x2, y2):
        with pytest.raises(ValueError):
            x2 -= y2

    def test_imul_shape_mismatch(self, x2, y2):
        with pytest.raises(ValueError):
            x2 *= y2

    def test_iadd_scalar(self, x, y):
        x.data_wo[...] = y.data_ro + 1.
        y += 1.0
        assert (x.data == y.data).all()

    def test_isub_scalar(self, x, y):
        x.data_wo[...] = y.data_ro - 1.
        y -= 1.0
        assert (x.data == y.data).all()

    def test_imul_scalar(self, x, y):
        x.data_wo[...] = 2 * y.data_ro
        y *= 2.0
        assert (x.data == y.data).all()

    def test_idiv_scalar(self, x, y):
        x.data_wo[...] = 2 * y.data_ro
        x /= 2.0
        assert (x.data == y.data).all()

    def test_norm(self):
        d = op3.Dat.from_sequence([3, 4], dtype=float)
        assert abs(d.norm - 5) < 1e-12
        assert isinstance(d.norm, numbers.Real)

    def test_inner(self):
        d1 = op3.Dat.from_sequence([3, 4], dtype=float)
        d2 = op3.Dat.empty_like(d1)
        d2.data_wo[...] = [4, 5]

        i1 = d1.inner(d2)
        assert abs(i1 - 32) < 1e-12

        i2 = d2.inner(d1)
        assert abs(i2 - 32) < 1e-12


@pytest.mark.parametrize("reshaped", ["lhs", "rhs"])
def test_linear_reshaped_assign(reshaped):
    axes1 = op3.AxisTree.from_iterable([10, 3])
    axes2 = op3.AxisTree(op3.Axis(15))

    dat1 = op3.Dat(axes1, data=np.arange(30))
    dat2 = op3.Dat.zeros(axes2, dtype=dat1.dtype)

    dat1_indexed = dat1[::2]

    if reshaped == "lhs":
        lhs = dat2.reshape(op3.AxisTree(dat1_indexed.axes.node_map))
        rhs = dat1_indexed
    else:
        assert reshaped == "rhs"
        lhs = dat2
        rhs = dat1_indexed.reshape(dat2.axes)

    lhs.assign(rhs, eager=True, eager_strategy="compile")

    assert np.equal(dat2.data_ro.ravel(), dat1.data_ro[::2].ravel()).all()


@pytest.mark.parametrize("reshaped", ["lhs", "rhs"])
def test_reshaped_indexed_assign_array_raises(reshaped):
    axes1 = op3.AxisTree.from_iterable([10, 3])
    axes2 = op3.AxisTree(op3.Axis(15))

    dat1 = op3.Dat(axes1, data=np.arange(30))
    dat2 = op3.Dat.zeros(axes2, dtype=dat1.dtype)

    dat1_reshaped = dat1[::2].reshape(dat2.axes)

    if reshaped == "lhs":
        lhs, rhs = dat1_reshaped, dat2
    else:
        assert reshaped == "rhs"
        lhs, rhs = dat2, dat1_reshaped

    with pytest.raises(op3.exceptions.InvalidArrayAccessException):
        lhs.assign(rhs, eager=True, eager_strategy="array")


@pytest.fixture
def sf():
    comm = MPI.COMM_WORLD

    if comm.size == 2:
        if comm.rank == 0:
            size = 15
            ilocal = np.asarray([11, 12, 13, 14], dtype=op3.IntType)
            iremote = np.asarray([[1, 2], [1, 3], [1, 4], [1, 8]], dtype=op3.IntType)
        else:
            size = 15
            ilocal = np.empty(0, dtype=op3.IntType)
            iremote = np.empty((0, 2), dtype=op3.IntType)
        return op3.StarForest.from_graph(size, ilocal, iremote, comm)
    else:
        assert comm.size == 1
        return op3.LocalStarForest(5, comm=comm)


@pytest.mark.parallel([1, 2])
@pytest.mark.parametrize("method", ["array", "compile", "lazy"])
def test_inc_assign_does_not_double_count_ghosts(sf, method):
    axes = op3.Axis(op3.AxisComponent.from_sf(sf))
    f = op3.Dat.empty(axes)
    f.assign(1, eager=True)
    g = f.copy()

    if method == "lazy":
        insn = f.assign(g, "inc")
        insn()
    else:
        f.assign(g, "inc", eager=True, eager_strategy=method)
    parallel_assert((f.data_ro == 2).all())


@pytest.mark.parametrize("index", [
    pytest.param((3, 1), id="unit_indexed_axis_tree"),
    pytest.param((slice(None, None, 2), 1), id="indexed_axis_tree"),
    pytest.param(Ellipsis, id="axis_tree")
])
def test_indexed_dat_data_matches_numpy_indexing(index):
    axes = op3.AxisTree.from_iterable([5, 3])
    data = np.arange(axes.size, dtype=np.float64)
    dat = op3.Dat(axes, data=data)

    expected = data.reshape((5, 3))[index]
    assert np.allclose(dat[index].data_ro.ravel(), expected.ravel())


@pytest.mark.parametrize("data_accessor", ["data_wo", "data_wo_with_halos", "data_rw", "data_rw_with_halos"])
@pytest.mark.parametrize("value", [
    pytest.param(3.0, id="scalar"),
    pytest.param(np.arange(15, dtype=np.float64).reshape(5, 3), id="array")
])
def test_dat_data_setters(data_accessor, value):
    """Test that ``dat.data_wo = x`` works (as opposed to ``dat.data_wo[...] = x``)."""
    axes = op3.AxisTree.from_iterable([5, 3])
    dat = op3.Dat.zeros(axes)
    setattr(dat, data_accessor, value)
    assert np.array_equal(dat.data_ro, np.broadcast_to(value, (5, 3)))


@pytest.mark.parametrize("index", [
    pytest.param((slice(None, None, 2), 1)),
    pytest.param((slice(1, 3), slice(0, 2))),
    pytest.param(slice(None, None, 2))
])
def test_indexed_dat_write_writes_indexed_entries(index):
    axes = op3.AxisTree.from_iterable([5, 3])
    dat = op3.Dat.zeros(axes)
    expected = np.zeros((5, 3))
    value = np.arange(1, expected[index].size + 1, dtype=np.float64).reshape(expected[index].shape)
    dat[index].data_wo = value
    expected[index] = value
    assert np.array_equal(dat.data_ro, expected)
