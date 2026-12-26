import collections
import gc
import re
import weakref
from unittest import mock

import numpy as np
import pytest
from immutabledict import immutabledict as idict

import pyop3 as op3


def check_subtree_size(axis_tree, path, pattern, size_fn):

    if not isinstance(path, collections.abc.Mapping):
        path = {axis_label: None for axis_label in path}
    path = idict(path)

    subtree = axis_tree.subtree(path)

    assert re.fullmatch(op3.utils.regexify(pattern), str(subtree.size))

    # Before iterating drop the subtree and linearise
    iterset = axis_tree.drop_subtree(path, allow_empty_subtree=True).linearize(path)

    pytest.xfail("Eager iteration of itersets not supported")
    for path_, ix in iterset.iter(eager=True):
        assert path_ == path
        assert op3.evaluate(subtree.size, ix) == size_fn(*ix.values())


def test_ragged_axis_tree_subtree_sizes():
    """Test subtree sizes.

    In this test the lowest axis depends on the value of the top axis but
    not the middle one.

    """
    axis1 = op3.Axis(3, "A")
    axis2 = op3.Axis(2, "B")
    axis3 = op3.Axis(
        op3.Dat(axis1, data=np.asarray([1, 2, 1], dtype=op3.IntType)),
        "C",
    )
    axes = op3.AxisTree.from_iterable((axis1, axis2, axis3))
    assert axes.local_size == 8

    check_subtree_size(axes, ["A"], "(2 * dat_#_buffer[i_{A}])", lambda i: 2 * [1, 2, 1][i])
    check_subtree_size(axes, ["A", "B"], "dat_#_buffer[i_{A}]", lambda i, j: [1, 2, 1][i])
    check_subtree_size(axes, ["A", "B", "C"], "0", lambda i, j, k: 0)


def test_axis_forest_getitem_is_cached():
    tree_a = op3.AxisTree(op3.Axis(5, "a"))
    tree_b = op3.AxisTree(op3.Axis(5, "b"))
    forest = op3.AxisForest([tree_a, tree_b])
    index = op3.Slice("a", [op3.AffineSliceComponent(None, 1, 4)])

    indexed = forest[index]
    # Fail if the cached lookup indexes the trees again.
    with mock.patch.object(
        op3.axis_tree.tree.AxisForest, "_getitem_uncached",
        side_effect=AssertionError("forest indexes its trees again"),
    ):
        assert forest[index] is indexed


def test_axis_forest_getitem_cache_is_bounded():
    tree_a = op3.AxisTree(op3.Axis(5, "a"))
    tree_b = op3.AxisTree(op3.Axis(5, "b"))
    forest = op3.AxisForest([tree_a, tree_b])

    # Index with a new subset each time, as DirichletBC node sets do, and
    # check that the cache does not keep every index alive.
    nindices = 200
    refs = []
    for _ in range(nindices):
        subset = op3.Dat(op3.Axis(2), data=np.asarray([1, 3], dtype=op3.IntType))
        index = op3.Slice("a", [op3.SubsetSliceComponent(None, subset)])
        forest[index]
        refs.append(weakref.ref(index))
    gc.collect()

    assert sum(ref() is not None for ref in refs) < nindices


def test_build_axis_tree_from_iterable():
    a = op3.AxisComponent(2, "a")
    b = op3.AxisComponent(4, "b")
    c = op3.AxisComponent(6, "c")
    axis_1 = op3.Axis([c], "axis_1")
    axis_2 = op3.Axis([a, b], "axis_2")

    # This is a valid tree since only the leaf is
    # a multi-component axis
    tree = op3.AxisTree.from_iterable([axis_1, axis_2])
    expected_tree = op3.AxisTree.from_nest({axis_1: [axis_2]})

    assert tree == expected_tree

    # This isn't a valid tree since the multi-component axis
    # isn't a leaf, so we expect this to raise
    with pytest.raises(op3.labeled_tree.InvalidTreeException):
        op3.AxisTree.from_iterable([axis_2, axis_1])
