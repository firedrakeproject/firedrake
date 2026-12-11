import pytest

import gem

from tsfc import impero_utils
from gem.gem import Index, Indexed, IndexSum, Product, Variable


def test_loop_fusion():
    i = Index()
    j = Index()
    Ri = Indexed(Variable('R', (6,)), (i,))

    def make_expression(i, j):
        A = Variable('A', (6,))
        s = IndexSum(Indexed(A, (j,)), (j,))
        return Product(Indexed(A, (i,)), s)

    e1 = make_expression(i, j)
    e2 = make_expression(i, i)

    def gencode(expr):
        impero_c = impero_utils.compile_gem([(Ri, expr)], (i, j))
        return impero_c.tree

    assert len(gencode(e1).children) == len(gencode(e2).children)


if __name__ == "__main__":
    import os
    import sys
    pytest.main(args=[os.path.abspath(__file__)] + sys.argv[1:])


def reduction_view():
    """A view of the reduction y_m = sum_j A_mj x_j, and its bound index m."""
    m, j = gem.indices(2)
    view = gem.ComponentTensor(gem.IndexSum(gem.Product(
        gem.Indexed(gem.Variable('A', (3, 4)), (m, j)),
        gem.Indexed(gem.Variable('x', (4,)), (j,))), (j,)), (m,))
    return view, m


def stored_tensors(assignments, prefix_ordering):
    """The tensors that compiling the assignments stores."""
    impero_c = impero_utils.compile_gem(assignments, prefix_ordering)
    return [t for t in impero_c.temporaries
            if isinstance(t, gem.ComponentTensor)]


def test_reduction_view_is_shared_by_its_readers():
    """Several readers of a view read the reduction without a copy."""
    view, m = reduction_view()
    i, k = gem.indices(2)
    u = gem.Indexed(gem.Variable('u', (3, 3)), (i, k))
    value = gem.Product(gem.Indexed(view, (i,)), gem.Indexed(view, (k,)))
    assert not stored_tensors([(u, value)], (i, k))


def test_reduction_view_read_elsewhere_keeps_its_storage():
    """A loop over the bound index of a view cannot read its other entries."""
    view, m = reduction_view()
    k = gem.Index(extent=3)
    v = gem.Indexed(gem.Variable('v', (3, 3)), (m, k))
    value = gem.Product(gem.Indexed(gem.Variable('w', (3,)), (m,)),
                        gem.Indexed(view, (k,)))
    assert stored_tensors([(v, value)], (m, k))


def test_reduction_view_read_whole_keeps_its_storage():
    """A view read whole, as a FlexiblyIndexed reshape, keeps its storage."""
    view, m = reduction_view()
    i = gem.Index(extent=3)
    u = gem.Indexed(gem.Variable('u', (3,)), (i,))
    value = gem.FlexiblyIndexed(view, ((0, ((i, 1),)),))
    assert stored_tensors([(u, value)], (i,))
