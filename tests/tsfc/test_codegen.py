import numpy
import pytest

from gem import gem
from tsfc import impero, impero_utils
from tsfc.flop_count import count_flops
from gem.gem import Index, Indexed, IndexSum, Product, Variable, jagged_lattice
from gem.interpreter import evaluate
from gem.node import traversal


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


def test_jagged_index_codegen(monkeypatch):
    import loopy as lp
    import tsfc.loopy

    # Execute the generated code so we check the numbers, not just the loop bounds
    monkeypatch.setattr(tsfc.loopy, "target", lp.ExecutableCTarget())

    n = 4
    extent = n + 1
    npts = 3
    ndof = (n + 1) * (n + 2) // 2

    rng = numpy.random.default_rng(7)
    # Table zero-padded outside the simplex lattice p + q > n, and a
    # clamped Morton index table for the coefficient gather
    B = rng.random((extent, extent, npts))
    morton = numpy.zeros((extent, extent), dtype=gem.uint_type)
    for p_, q_ in numpy.ndindex(morton.shape):
        if p_ + q_ > n:
            B[p_, q_] = 0.0
        else:
            morton[p_, q_] = (p_ + q_) * (p_ + q_ + 1) // 2 + q_
    c = rng.random(ndof)

    i = Index(name="i", extent=npts)
    p = Index(name="p", extent=extent)
    q = gem.JaggedIndex(name="q", extent=extent, parents=(p,))

    dof = gem.VariableIndex(Indexed(gem.Literal(morton, dtype=gem.uint_type), (p, q)))
    integrand = Product(Indexed(Variable("c", (ndof,)), (dof,)),
                        Indexed(gem.Literal(B), (p, q, i)))
    expr = IndexSum(integrand, (p, q))

    u = Variable("u", (npts,))
    impero_c = impero_utils.compile_gem([(Indexed(u, (i,)), expr)], (i, p, q))
    args = [lp.GlobalArg("u", dtype=numpy.float64, shape=(npts,)),
            lp.GlobalArg("c", dtype=numpy.float64, shape=(ndof,))]
    knl, _ = tsfc.loopy.generate(impero_c, args, numpy.float64)

    # The jagged loop must have a domain parametrized by its parent iname
    assert any(dom.space.param_names
               for dom in knl.default_entrypoint.domains)

    u_out = numpy.zeros(npts)
    knl(c=c, u=u_out)
    u_ref = numpy.tensordot(c[morton], B, axes=((0, 1), (0, 1)))
    assert numpy.allclose(u_out, u_ref, rtol=1e-14)


if __name__ == "__main__":
    import os
    import sys
    pytest.main(args=[os.path.abspath(__file__)] + sys.argv[1:])


def test_componenttensor_flop_count():
    i = gem.Index(extent=3)
    j = gem.Index(extent=3)
    x = gem.Variable("x", (3,))
    result = gem.Variable("result", (3,))
    tensor = gem.ComponentTensor(2 * gem.Indexed(x, (i,)), (i,))
    expression = gem.Indexed(tensor, (j,))
    impero_c = impero_utils.compile_gem(
        [(gem.Indexed(result, (j,)), expression)], (j,))

    assert count_flops(impero_c) == 6


def test_componenttensor_sharing_uses_scalar_temporary():
    """Keep shared work inside a component tensor's value loop."""
    i = gem.Index(extent=3)
    j = gem.Index(extent=3)
    x = gem.Variable("x", (3,))
    result = gem.Variable("result", (3,))
    shared = 2 * gem.Indexed(x, (i,))
    positive = gem.ComponentTensor(shared + 1, (i,))
    negative = gem.ComponentTensor(shared - 1, (i,))
    expression = gem.Indexed(positive, (j,)) \
        + gem.Indexed(negative, (j,))

    impero_c = impero_utils.compile_gem(
        [(gem.Indexed(result, (j,)), expression)], (j,))

    assert shared in impero_c.temporaries
    assert impero_c.indices[shared] == ()


def test_place_declarations_counts_equal_impero_subtrees():
    """Equal Impero nodes are distinct occurrences in the loop tree."""
    expression = gem.Variable("a", ()) * gem.Variable("b", ())
    tree = impero.Block([
        impero.Evaluate(expression),
        impero.Evaluate(expression),
    ])
    temporaries = impero_utils.collect_temporaries(tree)

    declare, indices = impero_utils.place_declarations(
        tree, temporaries, lambda node: node.free_indices)

    assert declare[tree] == []
    assert indices[expression] == ()
    assert all(declare[statement] for statement in tree.children)


def test_unflatten_compatible_returns_together():
    extent = 3
    p = gem.Index(extent=extent)
    q = gem.JaggedIndex(extent=extent, parents=(p,))
    X = gem.Variable("X", (extent, extent))
    Y = gem.Variable("Y", (extent, extent))
    ft_x = gem.FlattenedTensor(gem.Indexed(X, (p, q)), (p, q))
    ft_y = gem.FlattenedTensor(gem.Indexed(Y, (p, q)), (p, q))

    r = gem.Index(extent=6)
    result = gem.Variable("result", (6,))
    pairs = impero_utils.unflatten_returns([
        (gem.Indexed(result, (r,)),
         gem.Sum(gem.Indexed(ft_x, (r,)), gem.Indexed(ft_y, (r,))))
    ])

    assert len(pairs) == 1
    variable, expression = pairs[0]
    assert variable.free_indices == expression.free_indices
    assert len(variable.free_indices) == 2
    assert not any(isinstance(node, gem.FlattenedTensor)
                   for node in traversal((expression,)))


def test_unflatten_bijective_return_index():
    """Invert a compile-time permutation before exposing a return lattice."""
    extent = 3
    p = gem.Index(extent=extent)
    q = gem.JaggedIndex(extent=extent, parents=(p,))
    X = gem.Variable("X", (extent, extent))
    table = gem.FlattenedTensor(
        gem.Indexed(X, (p, q)), (p, q))

    r = gem.Index(extent=6)
    permutation = numpy.asarray([2, 0, 5, 1, 4, 3], dtype=gem.uint_type)
    mapped = gem.Indexed(table, (gem.VariableIndex(gem.Indexed(
        gem.Literal(permutation, dtype=gem.uint_type), (r,))),))
    output = gem.Variable("output", (6,))
    variable, optimized = impero_utils.unflatten_returns([
        (gem.Indexed(output, (r,)), mapped)
    ])[0]

    assert len(variable.free_indices) == 2
    scatter_expression = variable.multiindex[0].expression
    assert scatter_expression.children[0].shape == (extent, extent)
    assert not any(isinstance(node, gem.FlattenedTensor)
                   for node in traversal((optimized,)))

    values = numpy.arange(extent * extent, dtype=float).reshape(
        extent, extent)
    expected, = evaluate([mapped], {X: values})
    actual, scatter = evaluate(
        [optimized, variable.multiindex[0].expression], {X: values})
    points = table.lattice_points()
    coordinates = {
        index: points[:, position]
        for position, index in enumerate(variable.free_indices)
    }

    def sample(value):
        return value.arr[tuple(coordinates[index]
                               for index in value.fids)]

    dense = numpy.empty(6)
    dense[sample(scatter)] = sample(actual)
    assert numpy.array_equal(dense, expected.broadcast((r,)))


def test_unflatten_factorises_bilinear_arguments_together():
    """Two argument lattices are exposed before their local sums expand."""
    extent = 3
    p = gem.JaggedIndex(extent=extent)
    q = gem.JaggedIndex(extent=extent, parents=(p,))
    r = gem.JaggedIndex(extent=extent)
    s = gem.JaggedIndex(extent=extent, parents=(r,))
    ip, iq = gem.indices(2)

    variables = tuple(
        gem.Variable(name, shape)
        for name, shape in [
            ("A", (extent, 2)),
            ("B", (extent, extent, 2)),
            ("C", (extent, 2)),
            ("D", (extent, extent, 2)),
            ("E", (extent, 2)),
            ("F", (extent, extent, 2)),
            ("G", (extent, 2)),
            ("H", (extent, extent, 2)),
        ])
    A, B, C, D, E, F, G, H = variables
    left = gem.FlattenedTensor(gem.Sum(
        gem.Product(gem.Indexed(A, (p, ip)),
                    gem.Indexed(B, (p, q, iq))),
        gem.Product(gem.Indexed(C, (p, ip)),
                    gem.Indexed(D, (p, q, iq))),
    ), (p, q))
    right = gem.FlattenedTensor(gem.Sum(
        gem.Product(gem.Indexed(E, (r, ip)),
                    gem.Indexed(F, (r, s, iq))),
        gem.Product(gem.Indexed(G, (r, ip)),
                    gem.Indexed(H, (r, s, iq))),
    ), (r, s))

    i, j = gem.indices(2)
    output = gem.Variable("output", (6, 6))
    expression = gem.IndexSum(
        gem.Product(gem.Indexed(left, (i,)),
                    gem.Indexed(right, (j,))),
        (ip, iq))
    pairs = impero_utils.unflatten_returns([
        (gem.Indexed(output, (i, j)), expression)
    ])

    assert len(pairs) == 1
    variable, optimized = pairs[0]
    assert len(variable.free_indices) == 4
    assert all(isinstance(index, gem.JaggedIndex)
               for index in variable.free_indices)
    assert not any(isinstance(node, gem.FlattenedTensor)
                   for node in traversal((optimized,)))
    assert all(len(node.multiindex) == 1
               for node in traversal((optimized,))
               if isinstance(node, gem.IndexSum))

    rng = numpy.random.default_rng(2)
    bindings = {
        variable_: rng.random(variable_.shape)
        for variable_ in variables
    }
    expected, = evaluate([expression], bindings)
    actual, = evaluate([optimized], bindings)
    points = left.lattice_points()
    row_map, column_map = evaluate([
        index.expression for index in variable.multiindex
    ])
    row = row_map.arr[points[:, 0], points[:, 1]]
    column = column_map.arr[points[:, 0], points[:, 1]]
    row_indices = {
        index: points[:, position, None]
        for position, index in enumerate(row_map.fids)
    }
    column_indices = {
        index: points[None, :, position]
        for position, index in enumerate(column_map.fids)
    }
    indices = tuple((row_indices | column_indices)[index]
                    for index in actual.fids)
    values = actual.arr[indices]
    dense = numpy.empty((6, 6))
    dense[row[:, None], column[None, :]] = values
    assert numpy.allclose(dense, expected.broadcast((i, j)))


@pytest.mark.parametrize("operation", [gem.Sum, gem.Product])
def test_unflatten_incompatible_output_layouts(operation):
    p = gem.JaggedIndex(extent=3)
    q = gem.JaggedIndex(extent=3, parents=(p,))
    values = numpy.fromfunction(lambda i, j: i + j < 3, (3, 3))
    left = gem.FlattenedTensor(gem.Indexed(gem.Literal(values), (p, q)), (p, q))
    r = gem.Index(extent=6)
    right = gem.FlattenedTensor(gem.Indexed(gem.Literal(numpy.arange(6.)), (r,)), (r,))
    i = gem.Index(extent=6)
    expression = operation(gem.Indexed(left, (i,)), gem.Indexed(right, (i,)))
    output = gem.Indexed(gem.Variable("out", (6,)), (i,))
    actual = numpy.zeros(6)
    for variable, value in impero_utils.unflatten_returns([(output, expression)]):
        indices = variable.free_indices
        points = jagged_lattice(indices)
        point_indices = tuple(points.T)
        index, = variable.multiindex
        if isinstance(index, gem.Index):
            rows = points[:, indices.index(index)]
        else:
            rows = evaluate([index.expression])[0].broadcast(indices)[point_indices]
        values = evaluate([value])[0].broadcast(indices)[point_indices]
        numpy.add.at(actual, rows, values)
    expected, = evaluate([expression])
    assert numpy.array_equal(actual, expected.arr)
