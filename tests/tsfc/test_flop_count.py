import pytest
import gem.gem as gem
from tsfc.flop_count import count_flops
from tsfc.impero_utils import compile_gem, preprocess_gem


def test_count_flops(expression):
    expr, expected = expression
    flops = count_flops(expr)
    assert flops == expected


def test_flop_count_implicit_jagged_tabulation():
    n = 3
    i = gem.Index(extent=n)
    j = gem.JaggedIndex(extent=n, parents=(i,))
    x = gem.Variable("x", (n, n))
    result = gem.Variable("result", (n, n))
    tensor = gem.ComponentTensor(2 * x[i, j], (j,))
    impero = compile_gem([(result[i, j], tensor[j])], (i, j))

    # Count one multiply per rectangular entry and one add per jagged entry.
    assert count_flops(impero) == n**2 + n * (n + 1) // 2


def test_flop_count_componenttensor():
    n = 3
    i = gem.Index(extent=n)
    j = gem.Index(extent=n)
    x = gem.Variable("x", (n,))
    result = gem.Variable("result", (n,))
    tensor = gem.ComponentTensor(2 * x[i], (i,))
    impero = compile_gem([(result[j], tensor[j])], (j,))

    # Count one multiply and one add into the output per entry.
    assert count_flops(impero) == 2 * n


@pytest.fixture(params=("expr1", "expr2", "expr3", "expr4", "expr5"))
def expression(request):
    if request.param == "expr1":
        expr = gem.Sum(gem.Product(gem.Variable("a", ()), gem.Literal(2)),
                       gem.Division(gem.Literal(3), gem.Variable("b", ())))
        C = gem.Variable("C", (1,))
        i, = gem.indices(1)
        Ci = C[i]
        expr, = preprocess_gem([expr])
        assignments = [(Ci, expr)]
        expr = compile_gem(assignments, (i,))
        # C += a*2 + 3/b
        expected = 1 + 3
    elif request.param == "expr2":
        expr = gem.Comparison(">=", gem.MaxValue(gem.Literal(1), gem.Literal(2)),
                              gem.MinValue(gem.Literal(3), gem.Literal(1)))
        C = gem.Variable("C", (1,))
        i, = gem.indices(1)
        Ci = C[i]
        expr, = preprocess_gem([expr])
        assignments = [(Ci, expr)]
        expr = compile_gem(assignments, (i,))
        # C += max(1, 2) >= min(3, 1)
        expected = 1 + 3
    elif request.param == "expr3":
        expr = gem.Solve(gem.Identity(3), gem.Inverse(gem.Identity(3)))
        C = gem.Variable("C", (3, 3))
        i, j = gem.indices(2)
        Cij = C[i, j]
        expr, = preprocess_gem([expr[i, j]])
        assignments = [(Cij, expr)]
        expr = compile_gem(assignments, (i, j))
        # C += solve(Id(3x3), Id(3x3)^{-1})
        expected = 9 + 18 + 54 + 54
    elif request.param == "expr4":
        A = gem.Variable("A", (10, 15))
        B = gem.Variable("B", (8, 10))
        i, j, k = gem.indices(3)
        Aij = A[i, j]
        Bki = B[k, i]
        Cjk = gem.IndexSum(Aij * Bki, (i,))
        expr = Cjk
        expr, = preprocess_gem([expr])
        assignments = [(gem.Variable("C", (15, 8))[j, k], expr)]
        expr = compile_gem(assignments, (j, k))
        # Cjk += \sum_i Aij * Bki
        expected = 2 * 10 * 8 * 15
    elif request.param == "expr5":
        A = gem.Variable("A", (4,))
        B = gem.Variable("B", (4,))
        n = gem.Variable("n", (), dtype=gem.uint_type)
        two = gem.Literal(2, dtype=gem.uint_type)
        k = gem.VariableIndex(gem.Remainder(gem.FloorDiv(n, two), two))
        expr = gem.Product(gem.Indexed(A, (k,)), gem.Indexed(B, (k,)))
        C = gem.Variable("C", (1,))
        i, = gem.indices(1)
        expr, = preprocess_gem([expr])
        assignments = [(C[i], expr)]
        expr = compile_gem(assignments, (i,))
        # C += A[k] * B[k], where k = n // 2 % 2 is integer arithmetic
        expected = 1 + 1

    else:
        raise ValueError("Unexpected expression")
    return expr, expected
