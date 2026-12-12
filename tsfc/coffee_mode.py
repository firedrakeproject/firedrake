from functools import partial, reduce

from gem.node import traversal, Memoizer
from gem.gem import Failure, Sum, index_sum
from gem.optimise import replace_division, unroll_indexsum
from gem.refactorise import collect_monomials
from gem.unconcatenate import unconcatenate
from gem.utils import groupby

import tsfc.spectral as spectral
from tsfc.coffee import optimise_monomial_sum


def Integrals(expressions, quadrature_multiindex, argument_multiindices, parameters):
    """Constructs an integral representation for each GEM integrand
    expression.

    :arg expressions: integrand multiplied with quadrature weight;
                      multi-root GEM expression DAG
    :arg quadrature_multiindex: quadrature multiindex (tuple)
    :arg argument_multiindices: tuple of argument multiindices,
                                one multiindex for each argument
    :arg parameters: parameters dictionary

    :returns: list of integral representations
    """
    # Unroll
    max_extent = parameters["unroll_indexsum"]
    if max_extent:
        def predicate(index):
            return index.extent <= max_extent
        expressions = unroll_indexsum(expressions, predicate=predicate)
    # Integral representation: just a GEM expression
    return replace_division([index_sum(e, quadrature_multiindex) for e in expressions])


def flatten(var_reps, index_cache, return_increments=True):
    """Flatten the integral representations into assignments.

    Parameters
    ----------
    var_reps : collections.abc.Iterable
        Pairs of a return variable and the list of its integral
        representations.
    index_cache : dict
        The cache for :func:`gem.unconcatenate.unconcatenate`.
    return_increments : bool
        Whether the kernel will increment the return variables, rather than
        assign to them.

    Returns
    -------
    collections.abc.Iterable
        Pairs of a return variable and the GEM expression that the kernel
        stores in it.
    """
    assignments = unconcatenate([(variable, reduce(Sum, reps))
                                 for variable, reps in var_reps],
                                cache=index_cache)

    def group_key(assignment):
        variable, expression = assignment
        return variable.free_indices

    for argument_indices, assignment_group in groupby(assignments, group_key):
        variables, expressions = zip(*assignment_group)
        expressions = optimise_expressions(expressions, argument_indices)
        for var, expr in zip(variables, expressions):
            yield (var, expr)


finalise_options = dict(remove_componenttensors=False)


def optimise_expressions(expressions, argument_indices):
    """Perform loop optimisations on GEM DAGs

    :arg expressions: list of GEM DAGs
    :arg argument_indices: tuple of argument indices

    :returns: list of optimised GEM DAGs
    """
    # Skip optimisation for if Failure node is present
    for n in traversal(expressions):
        if isinstance(n, Failure):
            return expressions

    # Apply argument factorisation unconditionally
    classifier = partial(spectral.classify, set(argument_indices),
                         delta_inside=Memoizer(spectral._delta_inside))
    monomial_sums = collect_monomials(expressions, classifier)
    return [optimise_monomial_sum(ms, argument_indices) for ms in monomial_sums]
