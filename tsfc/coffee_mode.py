from functools import partial, reduce

from gem.node import traversal, Memoizer
from gem.gem import Failure, JaggedIndex, Sum, index_sum
from gem.optimise import (tabulate_indirect_contractions, replace_division,
                          unroll_indexsum)
from gem.refactorise import collect_monomials
from gem.utils import groupby

import tsfc.spectral as spectral
from tsfc.coffee import optimise_monomial_sum


def Integrals(expressions, quadrature_multiindex, argument_multiindices, parameters):
    r"""
    Construct an integral representation for each GEM integrand
    expression.

    Parameters
    ----------
    expressions : collections.abc.Iterable[gem.node.Node]
        Integrand multiplied with quadrature weight; multi-root GEM expression DAG.
    quadrature_multiindex : tuple[gem.gem.Index, ...]
        Quadrature multiindex (tuple).
    argument_multiindices : tuple[tuple[gem.gem.Index, ...], ...]
        Tuple of argument multiindices, one multiindex for each argument.
    parameters : dict
        Parameters dictionary.

    Returns
    -------
    list
        List of integral representations.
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
    r"""
    Flatten mode-specific intermediate representation to a series of
    assignments.

    Parameters
    ----------
    var_reps : collections.abc.Iterable
        Series of (return variable, [integral representation]) pairs.
    index_cache : dict
        Cache :class:`dict` for :func:`gem.unconcatenate.unconcatenate`.
    return_increments : bool
        Whether the kernel will increment the return variables, rather than
        assign to them.

    Returns
    -------
    collections.abc.Iterable
        Series of (return variable, GEM expression root) pairs.
    """
    pairs = [(variable, reduce(Sum, reps)) for variable, reps in var_reps]
    assignments = spectral.split_assignments(pairs, index_cache, return_increments)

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
    r"""
    Perform loop optimisations on GEM DAGs.

    Parameters
    ----------
    expressions : collections.abc.Iterable[gem.node.Node]
        List of GEM DAGs.
    argument_indices : tuple[gem.gem.Index, ...]
        Tuple of argument indices.

    Returns
    -------
    list[gem.node.Node]
        List of optimised GEM DAGs.
    """
    # Skip optimisation for if Failure node is present
    for n in traversal(expressions):
        if isinstance(n, Failure):
            return expressions

    # Apply argument factorisation unconditionally
    classifier = partial(spectral.classify, set(argument_indices),
                         delta_inside=Memoizer(spectral._delta_inside))
    monomial_sums = collect_monomials(expressions, classifier)
    if any(isinstance(index, JaggedIndex) for index in argument_indices):
        return [spectral.factorise_lattice_monomials(ms, argument_indices) for ms in monomial_sums]
    expressions = (optimise_monomial_sum(ms, argument_indices) for ms in monomial_sums)
    return [tabulate_indirect_contractions(expr) for expr in expressions]
