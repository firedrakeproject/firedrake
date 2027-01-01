"""This module contains an implementation of the COFFEE optimisation
algorithm operating on a GEM representation.

This file is NOT for code generation as a COFFEE AST.
"""

from collections import Counter
from collections.abc import Iterable
from itertools import chain, repeat
import logging

import numpy

from gem.gem import ComponentTensor, Index, Indexed, IndexSum, Node, Product, Sum, one
from gem.node import Memoizer, MemoizerArg
from gem.cost import has_arithmetic
from gem.optimise import (delta_elimination, filtered_replace_indices, make_product,
                          make_sum, remove_componenttensors)
from gem.refactorise import Monomial, MonomialSum
from gem.utils import groupby


__all__ = ['optimise_monomial_sum']


def monomial_sum_to_expression(monomial_sum: Iterable[Monomial]) -> Node:
    r"""
    Convert a monomial sum to a GEM expression.

    Parameters
    ----------
    monomial_sum : collections.abc.Iterable[gem.refactorise.Monomial]
        Monomials after argument factorisation.

    Returns
    -------
    gem.node.Node
        The sum of the factorised products.
    """
    # A coefficient can depend on argument indices after factorisation.
    # Cancel any Kronecker deltas that now select a single entry.
    groups = {}
    for sum_indices, atomics, rest in monomial_sum:
        indices, factors = delta_elimination(sum_indices, (*atomics, rest))
        if len(indices) < len(sum_indices):
            factors = remove_componenttensors(factors)
        # Preserve the order in which the groups first occur.
        _, products = groups.setdefault(frozenset(indices), (tuple(indices), []))
        products.append(make_product(factors))
    return make_sum(IndexSum(make_sum(products), indices)
                    for indices, products in groups.values())


def index_extent(factor, linear_indices):
    r"""
    Compute the product of the extents of linear indices of a GEM expression.

    Parameters
    ----------
    factor : gem.node.Node
        GEM expression.
    linear_indices : collections.abc.Iterable[gem.gem.Index]
        Set of linear indices.

    Returns
    -------
    int
        Product of extents of linear indices.
    """
    return numpy.prod([i.extent for i in factor.free_indices if i in linear_indices])


def sort_monomials(monomials):
    r"""
    Sort monomials to produce a better initial guess for :func:`find_optimal_atomics`.

    Parameters
    ----------
    monomials : list[gem.refactorise.Monomial]
        A list of :class:`gem.refactorise.Monomial`.

    Returns
    -------
    list[gem.refactorise.Monomial]
        The reordered list of monomials.
    """
    if len(monomials) <= 2:
        return monomials
    # Construct a monomial subset with non-intersecting atomics
    head = []
    rest = []
    atomics = set()
    for m in monomials:
        if atomics.intersection(m.atomics):
            rest.append(m)
        else:
            atomics.update(m.atomics)
            head.append(m)
    # Put non-intersecting subset first and recurse on the rest
    monomials = head + sort_monomials(rest)
    return monomials


def find_optimal_atomics(monomials, linear_indices):
    r"""
    Find optimal atomic common subexpressions, which produce least number of
    terms in the resultant IndexSum when factorised.

    Parameters
    ----------
    monomials : list[gem.refactorise.Monomial]
        A list of :class:`gem.refactorise.Monomial`, all of which should have the same sum indices.
    linear_indices : collections.abc.Iterable[gem.gem.Index]
        Tuple of linear indices.

    Returns
    -------
    list[gem.node.Node]
        List of atomic GEM expressions.
    """
    monomials = sort_monomials(monomials)

    atomics = tuple(dict.fromkeys(chain.from_iterable(monomial.atomics for monomial in monomials)))

    # Create a list of sets of indices to avoid any hashing during the search
    monomial_atomics = [set(map(atomics.index, m.atomics)) for m in monomials]

    # Precompute the cost of each atomic
    atomic_costs = list(map(index_extent, atomics, repeat(linear_indices)))

    def cost(solution):
        extent = sum(atomic_costs[i] for i in solution)
        # Prefer shorter solutions, but larger extents
        return (len(solution), -extent)

    optimal_solution = set(range(len(atomics)))  # pessimal but feasible solution
    optimal_cost = cost(optimal_solution)
    solution = set()
    solution_cost = (0, 0)

    max_it = 1 << 12
    it = iter(range(max_it))

    def solve(idx):
        nonlocal solution_cost, optimal_cost

        while idx < len(monomials) and solution.intersection(monomial_atomics[idx]):
            idx += 1

        if idx < len(monomials):
            if len(solution) < len(optimal_solution):
                for atomic in monomial_atomics[idx]:
                    atomic_cost = atomic_costs[atomic]
                    old_solution_cost = solution_cost
                    solution_cost = (solution_cost[0]+1, solution_cost[1]-atomic_cost)
                    if solution_cost < optimal_cost:
                        solution.add(atomic)
                        solve(idx + 1)
                        solution.remove(atomic)
                    solution_cost = old_solution_cost
        else:
            if solution_cost < optimal_cost:
                optimal_solution.clear()
                optimal_solution.update(solution)
                optimal_cost = solution_cost
            next(it)

    try:
        solve(0)
    except StopIteration:
        logger = logging.getLogger('tsfc')
        logger.warning("Solution to ILP problem may not be optimal: search "
                       "interrupted after examining %d solutions.", max_it)

    return tuple(atomics[i] for i in optimal_solution)


def factorise_atomics(monomials, optimal_atomics, linear_indices):
    """Group and factorise monomials using atomics as common subexpressions.

    Create new monomials for each group and optimise them recursively.

    Parameters
    ----------
    monomials :
        An iterable of :class:`gem.refactorise.Monomial`, all of which should
        have the same sum indices.
    optimal_atomics :
        List of tuples of atomics to be used as common subexpression.
    linear_indices :
        Tuple of linear indices.

    Returns
    -------
    list
        An iterable of :class:`gem.refactorise.Monomial` after factorisation.
    """
    if not optimal_atomics or len(monomials) <= 1:
        return monomials

    # Group monomials with respect to each optimal atomic
    def group_key(monomial):
        for oa in optimal_atomics:
            if oa in monomial.atomics:
                return oa
        assert False, "Expect at least one optimal atomic per monomial."
    factor_group = groupby(monomials, key=group_key)

    # We should not drop monomials
    assert sum(len(ms) for _, ms in factor_group) == len(monomials)

    sum_indices = next(iter(monomials)).sum_indices
    new_monomials = []
    for oa, monomials in factor_group:
        # Create new MonomialSum for the factorised out terms
        sub_monomials = []
        for monomial in monomials:
            atomics = list(monomial.atomics)
            atomics.remove(oa)  # remove common factor
            sub_monomials.append(Monomial((), tuple(atomics), monomial.rest))
        # Continue to factorise the remaining expression
        sub_monomials = optimise_monomials(sub_monomials, linear_indices)
        if len(sub_monomials) == 1:
            # Factorised part is a product, we add back the common atomics then
            # add to new MonomialSum directly rather than forming a product node
            # Retaining the monomial structure enables applying associativity
            # when forming GEM nodes later.
            sub_monomial, = sub_monomials
            new_monomials.append(
                Monomial(sum_indices, (oa,) + sub_monomial.atomics, sub_monomial.rest))
        else:
            # Factorised part is a summation, we need to create a new GEM node
            # and multiply with the common factor
            node = monomial_sum_to_expression(sub_monomials)
            # If the free indices of the new node intersect with linear indices,
            # add to the new monomial as `atomic`, otherwise add as `rest`.
            # Note: we might want to continue to factorise with the new atomics
            # by running optimise_monoials twice.
            if set(linear_indices) & set(node.free_indices):
                new_monomials.append(Monomial(sum_indices, (oa, node), one))
            else:
                new_monomials.append(Monomial(sum_indices, (oa, ), node))
    return new_monomials


def share_linear_maps(monomial_sum: MonomialSum, linear_indices: Iterable[Index]) -> MonomialSum:
    r"""
    Share linear maps between form arguments.

    Rename argument indices of equal extent to a common index before
    comparing factors. For example, the test and trial gradients can
    then use entries ``G[i]`` and ``G[j]`` of the same ``ComponentTensor``.

    Compare summands and factors up to permutation, retaining their
    multiplicities. Expand each distinct sum that depends on the
    argument index at most once per map. This can miss a match, but
    each expansion adds only one term.

    Parameters
    ----------
    monomial_sum : gem.refactorise.MonomialSum
        The sum of monomials to transform.
    linear_indices : collections.abc.Iterable[gem.gem.Index]
        The argument indices.

    Returns
    -------
    gem.refactorise.MonomialSum
        The sum with each shared map indexed by its original argument.
    """
    def count_factors(node: Node, self: Memoizer) -> Counter[Node]:
        if isinstance(node, Product):
            a, b = node.children
            return self(a) + self(b)
        return Counter((node,))

    linear_indices = tuple(linear_indices)
    canonical = {i.extent: Index(extent=i.extent) for i in linear_indices}
    if len(canonical) == len(linear_indices):
        return monomial_sum
    product = Memoizer(count_factors)
    arguments = frozenset(linear_indices)
    replacer = MemoizerArg(filtered_replace_indices)
    groups = {}
    for monomial in monomial_sum:
        for atomic in monomial.atomics:
            involved = arguments.intersection(atomic.free_indices)
            if len(involved) != 1:
                continue
            index, = involved
            common = canonical[index.extent]
            normal = replacer(atomic, ((index, common),))
            # Distribute products for comparison only. For example, if B is
            # symmetric, the entries (i, j) and (j, i) of J B J^T have the
            # same terms even though the inner sums differ.
            terms = Counter()
            expanded = set()
            pending = [(normal, Counter())]
            while pending:
                term, outer = pending.pop()
                factors = outer + product(term)
                for factor in factors:
                    if isinstance(factor, Sum) and common in factor.free_indices and factor not in expanded:
                        expanded.add(factor)
                        factors[factor] -= 1
                        pending.extend((child, factors) for child in factor.children)
                        break
                else:
                    terms[frozenset(factors.items())] += 1
            key = common, frozenset(terms.items())
            _, occurrences = groups.setdefault(key, (normal, []))
            occurrences.append((atomic, index))

    replacements = {}
    for (index, _), (normal, occurrences) in groups.items():
        indices = {i for _, i in occurrences}
        if len(indices) < 2 or not has_arithmetic((normal,)):
            continue
        tensor = ComponentTensor(normal, (index,))
        replacements.update(
            (atomic, Indexed(tensor, (original,)))
            for atomic, original in occurrences)

    if not replacements:
        return monomial_sum

    result = MonomialSum()
    for indices, atomics, rest in monomial_sum:
        factors = tuple(replacements.get(a, a) for a in atomics)
        result.add(indices, factors, rest)
    return result


def optimise_monomial_sum(monomial_sum, linear_indices):
    r"""
    Choose optimal common atomic subexpressions and factorise a
    :class:`gem.refactorise.MonomialSum` object to create a GEM expression.

    Parameters
    ----------
    monomial_sum : gem.refactorise.MonomialSum
        A :class:`gem.refactorise.MonomialSum` object.
    linear_indices : collections.abc.Iterable[gem.gem.Index]
        Tuple of linear indices.

    Returns
    -------
    gem.node.Node
        Factorised GEM expression.
    """
    monomial_sum = share_linear_maps(monomial_sum, linear_indices)
    groups = groupby(monomial_sum, key=lambda m: frozenset(m.sum_indices))
    new_monomials = []
    for _, monomials in groups:
        new_monomials.extend(optimise_monomials(monomials, linear_indices))
    return monomial_sum_to_expression(new_monomials)


def optimise_monomials(monomials, linear_indices):
    r"""
    Choose optimal common atomic subexpressions and factorise an iterable
    of monomials.

    Parameters
    ----------
    monomials : list[gem.refactorise.Monomial]
        A list of :class:`gem.refactorise.Monomial`, all of which should have the same sum indices.
    linear_indices : collections.abc.Iterable[gem.gem.Index]
        Tuple of linear indices.

    Returns
    -------
    collections.abc.Iterable[gem.refactorise.Monomial]
        An iterable of factorised :class:`gem.refactorise.Monomial`.
    """
    assert len(set(frozenset(m.sum_indices) for m in monomials)) <= 1, \
        "All monomials required to have same sum indices for factorisation"

    result = [m for m in monomials if not m.atomics]  # skipped monomials
    active_monomials = [m for m in monomials if m.atomics]

    while len(active_monomials) > 0:
        # Extract a connected component: maximal subset of monomials with intersecting atomics
        old_size = 0
        subset = {active_monomials[0]}
        while len(subset) > old_size:
            old_size = len(subset)
            for candidate in active_monomials:
                if candidate not in subset:
                    candidate_atomics = frozenset(candidate.atomics)
                    if any(candidate_atomics.intersection(m.atomics) for m in subset):
                        subset.add(candidate)
        connected_monomials = [m for m in active_monomials if m in subset]

        # Optimise the connected component and append to the result
        optimal_atomics = find_optimal_atomics(connected_monomials, linear_indices)
        result += factorise_atomics(connected_monomials, optimal_atomics, linear_indices)

        # Discard the connected component
        active_monomials = [m for m in active_monomials if m not in subset]

    return result
