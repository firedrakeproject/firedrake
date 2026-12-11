from collections import OrderedDict, defaultdict, namedtuple
from functools import partial
from itertools import chain, zip_longest

from gem.gem import (Constant, Delta, FlexiblyIndexed, Index, Indexed, IndexSum,
                     JaggedIndex, Node, Sum, index_sum, one)
from gem.node import Memoizer, MemoizerArg
from gem.cost import estimate_cost
from gem.optimise import (cancel_indirect_deltas, contraction, filtered_replace_indices,
                          has_linear_maps, tabulate_indirect_contractions)
from gem.optimise import delta_elimination as _delta_elimination
from gem.optimise import (make_product, make_sum, replace_division, traverse_product,
                          unroll_indexsum)
from gem.refactorise import ATOMIC, COMPOUND, OTHER, MonomialSum, collect_monomials
from gem.unconcatenate import unconcatenate
from gem.utils import groupby

from tsfc.coffee import optimise_monomial_sum


Integral = namedtuple('Integral', ['expression',
                                   'quadrature_multiindex',
                                   'argument_indices'])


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
    # Rewrite: a / b => a * (1 / b)
    expressions = replace_division(expressions)

    # Cancel indirect Deltas before preserving argument linear maps.
    # This turns sparse basis-column selection into ordinary indexed access.
    expressions = [cancel_indirect_deltas(e) for e in expressions]

    # Unroll
    max_extent = parameters["unroll_indexsum"]
    if max_extent:
        def predicate(index):
            return index.extent <= max_extent
        expressions = unroll_indexsum(expressions, predicate=predicate)

    expressions = [index_sum(e, quadrature_multiindex) for e in expressions]
    argument_indices = tuple(chain.from_iterable(argument_multiindices))
    return [Integral(e, quadrature_multiindex, argument_indices) for e in expressions]


def _delta_inside(node, self):
    """Does node contain a Delta?"""
    return any(isinstance(child, Delta) or self(child)
               for child in node.children)


def _group_key(pair):
    variable, expression = pair
    return frozenset(variable.free_indices)


def _preservable(pairs):
    """Can preserving argument linear maps change this factorisation?

    :arg pairs: output variables and their integrands
    :returns: whether an integrand contains an argument linear map
    """
    return any(
        has_linear_maps([expression], set(free_indices))
        for free_indices, pair_group in groupby(pairs, _group_key)
        for _, expression in pair_group)


def _factorise(pairs, quadrature_indices, preserve_maps):
    """Factorise each assignment over its form arguments.

    :arg pairs: output variables and their integrands
    :arg quadrature_indices: quadrature indices in source order
    :arg preserve_maps: retain argument linear maps as atomic factors
    :returns: output variables and their factorised GEM expressions
    """
    # Common memoizer to remove ComponentTensors
    index_replacer = MemoizerArg(filtered_replace_indices)
    # Common memoizer to test for Deltas inside expressions
    delta_inside = Memoizer(_delta_inside)
    # Variable ordering after delta cancellation
    narrow_variables = OrderedDict()
    # Assignments are variable -> MonomialSum map
    delta_simplified = defaultdict(MonomialSum)
    # Group assignment pairs by argument indices
    for free_indices, pair_group in groupby(pairs, _group_key):
        variables, expressions = zip(*pair_group)
        argument_indices = set(free_indices)
        classifier = partial(classify, argument_indices, delta_inside=delta_inside)
        # Argument factorise expressions
        monomial_sums = collect_monomials(
            expressions, classifier,
            argument_indices if preserve_maps else ())
        # For each monomial, apply delta cancellation and insert
        # result into delta_simplified.
        for variable, monomial_sum in zip(variables, monomial_sums):
            for monomial in monomial_sum:
                var, s, a, r = delta_elimination(variable, *monomial, index_replacer)
                narrow_variables.setdefault(var)
                delta_simplified[var].add(s, a, r)

    # Final factorisation
    plan = []
    for variable in narrow_variables:
        monomial_sum = delta_simplified[variable]
        # Collect sum indices applicable to the current MonomialSum
        sum_indices = set(chain.from_iterable(m.sum_indices for m in monomial_sum))
        # Put them in a deterministic order, quadrature indices first
        sum_indices = ([i for i in quadrature_indices if i in sum_indices]
                       + sorted(sum_indices.difference(quadrature_indices),
                                key=lambda index: index.count))
        # Apply sum factorisation combined with COFFEE technology
        if any(isinstance(index, JaggedIndex) for index in variable.free_indices):
            expression = factorise_lattice_monomials(monomial_sum, variable.index_ordering())
        else:
            expression = sum_factorise(variable, sum_indices, monomial_sum)
            expression = tabulate_indirect_contractions(expression)
        plan.append((variable, expression))
    return tuple(plan)


def scatter(pairs):
    """Cancel the Deltas of each assignment against its variable indices.

    A Delta between an argument index and an indirect index of summed
    indices selects one entry of the variable for each value of those
    indices.  Cancelling it writes each term into that entry.

    :arg pairs: output variables and their integrands
    :returns: the narrowed output variables and their integrands
    """
    index_replacer = MemoizerArg(filtered_replace_indices)
    delta_inside = Memoizer(_delta_inside)
    scattered = OrderedDict()
    for free_indices, pair_group in groupby(pairs, _group_key):
        variables, expressions = zip(*pair_group)
        classifier = partial(classify, set(free_indices), delta_inside=delta_inside)
        monomial_sums = collect_monomials(expressions, classifier)
        for variable, monomial_sum in zip(variables, monomial_sums):
            for monomial in monomial_sum:
                var, s, a, r = delta_elimination(variable, *monomial, index_replacer)
                scattered.setdefault(var, []).append(make_product([*a, r], tuple(s)))
    argument_indices = set().union(*(variable.free_indices for variable, _ in pairs))
    if all(argument_indices.issuperset(variable.free_indices) for variable in scattered):
        return pairs
    return [(variable, make_sum(terms)) for variable, terms in scattered.items()]


def factorise_lattice_monomials(monomial_sum: MonomialSum, argument_indices: tuple[Index, ...]) -> Node:
    """Sum-factorise each term, then factorise the sum over shared factors.

    Each term is contracted with its tensor-product quadrature weights
    exposed, which gives a product of 1D reductions.  Terms can share a
    reduction.  For example, along the last axis each argument of a
    Laplacian needs its 1D basis or its derivative, so 25 terms of an
    IntegratedLegendre Laplacian share four reductions over that axis.  The
    COFFEE algorithm factorises the sum over the reductions that the terms
    share.  In this example, the factors that multiply each of the four
    reductions are summed before the last mode indices vary.  Argument
    factors that do not depend on the summation indices multiply the sum of
    the contractions that they share.

    Parameters
    ----------
    monomial_sum
        The terms of the integrand, factorised over the argument indices.
    argument_indices
        The argument indices, which are the free indices of the result.

    Returns
    -------
    gem.gem.Node
        The factorised expression.
    """
    groups = OrderedDict()
    for term in monomial_sum:
        outer = tuple(a for a in term.atomics if not set(a.free_indices).intersection(term.sum_indices))
        inner = [a for a in term.atomics if a not in outer]
        expression = contraction(make_product([*inner, term.rest], term.sum_indices))
        # Keep each reduction as one factor, so that equal reductions match.
        _, factors = traverse_product(expression, stop_at=lambda node: isinstance(node, IndexSum))
        atomics = [f for f in factors if f.free_indices]
        rest = make_product([f for f in factors if not f.free_indices])
        groups.setdefault(outer, MonomialSum()).add((), atomics, rest)
    return make_sum([make_product([*outer, optimise_monomial_sum(terms, argument_indices)])
                     for outer, terms in groups.items()])


def flatten(var_reps, index_cache):
    quadrature_indices = OrderedDict()

    pairs = []  # assignment pairs
    for variable, reps in var_reps:
        # Extract argument indices
        argument_indices, = set(r.argument_indices for r in reps)
        assert set(variable.free_indices) == set(argument_indices)

        # Extract and verify expressions
        expressions = [r.expression for r in reps]
        assert all(set(e.free_indices) <= set(argument_indices)
                   for e in expressions)

        # Save assignment pair
        pairs.append((variable, Sum(*expressions)))

        # Collect quadrature_indices
        for r in reps:
            quadrature_indices.update(zip_longest(r.quadrature_multiindex, ()))

    # Split Concatenate nodes
    pairs = unconcatenate(pairs, cache=index_cache)

    # Scatter into the entries selected by indirect argument Deltas, so that
    # the factorisation sees the indices those entries depend on.
    pairs = scatter(pairs)

    # Expanding a linear map exposes scalar factorisation across its
    # entries, preserving one exposes a tabulation that several argument
    # axes share, and neither dominates.  Cost both and keep the cheaper,
    # skipping the second factorisation when there is no map to preserve.
    plans = [_factorise(pairs, quadrature_indices, False)]
    if _preservable(pairs):
        plans.append(_factorise(pairs, quadrature_indices, True))
    return min(plans, key=lambda plan: estimate_cost(
        expression for _, expression in plan))


# Delta cancellation removes the Deltas of summed indices, but a sum over a
# single entry is simplified to an indexing before it can cancel anything.
# Lower whichever Deltas remain.
finalise_options = dict(remove_componenttensors=False)


def classify(argument_indices, expression, delta_inside):
    """Classifier for argument factorisation"""
    indices = argument_indices.intersection(expression.free_indices)
    if not indices:
        return OTHER
    if len(indices) == 1 and isinstance(expression, (Delta, FlexiblyIndexed, Indexed)) and not delta_inside(expression):
        return ATOMIC
    if (isinstance(expression, Indexed) and isinstance(expression.children[0], Constant)
            and any(index.parents for index in indices)):
        # A one-dimensional table also reads the mode indices preceding its axis.
        return ATOMIC
    return COMPOUND


def delta_elimination(variable, sum_indices, args, rest, index_replacer):
    """IndexSum-Delta cancellation for monomials."""
    factors = list(args) + [variable, rest]  # construct factors

    def prune(factors):
        # Skip last factor (``rest``, see above) which can be
        # arbitrarily complicated, so its pruning may be expensive,
        # and its early pruning brings no advantages.
        result = [index_replacer(f, ()) for f in factors[:-1]]
        result.append(factors[-1])
        return result

    # Cancel sum indices
    sum_indices, factors = _delta_elimination(sum_indices, factors)
    factors = prune(factors)

    # Cancel variable indices
    var_indices, factors = _delta_elimination(variable.free_indices, factors)
    factors = prune(factors)

    # Destructure factors after cancellation
    rest = factors.pop()
    variable = factors.pop()
    args = [f for f in factors if f != one]

    # A Delta between a variable index and an indirect index of summed
    # indices scatters each term into the variable entry it selects, so
    # those summed indices become free indices of the variable.
    sum_indices = [i for i in sum_indices if i not in variable.free_indices]
    assert set(var_indices) <= set(variable.free_indices)
    return variable, sum_indices, args, rest


def sum_factorise(variable, tail_ordering, monomial_sum):
    if tail_ordering:
        key_ordering = OrderedDict()
        sub_monosums = defaultdict(MonomialSum)
        for sum_indices, atomics, rest in monomial_sum:
            # Pull out those sum indices that are not contained in the
            # tail ordering, together with those atomics which do not
            # share free indices with the tail ordering.
            #
            # Based on this, split the monomial sum, then recursively
            # optimise each sub monomial sum with the first tail index
            # removed.
            tail_indices = tuple(i for i in sum_indices if i in tail_ordering)
            tail_atomics = tuple(a for a in atomics
                                 if set(tail_indices) & set(a.free_indices))
            head_indices = tuple(i for i in sum_indices if i not in tail_ordering)
            head_atomics = tuple(a for a in atomics if a not in tail_atomics)
            key = (head_indices, head_atomics)
            key_ordering.setdefault(key)
            sub_monosums[key].add(tail_indices, tail_atomics, rest)
        sub_monosums = [(k, sub_monosums[k]) for k in key_ordering]

        monomial_sum = MonomialSum()
        for (sum_indices, atomics), monosum in sub_monosums:
            new_rest = sum_factorise(variable, tail_ordering[1:], monosum)
            monomial_sum.add(sum_indices, atomics, new_rest)

    # Use COFFEE algorithm to optimise the monomial sum
    return optimise_monomial_sum(monomial_sum, variable.index_ordering())
