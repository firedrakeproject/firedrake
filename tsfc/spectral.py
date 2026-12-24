from collections import OrderedDict, defaultdict, namedtuple
from collections.abc import Iterable, Iterator
from functools import partial
from itertools import chain, combinations, zip_longest

from gem.gem import (Constant, Delta, FlexiblyIndexed, Index, Indexed, IndexSum,
                     JaggedIndex, Node, Sum, extract_type, index_sum, one)
from gem.node import Memoizer, MemoizerArg, reuse_if_untouched
from gem.cost import estimate_cost
from gem.optimise import (cancel_indirect_deltas, contraction, filtered_replace_indices,
                          has_linear_maps, tabulate_indirect_contractions)
from gem.optimise import delta_elimination as _delta_elimination
from gem.optimise import (make_product, make_sum, replace_division,
                          traverse_product, unroll_indexsum, unroll_scatters, unroll_sparse_gathers)
from gem.refactorise import ATOMIC, COMPOUND, OTHER, Monomial, MonomialSum, collect_monomials
from gem.unconcatenate import unconcatenate
from gem.utils import groupby

from tsfc.coffee import optimise_monomial_sum


Integral = namedtuple('Integral', ['expression',
                                   'quadrature_multiindex',
                                   'argument_indices'])


def Integrals(expressions, quadrature_multiindex, argument_multiindices, parameters):
    r"""
    Sum each weighted integrand over the quadrature points.

    Parameters
    ----------
    expressions : collections.abc.Iterable[gem.node.Node]
        The weighted integrands.
    quadrature_multiindex : tuple[gem.gem.Index, ...]
        The indices of the quadrature points.
    argument_multiindices : tuple[tuple[gem.gem.Index, ...], ...]
        One tuple of indices per form argument.
    parameters : dict
        The compiler parameters.

    Returns
    -------
    list
        One ``Integral`` per integrand, in input order.
    """
    # Rewrite: a / b => a * (1 / b)
    expressions = replace_division(expressions)

    # Resolve indirect lookups before factorisation can hide the
    # Kronecker deltas inside a linear map.
    expressions = [cancel_indirect_deltas(e) for e in expressions]

    # Unroll
    max_extent = parameters["unroll_indexsum"]
    if max_extent:
        def predicate(index: Index) -> bool:
            return index.extent <= max_extent

        # Contract cellwise factors before unrolling their component indices.
        # Let K be the inverse Jacobian, u a coefficient and v a test function.
        # In (K^T u) . (K^T v), form K K^T once per cell if this costs less
        # than applying K^T twice at each quadrature point.
        points = frozenset(quadrature_multiindex)

        def stop(node: Node) -> bool:
            if points.isdisjoint(node.free_indices):
                return True
            return isinstance(node, IndexSum) and any(
                isinstance(i, JaggedIndex) or not predicate(i) for i in node.multiindex)

        def factorise(node: Node, self: Memoizer) -> Node:
            node = reuse_if_untouched(node, self)
            if isinstance(node, IndexSum) and not stop(node):
                indices, factors = traverse_product(node, stop_at=stop)
                # Only reorder nested sums if a component index can be
                # contracted without any of the point-dependent factors.
                varying = {i for f in factors if not points.isdisjoint(f.free_indices) for i in f.free_indices}
                if len(indices) > len(node.multiindex) and set(node.multiindex) - varying:
                    return make_product(factors, indices)
            return node

        # Defer contraction if two arguments have indices of equal
        # extent. COFFEE can then check whether they share a map.
        extents = [{i.extent for i in arg} for arg in argument_multiindices]
        if all(a.isdisjoint(b) for a, b in combinations(extents, 2)):
            planned = list(map(Memoizer(factorise), expressions))
            if planned != expressions and estimate_cost(planned) < estimate_cost(expressions):
                expressions = planned
        expressions = unroll_indexsum(expressions, predicate=predicate)

    expressions = [index_sum(e, quadrature_multiindex) for e in expressions]
    argument_indices = tuple(chain.from_iterable(argument_multiindices))
    return [Integral(e, quadrature_multiindex, argument_indices) for e in expressions]


def _delta_inside(node, self):
    """Does node contain a Delta?"""
    return any(isinstance(child, Delta) or self(child)
               for child in node.children)


def _argument_monomials(pairs: list[tuple[Node, Node]], preserve_maps: bool = False
                        ) -> Iterator[tuple[Node, Monomial]]:
    r"""
    Collect monomials for assignments with the same argument indices.

    Parameters
    ----------
    pairs : list[tuple[gem.gem.Node, gem.gem.Node]]
        The output variables and their integrands.
    preserve_maps : bool
        Whether to keep linear maps of the arguments as atomic factors.

    Yields
    ------
    tuple[gem.gem.Node, gem.refactorise.Monomial]
        The output variable and one term of its integrand.
    """
    delta_inside = Memoizer(_delta_inside)
    for indices, group in groupby(pairs, key=lambda pair: frozenset(pair[0].free_indices)):
        variables, expressions = zip(*group)
        classifier = partial(classify, indices, delta_inside=delta_inside)
        sums = collect_monomials(expressions, classifier, indices if preserve_maps else ())
        for variable, terms in zip(variables, sums):
            for term in terms:
                yield variable, term


def _factorise(pairs: list[tuple[Node, Node]], quadrature_indices: Iterable[Index],
               preserve_maps: bool, return_increments: bool) -> tuple[tuple[Node, Node], ...]:
    r"""
    Factorise each assignment over its form arguments.

    Parameters
    ----------
    pairs : list[tuple[gem.gem.Node, gem.gem.Node]]
        Return variables and their integrands.
    quadrature_indices : collections.abc.Iterable[gem.gem.Index]
        Quadrature indices in source order.
    preserve_maps : bool
        Whether to keep linear maps of the arguments as atomic factors.
    return_increments : bool
        Whether the kernel will increment the return variables.

    Returns
    -------
    tuple[tuple[gem.gem.Node, gem.gem.Node], ...]
        Return variables and their factorised expressions.
    """
    index_replacer = MemoizerArg(filtered_replace_indices)
    delta_simplified = defaultdict(MonomialSum)
    for variable, term in _argument_monomials(pairs, preserve_maps):
        var, indices, atomics, rest = delta_elimination(variable, *term, index_replacer, return_increments)
        delta_simplified[var].add(indices, atomics, rest)

    plan = []
    row_indices = {}
    for variable, monomial_sum in delta_simplified.items():
        sum_indices = set(chain.from_iterable(m.sum_indices for m in monomial_sum))
        # Keep the quadrature indices first to make the loop order reproducible.
        sum_indices = ([i for i in quadrature_indices if i in sum_indices]
                       + sorted(sum_indices.difference(quadrature_indices),
                                key=lambda index: index.count))
        ordering = variable.index_ordering()
        if any(isinstance(index, JaggedIndex) for index in ordering):
            # When a coefficient couples the axes, start with the first axis
            # so that terms can share factors on the remaining axes.
            def couples_axes(rest: Node) -> bool:
                _, factors = traverse_product(rest, stop_at=lambda node: isinstance(node, IndexSum))
                return any(set(sum_indices).issubset(f.free_indices) for f in factors)

            if len(monomial_sum) > 1 and len(sum_indices) > 1 and all(couples_axes(m.rest) for m in monomial_sum):
                expression = sum_factorise(variable, sum_indices[::-1], monomial_sum)
            else:
                expression = factorise_lattice_monomials(monomial_sum, ordering)
        else:
            expression = sum_factorise(variable, sum_indices, monomial_sum)
        expression = tabulate_indirect_contractions(expression, row_indices, ordering)
        plan.append((variable, expression))
    return tuple(plan)


def split_assignments(pairs: list[tuple[Node, Node]], index_cache: dict,
                      return_increments: bool) -> list[tuple[Node, Node]]:
    r"""
    Split the outputs into blocks and resolve indirect indices before factorisation.

    An indirect Delta selects one output entry for each value of a summed
    index. An increment can write directly to that entry. An assignment
    must also write the entries for which the Delta is zero.

    Parameters
    ----------
    pairs : list[tuple[gem.gem.Node, gem.gem.Node]]
        The output variables and their integrands.
    index_cache : dict
        The cache of indices for the blocks of concatenated expressions.
    return_increments : bool
        Whether the kernel will add to the output.

    Returns
    -------
    list[tuple[gem.gem.Node, gem.gem.Node]]
        The output entries and the expressions that contribute to them.
    """
    pairs = unconcatenate(pairs, cache=index_cache)
    if not return_increments or not extract_type((expr for _, expr in pairs), Delta):
        return pairs

    index_replacer = MemoizerArg(filtered_replace_indices)
    scattered = defaultdict(list)
    for variable, (indices, atomics, rest) in _argument_monomials(pairs):
        # Expose indirect Deltas under ComponentTensors. Leave the
        # quadrature sums for factorisation.
        args = [index_replacer(a, ()) for a in atomics]
        _, factors = _delta_elimination(variable.free_indices, [variable, *args],
                                        index_replacer=index_replacer, indirect_only=True)
        var, *args = (index_replacer(f, ()) for f in factors if f != one)
        summed = tuple(i for i in indices if i not in var.free_indices)
        scattered[var].append(make_product([*args, rest], summed))

    argument_indices = {i for variable, _ in pairs for i in variable.free_indices}
    if all(argument_indices.issuperset(variable.free_indices) for variable in scattered):
        return pairs
    return [(variable, make_sum(terms)) for variable, terms in scattered.items()]


def factorise_lattice_monomials(monomial_sum: MonomialSum, argument_indices: tuple[Index, ...]) -> Node:
    r"""
    Sum-factorise the monomials and factor out common reductions.

    For example, on the last axis of an integrated Legendre expansion,
    each argument of the Laplacian contributes a value or a derivative.
    This gives four possible products of interval basis functions.

    Parameters
    ----------
    monomial_sum : gem.refactorise.MonomialSum
        The terms of the integrand, factorised over the argument indices.
    argument_indices : tuple[gem.gem.Index, ...]
        The argument indices, which are the free indices of the result.

    Returns
    -------
    gem.gem.Node
        The factorised expression.
    """
    def argument_order(factor: Node) -> tuple[int, ...]:
        return tuple(i for i, index in enumerate(argument_indices) if index in factor.free_indices)

    groups = defaultdict(MonomialSum)
    for term in monomial_sum:
        # Order the factors by argument so that the products B[i, q] B[j, q]
        # and B[j, q] B[i, q] share the same reduction over q.
        factors = sorted(term.atomics, key=argument_order)
        summed = set(term.sum_indices)
        outer = tuple(a for a in factors if summed.isdisjoint(a.free_indices))
        inner = [a for a in factors if a not in outer]
        expression = contraction(make_product([*inner, term.rest], term.sum_indices))
        # Treat each IndexSum as an atomic factor for COFFEE.
        _, factors = traverse_product(expression, stop_at=lambda node: isinstance(node, IndexSum))
        atomics = [f for f in factors if f.free_indices]
        rest = make_product([f for f in factors if not f.free_indices])
        groups[outer].add((), atomics, rest)
    return make_sum([make_product([*outer, optimise_monomial_sum(terms, argument_indices)])
                     for outer, terms in groups.items()])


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

    pairs = split_assignments(pairs, index_cache, return_increments)

    # Compare the cost of factorising the entries of each linear map
    # with the cost of sharing its tabulation across arguments.
    plans = [_factorise(pairs, quadrature_indices, False, return_increments)]
    if any(has_linear_maps([expression], variable.free_indices) for variable, expression in pairs):
        plans.append(_factorise(pairs, quadrature_indices, True, return_increments))
    plan = min(plans, key=lambda plan: estimate_cost(
        expression for _, expression in plan))
    if return_increments:
        plan = unroll_scatters(plan)
    expressions = unroll_sparse_gathers(expression for _, expression in plan)
    return list(zip((variable for variable, _ in plan), expressions))


# A sum over a single entry simplifies to an indexed expression
# before cancellation. Replace any remaining Kronecker deltas.
finalise_options = dict(remove_componenttensors=False)


def classify(argument_indices: set[Index] | frozenset[Index], expression: Node, delta_inside: Memoizer) -> str:
    r"""
    Classify a factor by its dependence on the argument indices.

    Parameters
    ----------
    argument_indices : set[gem.gem.Index] | frozenset[gem.gem.Index]
        The indices of the form arguments.
    expression : gem.gem.Node
        The factor to classify.
    delta_inside : gem.node.Memoizer
        The predicate that checks for a Delta in a subexpression.

    Returns
    -------
    str
        The classification for :func:`gem.refactorise.collect_monomials`.
    """
    indices = argument_indices.intersection(expression.free_indices)
    if not indices:
        return OTHER
    # A diagonal entry can compare two indirect indices, each of which
    # depends on several loop indices. The Delta is still a single factor.
    if isinstance(expression, Delta):
        return ATOMIC
    if len(indices) == 1 and isinstance(expression, (FlexiblyIndexed, Indexed)) and not delta_inside(expression):
        return ATOMIC
    if (isinstance(expression, Indexed) and isinstance(expression.children[0], Constant)
            and any(index.parents for index in indices)):
        # A one-dimensional table also reads the mode indices preceding its axis.
        return ATOMIC
    return COMPOUND


def delta_elimination(variable, sum_indices, args, rest, index_replacer, return_increments):
    r"""
    Cancel the Deltas of a monomial against its sum indices.

    For an increment, also cancel the Deltas against the indices of the
    return variable. This narrows the return variable to the entries that
    the Deltas select, and leaves the other entries unwritten.

    Parameters
    ----------
    variable : gem.gem.Node
        The return variable.
    sum_indices : tuple
        The sum indices of the monomial.
    args : tuple
        The atomic factors of the monomial.
    rest : gem.gem.Node
        The remaining factor of the monomial.
    index_replacer : gem.node.MemoizerArg
        The memoizer that replaces indices.
    return_increments : bool
        Whether the kernel will increment the return variable, rather than
        assign to it.

    Returns
    -------
    tuple
        The return variable, the sum indices, the atomic factors and the
        remaining factor after the cancellation.
    """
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

    if return_increments:
        # Cancel variable indices
        var_indices, factors = _delta_elimination(variable.free_indices, factors)
        factors = prune(factors)
        # Indirect Deltas can turn summed indices into output indices.
        output_indices = factors[-2].free_indices
        sum_indices = [i for i in sum_indices if i not in output_indices]
        assert set(var_indices) <= set(output_indices)

    # Destructure factors after cancellation
    rest = factors.pop()
    variable = factors.pop()
    args = [f for f in factors if f != one]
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
