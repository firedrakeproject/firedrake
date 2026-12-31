from functools import reduce

from gem import index_sum, Sum
from gem.optimise import unroll_indexsum
from gem.unconcatenate import unconcatenate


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
    return [index_sum(e, quadrature_multiindex) for e in expressions]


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
    return unconcatenate([(variable, reduce(Sum, reps))
                          for variable, reps in var_reps],
                         cache=index_cache)


finalise_options = dict(remove_componenttensors=False)
"""To avoid duplicate work, these options that are safe to pass to
:py:func:`gem.impero_utils.preprocess_gem`."""
