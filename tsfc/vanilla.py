from functools import reduce

from gem import index_sum, Sum
from gem.optimise import unroll_indexsum
from gem.unconcatenate import unconcatenate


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
    return [index_sum(e, quadrature_multiindex) for e in expressions]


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
    return unconcatenate([(variable, reduce(Sum, reps))
                          for variable, reps in var_reps],
                         cache=index_cache)


finalise_options = dict(remove_componenttensors=False)
"""To avoid duplicate work, these options that are safe to pass to
:py:func:`gem.impero_utils.preprocess_gem`."""
