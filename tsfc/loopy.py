"""Generate loopy kernel from ImperoC tuple data.

This is the final stage of code generation in TSFC."""

from collections.abc import Iterable
from numbers import Integral
import numpy
from functools import singledispatch
from itertools import chain
from collections import defaultdict, OrderedDict

from gem import gem
from gem.jagged import simplex_lattice_ranks
from gem.node import Memoizer

import islpy as isl
import loopy as lp

import pymbolic.primitives as p
from loopy.symbolic import SubArrayRef

from pytools import UniqueNameGenerator

from tsfc import impero as imp
from tsfc.parameters import is_complex

from contextlib import contextmanager
from tsfc.parameters import target


def profile_insns(kernel_name, instructions, log=False):
    if log:
        event_name = "Log_Event_" + kernel_name
        event_id_var_name = "ID_" + event_name
        # Logging registration
        # The events are registered in pyop3 and the event id is passed onto the dll
        preamble = "#include <petsclog.h>\nPetscLogEvent "+event_id_var_name+" = -1;"
        # Profiling
        prepend = [lp.CInstruction("", "PetscLogEventBegin("+event_id_var_name+",0,0,0,0);")]
        append = [lp.CInstruction("", "PetscLogEventEnd("+event_id_var_name+",0,0,0,0);")]
        instructions = prepend + instructions + append
        return instructions, event_name, [("99"+"_"+kernel_name, preamble)]
    else:
        return instructions, None, None


@singledispatch
def _assign_dtype(expression, self):
    return set.union(*map(self, expression.children))


@_assign_dtype.register(gem.Terminal)
def _assign_dtype_terminal(expression, self):
    return {expression.dtype or self.scalar_type}


@_assign_dtype.register(gem.Variable)
def _assign_dtype_variable(expression, self):
    return {expression.dtype or self.scalar_type}


@_assign_dtype.register(gem.Zero)
@_assign_dtype.register(gem.Identity)
@_assign_dtype.register(gem.Delta)
def _assign_dtype_real(expression, self):
    return {expression.dtype or self.real_type}


@_assign_dtype.register(gem.Literal)
def _assign_dtype_identity(expression, self):
    return {expression.array.dtype}


@_assign_dtype.register(gem.Power)
def _assign_dtype_power(expression, self):
    # Conservative
    return {expression.dtype or self.scalar_type}


@_assign_dtype.register(gem.MathFunction)
def _assign_dtype_mathfunction(expression, self):
    if expression.name in {"abs", "real", "imag"}:
        return {expression.dtype or self.real_type}
    elif expression.name == "sqrt":
        return {expression.dtype or self.scalar_type}
    else:
        return set.union(*map(self, expression.children))


@_assign_dtype.register(gem.MinValue)
@_assign_dtype.register(gem.MaxValue)
def _assign_dtype_minmax(expression, self):
    # UFL did correctness checking
    return {expression.dtype or self.real_type}


@_assign_dtype.register(gem.Conditional)
def _assign_dtype_conditional(expression, self):
    return set.union(*map(self, expression.children[1:]))


@_assign_dtype.register(gem.Comparison)
@_assign_dtype.register(gem.LogicalNot)
@_assign_dtype.register(gem.LogicalAnd)
@_assign_dtype.register(gem.LogicalOr)
def _assign_dtype_logical(expression, self):
    return {expression.dtype or numpy.int8}


def assign_dtypes(expressions, scalar_type):
    r"""
    Assign numpy data types to expressions.

    Used for declaring temporaries when converting from Impero to lower level code.

    Parameters
    ----------
    expressions : collections.abc.Iterable[gem.node.Node]
        List of GEM expressions.
    scalar_type : :data:`numpy.typing.DTypeLike`
        Default scalar type.

    Returns
    -------
    list[tuple[gem.node.Node, numpy.dtype]]
        List of tuples (expression, dtype).
    """
    mapper = Memoizer(_assign_dtype)
    mapper.scalar_type = scalar_type
    mapper.real_type = numpy.finfo(scalar_type).dtype
    return [(e, numpy.result_type(*mapper(e))) for e in expressions]


class LoopyContext(object):
    def __init__(self, target=None):
        self.active_indices = {}  # gem index -> pymbolic variable
        self.index_extent = OrderedDict()  # pymbolic variable for indices -> extent
        self.index_parents = {}  # iname -> parent inames bounding a jagged index
        self.gem_to_pymbolic = {}  # gem node -> pymbolic variable
        self.compact_indices = {}  # temporary -> compact index layout
        self.lattice_offsets = {}  # lattice shape -> row offsets
        self.name_gen = UniqueNameGenerator()
        self.target = target
        self.reduction_inames = {}  # reduction -> first loop that shares its length
        self.vector_inames = set()
        self.loop_priorities = set()  # used to avoid disadvantageous loop interchanges

    def fetch_multiindex(self, multiindex):
        indices = []
        for index in multiindex:
            if isinstance(index, gem.Index):
                indices.append(self.active_indices[index])
            elif isinstance(index, gem.VariableIndex):
                indices.append(expression(index.expression, self))
            else:
                assert isinstance(index, int)
                indices.append(index)
        return tuple(indices)

    # Generate index from gem multiindex
    def gem_to_pym_multiindex(self, multiindex):
        indices = []
        for index in multiindex:
            assert index.extent
            if not index.name:
                name = self.name_gen(self.index_names[index])
            else:
                name = index.name
            self.index_extent[name] = index.extent
            indices.append(p.Variable(name))
        return tuple(indices)

    # Generate index from shape
    def pymbolic_multiindex(self, shape):
        indices = []
        for extent in shape:
            name = self.name_gen(self.index_names[extent])
            self.index_extent[name] = extent
            indices.append(p.Variable(name))
        return tuple(indices)

    # Generate pym variable from gem
    def pymbolic_variable_and_destruct(self, node):
        pym = self.pymbolic_variable(node)
        if isinstance(pym, p.Subscript):
            return pym.aggregate, pym.index_tuple
        else:
            return pym, ()

    def pymbolic_variable(self, node: gem.Node,
                          replacements: dict[gem.Index, p.ExpressionNode | int] | None = None
                          ) -> p.Variable | p.Subscript:
        r"""
        Return the variable or subscript for a GEM node.

        Parameters
        ----------
        node : gem.gem.Node
            The variable or temporary to read.
        replacements : dict | None
            The values to replace the bound indices of an inlined
            component tensor when computing the compact lattice rank.

        Returns
        -------
        pymbolic.primitives.Variable | pymbolic.primitives.Subscript
            The expression for the stored value.
        """
        pym = self._gem_to_pym_var(node)
        if node in self.compact_indices:
            active = self.active_indices if replacements is None else self.active_indices | replacements
            indices = tuple(
                self.lattice_rank(item, active) if isinstance(item, tuple)
                else active[item]
                for item in self.compact_indices[node])
            return p.Subscript(pym, indices) if indices else pym
        return pym

    def _gem_to_pym_var(self, node):
        try:
            pym = self.gem_to_pymbolic[node]
        except KeyError:
            name = self.name_gen(node.name)
            pym = p.Variable(name)
            self.gem_to_pymbolic[node] = pym
        return pym

    def lattice_rank(self, component: tuple[gem.JaggedIndex, ...],
                     active: dict[gem.Index, p.ExpressionNode | int]) -> p.Sum:
        r"""
        Return the compact rank of a point on a simplex lattice.

        Parameters
        ----------
        component : tuple[gem.gem.JaggedIndex, ...]
            The indices of the lattice in loop order.
        active : dict
            The mapping from each lattice index to its value at this access.

        Returns
        -------
        pymbolic.primitives.Sum
            The index of the point in lexicographic order.
        """
        # Store the rank of the first point of each row. The last index
        # then selects consecutive entries without an indirect lookup.
        shape = (component[0].extent, len(component))
        if shape not in self.lattice_offsets:
            offsets = simplex_lattice_ranks(component)[..., 0].copy()
            self.lattice_offsets[shape] = lp.TemporaryVariable(
                self.name_gen("lattice_offset"), shape=offsets.shape, dtype=offsets.dtype,
                initializer=offsets, address_space=lp.AddressSpace.LOCAL, read_only=True)
        table = self.lattice_offsets[shape]
        *prefix, last = (active[index] for index in component)
        return p.Subscript(p.Variable(table.name), tuple(prefix)) + last

    def active_inames(self):
        # Return all active indices
        return frozenset([i.name for i in self.active_indices.values()])

    def save_loop_ordering(self):
        """Save the active loops to prevent loop reordering."""
        priority = tuple(map(str, self.active_indices.values()))
        if len(priority) > 1:
            self.loop_priorities.add(priority)


@contextmanager
def active_indices(mapping, ctx):
    r"""
    Push active indices onto context.

    Parameters
    ----------
    mapping : dict
        Dict mapping gem indices to pymbolic index expressions.
    ctx : object
        Code generation context.

    Returns
    -------
    tsfc.loopy.LoopyContext
        New code generation context.
    """
    ctx.active_indices.update(mapping)
    ctx.save_loop_ordering()
    yield ctx
    for key in mapping:
        ctx.active_indices.pop(key)


def generate(impero_c, args, scalar_type, kernel_name="loopy_kernel", index_names=[],
             return_increments=True, log=False):
    r"""
    Generate loopy code.

    Parameters
    ----------
    impero_c : tsfc.impero_utils.ImperoC
        ImperoC tuple with Impero AST and other data.
    args : list[loopy.ArrayArg]
        List of loopy.GlobalArgs.
    scalar_type : str
        Type of scalars as C typename string.
    kernel_name : str
        Function name of the kernel.
    index_names : dict
        Pre-assigned index names.
    return_increments : bool
        Does codegen for Return nodes increment the lvalue, or assign?
    log : bool
        Bool if the Kernel should be profiled with Log events.

    Returns
    -------
    loopy.TranslationUnit
        Loopy kernel.
    """
    ctx = LoopyContext(target=target)
    ctx.index_names = defaultdict(lambda: "i", index_names)
    ctx.epsilon = numpy.finfo(scalar_type).resolution
    ctx.scalar_type = scalar_type
    ctx.return_increments = return_increments

    # Create arguments
    data = list(args)
    for i, (temp, dtype) in enumerate(assign_dtypes(impero_c.temporaries, scalar_type)):
        name = f"t{i}"
        if isinstance(temp, gem.Constant):
            data.append(lp.TemporaryVariable(name, shape=temp.shape, dtype=dtype, initializer=temp.array, address_space=lp.AddressSpace.LOCAL, read_only=True))
        else:
            shape, ctx.compact_indices[temp] = impero_c.temporary_layout(temp)
            data.append(lp.TemporaryVariable(name, shape=shape, dtype=dtype, address_space=lp.AddressSpace.LOCAL))
        ctx.gem_to_pymbolic[temp] = p.Variable(name)

    # Create instructions
    instructions = statement(impero_c.tree, ctx)

    data.extend(ctx.lattice_offsets.values())

    # add a no-op touching all kernel arguments to make sure they
    # are not silently dropped
    noop = lp.CInstruction(
        (), "", read_variables=frozenset({a.name for a in args}),
        within_inames=frozenset(), within_inames_is_final=True)
    instructions.append(noop)

    # Profile the instructions
    instructions, event_name, preamble = profile_insns(kernel_name, instructions, log)

    # Create domains
    domains = create_domains(ctx.index_extent.items(), ctx.index_parents)

    # Create loopy kernel
    knl = lp.make_kernel(
        domains,
        instructions,
        data,
        name=kernel_name,
        target=target,
        seq_dependencies=True,
        silenced_warnings=["summing_if_branches_ops"],
        lang_version=(2018, 2),
        preambles=preamble,
        loop_priority=frozenset(ctx.loop_priorities),
    )

    # Keep GCC from unrolling short loops that it can vectorize after
    # Loopy unrolls the reduction.
    tags = [(name, "unr_hint.1") for name in ctx.vector_inames - ctx.reduction_inames.keys()]
    for name, outer in ctx.reduction_inames.items():
        if name in ctx.index_parents:
            tags.append((outer, lp.UnrollByLengthTag(name)))
        else:
            tags.append((name, "unr"))
    return lp.tag_inames(knl, tags), event_name


def create_domains(indices: Iterable[tuple[str, int]],
                   index_parents: dict[str, tuple[str, ...]] | None = None) -> list[isl.Set | isl.BasicSet]:
    r"""
    Create ISL domains for independent and dependent indices.

    Parameters
    ----------
    indices : collections.abc.Iterable
        Pairs of an index name and its static extent.
    index_parents : dict | None
        Map from the name of a jagged index to the names of its parents,
        whose sum reduces its bound.

    Returns
    -------
    list[islpy.Set | islpy.BasicSet]
        Iteration domains for Loopy.
    """
    if index_parents is None:
        index_parents = {}
    domains = []
    for idx, extent in indices:
        parents = index_parents.get(idx, ())
        inames = isl.make_zero_and_vars([idx], parents)
        bound = inames[0] + extent
        for parent in parents:
            bound = bound - inames[parent]
        domains.append(inames[0].le_set(inames[idx])
                       & inames[idx].lt_set(bound))

    if not domains:
        domains = [isl.BasicSet("[] -> {[]}")]
    return domains


@singledispatch
def statement(tree, ctx):
    r"""
    Translate an Impero (sub)tree into loopy instructions corresponding
    to a C statement.

    Parameters
    ----------
    tree : tsfc.impero.Node
        Impero (sub)tree.
    ctx : object
        Miscellaneous code generation data.

    Returns
    -------
    list[loopy.InstructionBase]
        List of loopy instructions.
    """
    raise AssertionError(f"cannot generate loopy from {type(tree)}")


@statement.register(imp.Block)
def statement_block(tree, ctx):
    return list(chain.from_iterable(statement(child, ctx) for child in tree.children))


@statement.register(imp.For)
def statement_for(tree, ctx):
    extent = tree.index.extent
    assert extent
    idx = ctx.name_gen(ctx.index_names[tree.index])
    ctx.index_extent[idx] = extent
    # Use the full extent when a parent is out of scope. The product
    # of the factors vanishes outside the lattice.
    parents = tree.index.parents
    if parents and all(parent in ctx.active_indices for parent in parents):
        ctx.index_parents[idx] = tuple(ctx.active_indices[parent].name for parent in parents)
    with active_indices({tree.index: p.Variable(idx)}, ctx) as ctx_active:
        return statement(tree.children[0], ctx_active)


@statement.register(imp.Initialise)
def statement_initialise(leaf, ctx):
    return [lp.Assignment(expression(leaf.indexsum, ctx), 0.0, within_inames=ctx.active_inames())]


@statement.register(imp.Accumulate)
def statement_accumulate(leaf, ctx):
    lhs = expression(leaf.indexsum, ctx)
    rhs = lhs + expression(leaf.indexsum.children[0], ctx)
    *outer, inner = ctx.active_indices
    if inner in leaf.indexsum.multiindex and any(isinstance(i, gem.JaggedIndex) for i in ctx.active_indices):
        # Select the length once, just inside the last loop that determines it.
        depth = max((k + 1 for k, i in enumerate(outer) if i in inner.parents), default=0)
        inames = [i.name for i in ctx.active_indices.values()]
        ctx.reduction_inames[inames[-1]] = inames[depth]
        # Keep the adjacent loop for vectorisation if it has a fixed bound
        # and can fill a vector of four doubles.
        if outer and outer[-1].extent >= 4 and not set(outer[-1].parents).intersection(outer):
            ctx.vector_inames.add(inames[-2])
    return [lp.Assignment(lhs, rhs, within_inames=ctx.active_inames())]


@statement.register(imp.Return)
def statement_return(leaf, ctx):
    lhs = expression(leaf.variable, ctx)
    rhs = expression(leaf.expression, ctx)
    if ctx.return_increments:
        rhs = lhs + rhs

    insns = [lp.Assignment(lhs, rhs, within_inames=ctx.active_inames())]

    # GCC 15 and 16 can miscompile outer loops with interleaved stores.
    # TODO: Move this workaround into a compiler attribute.
    if not ctx.return_increments:
        barrier = (
            "#if defined(__GNUC__) && !defined(__clang__) && (__GNUC__ == 15 || __GNUC__ == 16)\n"
            '__asm__ __volatile__("" ::: "memory");\n'
            "#endif"
        )
        insns.append(lp.CInstruction((), barrier, within_inames=ctx.active_inames()))

    return insns


@statement.register(imp.ReturnAccumulate)
def statement_returnaccumulate(leaf, ctx):
    lhs = expression(leaf.variable, ctx)
    rhs = lhs + expression(leaf.indexsum.children[0], ctx)
    return [lp.Assignment(lhs, rhs, within_inames=ctx.active_inames())]


@statement.register(imp.Evaluate)
def statement_evaluate(leaf, ctx):
    expr = leaf.expression
    if isinstance(expr, gem.ListTensor):
        ops = []
        var, index = ctx.pymbolic_variable_and_destruct(expr)
        for multiindex, value in numpy.ndenumerate(expr.array):
            ops.append(lp.Assignment(p.Subscript(var, index + multiindex), expression(value, ctx), within_inames=ctx.active_inames()))
        return ops
    elif isinstance(expr, gem.Constant):
        return []
    elif isinstance(expr, gem.ComponentTensor):
        implicit_axes = tuple(
            index for index in expr.multiindex
            if index not in ctx.active_indices)
        implicit_indices = dict(zip(implicit_axes, ctx.gem_to_pym_multiindex(implicit_axes)))
        lookup = {**ctx.active_indices, **implicit_indices}
        value_indices = tuple(lookup[index] for index in expr.multiindex)
        var, sub_idx = ctx.pymbolic_variable_and_destruct(expr)
        lhs = p.Subscript(var, sub_idx + value_indices)
        with active_indices(implicit_indices, ctx) as ctx_active:
            return [lp.Assignment(lhs, expression(expr.children[0], ctx_active), within_inames=ctx_active.active_inames())]
    elif isinstance(expr, gem.Inverse):
        idx = ctx.pymbolic_multiindex(expr.shape)
        var = ctx.pymbolic_variable(expr)
        lhs = (SubArrayRef(idx, p.Subscript(var, idx)),)

        idx_reads = ctx.pymbolic_multiindex(expr.children[0].shape)
        var_reads = ctx.pymbolic_variable(expr.children[0])
        reads = (SubArrayRef(idx_reads, p.Subscript(var_reads, idx_reads)),)
        rhs = p.Call(p.Variable("inverse"), reads)

        return [lp.CallInstruction(lhs, rhs, within_inames=ctx.active_inames())]
    elif isinstance(expr, gem.Solve):
        idx = ctx.pymbolic_multiindex(expr.shape)
        var = ctx.pymbolic_variable(expr)
        lhs = (SubArrayRef(idx, p.Subscript(var, idx)),)

        reads = []
        for child in expr.children:
            idx_reads = ctx.pymbolic_multiindex(child.shape)
            var_reads = ctx.pymbolic_variable(child)
            reads.append(SubArrayRef(idx_reads, p.Subscript(var_reads, idx_reads)))
        rhs = p.Call(p.Variable("solve"), tuple(reads))

        return [lp.CallInstruction(lhs, rhs, within_inames=ctx.active_inames())]
    else:
        return [lp.Assignment(ctx.pymbolic_variable(expr), expression(expr, ctx, top=True), within_inames=ctx.active_inames())]


def expression(expr, ctx, top=False):
    r"""
    Translate GEM expression into a pymbolic expression.

    Parameters
    ----------
    expr : gem.node.Node
        GEM expression.
    ctx : object
        Miscellaneous code generation data.
    top : bool
        Do not generate temporary reference for the root node.

    Returns
    -------
    :data:`pymbolic.typing.Expression`
        Pymbolic expression.
    """
    if not top and expr in ctx.gem_to_pymbolic:
        return ctx.pymbolic_variable(expr)
    else:
        return _expression(expr, ctx)


@singledispatch
def _expression(expr, ctx):
    raise AssertionError(f"cannot generate expression from {type(expr)}")


@_expression.register(gem.Failure)
def _expression_failure(expr, ctx):
    raise expr.exception


@_expression.register(gem.Product)
def _expression_product(expr, ctx):
    return p.Product(tuple(expression(c, ctx) for c in expr.children))


@_expression.register(gem.Sum)
def _expression_sum(expr, ctx):
    return p.Sum(tuple(expression(c, ctx) for c in expr.children))


@_expression.register(gem.Division)
def _expression_division(expr, ctx):
    return p.Quotient(*(expression(c, ctx) for c in expr.children))


@_expression.register(gem.FloorDiv)
def _expression_floordiv(expr, ctx):
    return p.FloorDiv(*(expression(c, ctx) for c in expr.children))


@_expression.register(gem.Remainder)
def _expression_remainder(expr, ctx):
    return p.Remainder(*(expression(c, ctx) for c in expr.children))


@_expression.register(gem.Power)
def _expression_power(expr, ctx):
    return p.Variable("pow")(*(expression(c, ctx) for c in expr.children))


@_expression.register(gem.MathFunction)
def _expression_mathfunction(expr, ctx):
    if expr.name.startswith('cyl_bessel_'):
        # Bessel functions
        if is_complex(ctx.scalar_type):
            raise NotImplementedError("Bessel functions for complex numbers: "
                                      "missing implementation")
        nu, arg = expr.children
        nu_ = expression(nu, ctx)
        arg_ = expression(arg, ctx)
        if isinstance(ctx.target, lp.target.c.CWithGNULibcTarget):
            # Generate right functions calls to gnulibc bessel functions
            # cyl_bessel_{jy} -> bessel_{jy}
            name = expr.name[4:]
            return p.Variable(f"{name}n")(int(nu_), arg_)
        else:
            # Modified Bessel functions (C++ only)
            # These mappings work for FEniCS only, and fail with Firedrake
            # since no Boost available.
            # Is this actually still supported/has ever been used by anyone?
            if expr.name in {'cyl_bessel_i', 'cyl_bessel_k'}:
                name = 'boost::math::' + expr.name
                return p.Variable(name)(nu_, arg_)
            else:
                # cyl_bessel_{jy} -> {jy}
                name = expr.name[-1:]
                if nu == gem.Zero():
                    return p.Variable(f"{name}0")(arg_)
                elif nu == gem.one:
                    return p.Variable(f"{name}1")(arg_)
                else:
                    return p.Variable(f"{name}n")(nu_, arg_)
    else:
        if expr.name == "ln":
            name = "log"
        else:
            name = expr.name
        # Not all mathfunctions apply to complex numbers, but this
        # will be picked up in loopy. This way we allow erf(real(...))
        # in complex mode (say).
        return p.Variable(name)(*(expression(c, ctx) for c in expr.children))


@_expression.register(gem.MinValue)
def _expression_minvalue(expr, ctx):
    return p.Variable("min")(*[expression(c, ctx) for c in expr.children])


@_expression.register(gem.MaxValue)
def _expression_maxvalue(expr, ctx):
    return p.Variable("max")(*[expression(c, ctx) for c in expr.children])


@_expression.register(gem.Comparison)
def _expression_comparison(expr, ctx):
    left, right = [expression(c, ctx) for c in expr.children]
    return p.Comparison(left, expr.operator, right)


@_expression.register(gem.LogicalNot)
def _expression_logicalnot(expr, ctx):
    child, = expr.children
    return p.LogicalNot(expression(child, ctx))


@_expression.register(gem.LogicalAnd)
def _expression_logicaland(expr, ctx):
    return p.LogicalAnd(tuple([expression(c, ctx) for c in expr.children]))


@_expression.register(gem.LogicalOr)
def _expression_logicalor(expr, ctx):
    return p.LogicalOr(tuple([expression(c, ctx) for c in expr.children]))


@_expression.register(gem.Conditional)
def _expression_conditional(expr, ctx):
    return p.If(*[expression(c, ctx) for c in expr.children])


@_expression.register(gem.Constant)
def _expression_scalar(expr, ctx):
    assert not expr.shape
    v = expr.value
    if numpy.isnan(v):
        return p.Variable("NAN")
    r = numpy.round(v, 1)
    if r and numpy.abs(v - r) < ctx.epsilon:
        return r
    return v


@_expression.register(gem.Variable)
def _expression_variable(expr, ctx):
    return ctx.pymbolic_variable(expr)


@_expression.register(gem.Indexed)
def _expression_indexed(expr, ctx):
    rank = ctx.fetch_multiindex(expr.multiindex)
    aggregate = expr.aggregate
    if isinstance(aggregate, gem.ComponentTensor) and aggregate not in ctx.gem_to_pymbolic:
        body, = aggregate.children
        return ctx.pymbolic_variable(body, dict(zip(aggregate.multiindex, rank)))

    var = expression(aggregate, ctx)
    if isinstance(var, p.Subscript):
        rank = var.index + rank
        var = var.aggregate
    return p.Subscript(var, rank)


@_expression.register(gem.FlexiblyIndexed)
def _expression_flexiblyindexed(expr, ctx):
    var = expression(expr.children[0], ctx)

    rank = []
    for off, idxs in expr.dim2idxs:
        rank_ = [expression(off, ctx)]
        for index, stride in idxs:
            if isinstance(index, gem.Index):
                rank_.append(p.Product((ctx.active_indices[index], expression(stride, ctx))))
            elif isinstance(index, gem.VariableIndex):
                rank_.append(p.Product((expression(index.expression, ctx), expression(stride, ctx))))
            else:
                raise ValueError(f"Expecting Index or VariableIndex, not {type(index)}")
        rank.append(p.Sum(tuple(rank_)))

    return p.Subscript(var, tuple(rank))


@_expression.register(Integral)
def _expression_numbers_integral(expr, ctx):
    return expr
