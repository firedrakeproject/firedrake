"""Generate loopy kernel from ImperoC tuple data.

This is the final stage of code generation in TSFC."""

from numbers import Integral
import numpy
from functools import singledispatch
from collections import defaultdict, OrderedDict

from gem import gem
from gem.jagged import compact_index_layout, simplex_lattice_ranks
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
    """Assign numpy data types to expressions.

    Used for declaring temporaries when converting from Impero to lower level code.

    :arg expressions: List of GEM expressions.
    :arg scalar_type: Default scalar type.

    :returns: list of tuples (expression, dtype)."""
    mapper = Memoizer(_assign_dtype)
    mapper.scalar_type = scalar_type
    mapper.real_type = numpy.finfo(scalar_type).dtype
    return [(e, numpy.result_type(*mapper(e))) for e in expressions]


class LoopyContext(object):
    def __init__(self, target=None):
        self.indices = {}  # indices for declarations and referencing values, from ImperoC
        self.active_indices = {}  # gem index -> pymbolic variable
        self.index_extent = OrderedDict()  # pymbolic variable for indices -> extent
        self.tabulated = (None, ())  # axes and inames of the preceding tabulation
        self.index_parents = {}  # iname -> parent inames bounding a jagged index
        self.gem_to_pymbolic = {}  # gem node -> pymbolic variable
        self.compact_indices = {}  # temporary -> compact index layout
        self.lattice_ranks = {}  # lattice shape -> rank table and its entries
        self.name_gen = UniqueNameGenerator()
        self.target = target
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

    # Generate pym variable or subscript
    def pymbolic_variable(self, node):
        pym = self._gem_to_pym_var(node)
        if node in self.compact_indices:
            return self.compact_subscript(node, self.active_indices)
        if node in self.indices:
            indices = self.fetch_multiindex(self.indices[node])
            if indices:
                return p.Subscript(pym, indices)
        return pym

    def _gem_to_pym_var(self, node):
        try:
            pym = self.gem_to_pymbolic[node]
        except KeyError:
            name = self.name_gen(node.name)
            pym = p.Variable(name)
            self.gem_to_pymbolic[node] = pym
        return pym

    def compact_subscript(self, node, values):
        """Subscript a compactly stored temporary.

        :arg node: the temporary
        :arg values: map from each index of the temporary to the pymbolic
            value it is read at
        :returns: the pymbolic subscript, or the variable for a scalar
        """
        pym = self._gem_to_pym_var(node)
        indices = tuple(
            self.lattice_rank(item, tuple(values[index] for index in item))
            if isinstance(item, tuple) else values[item]
            for item in self.compact_indices[node])
        return p.Subscript(pym, indices) if indices else pym

    def lattice_rank(self, component, values):
        """Look up the compact rank of a simplex lattice point.

        A simplex lattice is stored along one compact dimension, so a
        temporary indexed by the lattice is subscripted by the rank of
        the point rather than by the lattice indices themselves. The
        ranks are tabulated once per lattice shape, which keeps the
        lattice visible in the AST and keeps the polynomial that defines
        the rank out of the loop body.
        """
        # Equal degree and dimension describe a simplex lattice fully,
        # so every lattice of one shape shares a single table.
        shape = (component[0].extent, len(component))
        try:
            table, _ = self.lattice_ranks[shape]
        except KeyError:
            table = p.Variable(self.name_gen("lattice_rank"))
            self.lattice_ranks[shape] = (
                table, simplex_lattice_ranks(component))
        return p.Subscript(table, values)

    def lattice_rank_tables(self, address_space):
        """Declare a read-only table for each tabulated simplex lattice."""
        return [
            lp.TemporaryVariable(
                table.name, shape=ranks.shape, dtype=ranks.dtype,
                initializer=ranks, address_space=address_space,
                read_only=True)
            for table, ranks in self.lattice_ranks.values()
        ]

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
    """Push active indices onto context.
   :arg mapping: dict mapping gem indices to pymbolic index expressions
   :arg ctx: code generation context.
   :returns: new code generation context."""
    ctx.active_indices.update(mapping)
    ctx.save_loop_ordering()
    yield ctx
    for key in mapping:
        ctx.active_indices.pop(key)


def generate(impero_c, args, scalar_type, kernel_name="loopy_kernel", index_names=[],
             return_increments=True, log=False):
    """Generates loopy code.

    :arg impero_c: ImperoC tuple with Impero AST and other data
    :arg args: list of loopy.GlobalArgs
    :arg scalar_type: type of scalars as C typename string
    :arg kernel_name: function name of the kernel
    :arg index_names: pre-assigned index names
    :arg return_increments: Does codegen for Return nodes increment the lvalue, or assign?
    :arg log: bool if the Kernel should be profiled with Log events
    :returns: loopy kernel
    """
    ctx = LoopyContext(target=target)
    ctx.indices = impero_c.indices
    ctx.index_names = defaultdict(lambda: "i", index_names)
    ctx.epsilon = numpy.finfo(scalar_type).resolution
    ctx.scalar_type = scalar_type
    ctx.return_increments = return_increments

    # Create arguments
    data = list(args)
    descriptors = []
    for temp, dtype in assign_dtypes(impero_c.temporaries, scalar_type):
        if isinstance(temp, gem.Constant):
            shape, layout = temp.shape, None
        else:
            shape, layout = compact_index_layout(
                tuple(ctx.indices[temp]))
            shape += temp.shape
        descriptors.append((temp, dtype, shape, layout))
    for i, (temp, dtype, shape, layout) in enumerate(descriptors):
        name = f"t{i}"
        if isinstance(temp, gem.Constant):
            data.append(lp.TemporaryVariable(name, shape=temp.shape, dtype=dtype, initializer=temp.array, address_space=lp.AddressSpace.LOCAL, read_only=True))
        else:
            data.append(lp.TemporaryVariable(
                name, shape=shape, dtype=dtype, initializer=None,
                address_space=lp.AddressSpace.LOCAL, read_only=False))
            ctx.compact_indices[temp] = layout
        ctx.gem_to_pymbolic[temp] = p.Variable(name)

    # Create instructions
    instructions = statement(impero_c.tree, ctx)

    data.extend(ctx.lattice_rank_tables(lp.AddressSpace.LOCAL))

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

    return knl, event_name


def create_domains(indices, index_parents=None):
    """Create ISL domains for independent and dependent indices.

    Parameters
    ----------
    indices : iterable of tuple
        Index names and their static extents.
    index_parents : mapping, optional
        Parent inames for simplex-lattice bounds.

    Returns
    -------
    list of isl.Set
        Iteration domains for Loopy.
    """
    domains = []
    for idx, extent in indices:
        parents = index_parents.get(idx, ()) if index_parents else ()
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
    """Translates an Impero (sub)tree into a loopy instructions corresponding
    to a C statement.

    :arg tree: Impero (sub)tree
    :arg ctx: miscellaneous code generation data
    :returns: list of loopy instructions
    """
    raise AssertionError(f"cannot generate loopy from {type(tree)}")


def tabulated_axes(tree):
    """The axes a statement binds, if it tabulates a tensor over its own."""
    if isinstance(tree, imp.Evaluate) \
            and isinstance(tree.expression, gem.ComponentTensor):
        return tree.expression.multiindex
    return None


@statement.register(imp.Block)
def statement_block(tree, ctx):
    # Tabulations of the same axes share a loop while they stay adjacent.
    # Anything between them is a statement the schedule placed outside that
    # loop, so the loop has to close before it and reopen after.
    instructions = []
    ctx.tabulated = (None, ())
    for child in tree.children:
        instructions.extend(statement(child, ctx))
        if tabulated_axes(child) is None:
            ctx.tabulated = (None, ())
    ctx.tabulated = (None, ())
    return instructions


@statement.register(imp.For)
def statement_for(tree, ctx):
    extent = tree.index.extent
    assert extent
    idx = ctx.name_gen(ctx.index_names[tree.index])
    ctx.index_extent[idx] = extent
    if isinstance(tree.index, gem.JaggedIndex) and \
            all(parent in ctx.active_indices for parent in tree.index.parents):
        # Tighten the loop bound of a jagged index nested inside its parents.
        # If a parent loop is not in scope, the rectangular bound `extent`
        # remains correct: jagged expressions are zero-padded.
        ctx.index_parents[idx] = tuple(ctx.active_indices[parent].name
                                       for parent in tree.index.parents)
    with active_indices({tree.index: p.Variable(idx)}, ctx) as ctx_active:
        return statement(tree.children[0], ctx_active)


@statement.register(imp.Initialise)
def statement_initialise(leaf, ctx):
    return [lp.Assignment(expression(leaf.indexsum, ctx), 0.0, within_inames=ctx.active_inames())]


@statement.register(imp.Accumulate)
def statement_accumulate(leaf, ctx):
    lhs = expression(leaf.indexsum, ctx)
    rhs = lhs + expression(leaf.indexsum.children[0], ctx)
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
        axes, implicit_values = ctx.tabulated
        if axes != implicit_axes:
            implicit_values = ctx.gem_to_pym_multiindex(implicit_axes)
            ctx.tabulated = (implicit_axes, implicit_values)
        implicit_indices = dict(zip(implicit_axes, implicit_values))
        value_indices = []
        for index in expr.multiindex:
            if index in ctx.active_indices:
                value_indices.append(ctx.active_indices[index])
            else:
                value_indices.append(implicit_indices[index])
        value_indices = tuple(value_indices)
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
    """Translates GEM expression into a pymbolic expression

    :arg expr: GEM expression
    :arg ctx: miscellaneous code generation data
    :arg top: do not generate temporary reference for the root node
    :returns: pymbolic expression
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
    aggregate, = expr.children
    if (isinstance(aggregate, gem.ComponentTensor)
            and aggregate not in ctx.gem_to_pymbolic):
        body, = aggregate.children
        if body in ctx.gem_to_pymbolic:
            replacements = dict(zip(aggregate.multiindex, expr.multiindex))
            multiindex = tuple(replacements.get(index, index)
                               for index in ctx.indices[body])
            rank = ctx.fetch_multiindex(multiindex)
            if body in ctx.compact_indices:
                return ctx.compact_subscript(body, dict(zip(ctx.indices[body], rank)))
            return p.Subscript(ctx._gem_to_pym_var(body), rank)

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
