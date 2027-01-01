"""Generate loopy kernel from ImperoC tuple data.

This is the final stage of code generation in TSFC."""

from collections.abc import Iterable
from numbers import Integral
import numpy
from functools import singledispatch
from itertools import chain
from collections import defaultdict, OrderedDict

from gem import gem

import islpy as isl
import loopy as lp

import pymbolic.primitives as p
from pymbolic.mapper.substitutor import make_subst_func
from pymbolic.typing import Expression
from loopy.symbolic import ArrayAccessFinder, SubArrayRef, SubstitutionMapper, get_dependencies

from pytools import UniqueNameGenerator

from tsfc import impero as imp
from tsfc.parameters import is_complex

from contextlib import contextmanager
from tsfc.parameters import target


# Upper bound on the estimated instruction count per unrolled block.
MAX_UNROLLED_INSTRUCTIONS = 2048

# Assumed number of double-precision values per vector on the GNU C target.
VECTOR_WIDTH = 4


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


class LoopyContext:
    def __init__(self, target=None):
        name_generator = UniqueNameGenerator()
        name_generator("const")  # pre-reserve this name because we don't want it
        name_generator("eval")  # pre-reserve this name because we don't want it

        self.indices = {}  # indices for declarations and referencing values, from ImperoC
        self.active_indices = {}  # gem index -> pymbolic variable
        self.index_extent = OrderedDict()  # pymbolic variable for indices -> extent
        self.index_parents = {}  # iname -> parent inames bounding a jagged index
        self.gem_to_pymbolic = {}  # gem node -> pymbolic variable
        self.name_gen = name_generator
        self.target = target
        self.reduction_inames = {}  # reduction -> loop at which its length is known
        self.vector_inames = set()
        self.loop_priorities = set()  # used to avoid disadvantageous loop interchanges
        self.temporaries = {}  # mapping from gem expr to loopy temporary variable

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

            if isinstance(node, gem.Temporary):
                temp = lp.TemporaryVariable(
                    name,
                    shape=node.shape,
                    dtype=node.dtype,
                    address_space=lp.AddressSpace.LOCAL,
                    read_only=False,
                )
                self.temporaries[node] = temp

            pym = p.Variable(name)
            self.gem_to_pymbolic[node] = pym
        return pym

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
    impero_c : tsfc.impero.Node
        Impero AST.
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

    # Create instructions
    instructions = statement(impero_c, ctx)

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
        args + list(ctx.temporaries.values()),
        name=kernel_name,
        target=target,
        seq_dependencies=True,
        silenced_warnings=["summing_if_branches_ops"],
        lang_version=(2018, 2),
        preambles=preamble,
        loop_priority=frozenset(ctx.loop_priorities),
    )

    # Leave the loop around an unrolled reduction available for GCC
    # to vectorise when it spans at least one vector.
    tags = [(name, "unr_hint.1") for name in ctx.vector_inames - ctx.reduction_inames.keys()
            if ctx.index_extent[name] >= VECTOR_WIDTH]
    unrolled = set()
    for name, outer in ctx.reduction_inames.items():
        parents = ctx.index_parents.get(name, ())
        # Each length needs its own copy of the surrounding instructions.
        # Specialising nested loops would multiply the number of copies.
        block = outer if parents else name
        loops = [insn.within_inames for insn in instructions if block in insn.within_inames]
        if not unrolled.isdisjoint(loops):
            continue
        n = ctx.index_extent[name]
        updates = n * (n + 1) // 2 if parents else n
        size = sum(updates if name in loop else n + 1 for loop in loops)
        if size > MAX_UNROLLED_INSTRUCTIONS:
            continue
        unrolled.update(loops)
        if not parents:
            tags.append((name, "unr"))
            continue
        tags.append((outer, lp.UnrollByLengthTag(name)))
        # Unrolling the parent can eliminate the length tests when each
        # iteration selects a distinct length and contains no other work.
        if len(parents) == 1:
            parent, = parents
            if (parent not in ctx.index_parents and parent not in ctx.vector_inames
                    and ctx.index_extent[parent] == ctx.index_extent[name]
                    and all(outer in insn.within_inames for insn in instructions if parent in insn.within_inames)):
                tags.append((parent, "unr"))
    return lp.tag_inames(knl, tags), event_name


def create_domains(indices: Iterable[tuple[str, int]],
                   index_parents: dict[str, tuple[str, ...]] | None = None) -> list[isl.Set | isl.BasicSet]:
    r"""
    Construct the ISL iteration domain for each loop index.

    Parameters
    ----------
    indices : collections.abc.Iterable
        Each index name paired with its static extent.
    index_parents : dict | None
        Parent inames for each jagged index. For example, an index
        ``j`` with extent ``n`` and parent ``i`` runs over ``0 <= j < n - i``.

    Returns
    -------
    list
        The ISL sets that define the iteration domains for Loopy.
    """
    if index_parents is None:
        index_parents = {}
    domains: list[isl.Set | isl.BasicSet] = []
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
def statement_for(tree: imp.For, ctx: LoopyContext) -> list[lp.InstructionBase]:
    """Lower a loop and its body to Loopy instructions.

    Parameters
    ----------
    tree : tsfc.impero.For
        The loop to translate.
    ctx : tsfc.loopy.LoopyContext
        The code generation context.

    Returns
    -------
    list[loopy.InstructionBase]
        The instructions in the loop.
    """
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
        body = statement(tree.statement, ctx_active)

    if idx in ctx.vector_inames:
        # One extra iteration fills the last vector. Reductions must
        # still use the original number of entries.
        if (extent + 1) % VECTOR_WIDTH == 0 and ctx.scalar_type == numpy.float64:
            pad_loop(idx, body, ctx)
        return body

    # Joining contiguous rows leaves at most one partial vector
    # at the end of the entire array.
    if parents or not body or len(tree.statement.children) != 1:
        return body
    child, = tree.statement.children
    if not isinstance(child, imp.For) or child.index.parents:
        return body
    inner = body[0].within_inames - ctx.active_inames() - {idx}
    if len(inner) != 1 or not inner.issubset(ctx.vector_inames):
        return body
    column, = inner
    pair = {idx, column}
    if (ctx.index_extent[column] != child.index.extent or not pair.isdisjoint(ctx.reduction_inames)
            or not pair.isdisjoint(ctx.reduction_inames.values())
            or any(pair.intersection(deps) for deps in ctx.index_parents.values())):
        return body

    axes = (p.Variable(idx), p.Variable(column))
    reads = ArrayAccessFinder()
    for insn in body:
        if (not isinstance(insn, lp.Assignment) or not isinstance(insn.assignee, p.Subscript)
                or insn.assignee.index_tuple[-2:] != axes):
            return body
        for access in reads(insn.expression) | {insn.assignee}:
            if pair.isdisjoint(get_dependencies(access)):
                continue
            if access.index_tuple[-2:] != axes or not pair.isdisjoint(get_dependencies(access.index_tuple[:-2])):
                return body

    # Retain the inner loop name and tags. When Loopy flattens the
    # array, the two subscripts simplify to the new loop index.
    ctx.loop_priorities = {tuple(i for i in order if i != idx) for order in ctx.loop_priorities}
    n = ctx.index_extent[column]
    ctx.index_extent[column] *= ctx.index_extent.pop(idx)
    q = p.Variable(column)
    subst = SubstitutionMapper(make_subst_func({idx: q // n, column: q % n}))
    return [insn.with_transformed_expressions(subst).copy(within_inames=insn.within_inames - {idx})
            for insn in body]


def pad_loop(name: str, body: list[lp.InstructionBase], ctx: LoopyContext) -> None:
    """Extend the loop by one iteration to fill the last vector.

    All writes must be to temporaries. Duplicate the last column of
    each constant array indexed by the loop. Only read an extra entry
    of a writable temporary if an earlier instruction fills it.

    Parameters
    ----------
    name : str
        The loop variable.
    body : list[loopy.InstructionBase]
        The instructions in the loop.
    ctx : tsfc.loopy.LoopyContext
        The code generation context.
    """
    if (name in ctx.reduction_inames or name in ctx.index_parents
            or any(name in parents for parents in ctx.index_parents.values())):
        return
    extent = ctx.index_extent[name]
    arrays = {t.name: expr for expr, t in ctx.temporaries.items()}
    column = p.Variable(name)
    reads = ArrayAccessFinder()
    written = set()
    pad = set()
    for insn in body:
        if not isinstance(insn, lp.Assignment):
            return
        target, = insn.assignee_var_names()
        if target not in arrays:
            return
        if isinstance(insn.assignee, p.Subscript):
            if insn.assignee.index_tuple[-1] != column:
                return
        elif target not in written and target in insn.read_dependency_names():
            return

        inputs = reads(insn.expression)
        for access in inputs | reads(insn.assignee):
            if name not in get_dependencies(access):
                continue
            source = access.aggregate.name
            indices = access.index_tuple
            if (source not in arrays or indices[-1] != column
                    or name in get_dependencies(indices[:-1])):
                return
            expr = arrays[source]
            if expr.shape[-1] != extent:
                return
            temp = ctx.temporaries[expr]
            if temp.shape == expr.shape:
                if access in inputs and not temp.read_only and source not in written:
                    return
                pad.add(expr)
        written.add(target)

    for expr in pad:
        temp = ctx.temporaries[expr]
        shape = (*temp.shape[:-1], extent + 1)
        data = temp.initializer
        if data is not None:
            data = numpy.pad(data, [(0, 0)] * (data.ndim - 1) + [(0, 1)], mode="edge")
        ctx.temporaries[expr] = temp.copy(shape=shape, initializer=data, dim_tags=None)
    ctx.index_extent[name] += 1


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


def tag_reduction(assignment: imp.Assignment, ctx: LoopyContext) -> None:
    r"""
    Select the loops to unroll and vectorise in a reduction on a lattice.

    Parameters
    ----------
    assignment : tsfc.impero.Assignment
        The assignment inside the active loops.
    ctx : tsfc.loopy.LoopyContext
        Code generation context.
    """
    if not assignment.reduction_indices or not any(isinstance(i, gem.JaggedIndex) for i in ctx.active_indices):
        return
    *outer, inner = ctx.active_indices
    if inner not in assignment.reduction_indices:
        return
    # Select the length once, just inside the last loop that determines it.
    depth = max((k + 1 for k, i in enumerate(outer) if i in inner.parents), default=0)
    inames = [i.name for i in ctx.active_indices.values()]
    ctx.reduction_inames[inames[-1]] = inames[depth]
    # Keep the adjacent loop for vectorisation when its bound is fixed.
    if outer and outer[-1] not in assignment.reduction_indices and not set(outer[-1].parents).intersection(outer):
        ctx.vector_inames.add(inames[-2])


@statement.register
def _(assignment: imp.Assignment, ctx):
    tag_reduction(assignment, ctx)
    return [
        lp.Assignment(
            expression(assignment.assignee, ctx, top=True),
            expression(assignment.expression, ctx, top=True),
            within_inames=ctx.active_inames(),
        )
    ]


@statement.register
def _(call: imp.Call, ctx):
    assignee = call.assignee

    idx_writes = ctx.pymbolic_multiindex(assignee.shape)
    lhs = SubArrayRef(idx_writes, expression(assignee, ctx, top=True)[idx_writes])

    reads = []
    for expr in call.expressions:
        idx_reads = ctx.pymbolic_multiindex(expr.shape)
        var_reads = ctx.pymbolic_variable(expr)
        reads.append(SubArrayRef(idx_reads, p.Subscript(var_reads, idx_reads)))
    rhs = p.Call(p.Variable(call.name), tuple(reads))

    return [lp.CallInstruction((lhs,), rhs, within_inames=ctx.active_inames())]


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
def _expression_scalar(expr: gem.Constant, ctx: LoopyContext, order: str = "C") -> Expression:
    """Translate a GEM constant into a pymbolic expression.

    Parameters
    ----------
    expr : gem.gem.Constant
        The constant to translate.
    ctx : tsfc.loopy.LoopyContext
        The code generation context.
    order : str
        Storage order for a new constant array. Use ``"C"`` for row-major
        order (last axis contiguous) or ``"F"`` for column-major order
        (first axis contiguous).

    Returns
    -------
    :data:`pymbolic.typing.Expression`
        The scalar value or a variable that refers to the constant array.
        A scalar NaN is represented by the variable ``NAN``.
    """
    if expr.shape:
        if expr not in ctx.temporaries:
            ctx.temporaries[expr] = lp.TemporaryVariable(
                ctx.name_gen("const"),
                shape=expr.shape,
                dtype=expr.dtype,
                initializer=expr.array,
                order=order,
                address_space=lp.AddressSpace.LOCAL,
                read_only=True,
            )
        return p.Variable(ctx.temporaries[expr].name)

    else:
        v = expr.value
        if numpy.isnan(v):
            return p.Variable("NAN")
        r = numpy.round(v, 1)
        if r and numpy.abs(v - r) < ctx.epsilon:
            return r
        return v


@_expression.register(gem.Tensor)
def _expression_variable(expr, ctx):
    return ctx.pymbolic_variable(expr)


@_expression.register(gem.Indexed)
def _expression_indexed(expr, ctx):
    rank = ctx.fetch_multiindex(expr.multiindex)
    if isinstance(expr.aggregate, gem.Constant):
        # Choose the layout on first use. For B[i, q] with i innermost,
        # store columns contiguously unless the reduction over i is
        # marked for unrolling.
        inner = next(reversed(ctx.active_indices), None)
        column_major = (len(rank) == 2 and expr.multiindex[0] is inner
                        and isinstance(expr.multiindex[1], gem.Index)
                        and rank[0].name not in ctx.reduction_inames)
        var = _expression_scalar(expr.aggregate, ctx, "F" if column_major else "C")
        # Widen the row index before multiplying by the stride so that GCC
        # can vectorise the row without allowing for unsigned 32-bit overflow.
        if (isinstance(expr.multiindex[0], gem.VariableIndex)
                and isinstance(rank[-1], p.Variable) and rank[-1].name in ctx.vector_inames):
            rank = (lp.TypeCast(numpy.intp, rank[0]), *rank[1:])
        return p.Subscript(var, rank)
    var = expression(expr.aggregate, ctx)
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
