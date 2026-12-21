"""Impero is a helper AST for generating C code (or equivalent,
e.g. COFFEE) from GEM.  An Impero expression is a proper tree, not
directed acyclic graph (DAG).  Impero is a helper AST, not a
standalone language; it is incomplete without GEM as its terminals
refer to nodes from GEM expressions.

Trivia:
 - Impero helps translating GEM into an imperative language.
 - Byzantine units in Age of Empires II sometimes say 'Impero?'
   (Command?) after clicking on them.
"""

from abc import ABCMeta, abstractmethod

from gem.gem import Index, as_gem
from gem.node import Node as NodeBase
from gem.pprint import Context as PPrintContext, to_str as gem_to_str


class Node(NodeBase):
    r"""
    Base class of all Impero nodes.
    """

    __slots__ = ()

    def __str__(self) -> str:
        ctx = PPrintContext()
        return self._pretty_string(indent=0, ctx=ctx)

    @abstractmethod
    def _pretty_string(self, *, indent: int, ctx: PPrintContext) -> str:
        raise NotImplementedError(
            f"_pretty_string not implemented for {type(self).__name__}"
        )


class Terminal(Node, metaclass=ABCMeta):
    r"""
    Abstract class for terminal Impero nodes.
    """

    __slots__ = ()

    children = ()

    @abstractmethod
    def loop_shape(self, free_indices):
        r"""
        Give the loop shape, an ordering of indices for an Impero
        terminal.

        Parameters
        ----------
        free_indices : collections.abc.Callable
            A callable mapping of GEM expressions to ordered free indices.
        """
        pass


class Evaluate(Terminal):
    """Assign the value of a GEM expression to a temporary."""

    __slots__ = ('expression',)
    __front__ = ('expression',)

    def __init__(self, expression):
        self.expression = expression

    def loop_shape(self, free_indices):
        return free_indices(self.expression)

    def _pretty_string(self, *, indent: int, ctx: PPrintContext) -> str:
        return f"{' ' * indent}evaluate({gem_to_str(self.expression, ctx)})"


class Initialise(Terminal):
    """Initialise an :class:`gem.gem.IndexSum`."""

    __slots__ = ('indexsum',)
    __front__ = ('indexsum',)

    def __init__(self, indexsum):
        self.indexsum = indexsum

    def loop_shape(self, free_indices):
        return free_indices(self.indexsum)

    def _pretty_string(self, *, indent: int, ctx: PPrintContext) -> str:
        return f"{' ' * indent}init({gem_to_str(self.indexsum, ctx)})"


class Accumulate(Terminal):
    """Accumulate terms into an :class:`gem.gem.IndexSum`."""

    __slots__ = ('indexsum',)
    __front__ = ('indexsum',)

    def __init__(self, indexsum):
        self.indexsum = indexsum

    def loop_shape(self, free_indices):
        return free_indices(self.indexsum.children[0])

    def _pretty_string(self, *, indent: int, ctx: PPrintContext) -> str:
        return f"{' ' * indent}acc({gem_to_str(self.indexsum, ctx)})"


class Noop(Terminal):
    """No-op terminal. Does not generate code, but wraps a GEM
    expression to have a loop shape, thus affects loop fusion."""

    __slots__ = ('expression',)
    __front__ = ('expression',)

    def __init__(self, expression):
        self.expression = expression

    def loop_shape(self, free_indices):
        return free_indices(self.expression)

    def _pretty_string(self, *, indent: int, ctx: PPrintContext) -> str:
        ii = ",".join((gem_to_str(i, ctx) for i in self.expression.free_indices))
        return f"{' ' * indent}noop({ii})"


class Return(Terminal):
    """Save value of GEM expression into an lvalue. Used to "return"
    values from a kernel."""

    __slots__ = ('variable', 'expression')
    __front__ = ('variable', 'expression')

    def __init__(self, variable, expression):
        # TODO: I expect this to fail for things like x[i, j] <- 0
        # assert set(variable.free_indices) == set(expression.free_indices),
        #     "LHS and RHS must 'see' the same loops"

        self.variable = variable
        self.expression = expression

    def loop_shape(self, free_indices):
        import pyop3.collections
        indices = pyop3.collections.OrderedSet()
        for obj in [self.variable, self.expression]:
            indices.update(free_indices(obj))
        return tuple(indices)

    def _pretty_string(self, *, indent: int, ctx: PPrintContext) -> str:
        lhs = gem_to_str(self.variable, ctx)
        rhs = gem_to_str(self.expression, ctx)
        return f"{' '*indent}{lhs} = {rhs}"


class ReturnAccumulate(Terminal):
    """Accumulate an :class:`gem.gem.IndexSum` directly into a return
    variable."""

    __slots__ = ('variable', 'indexsum')
    __front__ = ('variable', 'indexsum')

    def __init__(self, variable, indexsum):
        assert set(variable.free_indices) == set(indexsum.free_indices)

        self.variable = variable
        self.indexsum = indexsum

    def loop_shape(self, free_indices):
        return free_indices(self.indexsum.children[0])

    def _pretty_string(self, *, indent: int, ctx: PPrintContext) -> str:
        lhs = gem_to_str(self.variable, ctx)
        rhs = gem_to_str(self.indexsum, ctx)
        return f"{' '*indent}{lhs} += {rhs}"


class Block(Node):
    """An ordered set of Impero expressions.  Corresponds to a curly
    braces block in C."""

    __slots__ = ('children',)

    def __init__(self, statements):
        self.children = tuple(statements)

    def _pretty_string(self, *, indent: int, ctx: PPrintContext) -> str:
        return "\n".join(c._pretty_string(indent=indent, ctx=ctx) for c in self.children)


class For(Node):
    """For loop with an index which stores its extent, and a loop body
    expression which is usually a :class:`Block`."""

    __slots__ = ('index', 'children', 'is_parallel')
    __front__ = ('index',)
    __back__ = ('is_parallel',)

    def __new__(cls, index, statement, is_parallel=False):
        # In case of an empty loop, create a Noop instead.
        # Related: https://github.com/coneoproject/COFFEE/issues/98
        assert isinstance(statement, Block)
        if not statement.children:
            # This "works" because the loop_shape of this node is not
            # asked any more.
            return Noop(None)
        else:
            return super(For, cls).__new__(cls)

    def __init__(self, index, statement, is_parallel=False):
        self.index = index
        self.children = (statement,)
        self.is_parallel = is_parallel

    @property
    def statement(self) -> Node:
        stmt, = self.children
        return stmt

    def _pretty_string(self, *, indent: int, ctx: PPrintContext) -> str:
        prefix = f"{' '*indent}for ({self.index}) {{"
        body = self.statement._pretty_string(indent=indent+2, ctx=ctx)
        suffix = f"{' '*indent}}}"
        return "\n".join((prefix, body, suffix))


class ItemBatch(Node):
    """Node for the parallel execution of a loop on a GPU, one thread per item

    Additional arguments:
    batch_size: int - number of items (and threads) in each block
    """

    __slots__ = ('index', 'batch_size', 'children')
    __front__ = ('index', 'batch_size')

    def __init__(self, index: Index, batch_size: int, statement: Block) -> None:
        self.index = index
        self.batch_size = batch_size
        self.children = (statement,)

    @property
    def statement(self) -> Block:
        return self.children[0]

    def _pretty_string(self, *, indent: int, ctx: PPrintContext) -> str:
        body = self.statement._pretty_string(indent=indent+2, ctx=ctx)
        return f"{' '*indent}item_batch ({self.index}, batch_size={self.batch_size}) {{\n{body}\n{' '*indent}}}"


class Assignment(Terminal):
    __slots__ = ("assignee", "expression", "mode")

    children = ()

    def __init__(self, assignee, expression, mode):
        self.assignee = as_gem(assignee)
        self.expression = as_gem(expression)
        self.mode = mode

    def __eq__(self, other):
        return type(other) == type(self) and other._key == self._key

    def __hash__(self):
        return hash(self._key)

    @property
    def _key(self):
        return (type(self), self.assignee, self.expression, self.mode)

    def __repr__(self):
        return f"{type(self).__name__}({self.assignee!r}, {self.expression!r}, {self.mode!r})"

    def _pretty_string(self, *, indent: int, ctx: PPrintContext) -> str:
        match self.mode:
            case "write":
                infix = "="
            case "inc":
                infix = "+="
            case _:
                raise AssertionError

        return f"{' '*indent}{gem_to_str(self.assignee, ctx)} {infix} {gem_to_str(self.expression, ctx)}"

    def loop_shape(self, free_indices):
        # possibly this is fine now...
        import pyop3.collections
        indices = pyop3.collections.OrderedSet()
        for obj in [self.assignee, self.expression]:
            indices.update(free_indices(obj))
        return tuple(indices)
