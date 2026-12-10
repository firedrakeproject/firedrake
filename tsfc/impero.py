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

from gem.gem import as_gem
from gem.node import Node as NodeBase


class Node(NodeBase):
    """Base class of all Impero nodes"""

    __slots__ = ()


class Terminal(Node, metaclass=ABCMeta):
    """Abstract class for terminal Impero nodes"""

    __slots__ = ()

    children = ()

    @abstractmethod
    def loop_shape(self, free_indices):
        """Gives the loop shape, an ordering of indices for an Impero
        terminal.

        :arg free_indices: a callable mapping of GEM expressions to
                           ordered free indices.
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


class Initialise(Terminal):
    """Initialise an :class:`gem.IndexSum`."""

    __slots__ = ('indexsum',)
    __front__ = ('indexsum',)

    def __init__(self, indexsum):
        self.indexsum = indexsum

    def loop_shape(self, free_indices):
        return free_indices(self.indexsum)


class Accumulate(Terminal):
    """Accumulate terms into an :class:`gem.IndexSum`."""

    __slots__ = ('indexsum',)
    __front__ = ('indexsum',)

    def __init__(self, indexsum):
        self.indexsum = indexsum

    def loop_shape(self, free_indices):
        return free_indices(self.indexsum.children[0])


class Noop(Terminal):
    """No-op terminal. Does not generate code, but wraps a GEM
    expression to have a loop shape, thus affects loop fusion."""

    __slots__ = ('expression',)
    __front__ = ('expression',)

    def __init__(self, expression):
        self.expression = expression

    def loop_shape(self, free_indices):
        return free_indices(self.expression)


class Return(Terminal):
    """Save value of GEM expression into an lvalue. Used to "return"
    values from a kernel."""

    __slots__ = ('variable', 'expression')
    __front__ = ('variable', 'expression')

    def __init__(self, variable, expression):
        assert set(variable.free_indices) >= set(expression.free_indices)

        self.variable = variable
        self.expression = expression

    def loop_shape(self, free_indices):
        return free_indices(self.variable)


class ReturnAccumulate(Terminal):
    """Accumulate an :class:`gem.IndexSum` directly into a return
    variable."""

    __slots__ = ('variable', 'indexsum')
    __front__ = ('variable', 'indexsum')

    def __init__(self, variable, indexsum):
        assert set(variable.free_indices) == set(indexsum.free_indices)

        self.variable = variable
        self.indexsum = indexsum

    def loop_shape(self, free_indices):
        return free_indices(self.indexsum.children[0])


class Block(Node):
    """An ordered set of Impero expressions.  Corresponds to a curly
    braces block in C."""

    __slots__ = ('children',)

    def __init__(self, statements):
        self.children = tuple(statements)


class For(Node):
    """For loop with an index which stores its extent, and a loop body
    expression which is usually a :class:`Block`."""

    __slots__ = ('index', 'children')
    __front__ = ('index',)

    def __new__(cls, index, statement):
        # In case of an empty loop, create a Noop instead.
        # Related: https://github.com/coneoproject/COFFEE/issues/98
        assert isinstance(statement, Block)
        if not statement.children:
            # This "works" because the loop_shape of this node is not
            # asked any more.
            return Noop(None)
        else:
            return super(For, cls).__new__(cls)

    def __init__(self, index, statement):
        self.index = index
        self.children = (statement,)

    @property
    def statement(self):
        stmt, = self.children
        return stmt


class Assignment(Node):
    """Assignment instruction.

    Parameters
    ----------
    assignee
        The assignee GEM expression, must have scalar shape.
    expression
        The GEM expression that is getting assigned to ``assignee``

    """
    __slots__ = ("assignee", "expression")

    def __init__(self, assignee, expression):
        self.assignee = assignee
        self.expression = as_gem(expression)

    def __eq__(self, other):
        return type(other) == type(self) and other._key == self._key

    def __hash__(self):
        return hash(self._key)

    @property
    def _key(self):
        return (type(self), self.assignee, self.expression)

    def __repr__(self):
        return f"{type(self).__name__}({self.assignee!r}, {self.expression!r})"

    # needed?
    # def loop_shape(self, free_indices):
    #     # possibly this is fine now...
    #     import pyop3.collections
    #     indices = pyop3.collections.OrderedSet()
    #     for obj in [self.assignee, self.expression]:
    #         indices.update(free_indices(obj))
    #     return tuple(indices)
