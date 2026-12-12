import abc
import contextlib
import functools
from abc import abstractmethod
from typing import Any

import pymbolic as pym
from immutabledict import immutabledict as idict
from mpi4py import MPI

import pyop3.axis_tree
import pyop3.buffer
import pyop3.constants
import pyop3.insn
from pyop3 import utils


class LoopVisitor(pyop3.visitors.ObjectVisitor):
    """Abstract class for visitors that compile pyop3 objects.

    Unlike other visitors, this visitor treats axis trees as a tree
    of loops and traverses things accordingly.

    """

    def __init__(self):
        self.loop_indices = {}
        super().__init__()

    @contextlib.contextmanager
    def active_loop_indices(self, extra):
        prev = self.loop_indices.copy()
        self.loop_indices |= extra
        yield
        self.loop_indices = prev

    @contextlib.contextmanager
    def enter_loop(self, *args, **kwargs):
        yield

    @functools.singledispatchmethod
    def process(self, obj: Any, /):
        utils.raise_missing_dispatch_handler(obj)

    # {{{ pyop3.insn

    @process.register
    def _(self, null: pyop3.insn.NullInstruction, /, *args, **kwargs):
        pass

    @process.register
    def _(self, insn_list: pyop3.insn.InstructionList) -> None:
        for insn in insn_list:
            self(insn)

    @process.register
    def _(self, loop: pyop3.insn.Loop) -> None:
        self._compile_loop(loop, loop.index.iterset)

    @process.register
    def parse_assignment(self, assignment: pyop3.insn.NonEmptyArrayAssignment):
        if any(isinstance(arg, pyop3.expr.MatPetscMatBufferExpression) for arg in assignment.arguments):
            self._compile_petsc_mat(assignment)
        else:
            self._compile_array_assignment(
                assignment,
                assignment.axis_trees,
            )

    def _compile_array_assignment(
            self,
            assignment,
            axis_trees,
            *,
            iname_replace_maps=None,
            # TODO document these under "Other Parameters"
            axis_tree=None,
            paths=None
    ):
        if paths is None:
            paths = []
        if iname_replace_maps is None:
            iname_replace_maps = []

        if axis_tree is None:
            # First time calling this function, fetch from axis_trees
            axis_tree, *axis_trees = axis_trees
            paths += [idict()]
            iname_replace_maps += [idict()]

        assert not axis_tree.is_empty
        if isinstance(axis_tree, pyop3.axis_tree.AbstractUnitAxisTree):
            if axis_trees:
                self._compile_array_assignment(
                    assignment,
                    axis_trees,
                    iname_replace_maps=iname_replace_maps,
                    axis_tree=None,
                    paths=paths,
                )
            else:
                self.add_leaf_assignment(
                    assignment.assignee,
                    assignment.expression,
                    assignment.assignment_type,
                    paths,
                    iname_replace_maps,
                )
            return

        axis = axis_tree.node_map[paths[-1]]
        for component in axis.components:
            new_paths = paths.copy()
            new_paths[-1] = paths[-1] | {axis.label: component.label}

            if axis_tree.linearize(new_paths[-1], partial=True).size == 0:
                continue

            with self.enter_loop(component.size, iname_replace_maps[-1]) as iname:
                new_maps = iname_replace_maps.copy()
                new_maps[-1] = iname_replace_maps[-1] | {axis.label: iname}

                if axis_tree.node_map[new_paths[-1]]:
                    self._compile_array_assignment(
                        assignment,
                        axis_trees,
                        iname_replace_maps=new_maps,
                        axis_tree=axis_tree,
                        paths=new_paths
                    )
                elif axis_trees:
                    self._compile_array_assignment(
                        assignment,
                        axis_trees,
                        iname_replace_maps=new_maps,
                        axis_tree=None,
                        paths=new_paths
                    )
                else:
                    self.add_leaf_assignment(
                        assignment.assignee,
                        assignment.expression,
                        assignment.assignment_type,
                        new_paths,
                        new_maps,
                    )

    def _compile_loop(
        self,
        loop,
        axis_tree,
        *,
        axis=None,
        path=None,
        iname_map=None,
    ) -> None:
        if axis_tree is pyop3.axis_tree.UNIT_AXIS_TREE:
            for statement in loop.statements:
                self(statement)
            return

        if utils.strictly_all(x is None for x in {axis, path, iname_map}):
            axis = axis_tree.root
            path = idict()
            iname_map = idict()

        for component in axis.components:
            path_ = path | {axis.label: component.label}

            if axis_tree.linearize(path_, partial=True).size == 0:
                continue

            with self.enter_loop(component.size, iname_map) as iname:
                iname_replace_map_ = iname_map | {axis.label: iname}

                if subaxis := axis_tree.node_map[path_]:
                    self._compile_loop(
                        loop,
                        axis_tree,
                        axis=subaxis,
                        path=path_,
                        iname_map=iname_replace_map_
                    )
                else:
                    with self.active_loop_indices({
                        (loop.index.id, axis_label): iname
                        for axis_label, iname in iname_replace_map_.items()
                    }):
                        for statement in loop.statements:
                            self(statement)


class Pyop3Compiler(LoopVisitor):
    """Abstract class that visits pyop3 objects and lowers them to another IR."""

    def __init__(
        self,
        *,
        named_terminal_buffer_intents,
        comm: MPI.Comm,
        propagate_negatives: bool,
        mask_array_accesses: bool,
    ) -> None:
        # buffer (from original inputs) -> intent
        self.named_terminal_buffer_intents = named_terminal_buffer_intents
        self.comm = comm
        self.propagate_negatives = propagate_negatives
        self.mask_array_accesses = mask_array_accesses

        self._domains = []
        self._instructions = []
        self._arguments = []
        self._subkernels = []
        self._last_insn_id = None  # determine dependence

        self._name_generator = utils.UniqueNameGenerator()

        # buffer view -> name in kernel
        self.kernel_names = {}

        # buffer -> intent
        self.buffer_intents = {}

        # assignee name -> indirection expression
        self._assignees = {}

        super().__init__()

    @property
    def domains(self) -> tuple:
        return tuple(self._domains)

    @property
    def instructions(self) -> tuple:
        return tuple(self._instructions)

    @property
    def arguments(self) -> tuple:
        return tuple(sorted(self._arguments, key=lambda arg: getattr(arg, 'name', '')))

    @property
    def subkernels(self) -> tuple:
        return tuple(self._subkernels)

    @property
    def _depends_on(self):
        return frozenset({self._last_insn_id}) - {None}

    def _add_instruction(self, insn):
        self._instructions.append(insn)
        self._last_insn_id = insn.id

    # {{{ abstract methods

    @abstractmethod
    def var(self, iname: str, *args) -> str | pym.primitives.Variable:
        """
        Implementation to represent symbolic variable for respective IR
        """

    @abstractmethod
    def add_domain(self, iname: str, *args) -> None:
        pass

    @abstractmethod
    def add_assignment(self, assignee, expression, prefix: str = "insn") -> None:
        pass

    @abstractmethod
    def add_function_call(self, assignees, expression, prefix: str = "insn") -> None:
        pass

    @abstractmethod
    def add_buffer(self, buffer_view: pyop3.buffer.IndexedBuffer, intent: pyop3.constants.Intent | None = None) -> str:
        pass

    @abstractmethod
    def set_temporary_shapes(self, shapes) -> None:
        pass

    @abstractmethod
    def lower_expr(self, expr, iname_maps,
                   intent: pyop3.constants.Intent | None = None, paths=None):
        """
        Lower a PyOP3 expression to the target's IR representation.

        Returns:
            - pymbolic for Loopy
            - xDSL for MLIR
        """

    @abstractmethod
    def lower_buffer_access(
        self,
        buffer: pyop3.buffer.IndexedBuffer,
        layouts,
        iname_maps,
        *,
        intent,
    ):
        """
        Determine indexing and lower buffer expression to respective IR
        """

    @abstractmethod
    def add_leaf_assignment(
        self,
        assignee,
        expression,
        assignment_type,
        paths,
        iname_maps,
    ):
        pass

    @abstractmethod
    def register_extent(self, obj: Any, inames):
        pass

    # }}}

    def add_subkernel(self, subkernel):
        self._subkernels.append(subkernel)

    def unique_name(self, prefix: str) -> str:
        return self._name_generator(prefix)

    def __str__(self) -> str:
        '''
            Display key properties of CodegenContext
        '''
        ctx = f"Domain: {self.domains!s}\n\n"
        ctx += f"Instructions: {self.instructions!s}\n\n"
        ctx += f"Arguments: {self.arguments!s}\n\n"
        ctx += f"Subkernels: {self.subkernels!s}\n\n"
        return ctx

    @abc.abstractmethod
    def finalize_kernel(self):
        pass
