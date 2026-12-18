from __future__ import annotations

import abc
import contextlib
import copy
import dataclasses
import functools
import numbers
from collections.abc import Hashable
from typing import TYPE_CHECKING, Any, Self

import cupy as cp
import loopy as lp
import numpy as np
from immutabledict import immutabledict as idict
from mpi4py import MPI
from petsc4py import PETSc

import pyop3.axis_tree
import pyop3.buffer
import pyop3.cache
import pyop3.cc
import pyop3.config
import pyop3.constants
import pyop3.dtypes
import pyop3.expr
from pyop3 import utils
from pyop3.device import get_current_device
from pyop3.insn.base import (
    AbstractAssignment,
    Exscan,
    InstructionList,
    Loop,
    NullInstruction,
    StandaloneCalledFunction,
)
from pyop3.insn.visitors import collect_compiler_options

if TYPE_CHECKING:
    from pyop3.insn.exec import ParsedCompilerParameters  # TODO: define in this file


def _compile_static_hashkey(op, compiler_parameters: ParsedCompilerParameters) -> Hashable:
    # The kernel is generated for the current device
    return (op.disk_cache_key, compiler_parameters, pyop3.config, get_current_device())


# shortcut: memory only, GEM executables are not disk-cacheable yet
@pyop3.cache.memory_cache(
    hashkey=_compile_static_hashkey,
    get_comm=lambda op, *a, **kw: op.comm,
)
def _compile_static(op, compiler_parameters: ParsedCompilerParameters) -> tuple:
    """Compile the operation without regard for specific data values.

    This function is therefore suitable for disk caching.
    Function passes compilation process to compiler-specified backend

    Returns
    -------
    TU
    datamap
    compiler_options
        The libraries that are needed to compile and link the code.

    """
    insn = op.preprocess()

    compiler_options = collect_compiler_options(insn)
    # Recording a PETSc log event and attaching the debugger both call PETSc.
    if compiler_parameters.add_petsc_event or compiler_parameters.attach_debugger:
        compiler_options += pyop3.cc.CompilerOptions(libraries=(pyop3.cc.LIBPETSC,))
    function_name = "pyop3_loop"  # TODO: Provide as kwarg

    if isinstance(insn, InstructionList):
        cs_expr = insn.instructions
    else:
        cs_expr = (insn,)

    if compiler_parameters.backend == "loopy":
        from pyop3.compile.loopy import LoopyCompiler

        compiler = LoopyCompiler(
            named_terminal_buffer_intents=op.named_terminal_buffer_intents,
            comm=op.comm,
            propagate_negatives=compiler_parameters.propagate_negatives,
            mask_array_accesses=compiler_parameters.mask_array_accesses,
        )
        # NOTE: so I think LoopCollection is a better abstraction here - don't want to be
        # explicitly dealing with contexts at this point. Can always sniff them out again.
        # for context, ex in cs_expr:
        for ex in cs_expr:
            for e in pyop3.collections.as_tuple(ex):  # TODO: get rid of this loop
                # context manager?
                compiler.set_temporary_shapes(_collect_temporary_shapes(e))
                compiler(e)

    else:
        from pyop3.compile.gem import GemCompiler

        assert compiler_parameters.backend == "gem"
        compiler = GemCompiler(
            named_terminal_buffer_intents=op.named_terminal_buffer_intents,
            comm=op.comm,
            propagate_negatives=compiler_parameters.propagate_negatives,
            mask_array_accesses=compiler_parameters.mask_array_accesses,
        )
        for ex in cs_expr:
            for e in pyop3.collections.as_tuple(ex):  # TODO: get rid of this loop
                compiler.set_temporary_shapes(_collect_temporary_shapes(e))
                compiler(e)

    executable, arguments, buffer_intents = compiler.finalize_kernel(function_name, compiler_parameters, compiler_options)
    del compiler  # the compiler is done, don't touch it again

    # Replace buffers with their indices, so the result can be cached to disk
    kernel_name_to_buffer_info = {}
    buffer_intents_by_index = {}
    for kernel_arg_name, buf_view in arguments.items():
        buf_index = op.preprocessed_buffers.index(buf_view.buffer)
        kernel_name_to_buffer_info[kernel_arg_name] = (buf_index, buf_view.nest_indices)
        buffer_intents_by_index[buf_index] = buffer_intents[buf_view.buffer]

    return executable, kernel_name_to_buffer_info, buffer_intents_by_index


# NOTE: Make this overloaded function into class?
@functools.singledispatch
def _collect_temporary_shapes(expr):
    raise TypeError(f"No handler defined for {type(expr).__name__}")


@_collect_temporary_shapes.register(InstructionList)
def _(insn_list):
    return utils.merge_dicts(_collect_temporary_shapes(insn) for insn in insn_list)


@_collect_temporary_shapes.register(Loop)
def _(loop):
    shapes = {}
    for stmt in loop.statements:
        for temp, shape in _collect_temporary_shapes(stmt).items():
            if shape is None:
                continue
            if temp in shapes:
                assert shapes[temp] == shape
            else:
                shapes[temp] = shape
    return shapes


@_collect_temporary_shapes.register(AbstractAssignment)
@_collect_temporary_shapes.register(NullInstruction)
@_collect_temporary_shapes.register(Exscan)
def _(assignment: AbstractAssignment, /) -> idict:
    return idict()


@_collect_temporary_shapes.register
def _(call: StandaloneCalledFunction):
    # GEM kernels carry no Loopy arguments
    if not isinstance(call.function.code, lp.TranslationUnit):
        return idict()
    return idict(
        {
            arg.buffer: lp_arg.shape
            for lp_arg, arg in zip(
                call.function.code.default_entrypoint.args, call.arguments, strict=True
            )
            if isinstance(lp_arg, lp.ArrayArg)
        }
    )


@dataclasses.dataclass(frozen=True)
class Executable:
    """A callable function.

    Parameters
    ----------
    code:
        The computation to be performed.
    comm
        The communicator.

    Notes
    -----
    This class is intentionally distinct from `CompiledCodeExecutor` because
    the executable may be reused by multiple executors (for instance if the
    buffers are changed) and we want to reuse the work needed to generate
    the function pointer.

    """
    _comm: MPI.Comm
    extra_compiler_options: pyop3.cc.CompilerOptions = dataclasses.field(
        default=pyop3.cc.CompilerOptions(), kw_only=True
    )
    petsc_events: tuple[str, ...] = dataclasses.field(default=(), kw_only=True)

    # This dance is needed because we want to disk cache this object but also want to attach
    # collective semantics to it once loaded
    @property
    def comm(self) -> MPI.Comm:
        assert self._comm is not None
        return self._comm

    def with_comm(self, comm) -> Self:
        assert self._comm is None
        # Not dataclasses.replace: subclasses have their own __init__ with extra arguments
        new = copy.copy(self)
        object.__setattr__(new, "_comm", comm)
        return new

    def __call__(self, *args: Any) -> None:
        assert self.comm is not None
        self._callable(*args)

    @property
    @abc.abstractmethod
    def _callable(self):
        pass

    @staticmethod
    @abc.abstractmethod
    def as_callable_arg(buffer_view):
        pass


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

    # {{{ abstract methods

    @abc.abstractmethod
    def var(self, iname: str, *args):
        """
        Implementation to represent symbolic variable for respective IR
        """

    @abc.abstractmethod
    def add_domain(self, iname: str, *args) -> None:
        pass

    @abc.abstractmethod
    def add_assignment(self, assignee, expression, prefix: str = "insn") -> None:
        pass

    def add_buffer(
        self,
        buffer_view: pyop3.buffer.IndexedBuffer,
        intent: pyop3.constants.Intent | None = None,
    ) -> str:
        # TODO: This should check to make sure that we do not encounter any
        # loop-carried dependencies. For that to work we need to track the intent and
        # the indirection expression. Something like:
        #
        #   for i
        #     dat1[i] = ???
        #     dat2[i] = dat1[map1[i]]
        #
        # is illegal, but
        #
        #   for i
        #     dat1[2*i] = ???
        #     dat2[i] = dat1[2*i]
        #
        # is not.

        buffer = buffer_view.buffer
        if isinstance(buffer, pyop3.buffer.NullBuffer):
            assert not buffer_view.nest_indices
            # Note that intent is not important for temporaries
            try:
                return self.kernel_names[buffer_view]
            except KeyError:
                shape = self._temporary_shapes.get(buffer, (buffer.size,))
                assert isinstance(shape, tuple) and all(isinstance(s, numbers.Integral) for s in shape)
                name_in_kernel = self.add_temporary("t", buffer.dtype, shape=shape)
                return self.kernel_names.setdefault(buffer_view, name_in_kernel)

        else:
            if intent is None:
                raise ValueError("Global data must declare intent")

            if buffer in self.named_terminal_buffer_intents:
                self.buffer_intents[buffer] = self.named_terminal_buffer_intents[buffer]
            else:
                assert intent == pyop3.constants.READ
                self.buffer_intents[buffer] = intent

            # Inject constant buffer data into the generated code if sufficiently small
            # TODO: Enable this in an earlier pass (insert literals) (but have to make absolutely sure
            # that it is correctly included in the cache key).
            # if isinstance(handle, pyop3.buffer.ArrayBuffer):
            #     that it is correctly included in the cache key).
            #     Inject constant buffer data into the generated code if sufficiently small
            #     if (
            #         buffer.rank_equal
            #         and isinstance(buffer.size, numbers.Integral)
            #         and buffer.size < CONFIG.max_static_array_size
            #     ):
            #         return self.add_temporary(
            #             "t",
            #             buffer.dtype,
            #             initializer=buffer.data_ro,
            #             shape=buffer.data_ro.shape,
            #             read_only=True,
            #         )

            if buffer_view in self.kernel_names:
                return self.kernel_names[buffer_view]

            # Extract the underlying data as that is what we need to generate code
            handle = buffer_view.handle
            if isinstance(handle, (np.ndarray, cp.ndarray)):
                if isinstance(handle.dtype, np.dtypes.IntDType):
                    name_in_kernel = self.unique_name("idat")
                else:
                    name_in_kernel = self.unique_name("dat")

                # If the buffer is being passed straight through to a function then we
                # have to make sure that the shapes match
                shape = self._temporary_shapes.get(buffer, None)  # TODO: should be handle not buffer here?
                arg = self.arg(name_in_kernel, dtype=handle.dtype, shape=shape)
            else:
                assert isinstance(handle, PETSc.Mat)
                assert handle.type not in {"nest", "python"}
                name_in_kernel = self.unique_name("mat")
                # TODO: Abstract this for `mlir.py`
                arg = lp.ValueArg(name_in_kernel, dtype=pyop3.dtypes.OpaqueType("Mat"))

            self._arguments.append(arg)
            return self.kernel_names.setdefault(buffer_view, name_in_kernel)

    # FIXME, bad API but it is context-dependent
    def set_temporary_shapes(self, shapes):
        self._temporary_shapes = shapes

    @abc.abstractmethod
    def lower_expr(self, expr, iname_maps,
                   intent: pyop3.constants.Intent | None = None, paths=None):
        """
        Lower a PyOP3 expression to the target's IR representation.

        Returns:
            - pymbolic for Loopy
            - xDSL for MLIR
        """

    @abc.abstractmethod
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

    @abc.abstractmethod
    def add_leaf_assignment(
        self,
        assignee,
        expression,
        assignment_type,
        paths,
        iname_maps,
    ):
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
