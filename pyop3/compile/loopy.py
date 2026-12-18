from __future__ import annotations

import abc
import collections
import contextlib
import ctypes
import dataclasses
import functools
import numbers
import os
from functools import cached_property
from typing import Any

import loopy as lp
import numpy as np
import petsctools
import pymbolic as pym
from immutabledict import immutabledict as idict
from petsc4py import PETSc

import pyop3.axis_tree
import pyop3.buffer
import pyop3.cache
import pyop3.cc
import pyop3.config
import pyop3.constants
import pyop3.dtypes
import pyop3.expr
import pyop3.insn
import pyop3.compile.transform
from pyop3 import mpi, utils
from pyop3.buffer import (
    PetscMatBuffer,
)
from pyop3.compile.core import Pyop3Compiler, Executable
from pyop3.insn.exec import ParsedCompilerParameters

from pyop3.constants import INC, MAX_RW, MAX_WRITE, MIN_RW, MIN_WRITE, READ, RW, WRITE
from pyop3.dtypes import IntType
from pyop3.insn.base import (
    AssignmentType,
    assignment_type_as_intent,
)


# FIXME this needs to be synchronised with TSFC, tricky
# shared base package? or both set by Firedrake - better solution
LOOPY_TARGET = lp.CWithGNULibcTarget()
LOOPY_LANG_VERSION = (2018, 2)


@dataclasses.dataclass(frozen=True)
class LoopyExecutable(Executable):
    """A callable function.

    Parameters
    ----------
    translation_unit : loopy.TranslationUnit
        Loopy kernel of the computation to be performed.

    """

    translation_unit: lp.TranslationUnit

    def __init__(self, translation_unit, **kwargs):
        object.__setattr__(self, "translation_unit", translation_unit)
        super().__init__(**kwargs)

    @cached_property
    def _callable(self) -> collections.abc.Callable[[int, ...], None]:
        """Compile the code and return a function pointer."""
        # ideally move this logic somewhere else
        cppargs = (
            *petsctools.get_petsc_dirs(prefix="-I", subdir="include"),
            *(f"-I{incdir}" for incdir in self.extra_compiler_options.include_dirs),
        )
        ldargs = (
            *petsctools.get_petsc_dirs(prefix="-L", subdir="lib"),
            *petsctools.get_petsc_dirs(prefix="-Wl,-rpath,", subdir="lib"),
            "-lpetsc",
            "-lm",
            *(f"-L{libdir}" for libdir in self.extra_compiler_options.lib_dirs),
            *(f"-l{lib}" for lib in self.extra_compiler_options.libs),
        )

        # NOTE: no - instead of this inspect the compiler parameters!!!
        # TODO: Make some sort of function in config.py
        if "LIKWID_MODE" in os.environ:
            cppargs += ("-DLIKWID_PERFMON",)
            ldargs += ("-llikwid",)

        dll = pyop3.cc.load(self._device_code, "c", cppargs, ldargs, comm=self.comm)

        for event in self.petsc_events:
            # Create the event in python and then set in the shared library to avoid
            # allocating memory over and over again in the C kernel.
            ctypes.c_int.in_dll(dll, f"id_{event}").value = PETSc.Log.Event(event).id

        func = getattr(dll, "pyop3_loop")
        func.argtypes = self.arg_ctypes
        func.restype = None
        return func

    @cached_property
    def _device_code(self):
        return _loopy_to_c_string(self)

    @cached_property
    def arguments(self):  # arg_names
        assert False, "old code"
        return tuple(a.name for a in self.translation_unit.default_entrypoint.args)

    @cached_property
    def arg_ctypes(self):
        return tuple(
            _cast_loopy_arg_to_ctypes_type(a)
            for a in self.translation_unit.default_entrypoint.args
        )

    @staticmethod
    def as_callable_arg(buffer_view: Any, /, **kwargs) -> int:
        return LoopyExecutable._handle_as_callable_arg(buffer_view.handle)

    @functools.singledispatchmethod
    @staticmethod
    def _handle_as_callable_arg(handle: Any, /) -> int:
        utils.raise_missing_dispatch_handler(handle)

    @_handle_as_callable_arg.register
    @staticmethod
    def _(arr: np.ndarray, /) -> int:
        return arr.ctypes.data

    @_handle_as_callable_arg.register
    @staticmethod
    def _(mat: PETSc.Mat, /) -> int:
        assert mat.type != PETSc.Mat.Type.PYTHON, \
            "Python-type mats should be unpacked by now"
        return mat.handle


# TODO: This should probably get folded into '_compile_static', otherwise we
# have to get the translation unit from cache, hash it, then get the thing
# we actually want from the cache.
@pyop3.cache.memory_cache(
    hashkey=lambda ex: utils._loopy_key_builder(ex.translation_unit),
    get_comm=lambda ex: ex.comm,
)
@pyop3.cache.disk_only_cache(
    hashkey=lambda ex: utils._loopy_key_builder(ex.translation_unit),
    get_comm=lambda ex: ex.comm,
    bcast=True,
)
def _loopy_to_c_string(executable: LoopyExecutable) -> str:
    return lp.generate_code_v2(executable.translation_unit).device_code()


@functools.singledispatch
def _cast_loopy_arg_to_ctypes_type(obj: Any) -> type:
    utils.raise_missing_dispatch_handler(obj)


@_cast_loopy_arg_to_ctypes_type.register(lp.ArrayArg)
def _(arg: lp.ArrayArg) -> type:
    return ctypes.c_voidp


@_cast_loopy_arg_to_ctypes_type.register(lp.ValueArg)
def _(arg: lp.ValueArg):
    if isinstance(arg.dtype, pyop3.dtypes.OpaqueType):
        return ctypes.c_voidp
    else:
        return np.ctypeslib.as_ctypes_type(arg.dtype)


class _MinSubscriptOffsetMapper(pym.mapper.IdentityMapper):
    def __init__(self):
        self.subscript_found = False
        super().__init__()

    def map_sum(self, expr):
        assert len(expr.children) == 2
        a, b = map(self.rec, expr.children)
        return pym.primitives.If(pym.primitives.Comparison(a, "<", b), a, b)

    def map_subscript(self, expr):
        self.subscript_found = True
        # do not recurse
        return utils.just_one(expr.index_tuple)


def _min_subscript_offset(expr: pym.Expression) -> pym.Expression | None:
    """Return an expression for the minimum subscript offset in an expression.

    This is important because we sometimes need to be able to check if we are
    indexing with negative values (and hence might want to mask the access).

    If no subscripts are found then `None` is returned.

    """
    mapper = _MinSubscriptOffsetMapper()
    mapped_expr = mapper(expr)
    if mapper.subscript_found:
        return mapped_expr
    else:
        return None


class LACallable(lp.ScalarCallable, metaclass=abc.ABCMeta):
    """
    The LACallable (Linear algebra callable)
    replaces loopy.CallInstructions to linear algebra functions
    like solve or inverse by LAPACK calls.
    """
    def __init__(self, name=None, arg_id_to_dtype=None,
                 arg_id_to_descr=None, name_in_target=None):
        if name is not None:
            assert name == self.name

        name_in_target = name_in_target if name_in_target else self.name
        super().__init__(
            self.name,
            arg_id_to_dtype=arg_id_to_dtype,
            arg_id_to_descr=arg_id_to_descr,
            name_in_target=name_in_target
        )

    @abc.abstractproperty
    def name(self):
        pass

    @abc.abstractmethod
    def generate_preambles(self, target):
        pass

    def with_types(self, arg_id_to_dtype, callables_table):
        dtypes = {}
        for i in range(len(arg_id_to_dtype)):
            if arg_id_to_dtype.get(i) is None:
                # the types provided aren't mature enough to specialize the
                # callable
                return (self.copy(arg_id_to_dtype=arg_id_to_dtype),
                        callables_table)
            else:
                mat_dtype = arg_id_to_dtype[i].numpy_dtype
                dtypes[i] = lp.types.NumpyType(mat_dtype)
        dtypes[-1] = lp.types.NumpyType(dtypes[0].dtype)

        return (self.copy(name_in_target=self.name_in_target,
                arg_id_to_dtype=idict(dtypes)),
                callables_table)

    def emit_call_insn(self, insn, target, expression_to_code_mapper):
        assert self.is_ready_for_codegen()
        assert isinstance(insn, lp.CallInstruction)
        assert self.arg_id_to_dtype is not None
        assert self.arg_id_to_descr is not None

        parameters = insn.expression.parameters

        parameters = list(parameters)
        par_dtypes = [self.arg_id_to_dtype[i] for i, _ in enumerate(parameters)]

        parameters.append(insn.assignees[-1])
        par_dtypes.append(self.arg_id_to_dtype[0])

        mat_descr = self.arg_id_to_descr[0]
        arg_c_parameters = [
            expression_to_code_mapper(
                par,
                pym.mapper.stringifier.PREC_NONE,
                lp.expression.dtype_to_type_context(target, par_dtype),
                par_dtype
            ).expr
            for par, par_dtype in zip(parameters, par_dtypes)
        ]
        c_parameters = [arg_c_parameters[-1]]
        c_parameters.extend([arg for arg in arg_c_parameters[:-1]])
        c_parameters.append(np.int32(mat_descr.shape[1]))  # n
        return pym.var(self.name_in_target)(*c_parameters), False


# Read c files  for linear algebra callables in on import
if mpi.COMM_WORLD.rank == 0:
    with open(os.path.dirname(__file__)+"/inverse.c", "r") as myfile:
        inverse_preamble = myfile.read()
    with open(os.path.dirname(__file__)+"/solve.c", "r") as myfile:
        solve_preamble = myfile.read()
else:
    solve_preamble = None
    inverse_preamble = None

inverse_preamble = mpi.COMM_WORLD.bcast(inverse_preamble, root=0)
solve_preamble = mpi.COMM_WORLD.bcast(solve_preamble, root=0)


class INVCallable(LACallable):
    """
    The InverseCallable replaces loopy.CallInstructions to "inverse"
    functions by LAPACK getri.
    """
    name = "inverse"

    def generate_preambles(self, target):
        assert isinstance(target, type(target))
        yield ("inverse", inverse_preamble)


class SolveCallable(LACallable):
    """
    The SolveCallable replaces loopy.CallInstructions to "solve"
    functions by LAPACK getrs.
    """
    name = "solve"

    def generate_preambles(self, target):
        assert isinstance(target, type(target))
        yield ("solve", solve_preamble)


class LoopyCompiler(Pyop3Compiler):

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self._within_inames = frozenset()
        self._last_insn_id = None  # determine dependence

        # initializer hash -> temporary name
        self._reusable_temporaries: dict[int, str] = {}

        # Local kernels can call C standard library functions (e.g. 'creal') without including their headers.
        self._preambles: dict[str, str] = {
            "20_complex": "#include <complex.h>",
            "20_math": "#include <math.h>",
        }

    @property
    def domains(self) -> tuple:
        return tuple(self._domains)

    @property
    def instructions(self) -> tuple:
        return tuple(self._instructions)

    @property
    def arguments(self) -> tuple:
        return tuple(sorted(self._arguments, key=lambda arg: arg.name))

    @property
    def subkernels(self) -> tuple:
        return tuple(self._subkernels)

    def add_subkernel(self, subkernel):
        self._subkernels.append(subkernel)

    def var(self, iname: str, *args) -> pym.primitives.Variable:
        return pym.var(iname)

    def arg(self, name, dtype, shape) -> lp.Argument:
        return lp.GlobalArg(name, dtype=dtype, shape=shape)

    def add_domain(self, iname, *args):
        nargs = len(args)
        if nargs == 1:
            start, stop = 0, args[0]
        else:
            assert nargs == 2
            start, stop = args[0], args[1]
        domain_str = f"{{ [{iname}]: {start} <= {iname} < {stop} }}"
        self._domains.append(domain_str)

    def add_assignment(self, assignee, expression, prefix="insn"):
        insn = lp.Assignment(
            assignee,
            expression,
            id=self._name_generator(prefix),
            within_inames=frozenset(self._within_inames),
            depends_on=self._depends_on,
            depends_on_is_final=True,
        )
        self._add_instruction(insn)
        self._last_insn_id = insn.id

    def add_cinstruction(self, insn_str, read_variables=frozenset()):
        cinsn = lp.CInstruction(
            (),
            insn_str,
            read_variables=frozenset(read_variables),
            id=self.unique_name("insn"),
            within_inames=self._within_inames,
            within_inames_is_final=True,
            depends_on=self._depends_on,
        )
        self._add_instruction(cinsn)
        self._last_insn_id = cinsn.id

    def add_temporary(self, prefix="t", dtype=IntType, *, shape=(), initializer: np.ndarray = None, read_only: bool = False) -> str:
        # If multiple temporaries with the same initializer are used then they
        # can be shared.
        can_reuse = initializer is not None and read_only
        if can_reuse:
            key = initializer.data.tobytes()
            if key in self._reusable_temporaries:
                return self._reusable_temporaries[key]

        name_in_kernel = self.unique_name(prefix)
        arg = lp.TemporaryVariable(
            name_in_kernel,
            dtype=dtype,
            shape=shape,
            initializer=initializer,
            read_only=read_only,
            address_space=lp.AddressSpace.LOCAL,
        )
        self._arguments.append(arg)

        if can_reuse:
            self._reusable_temporaries[key] = name_in_kernel

        return name_in_kernel

    def add_opaque(self, opaque: pyop3.expr.OpaqueTerminal, intent) -> str:
        if opaque in self.kernel_names:
            return self.kernel_names[opaque]

        name_in_kernel = self.unique_name("opaque")
        loopy_arg = lp.ValueArg(name_in_kernel, dtype=opaque.dtype)

        self.buffer_intents[opaque] = intent
        self._arguments.append(loopy_arg)
        self.kernel_names[opaque] = name_in_kernel
        return name_in_kernel

    @contextlib.contextmanager
    def enter_loop(self, size, iname_replace_map) -> None:
        if size == 1:
            yield None
            return

        iname = self.unique_name("i")
        ext = self.register_extent(size, iname_replace_map)
        self.add_domain(iname, ext)

        orig_within_inames = self._within_inames
        self._within_inames |= {iname}
        yield iname
        self._within_inames = orig_within_inames

    def lower_buffer_access(
        self,
        buffer_view: pyop3.buffer.IndexedBuffer,
        layouts,
        iname_maps,
        *,
        intent,
    ) -> pym.Expression:
        name_in_kernel = self.add_buffer(buffer_view, intent)

        buffer = buffer_view.buffer
        if isinstance(buffer, PetscMatBuffer):
            buffer = buffer_view.denested.getPythonContext().buffer

        # At this point we know how to address each axis of the underlying buffer.
        # This is sufficient to address a flat buffer, but for a buffer with more
        # dimensions (i.e. a matrix) we have to do more work. As an example
        # consider accessing a 2D buffer with shape (5, 5) using layout functions
        # '2*i+1' and 'j+2' for the rows and columns respectively, where
        # '0<=i<2' and '0<=j<3'. The offset expression that we want from this is:
        #
        #     5*(2*i+1) + (j+2)
        #
        # Which we can only determine from knowing the underlying buffer shape.
        offset_expr = sum(
            stride * self.lower_expr(layout, [iname_map])
            for stride, layout, iname_map in zip(
                utils.strides(buffer.shape),
                layouts,
                iname_maps,
                strict=True
            )
        )

        # Add some leading zeros to make loopy happy
        indices = self.maybe_multiindex(buffer_view.buffer, offset_expr)

        subscript = pym.subscript(pym.var(name_in_kernel), indices)
        if self.propagate_negatives and intent == READ:
            idx = indices[-1]  # only the final index has meaning
            is_negative = pym.primitives.Comparison(idx, "<", 0)
            return pym.primitives.If(is_negative, -1, subscript)
        else:
            return subscript

    def maybe_multiindex(self, buffer, offset_expr):
        # hack to handle the facbuffer.t that temporaries can have shape but we want to
        # linearly index it here
        if buffer in self._temporary_shapes:
            shape = self._temporary_shapes[buffer]
            rank = len(shape)
            extra_indices = (0,) * (rank - 1)

            # also has to be a scalar, not an expression
            temp_offset_name = self.add_temporary("j")
            temp_offset_var = pym.var(temp_offset_name)
            self.add_assignment(temp_offset_var, offset_expr)
            indices = extra_indices + (temp_offset_var,)
        else:
            indices = (offset_expr,)

        return indices

    # NOTE: This could probably be refactored
    def add_leaf_assignment(
        self,
        assignee,
        expression,
        assignment_type,
        paths,
        iname_replace_maps,
    ):
        intent = assignment_type_as_intent(assignment_type)
        lexpr = self.lower_expr(
            assignee,
            iname_replace_maps,
            intent=intent,
            paths=paths,
        )
        rexpr = self.lower_expr(
            expression,
            iname_replace_maps,
            paths=paths,
        )

        match assignment_type:
            case AssignmentType.WRITE:
                pass
            case AssignmentType.INC:
                rexpr = lexpr + rexpr
            case AssignmentType.MAX:
                rexpr = pym.Variable("max")(lexpr, rexpr)
            case AssignmentType.MIN:
                rexpr = pym.Variable("min")(lexpr, rexpr)
            case _:
                raise NotImplementedError

        if self.mask_array_accesses:
            # a[off_a] = off_b < 0 ? a[off_a] : b[off_b]
            offset_expr = _min_subscript_offset(rexpr)
            # if there are no subcripts then the mask is pointless
            if offset_expr is not None:
                cond = pym.primitives.Comparison(offset_expr, "<", 0)
                rexpr = pym.primitives.If(cond, lexpr, rexpr)

        self.add_assignment(lexpr, rexpr)

    def lower_expr(self, expr, iname_maps, *, intent=READ, paths=None):
        return self._lower_expr(expr, iname_maps=iname_maps, intent=intent, paths=paths)

    @functools.singledispatchmethod
    def _lower_expr(self, expr, /, **kwargs):
        utils.raise_missing_dispatch_handler(expr)

    @_lower_expr.register
    def _(self, num: numbers.Number, /, **kwargs) -> numbers.Number:
        return num

    @_lower_expr.register
    def _(self, add: pyop3.expr.Add, /, **kwargs):
        return (
            self._lower_expr(add.a, **kwargs)
            + self._lower_expr(add.b, **kwargs)
        )

    @_lower_expr.register
    def _(self, sub: pyop3.expr.Sub, /, **kwargs):
        return (
            self._lower_expr(sub.a, **kwargs)
            - self._lower_expr(sub.b, **kwargs)
        )

    @_lower_expr.register
    def _(self, mul: pyop3.expr.Mul, /, **kwargs):
        return (
            self._lower_expr(mul.a, **kwargs)
            * self._lower_expr(mul.b, **kwargs)
        )

    @_lower_expr.register
    def _(self, mod: pyop3.expr.Modulo, /, **kwargs):
        return (
            self._lower_expr(mod.a, **kwargs)
            % self._lower_expr(mod.b, **kwargs)
        )

    @_lower_expr.register
    def _(self, or_: pyop3.expr.Or, /, **kwargs):
        return pym.primitives.LogicalOr((
            self._lower_expr(or_.a, **kwargs),
            self._lower_expr(or_.b, **kwargs),
        ))

    @_lower_expr.register
    def _(self, neg: pyop3.expr.Neg, /, **kwargs):
        return -self._lower_expr(neg.a, **kwargs)

    @_lower_expr.register
    def _(self, fdiv: pyop3.expr.FloorDiv, /, **kwargs):
        return (
            self._lower_expr(fdiv.a, **kwargs)
            // self._lower_expr(fdiv.b, **kwargs)
        )

    @_lower_expr.register
    def _(self, cond: pyop3.expr.Comparison, /, **kwargs):
        return pym.primitives.Comparison(
            self._lower_expr(cond.a, **kwargs),
            cond._symbol,
            self._lower_expr(cond.b, **kwargs),
        )

    @_lower_expr.register
    def _(self, cond: pyop3.expr.Conditional, /, **kwargs):
        return pym.primitives.If(
            self._lower_expr(cond.a, **kwargs),
            self._lower_expr(cond.b, **kwargs),
            self._lower_expr(cond.c, **kwargs),
        )

    @_lower_expr.register
    def _(self, axis_var: pyop3.expr.AxisVar, /, *, iname_maps, **kwargs):
        active_indices = utils.just_one(iname_maps)
        iname = active_indices[axis_var.axis.label]
        return pym.var(iname) if iname is not None else 0

    @_lower_expr.register
    def _(self, loop_var: pyop3.expr.LoopIndexVar, /, **kwargs):
        iname = self.loop_indices[(loop_var.loop_index.id, loop_var.axis.label)]
        return pym.var(iname) if iname is not None else 0

    @_lower_expr.register
    def _(
        self,
        expr: pyop3.expr.ScalarBufferExpression,
        /,
        *,
        iname_maps,
        intent,
        **kwargs,
    ):
        return self.lower_buffer_access(expr.buffer_view, [0], iname_maps, intent=intent)

    @_lower_expr.register
    def _(
        self,
        expr: pyop3.expr.LinearDatBufferExpression,
        /,
        *,
        iname_maps,
        intent,
        **kwargs,
    ):
        return self.lower_buffer_access(
            expr.buffer_view,
            [expr.layout],
            iname_maps,
            intent=intent,
        )

    @_lower_expr.register
    def _(
        self,
        expr: pyop3.expr.NonlinearDatBufferExpression,
        /,
        *,
        iname_maps,
        intent,
        paths,
    ):
        path = utils.just_one(paths)
        return self.lower_buffer_access(
            expr.buffer_view,
            [expr.layouts[path]],
            iname_maps,
            intent=intent,
        )

    @_lower_expr.register
    def _(
        self,
        mat_expr: pyop3.expr.MatPetscMatBufferExpression,
        /,
        *,
        iname_maps,
        intent,
        paths,
    ):
        row_path, column_path = paths
        layouts = (
            mat_expr.row_layout.linearize(row_path),
            mat_expr.column_layout.linearize(column_path),
        )
        return self.lower_buffer_access(
            mat_expr.buffer_view,
            layouts,
            iname_maps,
            intent=intent,
        )

    @_lower_expr.register(pyop3.expr.MatArrayBufferExpression)
    def _(
        self,
        expr: pyop3.expr.MatArrayBufferExpression,
        /,
        *,
        iname_maps,
        intent,
        paths,
    ):
        row_path, column_path = paths
        layouts = (expr.row_layouts[row_path], expr.column_layouts[column_path])
        return self.lower_buffer_access(
            expr.buffer_view,
            layouts,
            iname_maps,
            intent=intent,
        )

    def finalize_kernel(
        self,
        function_name: str,
        compiler_parameters: ParsedCompilerParameters,
        cc_options: pyop3.cc.CompilerOptions,
    ) -> lp.TranslationUnit:
        # Include the headers of every library that the code is linked against.
        preambles = {
            **self._preambles,
            **{f"30_{header}": f"#include <{header}>" for header in cc_options.headers},
        }

        # add a no-op instruction touching all of the kernel arguments so they are
        # not silently dropped
        noop = lp.CInstruction(
            (),
            "",
            read_variables=frozenset({a.name for a in self.arguments}),
            within_inames=frozenset(),
            within_inames_is_final=True,
            depends_on=self._depends_on,
        )
        self._instructions.append(noop)

        translation_unit = lp.make_kernel(
            self.domains,
            self.instructions,
            self.arguments,
            name=function_name,
            target=LOOPY_TARGET,
            lang_version=LOOPY_LANG_VERSION,
            preambles=tuple(preambles.items()),
        )
        translation_unit = lp.merge((translation_unit, *self.subkernels))

        entrypoint = translation_unit.default_entrypoint
        if compiler_parameters.add_likwid_markers:
            entrypoint = pyop3.compile.transform.with_likwid_markers(entrypoint)
        if compiler_parameters.add_petsc_event:
            entrypoint = pyop3.compile.transform.with_petsc_event(entrypoint)
        if compiler_parameters.attach_debugger:
            entrypoint = pyop3.compile.transform.with_attach_debugger(entrypoint)
        translation_unit = translation_unit.with_kernel(entrypoint)

        translation_unit = translation_unit.with_kernel(entrypoint)

        if compiler_parameters.add_petsc_event:
            petsc_events = (translation_unit.default_entrypoint.name,)
        else:
            petsc_events = ()

        # Match arguments to the calling order for the kernel and drop any
        # temporaries
        kernel_name_to_buffer_map = utils.invert_mapping(self.kernel_names)
        sorted_kernel_names = {}
        for key in sorted(kernel_name_to_buffer_map.keys()):
            buf_view = kernel_name_to_buffer_map[key]
            if isinstance(buf_view.buffer, pyop3.buffer.ConcreteBuffer):
                sorted_kernel_names[key] = buf_view
            else:
                assert isinstance(buf_view.buffer, pyop3.buffer.NullBuffer)

        return (
            LoopyExecutable(
                translation_unit.with_kernel(entrypoint),
                _comm=None,
                extra_compiler_options=cc_options,
                petsc_events=petsc_events,
            ),
            sorted_kernel_names,
            self.buffer_intents,
        )

    @functools.singledispatchmethod
    def register_extent(self, obj: Any, *args, **kwargs):
        raise TypeError(f"No handler defined for {type(obj).__name__}")

    @register_extent.register(numbers.Integral)
    def _(self, num: numbers.Integral, *args, **kwargs):
        return num

    @register_extent.register(pyop3.expr.Expression)
    def _(self, expr: pyop3.expr.Expression, inames):
        pym_expr = self.lower_expr(expr, [inames])
        extent_name = self.add_temporary("p")
        self.add_assignment(pym.var(extent_name), pym_expr)
        return extent_name

    @functools.singledispatchmethod
    def process(self, obj, /, *args, **kwargs):
        return super().process(obj, *args, **kwargs)

    @process.register(pyop3.insn.StandaloneCalledFunction)
    def _(self, call):
        args = [(arg, spec) for arg, spec in zip(call.arguments, call.argspec, strict=True)]
        code = call.function.code
        input_refs = []
        output_refs = []
        loopy_args = code.default_entrypoint.args
        for loopy_arg, (arg, spec) in zip(loopy_args, args, strict=True):
            name_in_kernel = self.add_buffer(arg, spec.intent)
            if isinstance(loopy_arg, lp.ArrayArg):
                # array arguments to an inner kernel require all strides to be defined
                indices = []
                for s in loopy_arg.shape:
                    iname = self.unique_name("i")
                    self.add_domain(iname, s)
                    indices.append(pym.var(iname))
                indices = tuple(indices)
                ref = lp.symbolic.SubArrayRef(
                    indices, pym.var(name_in_kernel)[indices]
                )
            else:
                assert isinstance(loopy_arg, lp.ValueArg)
                ref = pym.var(name_in_kernel)
            if isinstance(loopy_arg.dtype, lp.types.OpaqueType):
                # no packing, passthrough arg, don't treat as written
                input_refs.append(ref)
            else:
                if spec.intent in {READ, RW, INC, MIN_RW, MAX_RW}:
                    input_refs.append(ref)
                if spec.intent in {WRITE, RW, INC, MIN_RW, MIN_WRITE, MAX_RW, MAX_WRITE}:
                    output_refs.append(ref)
        assignees = tuple(output_refs)
        expression = pym.primitives.Call(
            pym.var(code.default_entrypoint.name), tuple(input_refs)
        )
        insn = lp.CallInstruction(
            assignees,
            expression,
            id=self._name_generator("call"),
            within_inames=self._within_inames,
            within_inames_is_final=True,
            depends_on=self._depends_on,
            depends_on_is_final=True,
        )
        self._add_instruction(insn)
        self._last_insn_id = insn.id
        subkernel = code.with_entrypoints(frozenset())
        self.add_subkernel(subkernel)

    @process.register(pyop3.insn.Exscan)
    def _(self, exscan):
        if exscan.scan_type != "+":
            raise NotImplementedError
        domain_var = self.register_extent(
            exscan.extent,
            {},
        )
        iname = self.unique_name("i")
        self.add_domain(iname, domain_var)

        iname_var = self.var(iname)
        iname_map = {exscan.scan_axis.label: iname}

        lexpr = self.lower_expr(exscan.assignee, [iname_map], intent=RW)
        rexpr = lexpr + self.lower_expr(exscan.expression, [iname_map])

        lexpr = pym.substitute(lexpr, {iname: iname_var+1})
        self.add_assignment(lexpr, rexpr)

    def _compile_petsc_mat(self, assignment):
        # We need to know whether the matrix is the assignee or not because we need
        # to know whether to put MatGetValues or MatSetValues
        if isinstance(assignment.assignee.buffer_view.buffer, PetscMatBuffer):
            mat = assignment.assignee
            expr = assignment.expression
            setting_mat_values = True
        else:
            mat = assignment.expression
            expr = assignment.assignee
            setting_mat_values = False

        row_axis_tree, column_axis_tree = assignment.axis_trees

        assert isinstance(expr, pyop3.expr.BufferExpression)
        # now emit the right line of code, this should properly be a lp.ScalarCallable
        # https://petsc.org/release/manualpages/Mat/MatGetValuesLocal/
        mat_name = self.add_buffer(mat.buffer_view, assignment_type_as_intent(assignment.assignment_type))
        array_name = self.add_buffer(expr.buffer_view, READ)

        rsize = row_axis_tree.size
        csize = column_axis_tree.size
        # these sizes can be expressions that need evaluating
        rsize_var = self.register_extent(
            rsize,
            {},
        )
        csize_var = self.register_extent(
            csize,
            {},
        )

        # convert the generic expressions to
        # for example:
        #
        #   map0[3*i0 + i1]
        #   map0[3*i0 + i2 + 3]
        #
        # to the shared top-level layout:
        #
        #   map0[3*i0]
        #
        # which is what Mat{Get,Set}Values() needs.
        layout_exprs = []
        for layout in [mat.row_layout, mat.column_layout]:
            subst_sublayout = layout.layouts[idict()]
            subst_layout = pyop3.expr.LinearDatBufferExpression(layout.buffer, subst_sublayout)
            layout_expr = self.lower_expr(subst_layout, ((),))
            layout_exprs.append(layout_expr)
        irow, icol = layout_exprs

        # FIXME:
        blocked = False

        # hacky
        myargs = [
            assignment, mat_name, array_name, rsize_var, csize_var, irow, icol, blocked
        ]
        if setting_mat_values:
            match assignment.assignment_type:
                case AssignmentType.WRITE:
                    call_str = _petsc_mat_store(*myargs)
                case AssignmentType.INC:
                    call_str = _petsc_mat_add(*myargs)
                case _:
                    raise AssertionError
        else:
            call_str = _petsc_mat_load(*myargs)

        self.add_cinstruction(call_str)


def _petsc_mat_load(assignment, mat_name, array_name, nrow, ncol, irow, icol, blocked):
    if blocked:
        return f"MatGetValuesBlockedLocal({mat_name}, {nrow}, &({irow}), {ncol}, &({icol}), &({array_name}[0]));"
    else:
        return f"MatGetValuesLocal({mat_name}, {nrow}, &({irow}), {ncol}, &({icol}), &({array_name}[0]));"


def _petsc_mat_store(assignment, mat_name, array_name, nrow, ncol, irow, icol, blocked):
    if blocked:
        return f"MatSetValuesBlockedLocal({mat_name}, {nrow}, &({irow}), {ncol}, &({icol}), &({array_name}[0]), INSERT_VALUES);"
    else:
        return f"MatSetValuesLocal({mat_name}, {nrow}, &({irow}), {ncol}, &({icol}), &({array_name}[0]), INSERT_VALUES);"


def _petsc_mat_add(assignment, mat_name, array_name, nrow, ncol, irow, icol, blocked):
    if blocked:
        return f"MatSetValuesBlockedLocal({mat_name}, {nrow}, &({irow}), {ncol}, &({icol}), &({array_name}[0]), ADD_VALUES);"
    else:
        return f"MatSetValuesLocal({mat_name}, {nrow}, &({irow}), {ncol}, &({icol}), &({array_name}[0]), ADD_VALUES);"
