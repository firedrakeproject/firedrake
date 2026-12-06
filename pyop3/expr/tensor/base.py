from __future__ import annotations

import abc
import typing
import weakref
from collections.abc import Callable, Hashable
from typing import ClassVar, Literal, Self

import numpy as np
from mpi4py import MPI
from petsc4py import PETSc

import pyop3.axis_tree
import pyop3.cache
import pyop3.record
from pyop3.axis_tree.tree import AbstractNonUnitAxisTree
from pyop3.cache import cached_method
from pyop3.exceptions import InvalidIndexCountException
from pyop3.expr import TerminalExpression
from pyop3.expr.base import ExpressionT

if typing.TYPE_CHECKING:
    import pyop3.insn
    import pyop3.insn.exec


class Tensor(TerminalExpression, abc.ABC):

    DEFAULT_PREFIX: ClassVar[str] = "array"

    @property
    def comm(self) -> MPI.Comm:
        return self.buffer.comm

    def __getitem__(self, indices):
        # Handle the fact that 'obj[123]' sets 'indices' to '123' (not a tuple)
        # but 'obj[123, 456]' sets it to '(123, 456)' (a tuple).
        if not isinstance(indices, tuple):
            indices = (indices,)

        if len(indices) != self.dim:
            raise InvalidIndexCountException(
                f"Wrong number of indices provided during indexing. Expected {self.dim} but got {len(indices)}.")
        return self.getitem(*indices, strict=False)

    # Since __getitem__ is implemented, this class is implicitly considered
    # to be iterable (which it's not). This avoids some confusing behaviour.
    __iter__ = None

    # {{{ abstract methods

    __abstract_record_attrs = ("name", "buffer")

    @property
    @abc.abstractmethod
    def transform(self):
        pass

    @property
    @abc.abstractmethod
    def dim(self) -> int:
        pass

    @property
    @abc.abstractmethod
    def size(self) -> int:
        pass

    @abc.abstractmethod
    def getitem(self, *indices, strict=False):
        pass

    @abc.abstractmethod
    def with_axis_trees(self, trees):
        pass

    def assemble(self) -> None:
        """Ensure that values are up-to-date."""
        self.buffer.assemble()

    @property
    @abc.abstractmethod
    def axis_trees(self) -> tuple[AbstractNonUnitAxisTree, ...]:
        pass

    # }}}

    # {{{ arithmetic

    def __iadd__(self, other: ExpressionT, /) -> Self:
        if other != 0:
            self.iassign(other, eager=True)
        return self

    def __isub__(self, other: ExpressionT, /) -> Self:
        if other != 0:
            self.iassign(-other, eager=True)
        return self

    def __imul__(self, other: ExpressionT, /) -> Self:
        if other != 1:
            self.assign(self*other, eager=True)
        return self

    def __itruediv__(self, other: ExpressionT, /) -> Self:
        if other != 1:
            self.assign(self/other, eager=True)
        return self

    # }}}

    @property
    def dtype(self) -> np.dtype:
        return self.buffer.dtype

    @property
    def data_ro(self) -> np.ndarray:
        """Return a read-only view of the data stored by the dat."""
        return self.as_array("ro")

    @property
    def data_wo(self) -> np.ndarray:
        """Return a write-only view of the data stored by the dat."""
        return self.as_array("wo")

    @property
    def data_rw(self) -> np.ndarray:
        """Return a modifiable view of the data stored by the dat."""
        return self.as_array("rw")

    # TODO: eventually deprecate this
    @property
    def data(self):
        return self.data_rw

    @PETSc.Log.EventDecorator()
    def assign(
        self,
        other: ExpressionT,
        /,
        mode: Literal["write", "inc", "max", "min"] = "write",
        *,
        eager: bool = False,
        eager_strategy: Literal["array", "compile"] | None = None,
        compiler_parameters: pyop3.insn.exec.CompilerParametersT | None = None,
        **kwargs,
    ) -> pyop3.insn.Assignment | None:
        """Assign a value to this tensor.

        Parameters
        ----------
        other : pyop3.types.ExpressionT
            The expression getting assigned to ``self``.
        mode : typing.Literal["write", "inc", "max", "min"]
            The assignment mode. Default is ``"write"``.
        eager : bool
            Should the assignment be performed eagerly? If :data:`False` then a
            symbolic :class:`pyop3.Assignment` object is returned and the
            values held by ``self`` are unchanged. Default is :data:`False`.
        eager_strategy : typing.Literal["array", "compile"] | None
            If performing the assignment eagerly, should the operations be done
            using numpy-style array operations or via the compiler? The former
            can be faster since it avoids code generation overhead, but cannot
            account for complex data access patterns. If :data:`None` and the
            mode is ``"write"``, reuse the compiled code of the same
            assignment if it already ran, otherwise use ``"array"``. Default
            is :data:`None`.
        compiler_parameters : pyop3.types.CompilerParametersT | None
            Compiler parameters to pass to the compiler. Only valid for eager
            assignments with ``eager_strategy`` ``"compile"``.
        _weakref : bool
            Should the assignee (``self``) be passed as a weakref to the
            :class:`pyop3.Assignment` instead of a strong reference? The
            default value is :data:`True`. This option avoids a reference cycle
            and hence is useful for reducing load on the generational garbage
            collector. However, for code like:

            .. code-block:: python

               assignment = dat[subset].assign(x)
               assignment()

            this will lead to invalid references since ``dat[subset]`` is only a
            temporary object and will die without a strong reference.

            The option is only accepted when the assignment can be compiled,
            which means that ``eager`` is :data:`False` or ``eager_strategy``
            is ``"compile"``.

        Returns
        -------
        pyop3.Assignment | None
            If ``eager`` is :data:`False` this method returns the symbolic assignment
            instruction. If ``eager`` is :data:`True` then nothing is returned.

        """
        return self._assign(
            other,
            mode,
            eager=eager,
            eager_strategy=eager_strategy,
            compiler_parameters=compiler_parameters,
            **kwargs,
        )

    def iassign(
        self,
        other: ExpressionT,
        /,
        *,
        eager: bool = False,
        eager_strategy: Literal["array", "compile"] | None = None,
        compiler_parameters: pyop3.insn.exec.CompilerParametersT | None = None,
        **kwargs,
    ) -> pyop3.insn.Assignment | None:
        return self._assign(other, "inc", eager=eager, eager_strategy=eager_strategy, compiler_parameters=compiler_parameters, **kwargs)

    def _assign(
        self,
        other: ExpressionT,
        /,
        mode: Literal["write", "inc", "max", "min"],
        *,
        eager: bool,
        eager_strategy: Literal["array", "compile"] | None,
        compiler_parameters: pyop3.insn.exec.CompilerParametersT | None,
        **kwargs
    ) -> pyop3.insn.Assignment | None:
        if compiler_parameters is not None and not eager:
            raise ValueError("Compiler parameters can only be passed to eager operations")

        if eager:
            if eager_strategy is None and mode == "write" and not kwargs:
                # Reuse the compiled code of a cached assignment that already ran
                # with these compiler parameters. Do not compile code here.
                # Exclude "inc": in parallel, the compiled "inc" also visits the
                # ghost entries and sync_roots then adds them to their owners,
                # which the array assignment does not do.
                try:
                    assign_insn = pyop3.cache.get_cached_method_value(
                        self, "_symbolic_assign_cached", other, mode
                    )
                    pyop3.cache.get_cached_method_value(
                        assign_insn, "_get_execution_context", compiler_parameters
                    )
                except KeyError:
                    pass
                else:
                    assign_insn(compiler_parameters=compiler_parameters)
                    return

            if eager_strategy is None:
                try:
                    self._array_assign(other, mode, **kwargs)
                except BaseException as e:
                    raise e
                    # TODO: log a warning, or do something else sensible
                    self._symbolic_assign(other, mode, **kwargs)(compiler_parameters=compiler_parameters)
            elif eager_strategy == "array":
                self._array_assign(other, mode, **kwargs)
            else:
                assert eager_strategy == "compile"
                self._symbolic_assign(other, mode, **kwargs)(compiler_parameters=compiler_parameters)
            return

        else:
            if eager_strategy is not None:
                raise ValueError(
                    "'eager_strategy' is only a valid option for eagerly evaluated assignments"
                )

            return self._symbolic_assign(other, mode, **kwargs)

    def _symbolic_assign(self, other, /, mode: Literal["write", "inc"], **kwargs) -> pyop3.insn.Assignment:
        import pyop3
        from pyop3.insn import Assignment

        if bool(pyop3.expr.visitors.collect_loop_index_vars(self)):
            # Cannot count on self to persist, assume the assignment holds the main reference
            return Assignment(self, other, mode)
        else:
            return self._symbolic_assign_cached(other, mode, **kwargs)

    @cached_method(make_cache=lambda: pyop3.cache.LRUCache(5))
    def _symbolic_assign_cached(
        self,
        other,
        /,
        mode: Literal["write", "inc"],
        _weakref: bool = True,
    ) -> pyop3.insn.Assignment:
        from pyop3.insn import Assignment

        # We want to cache the assignment instruction for performance but the
        # reference cycles this creates are so complicated that they seem to
        # be entirely invisible to the garbage collector. We therefore pass
        # a weakref here instead of self.
        # We pass a weakref.ref instead of a weakref.proxy because consumers
        # do actually need to know that they have been passed a weakref-ed
        # object and weakref.proxy objects don't advertise that information.
        # In some circumstances (e.g. during compiler passes) we generate
        # assignments where the assignment persists and needs to hold a
        # reference to the assignee, not the other way around. The '_weakref'
        # flag allows us to control this.
        assignee = weakref.ref(self) if _weakref else self

        return Assignment(assignee, other, mode)

    def _array_assign(self, other: ExpressionT, /, mode: Literal["write", "inc", "max", "min"]) -> None:
        from pyop3.expr.visitors import evaluate_arraywise

        # Write all entries, including ghost and constrained ones, so that the
        # same entries are written as by the compiled assignment
        other_eval = evaluate_arraywise(other)
        match mode:
            case "write":
                self.data_wo_with_halos[...] = other_eval
            case "inc":
                self.data_rw_with_halos[...] += other_eval
            case "max":
                data = self.data_rw_with_halos
                np.maximum(data, other_eval, out=data)
            case "min":
                data = self.data_rw_with_halos
                np.minimum(data, other_eval, out=data)
            case _:
                raise AssertionError(f"Assignment mode '{mode}' not recognised")

    @PETSc.Log.EventDecorator()
    def zero(self, **kwargs) -> pyop3.insn.Assignment | None:
        return self.assign(0, **kwargs)

    def duplicate(self, *, copy: bool = False, constant: bool | None = None) -> Tensor:
        """Return a duplicate of the tensor.

        Parameters
        ----------
        copy
            Whether to copy values to the new object.
        constant
            Is the duplicate mutable or not? If `None` then default to the const-ness
            of the original object.

        """
        name = f"{self.name}_copy"
        buffer = self.buffer.duplicate(copy=copy, constant=constant)
        return self.record_new(_name=name, _buffer=buffer)

    def copy(self, *, constant: bool | None = None) -> Tensor:
        """Return a copy of the tensor.

        Parameters
        ----------
        constant
            Is the copy mutable or not? If `None` then default to the const-ness
            of the original object.

        """
        return self.duplicate(copy=True, constant=constant)

    def concretize(self):
        """Convert to an expression, can no longer be indexed properly"""
        raise NotImplementedError

    def with_context(self, context) -> Self:
        new_axis_trees = []
        for axis_tree in self.axis_trees:
            if isinstance(axis_tree, pyop3.index_tree.LoopContextSensitive):
                cf_axis_tree = axis_tree.with_context(context)
            else:
                cf_axis_tree = axis_tree
            new_axis_trees.append(cf_axis_tree)
        return self.with_axis_trees(new_axis_trees)


# NOTE: No idea if this is where this should live, quite possibly this is wrong
class TensorTransform(pyop3.obj.Object, abc.ABC):

    __abstract_record_attrs = ("prev",)

    # @property
    # @abc.abstractmethod
    # def nest_indices(self) -> tuple[tuple[int, int], ...]:
    #     pass


class CallableTensorTransform(TensorTransform):
    pass


@pyop3.record.frozenrecord()
class OutOfPlaceCallableTensorTransform(CallableTensorTransform):

    transform_in: Callable[[Tensor, Tensor], None]
    transform_out: Callable[[Tensor, Tensor], None]
    prev: TensorTransform | None = None

    def get_instruction_executor_cache_key(self, visitor) -> Hashable:
        return (
            type(self),
            self.transform_in,
            self.transform_out,
            visitor(self.prev),
        )


class IdentityTensorTransform(TensorTransform):
    pass


@pyop3.record.frozenrecord()
class ReshapeTensorTransform(IdentityTensorTransform):

    axis_trees: tuple[pyop3.axis_tree.AxisTree, ...]
    prev: TensorTransform | None = None

    def get_instruction_executor_cache_key(self, visitor) -> Hashable:
        # The buffers inside these axis trees (layouts and region sizes) are
        # not replaced when a compiled loop is reused, so key them by identity.
        with visitor.identity_hash_buffers():
            axis_trees_key = tuple(map(visitor, self.axis_trees))
        return (
            type(self),
            axis_trees_key,
            visitor(self.prev),
        )

    def __record_post_init(self):
        assert not any(
            isinstance(t, pyop3.axis_tree.AxisForest)
            for t in self.axis_trees
        )
