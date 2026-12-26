from __future__ import annotations

import collections
import contextlib
import functools
import numbers
import types
import numpy as np
from collections.abc import Mapping
from typing import Any

import pyop3.config 
from pyop3 import utils
from pyop3.buffer import NullBuffer, ArrayBuffer, IndexedBuffer
from pyop3.device import Device, HOST_DEVICE, get_current_device, MetalGPU
from pyop3.compile.passes.mlir.atomics import ATOMIC_RMW_KIND_ADDF, ATOMIC_RMW_KIND_ADDI
from pyop3.compile.passes.impero.utils import is_temporary

from gem import gem, impero as imp
from gem.impero_utils import gem_nodes, terminals
from gem.node import pre_traversal

from xdsl.dialects import arith, func, gpu, memref, scf, tensor
from xdsl.dialects.bufferization import MaterializeInDestinationOp, ToTensorOp
from xdsl.dialects import math as xmath
from xdsl.dialects.linalg.attrs import IteratorTypeAttr
from xdsl.dialects.linalg.ops import GenericOp, IndexOp, YieldOp
from xdsl.builder import Builder, InsertPoint
from xdsl.ir import SSAValue, Block, Region, Operation
from xdsl.ir.affine import AffineExpr, AffineMap

from xdsl.dialects.builtin import (
    AffineMapAttr,
    DenseIntOrFPElementsAttr,
    DYNAMIC_INDEX,
    IntegerType,
    IndexType,
    IntegerAttr,
    FloatAttr,
    i1, i64, f32, f64,
    MemRefType,
    ModuleOp,
    NoneAttr,
    StridedLayoutAttr,
    StringAttr,
    TensorType,
    UnitAttr,
)

INDEX_TYPE = IndexType()
FLOAT_TYPES = (f32, f64)

# ffast-math flag. No MLIR pass can apply this so has to be done at codegen.
FP_FAST = arith.FastMathFlagsAttr("fast")


def device_float_type():
    if isinstance(get_current_device(), MetalGPU):
        return f32
    return f64


def get_mlir_type(dtype):
    dt = np.dtype(dtype)
    if dt.kind == "f":
        if isinstance(get_current_device(), MetalGPU):
            return f32
        else:
            return f64 if dt.itemsize == 8 else f32
    elif dt.kind in "iu":
        return IntegerType(8 * dt.itemsize)
    elif dt.kind == "b":
        return i1

    raise NotImplementedError(f"No MLIR element type for dtype {dt}")

def is_float(t) -> bool:
    return t in FLOAT_TYPES

# NOTE: Do I want this function? It feels wrong grouping these types
def is_intlike(t) -> bool:
    return t == INDEX_TYPE or isinstance(t, IntegerType)


def _perfect_nest(tree: imp.Node) -> tuple[list[gem.Index], list[imp.Node]]:
    """Return the indices of the loops that `tree` opens one inside the other, and the statements of their bodies in program order.

    Evaluations are skipped, so a loop whose only other statement is a loop is part of the nest.
    """
    loops, statements = [], [tree]
    while len(nest := [s for s in statements if not isinstance(s, imp.Evaluate)]) == 1 and isinstance(nest[0], imp.For):
        loops.append(nest[0].index)
        i = statements.index(nest[0])
        statements[i:i + 1] = nest[0].statement.children
    return loops, statements


def _static_extent(index: gem.Index) -> int | None:
    """Return the extent of `index` if it is known at compile time, either an integer or a scalar GEM constant."""
    extent = index.extent
    if isinstance(extent, gem.Constant) and not extent.shape:
        return int(extent.value)
    return extent if isinstance(extent, numbers.Integral) else None


@functools.singledispatch
def _affine(expr, loops: list[gem.Index]) -> dict | None:
    """Return the integer expression `expr` as a map from terms to coefficients, or None if it is not affine in the loops.

    A term is 1 (the constant), an index, or a GEM node that does not depend on the loops.
    """
    return None if set(expr.free_indices) & set(loops) else {expr: 1}


@_affine.register
def _(expr: numbers.Integral, loops):
    return {1: int(expr)}


@_affine.register
def _(expr: gem.Constant, loops):
    return {1: int(expr.value)}


@_affine.register
def _(expr: gem.Index, loops):
    return {expr: 1}


@_affine.register
def _(expr: gem.VariableIndex, loops):
    return _affine(expr.expression, loops)


@_affine.register
def _(expr: gem.Sum, loops):
    a, b = (_affine(c, loops) for c in expr.children)
    if a is None or b is None:
        return None
    return {t: a.get(t, 0) + b.get(t, 0) for t in a | b}


@_affine.register
def _(expr: gem.Product, loops):
    """A product is affine if one factor is a constant."""
    a, b = (_affine(c, loops) for c in expr.children)
    if a is None or b is None:
        return None
    if a.keys() <= {1}:
        a, b = b, a
    if b.keys() <= {1}:
        return {t: c * b[1] for t, c in a.items()}
    return _affine.dispatch(gem.Node)(expr, loops)


def _strides(indexed: gem.Indexed, loops: list[gem.Index]) -> dict[gem.Index, int] | None:
    """Return the nonzero stride of each loop index in the flat address of `indexed`, in the order of the loops.

    Return None if the address is not affine in the loops.
    """
    aggregate = indexed.children[0]
    if not isinstance(aggregate, (gem.Variable, gem.Literal)):
        return None
    address = collections.Counter()
    for index, stride in zip(indexed.multiindex, utils.row_major_strides(aggregate.shape)):
        if (terms := _affine(index, loops)) is None:
            return None
        address.update({t: c * stride for t, c in terms.items()})
    return {i: address[i] for i in loops if address[i]}


class SymbolTable:
    """
    Class deals with SSAValues for a respective scope.

    e.g: SSAValues inside scf.ForOp are not valid outside the iterative loop.
    """
    def __init__(self) -> None:
        self._scopes: list[dict[Any, SSAValue]] = [dict()]

    def push(self) -> None:
        self._scopes.append(dict())

    def pop(self) -> None:
        self._scopes.pop()

    def define(self, key, value: SSAValue) -> None:
        """ Key should only be defined once in a scope. An inner scope can shadow an outer scope SSA - happens for accumulators """
        assert key not in self._scopes[-1], f"{key} is already defined in this scope"
        self._scopes[-1][key] = value

    def update(self, key, value: SSAValue) -> None:
        """ SSA value of a key is updated - used for summation operations
        
        Key should already exist 
        """
        assert any(key in scope for scope in self._scopes) 
        for scope in reversed(self._scopes):
            if key in scope:
                scope[key] = value
                break

    def __getitem__(self, key) -> SSAValue:
        """ Seek SSAValue from innermost -> outermost scope """
        for scope in reversed(self._scopes):
            if key in scope:
                return scope[key]
        raise KeyError(f"{key} is not in the SSA symbol table")

    def __contains__(self, key) -> bool:
        return any(key in s for s in self._scopes)


class MLIRBuilder:
    """ Class traverses an Impero AST and builds an MLIR Module Operation

    """
    def __init__(
        self,
        root,
        arguments: Mapping[str, IndexedBuffer],
        name: str = "imp_kernel",
    ) -> None:
        """Create the kernel FuncOp, with one memref argument for each buffer in `arguments`.

        :arg root: Impero tree that `build` translates. A value that one loop computes
            and another loop reads must already be stored in a temporary, see
            `pyop3.compile.passes.impero.item_loop.assign_crossing_values`.
        :arg arguments: Map from the kernel name of each buffer to its buffer view.
            Temporaries (views of a `NullBuffer`) are not function arguments and are dropped.
        :arg name: The name of the generated MLIR kernel

        """
        self._root = root

        # Kernel name -> buffer view, for the buffers that are function arguments
        # Excluding NullBuffers that are not function arguments 
        self._arguments: dict[str, IndexedBuffer] = {
            kernel_name: buffer_view
            for kernel_name, buffer_view in arguments.items()
            if not isinstance(buffer_view.buffer, NullBuffer)
        }

        # Collect MLIR memref types for FuncOp operation
        arg_types = [
            MemRefType(get_mlir_type(buffer_view.buffer.dtype), shape=[DYNAMIC_INDEX])
            for buffer_view in self._arguments.values()
        ]

        self._func_op = func.FuncOp(name, (arg_types, ()))
        self._func_op.attributes["llvm.emit_c_interface"] = UnitAttr()
        entry_block = self._func_op.body.block

        # Builder stack - Builder object acts as bridge to generate code for a given reg/block/op
        self._builder_stack: list[Builder] = [
            Builder(InsertPoint.at_end(entry_block))
        ]

        # Kernel name -> SSAValue of the function argument
        self._argument_values: dict[str, SSAValue] = dict(zip(self._arguments, entry_block.args))

        # The block that values are hoisted to: the function body, or the body of the item loop
        # while it is generated, so that each item (each GPU thread) gets its own temporaries
        self._entry: Block = entry_block

        # (Hoisting block, variable name or gem.Literal) -> SSAValue of the buffer declared in the block
        self._buffers: dict[tuple[Block, Any], SSAValue] = {}

        # Constant attribute -> SSAValue of its arith.constant in the function body
        self._constants: dict[FloatAttr | IntegerAttr, SSAValue] = {}

        # In the body of a linalg.generic: the current value of each assignee, and the tensor of each buffer that the body gathers from
        self._outputs: dict[gem.Indexed, SSAValue] | None = None
        self._tensors: dict[SSAValue, SSAValue] = {}

        self.symbol_table = SymbolTable()

        # Globally defined arrays - like quadrature weights
        self.global_ops: list[Operation] = list()

        self._name_generator = utils.UniqueNameGenerator()

        # Argument name -> Device that the argument must be placed on
        self._argument_devices: dict[str, Device] = dict.fromkeys(self._arguments, get_current_device())


    @property
    def builder(self) -> Builder:
        return self._builder_stack[-1]

    @property
    def _in_item_loop(self) -> bool:
        """Whether code is currently generated inside the loop over the items."""
        return self._entry is not self._func_op.body.block

    @property
    def arguments(self) -> dict[str, IndexedBuffer]:
        """ Arguments as pyop3 buffers """
        return [arg.buffer for arg in self._arguments.values()]

    @property
    def argument_devices(self) -> dict[str, Device]:
        """The device that each function argument must be placed on.
        
        The default of the function argument is given by `get_current_device`
        (The device as of when code generation takes place).
        
        Returns list of devices, order should match the exec arguments 

        """
        return list(self._argument_devices.values())

    def build(self) -> tuple[ModuleOp, dict[str, IndexedBuffer], str]:
        """Construct the MLIR module, containing the kernel FuncOp, from the Impero tree.

        :returns tuple (The module, the kernel arguments, ctype function name)
        """
        self.process(self._root)
        self.insert(func.ReturnOp())

        modop = ModuleOp([*self.global_ops, self._func_op])

        if pyop3.config.debug_checks:
            modop.verify()

        return modop, self.arguments, f"_mlir_ciface_{self._func_op.sym_name.data}"

    # {{{ helpers

    def unique_name(self, prefix: str) -> str:
        return self._name_generator(prefix)

    def insert(self, op: Operation) -> SSAValue | None:
        """Insert an MLIR operation into the current block, returning its first result."""
        self.builder.insert(op)
        results = op.results
        return results[0] if results else None

    def insert_at_entry(self, op: Operation) -> SSAValue:
        """Insert an MLIR operation at the start of the hoisting block, so that it dominates every use."""
        Builder(InsertPoint.at_start(self._entry)).insert(op)
        return op.results[0]

    def _const(self, value, mlir_type) -> SSAValue:
        """Return the SSA value of a scalar constant, reusing it if it already exists.

        Constants are defined at the start of the function body, so that they dominate
        every use. `gpu-kernel-outlining` copies the constants that a GPU kernel uses into it.
        """
        if is_float(mlir_type):
            attr = FloatAttr(float(value), mlir_type)
        else:
            attr = IntegerAttr(int(value), mlir_type)
        if attr not in self._constants:
            op = Builder(InsertPoint.at_start(self._func_op.body.block)).insert(arith.ConstantOp(attr))
            self._constants[attr] = op.result
        return self._constants[attr]

    def _convert_type(self, v: SSAValue, to) -> SSAValue:
        """ Function converts an SSA to the desired type `to`, if necessary

        Allows for:
          - Truncation or extension of values
          - Index casting
          - Float / Integer conversion

        Consider dropping the extension of values.
        """

        frm = v.type
        if frm == to:
            return v

        if is_intlike(frm) and is_intlike(to):
            # A boolean is unsigned, so that true becomes 1 and not -1
            if frm == i1:
                return self._convert_type(self.insert(arith.ExtUIOp(v, i64 if to == INDEX_TYPE else to)), to)
            if INDEX_TYPE in (frm, to):
                return self.insert(arith.IndexCastOp(v, to))
            if to.width.data > frm.width.data:
                return self.insert(arith.ExtSIOp(v, to))
            return self.insert(arith.TruncIOp(v, to))

        elif is_intlike(frm) and is_float(to):
            if frm == INDEX_TYPE:
                v = self.insert(arith.IndexCastOp(v, i64))
            return self.insert((arith.UIToFPOp if frm == i1 else arith.SIToFPOp)(v, to))

        elif is_float(frm) and is_float(to):
            cls = arith.ExtFOp if to == f64 else arith.TruncFOp
            return self.insert(cls(v, to))

        elif is_float(frm) and is_intlike(to):
            v = self.insert(arith.FPToSIOp(v, i64 if to == INDEX_TYPE else to))
            return self._convert_type(v, to)

        raise NotImplementedError(f"Casting from {frm} to {to} is not implemented")

    def _to_index(self, ssa: SSAValue) -> SSAValue:
        return self._convert_type(ssa, INDEX_TYPE)

    def _to_float(self, ssa: SSAValue) -> SSAValue:
        """Convert an integer scalar to f64, because the MLIR math functions take floating-point operands."""
        # return ssa if is_float(ssa.type) else self._convert_type(ssa, f64)
        return ssa if is_float(ssa.type) else self._convert_type(ssa, device_float_type())

    def _align_scalars(self, a: SSAValue, b: SSAValue):
        """ Bring two scalars to common type

        Promotion order:
        (float > index > int)
        (wider bit > smaller bit)

        Index is ambiguous but if it needs to be stored in buffer, it will be recast to buffer type.

        """

        if a.type == b.type:
            return a, b

        if is_float(a.type) or is_float(b.type):
            floats = [t for t in (a.type, b.type) if is_float(t)]
            target = f64 if f64 in floats else floats[0]

        elif INDEX_TYPE in (a.type, b.type):
            target = INDEX_TYPE

        # NOTE: Really don't like promotion of types
        else:
            target = a.type if a.type.width.data >= b.type.width.data else b.type

        return self._convert_type(a, target), self._convert_type(b, target)

    def _binary(self, a, b, float_op, int_op) -> SSAValue:
        """Apply float_op or int_op to a and b after promoting them to a common type.

        float_op can be None for operations that are only defined for integers.
        Floating-point operations carry the `fast` fast-math flags, so that LLVM can, for example,
        fuse a multiply and the add that uses its result into one FMA instruction.
        """
        a, b = self._align_scalars(a, b)
        if is_float(a.type):
            if float_op is None:
                raise TypeError(f"{int_op.__name__} is not defined for floating point operands")
            return self.insert(float_op(a, b, flags=FP_FAST))
        return self.insert(int_op(a, b))

    # }}}

    # {{{ buffers

    def buffer_for(self, node) -> SSAValue:
        """Return the SSA value of the buffer that backs `node`, declaring it if needed.

        A `gem.Variable` becomes either a temporary allocation or a function
        argument, and a `gem.Literal` becomes a read-only global constant.
        """
        if isinstance(node, gem.Variable) and node.name in self._argument_values:
            return self._argument_values[node.name]
        key = (self._entry, node.name if isinstance(node, gem.Variable) else node)
        if key not in self._buffers:
            self._buffers[key] = self._declare_buffer(node)
        return self._buffers[key]

    @functools.singledispatchmethod
    def _declare_buffer(self, node) -> SSAValue:
        utils.raise_missing_dispatch_handler(node)

    @_declare_buffer.register(gem.Variable)
    def _(self, node: gem.Variable) -> SSAValue:
        """Declare a temporary as a stack allocation at the start of the entry block.

        Function arguments are declared when the builder is created, so only
        temporaries reach this point.

        Inside the parallel loop the entry block is the loop body, so each
        iteration (each GPU thread) gets its own copy of the temporary, in the
        private address space of the device. The allocation is not initialised,
        so each entry must be written before it is read.
        """
        if not is_temporary(node):
            raise ValueError(f"{node.name!r} is neither a temporary nor a kernel argument")

        # Temporaries inside the item loop are private to each GPU thread
        space = get_current_device().private_address_space if self._in_item_loop else None
        memory_space = NoneAttr() if space is None else IntegerAttr(space, i64)
        return self.insert_at_entry(memref.AllocaOp.get(get_mlir_type(node.dtype), shape=node.shape, memory_space=memory_space))


    @_declare_buffer.register(gem.Literal)
    def _(self, node: gem.Literal) -> SSAValue:
        """ Define Literal (tensor-valued constant) as global constant read-only (flat) buffer """
        device = get_current_device()
        node_dtype = get_mlir_type(node.dtype)

        # Set a private array only for Metal and inside the item loop
        if isinstance(device, MetalGPU) and self._in_item_loop:
            space = device.private_address_space
            memory_space = IntegerAttr(space, i64)
            alloca_op = memref.AllocaOp.get(node_dtype, shape=(node.array.size, ), memory_space=memory_space)
            alloca_val = alloca_op.results[0]  # SSA value of the allocated array
            self.insert_at_entry(alloca_op)  # insert allocas at the start of the entry block
            # now define store ops AFTER the alloca ops
            builder = Builder(InsertPoint.after(alloca_op))
            for k, v in enumerate(node.array.flat):
                val = self._const(v, node_dtype)
                idx = self._const(k, INDEX_TYPE)
                store_op = memref.StoreOp.get(val, alloca_val, [idx])
                builder.insert(store_op)
            return alloca_val

        return self._declare_global(
            self.unique_name("literal"),
            node_dtype,
            node.array.flatten(),
            constant=True,
        )

    def _declare_global(
        self, name: str, mlir_type, array: np.ndarray, *, constant: bool
    ) -> SSAValue:
        """Declare a private module-level memref.global and fetch it in the entry block.

        The fetch is placed in the entry block so that it dominates all uses.

        :arg name: symbol name of the global.
        :arg mlir_type: MLIR element type.
        :arg array: A flat array that provides the initial contents and the shape.
        :arg constant: Boolean flag on whether the global is read-only.

        :raises ValueError: If a global with the same name is already declared.

        """
        # Make sure that existing global op does not exist
        if any(op.sym_name.data == name for op in self.global_ops):
            raise ValueError(f"A global with the name {name!r} is already declared")

        # TODO: Assign memory-level in the MemRefType
        memref_type = MemRefType(mlir_type, array.shape)
        value = DenseIntOrFPElementsAttr.from_list(
            TensorType(mlir_type, array.shape), array.data
        )

        self.global_ops.append(
            memref.GlobalOp.get(
                StringAttr(name),
                memref_type,
                value,
                sym_visibility=StringAttr("private"),
                constant=UnitAttr() if constant else None,
            )
        )

        return self.insert_at_entry(memref.GetGlobalOp(name, memref_type))


    # }}}

    # {{{ indexing

    @functools.singledispatchmethod
    def get_index_ssa(self, idx) -> SSAValue:
        utils.raise_missing_dispatch_handler(idx)

    @get_index_ssa.register(numbers.Integral)
    def _(self, idx: numbers.Integral):
        return self._const(idx, INDEX_TYPE)

    @get_index_ssa.register(gem.Constant)
    def _(self, idx: gem.Constant):
        return self._const(idx.value, INDEX_TYPE)

    @get_index_ssa.register(gem.Node)
    def _(self, idx):
        return self._to_index(self.process(idx))

    def linearise_index(self, multiindex, strides) -> SSAValue:
        """ Receives a list of ints and gem.{Index, VariableIndex} and returns SSA linearised access 
        """

        assert len(multiindex) == len(strides), "Strides length must match indices"

        # linearised = sum(index * stride)
        linearised = None
        for ind, step in zip(multiindex, strides):
            term = self.get_index_ssa(ind)
            # Ignore factor of 1, constant folding 
            if step != 1:
                term = self.insert(arith.MuliOp(term, self._const(int(step), INDEX_TYPE)))
            linearised = term if linearised is None else self.insert(arith.AddiOp(linearised, term))

        return linearised if linearised is not None else self._const(0, INDEX_TYPE)

    def _address(self, node) -> tuple[SSAValue, list[SSAValue]]:
        """Return the buffer and the (flat) index """
        # TODO: Figure out why this assert is actually true
        variable = node.children[0]
        assert isinstance(variable, gem.Variable)

        index, = node.multiindex
        index_ssa = self.get_index_ssa(index)
        return self.buffer_for(variable), [index_ssa]

    def _load(self, aggregate, multiindex) -> SSAValue:
        """Load aggregate[multiindex] from the row-major buffer of `aggregate`."""
        buf = self.buffer_for(aggregate)
        index = self.linearise_index(multiindex, utils.row_major_strides(aggregate.shape))
        if buf in self._tensors:
            return self.insert(tensor.ExtractOp(self._tensors[buf], [index], buf.type.element_type))
        return self.insert(memref.LoadOp.get(buf, [index]))

    @functools.singledispatchmethod
    def index_into(self, aggregate, multiindex) -> SSAValue:
        """ Value of aggregate[multiindex] for any tensor-valued aggregate """
        utils.raise_missing_dispatch_handler(aggregate)

    @index_into.register(gem.Zero)
    def _(self, aggregate: gem.Zero, multiindex) -> SSAValue:
        return self._const(0, get_mlir_type(aggregate.dtype))

    @index_into.register(gem.Identity)
    def _(self, aggregate: gem.Identity, multiindex) -> SSAValue:
        i, j = (self.get_index_ssa(k) for k in multiindex)
        eq = self.insert(arith.CmpiOp(i, j, "eq"))
        t = get_mlir_type(aggregate.dtype)
        return self.insert(arith.SelectOp(eq, self._const(1, t), self._const(0, t)))

    @index_into.register(gem.Literal)
    @index_into.register(gem.Variable)
    def _(self, aggregate, multiindex) -> SSAValue:
        return self._load(aggregate, multiindex)

    # }}}

    def process(self, obj: Any, /, **kwargs):
        """Return the SSA value of `obj`, reusing a value that is already bound in scope.

        Only GEM nodes are looked up in the symbol table. A value that is
        defined inside a loop is visible only within that loop, so a later
        use outside the loop computes the value again.
        """
        if isinstance(obj, gem.Node) and obj in self.symbol_table:
            return self.symbol_table[obj]
        return self._process(obj, **kwargs)

    @functools.singledispatchmethod
    def _process(self, obj: Any, /, **kwargs):
        utils.raise_missing_dispatch_handler(obj)

    # {{{ impero types

    @_process.register(imp.Block)
    def process_block(self, tree):
        for child in tree.children:
            self.process(child)

    @_process.register(imp.For)
    def process_for(self, tree):
        assert tree.index.extent
        with self._enter_loop(tree) as body:
            self.process(body)

    def _enter_loop(self, tree: imp.For) -> contextlib.AbstractContextManager:
        """Return the context of the MLIR loop of `tree`: `scf.parallel`, `linalg.generic` or `scf.for`.

        The context yields the body to generate in the loop. A generic spans the loops of a
        perfect nest, so its body is that of the whole nest.

        Only the outermost parallel loop is mapped to `scf.parallel`. A parallel loop
        inside it, for example the loop over the layers of an extruded mesh, runs
        sequentially in each iteration.
        """
        if tree.is_parallel and not self._in_item_loop:
            return self.enter_parallel(tree)
        if not isinstance(get_current_device(), MetalGPU) and self._is_generic(tree):
            return self.enter_generic(tree)

        return self.enter_for(tree)

    @_process.register(imp.ItemBatch)
    def process_item_batch(self, batch):
        """Launch one block of `batch.batch_size` threads per batch of items, one thread per item.

        At least one block is launched, so that the grid is valid when there are no items.
        The threads past the last item do nothing.
        """
        extent = batch.index.extent
        self.declare_runtime_expr_on_host(extent)
        num_items = self.get_index_ssa(extent)
        one = self._const(1, INDEX_TYPE)

        batch_size = self._const(batch.batch_size, INDEX_TYPE)
        num_blocks = self.insert(arith.CeilDivUIOp(num_items, batch_size))
        num_blocks = self.insert(arith.MaxUIOp(num_blocks, one))

        # The arguments are the block ids, thread ids, grid sizes and block sizes, each (x, y, z)
        body = Block(arg_types=[INDEX_TYPE] * 12)
        self.insert(gpu.LaunchOp(Region(body), [num_blocks, one, one], [batch_size, one, one]))

        block_id, thread_id = body.args[0], body.args[3]
        with self._item_loop(body):
            first = self.insert(arith.MuliOp(block_id, batch_size))
            item = self.insert(arith.AddiOp(first, thread_id))
            with self._if(self.insert(arith.CmpiOp(item, num_items, "ult"))):
                self.symbol_table.define(batch.index, item)
                self.process(batch.statement)

            self.insert(gpu.TerminatorOp())

    def find_accumulators(self, tree) -> list[gem.IndexSum]:
        """Return the IndexSums that are accumulated within `tree` and carried as iter_args.

        MLIR is an SSA compiler, so a scalar sum that is initialised in an enclosing scope
        must be passed through the loop as an iterator argument. The arguments must be
        found before the loop is entered.
        """
        nodes = list(pre_traversal([tree]))
        accumulated = dict.fromkeys(n.indexsum for n in nodes if isinstance(n, imp.Accumulate))
        initialised = {n.indexsum for n in nodes if isinstance(n, imp.Initialise)}
        outside = [s for s in accumulated if s not in initialised]
        if missing := [s for s in outside if s not in self.symbol_table]:
            raise ValueError(f"IndexSums {missing!r} are accumulated outside the loop that initialises them")
        return outside

    def _is_generic(self, tree: imp.For) -> bool:
        """Whether the perfect loop nest of `tree` can be generated as a `linalg.generic`.

        The loops of the nest must have static extents. The innermost body must assign, and it is
        the only part of the nest that can assign. It can assign only to temporaries, at addresses
        that are affine in the loops. Every assignee must depend on the same loops: these are the
        parallel loops, and the other loops are reductions.
        The nest must carry no accumulator.
        """
        loops, statements = _perfect_nest(tree)
        assignees = [s.assignee for s in statements if isinstance(s, imp.Assignment)]
        # The loops that each assignee depends on, or None if its address is not affine in them
        parallel = {None if s is None else tuple(s) for s in (_strides(a, loops) for a in assignees)}
        return (
            len(parallel) == 1 and None not in parallel
            and None not in map(_static_extent, loops)
            and all(is_temporary(a.children[0]) for a in assignees)
            and sum(isinstance(t, imp.Assignment) for _, t in terminals(tree)) == len(assignees)
            and not self.find_accumulators(tree.children[0])
        )

    def _view(self, indexed: gem.Indexed, loops: list[gem.Index]) -> tuple[SSAValue, AffineMapAttr]:
        """Return a strided memref view of the buffer that `indexed` addresses over the loops, and its indexing map.

        The view has one dimension for each loop that the address of `indexed` depends on.
        Its offset is the address of `indexed` where every loop index is 0.
        """
        aggregate = indexed.children[0]
        buf = self.buffer_for(aggregate)

        self.symbol_table.push()
        for index in loops:
            self.symbol_table.define(index, self._const(0, INDEX_TYPE))
        offset = self.linearise_index(indexed.multiindex, utils.row_major_strides(aggregate.shape))
        self.symbol_table.pop()

        strides = _strides(indexed, loops)
        sizes, view_strides = list(map(_static_extent, strides)), list(strides.values())
        layout = StridedLayoutAttr(view_strides, offset=None)
        view_type = MemRefType(buf.type.element_type, sizes, layout, buf.type.memory_space)
        view = self.insert(memref.ReinterpretCastOp.from_dynamic(buf, [offset], sizes, view_strides, view_type))
        indexing = AffineMap(len(loops), 0, tuple(AffineExpr.dimension(loops.index(i)) for i in strides))
        return view, AffineMapAttr(indexing)

    def _to_tensor(self, buf: SSAValue, writable: bool = False) -> SSAValue:
        """Return the tensor of the memref `buf`. A writable tensor is updated in place by bufferization."""
        return self.insert(ToTensorOp(buf, restrict=True, writable=writable))

    @_process.register(imp.Evaluate)
    def process_evaluate(self, leaf):
        """Compute the value of a GEM temporary, where Impero places it.

        The value is computed here because its operands are in scope here. For example,
        an IndexSum operand is only bound in the loop that accumulates it. The value is
        bound in the symbol table for uses in the same loop.

        Outside the parallel loop the computation is skipped. These temporaries do not
        depend on the parallel loop index, and each use inside the parallel loop computes
        them again on the device.
        """
        expr = leaf.expression
        # Tensor-valued constants are read through their global buffer
        if not self._in_item_loop or expr.shape or expr in self.symbol_table:
            return
        self.symbol_table.define(expr, self.process(expr))

    @_process.register(imp.Initialise)
    def process_initialise(self, leaf):
        """Bind a scalar IndexSum to 0."""
        indexsum = leaf.indexsum
        assert not indexsum.shape

        zero = self._const(0, get_mlir_type(indexsum.dtype))
        self.symbol_table.define(indexsum, zero)

    @_process.register(imp.Accumulate)
    def process_accumulate(self, leaf):
        """Add a term to a scalar gem.IndexSum, and rebind the sum to the result

        Inside the summation loops the sum is the iter_arg of the innermost scf.for
        """
        indexsum = leaf.indexsum
        acc = self.symbol_table[indexsum]
        # The summed indices are bound by the enclosing For loops.
        term = self.process(indexsum.children[0])
        if not acc.type == term.type:
            raise TypeError(f"Accumulator and Summee should match type ({acc.type}, {term.type})")
        summed = self._binary(acc, term, arith.AddfOp, arith.AddiOp)
        self.symbol_table.update(indexsum, summed)
        return summed

    @_process.register(imp.Assignment)
    def process_assignment(self, leaf):
        """Store the value of leaf.expression into the buffer of leaf.assignee

        An `inc` loads, adds and stores. An `atomic` is an increment that other
        threads may do at the same time, see `mark_atomics` to see how atomics flag attached
        """
        assignee = leaf.assignee
        if not isinstance(assignee, gem.Indexed):
            raise NotImplementedError(
                f"Assignment to {type(assignee).__name__} is not supported, expected gem.Indexed"
            )

        if self._outputs is not None:
            current = self._outputs[assignee]
            value = self.process(leaf.expression)
            if value.type != current.type:
                raise TypeError(f"Buffer and expression types do not match: {current.type}, {value.type}")
            if leaf.mode == "inc":
                value = self._binary(current, value, arith.AddfOp, arith.AddiOp)
            self.symbol_table.define(assignee, value)
            return

        buf, idx = self._address(assignee)
        value = self.process(leaf.expression)

        if not buf.type.element_type == value.type:
            raise TypeError(f"Buffer and expression types do not match: {buf.type.element_type}, {value.type}")

        match leaf.mode:
            case "write":
                pass
            case "atomic":
                self.insert(
                    memref.AtomicRMWOp(
                        operands=[value, buf, idx],
                        result_types=[value.type],
                        properties={"kind": IntegerAttr(
                            ATOMIC_RMW_KIND_ADDF if is_float(value.type) else ATOMIC_RMW_KIND_ADDI, i64
                        )},
                    )
                )
                return
            case "inc":
                current = self.insert(memref.LoadOp.get(buf, idx))
                value = self._binary(current, value, arith.AddfOp, arith.AddiOp)
            case _:
                raise NotImplementedError(f"Assignment mode {leaf.mode!r} is not supported")

        self.insert(memref.StoreOp.get(value, buf, idx))

    # }}}

    # {{{ gem types

    @_process.register(gem.Zero)
    def _(self, leaf):
        assert not leaf.shape
        return self._const(0, get_mlir_type(leaf.dtype))

    @_process.register(gem.Literal)
    def _(self, leaf):
        """ Process gem.Literal which is a scalar or tensor constant """
        if leaf.shape:
            return self.buffer_for(leaf) 
        else:
            return self._const(leaf.value, get_mlir_type(leaf.dtype))

    @_process.register(gem.Index)
    def _(self, leaf):
        # A bound index is returned by the symbol table lookup in `process`.
        raise ValueError(f"Index {leaf!r} is used outside of a loop that binds it")

    @_process.register(gem.VariableIndex)
    def _(self, leaf):
        return self.process(leaf.expression)

    @_process.register(gem.Indexed)
    def _(self, leaf):
        return self.index_into(leaf.children[0], leaf.multiindex)
    
    @_process.register(gem.IndexSum)
    def process_indexsum(self, leaf):
        """Raise an error, because the value of an IndexSum cannot be computed from its expression.

        The value is computed by `imp.Initialise` and `imp.Accumulate`, and read from the
        symbol table in the same loop. A sum that another loop reads is stored in a
        temporary by the "assign_crossing_values" compiler pass
        """
        raise ValueError(f"IndexSum {leaf!r} is read outside the loop that computes it")

    # }}}

    # {{{ gem operations

    # Maps each binary GEM node type to its MLIR (float_op, int_op) pair.
    # A float_op of None means that the operation is only defined for integers.
    _binary_ops = {
        gem.Sum: (arith.AddfOp, arith.AddiOp),
        gem.Product: (arith.MulfOp, arith.MuliOp),
        gem.Division: (arith.DivfOp, arith.DivSIOp),
        gem.MinValue: (arith.MinimumfOp, arith.MinSIOp),
        gem.MaxValue: (arith.MaximumfOp, arith.MaxSIOp),
        gem.FloorDiv: (None, arith.FloorDivSIOp),
        gem.Remainder: (None, arith.RemSIOp),
        gem.LogicalAnd: (None, arith.AndIOp),
        gem.LogicalOr: (None, arith.OrIOp),
    }

    @_process.register(gem.Scalar)
    def process_binary(self, expr):
        """Process a GEM node with two scalar children through the _binary_ops table.

        Other scalar nodes that do not have a more specific handler raise a missing handler error.
        """
        if type(expr) not in self._binary_ops:
            utils.raise_missing_dispatch_handler(expr)

        float_op, int_op = self._binary_ops[type(expr)]
        a, b = (self.process(c) for c in expr.children)
        return self._binary(a, b, float_op, int_op)

    # Mapping between Impero/GEM equality comparisons and MLIR for ordered/signed comparison operators
    compare_ordered_floats = {"<": "olt", "<=": "ole", ">": "ogt", ">=": "oge", "==": "oeq", "!=": "one"}
    compare_signed_ints = {"<": "slt", "<=": "sle", ">": "sgt", ">=": "sge", "==": "eq", "!=": "ne"}

    @_process.register(gem.Comparison)
    def _(self, expr):
        a, b = self._align_scalars(*(self.process(c) for c in expr.children))
        if is_float(a.type):
            return self.insert(arith.CmpfOp(a, b, self.compare_ordered_floats[expr.operator]))
        return self.insert(arith.CmpiOp(a, b, self.compare_signed_ints[expr.operator]))

    @_process.register(gem.Conditional)
    def _(self, expr):
        cond, then, else_ = (self.process(c) for c in expr.children)
        then, else_ = self._align_scalars(then, else_)
        return self.insert(arith.SelectOp(cond, then, else_))

    # Maps each GEM math function name to the MLIR op that computes it on floats.
    _math_ops = {
        "abs": xmath.AbsFOp,
        "sqrt": xmath.SqrtOp,
        "exp": xmath.ExpOp,
        "ln": xmath.LogOp,
        "sin": xmath.SinOp,
        "cos": xmath.CosOp,
        "tan": xmath.TanOp,
        "sinh": xmath.SinhOp,
        "cosh": xmath.CoshOp,
        "tanh": xmath.TanhOp,
        "asin": xmath.AsinOp,
        "acos": xmath.AcosOp,
        "atan": xmath.AtanOp,
        "atan2": xmath.Atan2Op,
        "erf": xmath.ErfOp,
    }

    @_process.register(gem.MathFunction)
    def _(self, expr):
        args = [self.process(c) for c in expr.children]
        if expr.name == "abs" and not is_float(args[0].type):
            return self.insert(xmath.AbsIOp(args[0]))
        if expr.name not in self._math_ops:
            raise NotImplementedError(f"Math function {expr.name!r} is not implemented")
        args = [self._to_float(a) for a in args]
        if len(args) == 2:
            args = self._align_scalars(*args)
        return self.insert(self._math_ops[expr.name](*args))

    @_process.register(gem.Power)
    def _(self, expr):
        """Compute a power in floating point, as the C `pow` of the loopy backend does.

        The MLIR lowering has no pass for `math.ipowi`, so integer powers are also computed in floating point.
        """
        base, exponent = (self._to_float(self.process(c)) for c in expr.children)
        return self.insert(xmath.PowFOp(*self._align_scalars(base, exponent)))

    # }}}

    # {{{ misc types

    @_process.register
    def _(self, obj: types.NoneType, /, **kwargs):
        return obj

    @_process.register
    def _(self, obj: numbers.Number, /, **kwargs):
        # return self._const(obj, i64 if isinstance(obj, numbers.Integral) else f64)
        return self._const(obj, i64 if isinstance(obj, numbers.Integral) else device_float_type())

    # }}}

    def declare_runtime_expr_on_host(self, expr) -> None:
        """ Mapping all function arguments related to `expr` onto the HOST_DEVICE, for runtime-known extent

        expr is possibly: (numbers.Integral, gem.VariableIndex)
        """
        if isinstance(expr, gem.VariableIndex):
            expr = expr.expression
        if not isinstance(expr, gem.Node):
            return

        # pre_traversal guarantees walk of the index expressions of gem.Indexed nodes
        for node in pre_traversal([expr]):
            # If variable and non-temporary 
            if isinstance(node, gem.Variable) and isinstance(node.data.buffer, ArrayBuffer):
                self._argument_devices[node.name] = HOST_DEVICE

    # TODO: Can we move this to ImplicitBuilder?
    @contextlib.contextmanager
    def enter_for(self, tree: imp.For):
        """Open an `scf.for` loop over the index of `tree`, and yield its body.

        The IndexSums that the body accumulates, see `find_accumulators`, are carried
        through the loop as iter_args. Inside the loop they are bound to the block
        arguments, and after the loop they are rebound to the loop results.
        """
        index = tree.index
        accumulators = self.find_accumulators(tree.children[0])

        # Loop bounds must be read on host and used for setting GPU grid bounds
        self.declare_runtime_expr_on_host(index.extent)

        lb = self._const(0, INDEX_TYPE)
        ub = self.get_index_ssa(index.extent)
        step = self._const(1, INDEX_TYPE)

        init = [self.symbol_table[key] for key in accumulators]
        arg_types = [INDEX_TYPE, *(value.type for value in init)]

        loop_op = scf.ForOp(lb, ub, step, init, Region(Block(arg_types=arg_types)))
        self.insert(loop_op)

        body = loop_op.body.block
        with self._scope(body):
            self.symbol_table.define(index, body.args[0])

            for key, arg in zip(accumulators, body.args[1:]):
                self.symbol_table.define(key, arg)
            
            yield tree.children[0]
            self.insert(scf.YieldOp(*(self.symbol_table[key] for key in accumulators)))

        # Include the summed arguments into the scope upon exit  
        for key, result in zip(accumulators, loop_op.results):
            self.symbol_table.update(key, result)

    @contextlib.contextmanager
    def enter_parallel(self, tree: imp.For):
        """Open an `scf.parallel` loop over the index of `tree`, and yield its body. The extent is read on the host to size the GPU grid."""
        index = tree.index
        self.declare_runtime_expr_on_host(index.extent)

        lb = self._const(0, INDEX_TYPE)
        ub = self.get_index_ssa(index.extent)
        step = self._const(1, INDEX_TYPE)
        body = Block(arg_types=[INDEX_TYPE])

        self.insert(scf.ParallelOp([lb], [ub], [step], Region(body)))

        with self._item_loop(body):
            self.symbol_table.define(index, body.args[0])
            yield tree.children[0]
            self.insert(scf.ReduceOp())

    @contextlib.contextmanager
    def enter_generic(self, tree: imp.For):
        """Open a `linalg.generic` on tensors over the perfect loop nest of `tree`, see `_is_generic`, and yield the body of the nest.

        Each assignment of the body yields its value to a tensor of a strided view of its temporary.
        The reads at affine addresses of the loops are inputs, read through views, and the body
        extracts the other reads from whole buffers.
        """
        loops, statements = _perfect_nest(tree)
        assignees = [s.assignee for s in statements if isinstance(s, imp.Assignment)]
        indexed = [n for n in gem_nodes(tree) if isinstance(n, gem.Indexed) and n not in assignees]
        inputs = [
            n for n in indexed
            if _strides(n, loops) and all(i in loops or i in self.symbol_table for i in n.free_indices)
        ]
        gathered = dict.fromkeys(
            n.children[0] for n in indexed
            if n not in inputs and isinstance(n.children[0], (gem.Variable, gem.Literal))
        )

        operands = [*inputs, *assignees]
        views, maps = zip(*(self._view(n, loops) for n in operands))
        tensors = [self._to_tensor(view, writable=n in assignees) for n, view in zip(operands, views)]
        ins, outs = tensors[:len(inputs)], tensors[len(inputs):]
        self._tensors = {buf: self._to_tensor(buf) for buf in map(self.buffer_for, gathered)}

        parallel = _strides(assignees[0], loops)
        iterators = [IteratorTypeAttr.parallel() if i in parallel else IteratorTypeAttr.reduction() for i in loops]
        body = Block(arg_types=[t.type.element_type for t in tensors])
        generic = GenericOp(ins, outs, Region(body), list(maps), iterators, [t.type for t in outs])
        self.insert(generic)

        with self._scope(body):
            for dim, index in enumerate(loops):
                self.symbol_table.define(index, self.insert(IndexOp(dim)))
            for node, arg in zip(inputs, body.args):
                self.symbol_table.define(node, arg)
            self._outputs = dict(zip(assignees, body.args[len(inputs):]))
            yield imp.Block(statements)
            self.insert(YieldOp(*(self.symbol_table[a] for a in assignees)))
        self._outputs, self._tensors = None, {}

        for view, result in zip(views[len(inputs):], generic.results):
            self.insert(MaterializeInDestinationOp(operands=[result, view], properties={"restrict": UnitAttr(), "writable": UnitAttr()}, result_types=[[]]))

    @contextlib.contextmanager
    def _if(self, condition: SSAValue):
        """Open an `scf.if` without results or else branch."""
        then = Block()
        self.insert(scf.IfOp(condition, [], Region(then)))
        with self._scope(then):
            yield
            self.insert(scf.YieldOp())

    @contextlib.contextmanager
    def _scope(self, block: Block):
        """Generate code at the end of `block`, in a new symbol-table scope."""
        self.symbol_table.push()
        self._builder_stack.append(Builder(InsertPoint.at_end(block)))

        yield
        
        self._builder_stack.pop()
        self.symbol_table.pop()

    @contextlib.contextmanager
    def _item_loop(self, block: Block):
        """Generate the loop over the items at the end of `block`, hoisting values to its start."""
        assert not self._in_item_loop, "Item loops do not nest"
        self._entry = block
        with self._scope(block):
            yield
        self._entry = self._func_op.body.block
