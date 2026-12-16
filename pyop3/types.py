# Note that this file contains imports from all of pyop3. This module should
# therefore only be imported inside a 'typing.TYPE_CHECKING' block.

from collections.abc import Hashable, Mapping, Sequence
from decimal import Decimal
from fractions import Fraction
from typing import Any, Literal, TypeAlias

import immutabledict
import numpy as np
from petsc4py import PETSc

import pyop3


# TODO: When we drop Python 3.11, use the 'type' keyword here so Sphinx will
# document these properly

KwargsT: TypeAlias = Mapping[str, Any]
PetscSizeT: TypeAlias = tuple[int | None, int | None]

# number types
# For example, static type checkers don't see `int` as being a valid subtype of `numbers.Integral`
# See https://github.com/python/mypy/issues/3186 for a long discussion on this

Integer: TypeAlias = int | np.integer
Real: TypeAlias = Integer | float | np.floating | Fraction
Complex: TypeAlias = RealScalar | complex | np.complexfloating | Decimal


# {{{ tree types

LabelT: TypeAlias = Hashable
"""Something that may be used as a label."""
NodeLabelT: TypeAlias = LabelT
"""Something that may be used as a label for a node."""
NodeComponentLabelT: TypeAlias = LabelT
"""Something that may be used as a label for a node component."""
PathT: TypeAlias = Mapping[NodeLabelT, NodeComponentLabelT]
"""Type alias for things can be parsed into a tree path."""
ConcretePathT: TypeAlias = immutabledict.immutabledict[NodeLabelT, NodeComponentLabelT]
"""Type alias for a tree path."""

# }}}


# {{{ axis tree types

AxisLabelT: TypeAlias = NodeLabelT
"""Type alias for axis labels."""
AxisComponentLabelT: TypeAlias = NodeComponentLabelT
"""Type alias for axis component labels."""
AxisComponentRegionLabelT: TypeAlias = LabelT
"""Type alias for axis component region labels."""

AxisComponentLike: TypeAlias = pyop3.AxisComponent | AxisComponentLabelT
"""Type alias for things that can be parsed into axis components."""
AxisComponentRegionSizeT: TypeAlias = Integer | pyop3.expr.LinearDatBufferExpression

# }}}


# {{{ index tree types

SliceComponentsT: TypeAlias = (
    Sequence[pyop3.SliceComponent]
    | pyop3.SliceComponent
    | Mapping[NodeComponentLabelT, Any]
    | NodeComponentLabelT
)

# }}}

# {{{ expr types

ExpressionT: TypeAlias = Any
"""Type alias for something that can be understood as a pyop3 expression."""

# }}}

# {{{ array types

ArrayT: TypeAlias = np.ndarray | pyop3.arrayref.ArrayReference

# DeviceArrayT = np.ndarray | cp.array
DeviceArrayT: TypeAlias = np.ndarray

MatInsertMode: TypeAlias = Literal[PETSc.InsertMode.INSERT_VALUES, PETSc.InsertMode.ADD_VALUES]

# }}}

# {{{ codegen

CompilerParametersT: TypeAlias = pyop3.insn.CompilerParameters | Mapping[str, Hashable]
"""Type alias for something that can be passed as ``compiler_parameters``."""

# }}}
