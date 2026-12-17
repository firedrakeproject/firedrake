from __future__ import annotations

import functools
import numbers
from typing import TYPE_CHECKING

import numpy as np

import pyop3.expr
from pyop3.expr.visitors.base import OverloadedExpressionEvaluator


if TYPE_CHECKING:
    from pyop3.types import *


class ArraywiseEvaluator(OverloadedExpressionEvaluator):

    def __init__(self) -> None:
        # Pass reuse_results=False because numpy arrays are not hashable
        super().__init__(reuse_results=False)

    @functools.singledispatchmethod
    def process(self, obj: ExpressionT, /) -> ExpressionT:
        return super().process(obj)

    @process.register
    def _(self, scalar: pyop3.expr.Scalar, /) -> numbers.Number:
        return scalar.value

    @process.register
    def _(self, dat: pyop3.expr.Dat, /) -> np.ndarray:
        # Read the ghost and constrained entries too, to match the entries
        # written by Tensor._array_assign
        return dat.data_ro_with_halos


def evaluate_arraywise(expr: ExpressionT):
    return ArraywiseEvaluator()(expr)
