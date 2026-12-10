from __future__ import annotations

import dataclasses
import functools
import itertools
import numpy as np
from numpy.typing import ArrayLike
import ctypes
from contextlib import contextmanager
import os
import sys
from pyop3.cache import cached_on
import ufl
import finat.ufl
import FIAT
import weakref
from collections import OrderedDict, defaultdict
from collections.abc import Sequence, Generator, Callable
from ufl.classes import ReferenceGrad
from ufl.cell import CellSequence
from ufl.domain import extract_unique_domain, extract_domains
import enum
import numbers
from functools import cached_property
import abc
from immutabledict import immutabledict as idict
import firedrake_rtree
from textwrap import dedent
from pathlib import Path
import typing
import warnings
from typing import Any, Iterable
from typing import Literal

from pyop3.mpi import (
    MPI, COMM_WORLD, temp_internal_comm, collective
)
from pyop3.cache import with_self_heavy_cache, cached_method, cached_property_until, cached_method_until
import pyop3 as op3
from pyop3.utils import readonly
from finat.element_factory import as_fiat_cell
import petsctools
from petsctools import OptionsManager, get_external_packages

import firedrake.cython.dmcommon as dmcommon
from firedrake.cython.dmcommon import DistributedMeshOverlapType
import firedrake.extrusion_utils as eutils
import firedrake.cython.rtree as rtree
import firedrake.utils as utils
from firedrake.utils import IntType, IntType_c, RealType, RealType_c, as_ctypes
from firedrake.logging import logger
from firedrake.parameters import parameters
from firedrake.petsc import PETSc, DEFAULT_PARTITIONER
from firedrake.adjoint_utils import MeshGeometryMixin
from firedrake.exceptions import VertexOnlyMeshMissingPointsError, NonUniqueMeshSequenceError, FunctionMigrationError
import gem

try:
    import netgen
except ImportError:
    netgen = None
    ngsPETSc = None
# Only for docstring
import mpi4py  # noqa: F401


if typing.TYPE_CHECKING:
    from firedrake import CoordinatelessFunction, Function, Cofunction





















