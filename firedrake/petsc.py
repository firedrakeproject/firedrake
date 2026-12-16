from __future__ import annotations

import contextlib
import gc
from copy import deepcopy
from types import MappingProxyType
from typing import Any
from warnings import warn
import typing

import petsctools
from mpi4py import MPI
from petsc4py import PETSc
from pyop3 import mpi


if typing.TYPE_CHECKING:
    from firedrake.functionspaceimpl import WithGeometry


__all__ = ("PETSc",)


class FiredrakePETScError(Exception):
    pass


def _extract_comm(obj: Any) -> MPI.Comm | None:
    """Extract and return the comm of a given object.

    Parameters
    ----------
    obj : typing.Any
        Any Firedrake object or any comm.

    Returns
    -------
    mpi4py.MPI.Comm | petsc4py.PETSc.Comm | None
        A communicator if found, else ``None``.
    """
    if isinstance(obj, PETSc.Comm | mpi.MPI.Comm):
        return obj
    elif hasattr(obj, "comm"):
        return obj.comm
    else:
        return None


@mpi.collective
def garbage_cleanup(obj: Any) -> None:
    """Clean up garbage PETSc objects on a Firedrake object or any comm.

    Parameters
    ----------
    obj : typing.Any
        Any Firedrake object with a comm, or any comm.
    """
    # We are manually calling the Python cyclic garbage collection routine to
    # get as many unreachable reference cycles swept up before we call the PETSc
    # cleanup routine. This routine is designed to free up as much memory as
    # possible for memory constrained systems
    gc.collect()
    comm = _extract_comm(obj)
    if comm:
        PETSc.garbage_cleanup(comm)  # type: ignore [bad-argument-type]
    else:
        raise FiredrakePETScError("No comm found, cannot clean up garbage")


@mpi.collective
def garbage_view(obj: Any) -> None:
    """View garbage PETSc objects stored on a Firedrake object or any comm.

    Parameters
    ----------
    obj : typing.Any
        Any Firedrake object with a comm, or any comm.
    """
    # We are manually calling the Python cyclic garbage collection routine so
    # that as many unreachable PETSc objects are visible in the garbage view.
    gc.collect()
    comm = _extract_comm(obj)
    if comm:
        PETSc.garbage_view(comm)  # type: ignore [bad-argument-type]
    else:
        raise FiredrakePETScError("No comm found, cannot view garbage")


external_packages = petsctools.get_external_packages()

# Setup default partitioner
# Manually define the priority until
# https://petsc.org/main/src/dm/partitioner/interface/partitioner.c.html#PetscPartitionerGetDefaultType
# is added to petsc4py
partitioner_priority = ["parmetis", "ptscotch", "chaco"]
for partitioner in partitioner_priority:
    if partitioner in external_packages:
        DEFAULT_PARTITIONER = partitioner
        break
else:
    warn(
        "No external package for " + ", ".join(partitioner_priority)
        + " found, defaulting to PETSc simple partitioner. This may not be optimal."
    )
    DEFAULT_PARTITIONER = "simple"

# Setup default direct solver
direct_solver_priority = ["mumps", "superlu_dist", "pastix"]
for solver in direct_solver_priority:
    if solver in external_packages:
        DEFAULT_DIRECT_SOLVER = solver
        _DEFAULT_DIRECT_SOLVER_PARAMETERS = {"mat_solver_type": solver}
        break
else:
    warn(
        "No external package for " + ", ".join(direct_solver_priority)
        + " found, defaulting to PETSc LU. This will only work in serial."
    )
    DEFAULT_DIRECT_SOLVER = "petsc"
    _DEFAULT_DIRECT_SOLVER_PARAMETERS = {"mat_solver_type": "petsc"}

# MUMPS needs an additional parameter set
# From the MUMPS documentation:
# > ICNTL(14) controls the percentage increase in the estimated working space...
# > ... Remarks: When significant extra fill-in is caused by numerical pivoting, increasing ICNTL(14) may help.
if DEFAULT_DIRECT_SOLVER == "mumps":
    _DEFAULT_DIRECT_SOLVER_PARAMETERS["mat_mumps_icntl_14"] = 200

# Setup default AMG preconditioner
amg_priority = ["hypre", "ml"]
for amg in amg_priority:
    if amg in external_packages:
        DEFAULT_AMG_PC = amg
        break
else:
    DEFAULT_AMG_PC = "gamg"


# Parameters must be flattened for `set_defaults` in `solving_utils.py` to
# mutate options dictionaries "correctly".
# TODO: refactor `set_defaults` in `solving_utils.py`
_DEFAULT_KSP_PARAMETERS = petsctools.flatten_parameters({
    "mat_type": "aij",
    "ksp_type": "preonly",
    "ksp_rtol": 1e-7,
    "pc_type": "lu",
    "pc_factor": _DEFAULT_DIRECT_SOLVER_PARAMETERS
})

_DEFAULT_SNES_PARAMETERS = {
    "snes_type": "newtonls",
    "snes_linesearch_type": "basic",
    # Really we want **DEFAULT_KSP_PARAMETERS in here, but it isn't the way the NonlinearVariationalSolver class works
}
# We also want looser KSP tolerances for non-linear solves
# DEFAULT_SNES_PARAMETERS["ksp_rtol"] = 1e-5
# this is specified in the NonlinearVariationalSolver class

# Make all of the `DEFAULT_` dictionaries immutable so someone doesn't accidentally overwrite them
DEFAULT_DIRECT_SOLVER_PARAMETERS = MappingProxyType(deepcopy(_DEFAULT_DIRECT_SOLVER_PARAMETERS))
DEFAULT_KSP_PARAMETERS = MappingProxyType(deepcopy(_DEFAULT_KSP_PARAMETERS))
DEFAULT_SNES_PARAMETERS = MappingProxyType(deepcopy(_DEFAULT_SNES_PARAMETERS))


@contextlib.contextmanager
def local_submat(mat: PETSc.Mat, row_space: WithGeometry, column_space: WithGeometry):
    """Yield a temporary reference to a submatrix pulled from a larger one.

    This is useful if you want to modify a block of a multi-space matrix in
    a unified way regardless of whether it is a MATNEST or some monolithic
    matrix type.

    Parameters
    ----------
    mat : petsc4py.PETSc.Mat
        The larger matrix.
    row_space : firedrake.functionspaceimpl.WithGeometry
        The function space for the rows of the submatrix.
    column_space : firedrake.functionspaceimpl.WithGeometry
        The function space for the columns of the submatrix.

    Yields
    ------
    petsc4py.PETSc.Mat
        A temporary reference to the submatrix.
    """
    if row_space.index is None and column_space.index is None:
        yield mat
        return

    if mat.type == PETSc.Mat.Type.NEST:
        yield mat.getNestSubMatrix(row_space.index or 0, column_space.index or 0)
    else:
        row_is = row_space.parent.local_ises[row_space.index]
        column_is = column_space.parent.local_ises[column_space.index]
        submat = mat.getLocalSubMatrix(row_is, column_is)
        yield submat
        mat.restoreLocalSubMatrix(row_is, column_is, submat)
