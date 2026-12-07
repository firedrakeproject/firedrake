import numpy as np
import pytest
from mpi4py import MPI
from pytest_mpi import parallel_assert
from petsc4py import PETSc

import pyop3 as op3


@pytest.fixture
def sf():
    comm = MPI.COMM_WORLD

    if comm.size == 2:
        if comm.rank == 0:
            size = 15
            ilocal = np.asarray([11, 12, 13, 14], dtype=op3.IntType)
            iremote = np.asarray([[1, 2], [1, 3], [1, 4], [1, 8]], dtype=op3.IntType)
        else:
            size = 15
            ilocal = np.empty(0, dtype=op3.IntType)
            iremote = np.empty((0, 2), dtype=op3.IntType)
        return op3.StarForest.from_graph(size, ilocal, iremote, comm)
    else:
        assert comm.size == 1
        return op3.sf.local_sf(5, comm=comm)


@pytest.mark.parallel([1, 2])
@pytest.mark.parametrize("method", ["array", "compile", "lazy"])
def test_inc_assign_does_not_double_count_ghosts(sf, method):
    axes = op3.Axis(op3.AxisComponent.from_sf(sf))
    f = op3.Dat.empty(axes)
    f.assign(1, eager=True)
    g = f.copy()

    if method == "lazy":
        insn = f.assign(g, "inc")
        insn()
    else:
        f.assign(g, "inc", eager=True, eager_strategy=method)
    parallel_assert((f.data_ro == 2).all())
