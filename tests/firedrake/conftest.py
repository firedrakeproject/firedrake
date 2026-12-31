"""Global test configuration."""

import functools
import importlib.util
import os
import shutil
import sys

# Disable warnings for missing options when running with pytest as PETSc does
# not know what to do with the pytest arguments.
os.environ["FIREDRAKE_DISABLE_OPTIONS_LEFT"] = "1"

import pytest
from mpi4py import MPI
from petsctools import get_external_packages
from pyadjoint.tape import (
    annotate_tape, get_working_tape, set_working_tape,
    continue_annotation, pause_annotation
)

from firedrake.petsc import PETSc


# Use a non-interactive backend for matplotlib if DISPLAY is undefined. This
# prevents test failures when developing remotely.
try:
    import matplotlib
except ImportError:
    pass
else:
    if os.environ.get("DISPLAY", "") == "":
        matplotlib.use("Agg")


@functools.cache
def _skip_test_dependency(dependency):
    """
    Returns whether to skip tests with a certain dependency.

    Usually, this will return True if the dependency is not available.
    However, on CI we never want to skip tests because we should
    test all functionality there, so if the environment variable
    FIREDRAKE_CI=1 then this will always return False.
    """
    skip = True

    if os.getenv("FIREDRAKE_CI") == "1":
        return not skip

    if dependency == "slepc":
        try:
            from slepc4py import SLEPc  # noqa: F401
            del SLEPc
            return not skip
        except ImportError:
            return skip

    elif dependency == 'matplotlib':
        try:
            import matplotlib  # noqa: F401
            del matplotlib
            return not skip
        except ImportError:
            return skip

    elif dependency == "pytorch":
        try:
            import firedrake.ml.pytorch as fd_torch  # noqa: F401
            del fd_torch
            return not skip
        except ImportError:
            return skip

    elif dependency == "jax":
        try:
            import firedrake.ml.jax as fd_jax  # noqa: F401
            del fd_jax
            return not skip
        except ImportError:
            return skip

    elif dependency == "netgen":
        try:
            import netgen  # noqa: F401
            del netgen
            import ngsPETSc  # noqa: F401
            del ngsPETSc
            return not skip
        except ImportError:
            return skip

    elif dependency == "vtk":
        try:
            import vtk  # noqa: F401
            del vtk
            return not skip
        except ImportError:
            return skip

    elif dependency == "pygraphviz":
        try:
            import pygraphviz  # noqa: F401
            del pygraphviz
            return not skip
        except ImportError:
            return skip

    elif dependency == "gmsh":
        # The demos use both the gmsh program and its Python module
        if shutil.which("gmsh") and importlib.util.find_spec("gmsh"):
            return not skip
        else:
            return skip

    elif dependency in ("mumps", "hypre", "exodusii", "cgns", "triangle", "tetgen"):
        return dependency not in get_external_packages()

    else:
        raise ValueError(f"Unrecognised dependency to check: {dependency}")


dependency_skip_markers_and_reasons = (
    ("mumps", "skipmumps", "MUMPS not installed with PETSc"),
    ("hypre", "skiphypre", "hypre not installed with PETSc"),
    ("exodusii", "skipexodusii", "ExodusII not installed with PETSc"),
    ("cgns", "skipcgns", "CGNS not installed with PETSc"),
    ("triangle", "skiptriangle", "Triangle not installed with PETSc"),
    ("tetgen", "skiptetgen", "TetGen not installed with PETSc"),
    ("slepc", "skipslepc", "SLEPc is not installed"),
    ("pytorch", "skiptorch", "PyTorch is not installed"),
    ("jax", "skipjax", "JAX is not installed"),
    ("matplotlib", "skipplot", "Matplotlib is not installed"),
    ("netgen", "skipnetgen", "Netgen and ngsPETSc are not installed"),
    ("vtk", "skipvtk", "VTK is not installed"),
    ("pygraphviz", "skipgraphviz", "pygraphviz is not installed"),
    ("gmsh", "skipgmsh", "gmsh or its Python module is not installed"),
)


# This allows us to check test dependencies within tests e.g. the demo tests
@pytest.fixture
def skip_dependency():
    return _skip_test_dependency, dependency_skip_markers_and_reasons


def pytest_configure(config):
    """Register an additional marker."""
    config.addinivalue_line(
        "markers",
        "skipmumps: mark as skipped unless MUMPS is installed"
    )
    config.addinivalue_line(
        "markers",
        "skiphypre: mark as skipped unless hypre is installed"
    )
    config.addinivalue_line(
        "markers",
        "skipexodusii: mark as skipped unless ExodusII is installed"
    )
    config.addinivalue_line(
        "markers",
        "skipcgns: mark as skipped unless CGNS is installed"
    )
    config.addinivalue_line(
        "markers",
        "skiptriangle: mark as skipped unless Triangle is installed"
    )
    config.addinivalue_line(
        "markers",
        "skiptetgen: mark as skipped unless TetGen is installed"
    )
    config.addinivalue_line(
        "markers",
        "skipcomplex: mark as skipped in complex mode"
    )
    config.addinivalue_line(
        "markers",
        "skipreal: mark as skipped unless in complex mode"
    )
    config.addinivalue_line(
        "markers",
        "skipslepc: mark as skipped if slepc4py is not installed"
    )
    config.addinivalue_line(
        "markers",
        "skipvtk: mark as skipped if vtk is not installed"
    )
    config.addinivalue_line(
        "markers",
        "skipgraphviz: mark as skipped if pygraphviz is not installed"
    )
    config.addinivalue_line(
        "markers",
        "skiptorch: mark as skipped if PyTorch is not installed"
    )
    config.addinivalue_line(
        "markers",
        "skipjax: mark as skipped if JAX is not installed"
    )
    config.addinivalue_line(
        "markers",
        "skipplot: mark as skipped if matplotlib is not installed"
    )
    config.addinivalue_line(
        "markers",
        "skipnetgen: mark as skipped if netgen and ngsPETSc is not installed"
    )
    config.addinivalue_line(
        "markers",
        "skipgmsh: mark as skipped if the gmsh program or its Python module is not installed"
    )
    config.addinivalue_line(
        "markers",
        "skipnogpu: mark as skipped when GPU hardware is unavailable"
    )


def pytest_collection_modifyitems(session, config, items):
    from firedrake.utils import complex_mode, device_matrix_type

    for item in items:
        if complex_mode:
            skipcomplex_marker = item.get_closest_marker("skipcomplex")
            if skipcomplex_marker is not None:
                reason = skipcomplex_marker.kwargs.get("reason", "Test makes no sense in complex mode")
                item.add_marker(pytest.mark.skip(reason=reason))
        else:
            if item.get_closest_marker("skipreal") is not None:
                item.add_marker(pytest.mark.skip(reason="Test makes no sense unless in complex mode"))

        if device_matrix_type(warn=False) is None:
            if item.get_closest_marker("skipnogpu") is not None:
                item.add_marker(pytest.mark.skip(reason="Test requires GPU hardware to run."))

        for dep, marker, reason in dependency_skip_markers_and_reasons:
            if item.get_closest_marker(marker) is not None and _skip_test_dependency(dep):
                item.add_marker(pytest.mark.skip(reason))


@pytest.fixture(scope="module", autouse=True)
def check_empty_tape(request):
    """Check that the tape is empty at the end of each module.
    """
    def finalizer():
        # make sure taping is switched off
        assert not annotate_tape()

        # make sure the tape is empty
        tape = get_working_tape()
        if tape is not None:
            assert len(tape.get_blocks()) == 0

    request.addfinalizer(finalizer)


@pytest.fixture
def set_test_tape():
    """Set a new working tape specifically for this test.
    """
    continue_annotation()
    with set_working_tape():
        yield
    pause_annotation()


@pytest.fixture
def clear_pyplot_figures():
    """Destroy all pyplot figures to prevent leaks."""
    import matplotlib.pyplot as plt

    yield
    plt.close("all")


class _petsc_raises:
    """Context manager for catching PETSc-raised exceptions.

    The usual `pytest.raises` exception handler is not suitable for errors
    raised inside a callback to PETSc because the error is wrapped inside a
    `PETSc.Error` object and so this context manager unpacks this to access
    the actual internal error.

    Parameters
    ----------
    exc_type :
        The exception type that is expected to be raised inside a PETSc callback.

    """
    def __init__(self, exc_type):
        self.exc_type = exc_type

    def __enter__(self):
        pass

    def __exit__(self, exc_type, exc_val, traceback):
        # There is a bug where 'exc_val' is occasionally the wrong thing,
        # either 'None' or some unrelated garbage collection error. In my
        # tests this error only exists for Python < 3.12.11.
        if exc_type is PETSc.Error:
            if sys.version_info < (3, 12, 11):
                return True
            else:
                if isinstance(exc_val.__cause__, self.exc_type):
                    return True


@pytest.fixture
def petsc_raises():
    # This function is needed because pytest does not support classes as fixtures.
    return _petsc_raises


@pytest.fixture
def garbage_cleanup():
    """Fixture that runs the parallel garbage collector."""
    yield
    PETSc.garbage_cleanup(MPI.COMM_WORLD)
