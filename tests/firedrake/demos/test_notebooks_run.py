import glob
import os
import shutil
import subprocess
import sys

import pytest


CWD = os.path.abspath(os.path.dirname(__file__))
NOTEBOOK_DIR = os.path.join(CWD, "..", "..", "..", "docs", "notebooks")

NOTEBOOK_PARAMS = [
    pytest.param(
        "01-spd-helmholtz.py",
        marks=[pytest.mark.skipcomplex, pytest.mark.skipplot],
    ),
    pytest.param(
        "02-poisson.py",
        marks=[pytest.mark.skipcomplex, pytest.mark.skipplot],
    ),
    pytest.param(
        "03-elasticity.py",
        marks=[pytest.mark.skipcomplex, pytest.mark.skipplot],
    ),
    pytest.param(
        "04-burgers.py",
        marks=[pytest.mark.skipcomplex, pytest.mark.skipplot, pytest.mark.skipirksome]
    ),
    pytest.param(
        "05-mixed-poisson.py",
        marks=[pytest.mark.skipcomplex, pytest.mark.skipplot],
    ),
    pytest.param(
        "06-pde-constrained-optimisation.py",
        marks=[pytest.mark.skipcomplex, pytest.mark.skipplot],
    ),
    pytest.param(
        "07-geometric-multigrid.py",
        marks=[pytest.mark.skipcomplex, pytest.mark.skipplot],
    ),
    pytest.param(
        "08-composable-solvers.py",
        marks=[pytest.mark.skipcomplex, pytest.mark.skipplot, pytest.mark.skipmumps],
    ),
    pytest.param(
        "09-hybridisation.py",
        marks=[pytest.mark.skipcomplex, pytest.mark.skipplot],
    ),
    pytest.param(
        "10-sum-factorisation.py",
        marks=[pytest.mark.skipcomplex, pytest.mark.skipplot],
    ),
    pytest.param(
        "11-extract-adjoint-solutions.py",
        marks=[pytest.mark.skipplot, pytest.mark.skipgraphviz],
    ),
    pytest.param(
        "12-HPC_demo.py",
        marks=[pytest.mark.skipcomplex, pytest.mark.skipplot, pytest.mark.skipmumps],
    ),
]

NOTEBOOKS = [np.values[0] for np in NOTEBOOK_PARAMS]


def test_no_missing_notebooks():
    all_notebooks = set(NOTEBOOKS)
    for py_file in glob.glob(f"{NOTEBOOK_DIR}/*.py"):
        py_file = os.path.basename(py_file)
        assert py_file in all_notebooks
        all_notebooks.remove(py_file)
    assert not all_notebooks, "Unrecognised notebooks listed"


@pytest.mark.parametrize("py_file", NOTEBOOK_PARAMS, ids=NOTEBOOKS)
def test_notebook_runs(py_file, tmpdir, monkeypatch):
    # Copy across the data files the notebooks reference at runtime (relative to
    # the working directory) and convert the py:percent script to a notebook.
    for data in (
        glob.glob(os.path.join(NOTEBOOK_DIR, "*.geo"))
        + glob.glob(os.path.join(NOTEBOOK_DIR, "*.msh"))
    ):
        shutil.copy(data, str(tmpdir))
    image_dir = os.path.join(NOTEBOOK_DIR, "image")
    if os.path.isdir(image_dir):
        shutil.copytree(image_dir, str(tmpdir.join("image")))

    # Apply the same matplotlib display settings the docs build uses, via an
    # IPython profile pointed at by IPYTHONDIR (the notebooks carry no preamble).
    profile = tmpdir.join("ipython", "profile_default")
    os.makedirs(str(profile), exist_ok=True)
    shutil.copy(os.path.join(NOTEBOOK_DIR, "..", "ipython_kernel_config.py"), str(profile))
    env = dict(os.environ, IPYTHONDIR=str(tmpdir.join("ipython")))

    monkeypatch.chdir(tmpdir)
    ipynb_file = str(tmpdir.join(os.path.splitext(py_file)[0] + ".ipynb"))
    subprocess.check_call(
        ["jupytext", "--to", "ipynb", "--output", ipynb_file, os.path.join(NOTEBOOK_DIR, py_file)]
    )
    subprocess.check_call([sys.executable, "-m", "pytest", "--nbval-lax", ipynb_file], env=env)
