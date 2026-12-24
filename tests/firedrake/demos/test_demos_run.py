import glob
import importlib
import os
import shutil
import subprocess
import sys
from collections import namedtuple
from pathlib import Path
from os.path import abspath, basename, dirname, join, splitext

import pyadjoint
import pytest


Demo = namedtuple("Demo", ["loc", "files"], defaults=[()])


CWD = abspath(dirname(__file__))
DEMO_DIR = join(CWD, "..", "..", "..", "demos")

DEMO_PARAMS = [
    pytest.param(
        Demo(("adaptive_multigrid", "adaptive_multigrid")),
        marks=[pytest.mark.skipcomplex, pytest.mark.skipplot, pytest.mark.skipnetgen, pytest.mark.skipvtk],
    ),
    pytest.param(Demo(("benney_luke", "benney_luke")), marks=pytest.mark.skipvtk),
    pytest.param(
        Demo(("boussinesq", "boussinesq")),
        marks=[pytest.mark.skipcomplex, pytest.mark.skipnetgen, pytest.mark.skipvtk],
    ),
    pytest.param(
        Demo(("burgers", "burgers")),
        marks=[pytest.mark.skipcomplex, pytest.mark.skipvtk],
    ),
    pytest.param(
        Demo(("camassa-holm", "camassaholm")),
        marks=[pytest.mark.skipcomplex, pytest.mark.skipvtk],
    ),
    pytest.param(
        Demo(("deflation", "deflation")),
        marks=[pytest.mark.skipcomplex, pytest.mark.skipplot],
    ),
    pytest.param(
        Demo(("DG_advection", "DG_advection")),
        marks=[pytest.mark.skipcomplex, pytest.mark.skipplot],
    ),
    pytest.param(
        Demo(("eigenvalues_QG_basinmodes", "qgbasinmodes")),
        marks=[pytest.mark.skipcomplex, pytest.mark.skipplot, pytest.mark.skipslepc, pytest.mark.skipvtk]
    ),
    pytest.param(
        Demo(("extruded_continuity", "extruded_continuity")),
        marks=pytest.mark.skipcomplex,
    ),
    pytest.param(
        Demo(("extruded_shallow_water", "extruded_shallow_water")),
        marks=[pytest.mark.skipcomplex, pytest.mark.skipvtk],
    ),
    pytest.param(
        Demo(("helmholtz", "helmholtz")),
        marks=[pytest.mark.skipcomplex, pytest.mark.skipvtk],
    ),
    pytest.param(
        Demo(("higher_order_mass_lumping", "higher_order_mass_lumping")),
        marks=[pytest.mark.skipcomplex, pytest.mark.skipvtk],
    ),
    pytest.param(
        Demo(("immersed_fem", "immersed_fem")),
        marks=pytest.mark.skipcomplex,
    ),
    pytest.param(
        Demo(("linear_fluid_structure_interaction", "linear_fluid_structure_interaction")),
        marks=[pytest.mark.skipcomplex, pytest.mark.skipvtk],
    ),
    pytest.param(
        Demo(("linear-wave-equation", "linear_wave_equation")),
        marks=[pytest.mark.skipcomplex, pytest.mark.skipvtk],
    ),
    pytest.param(
        Demo(("ma-demo", "ma-demo")),
        marks=[pytest.mark.skipcomplex, pytest.mark.skipvtk],
    ),
    pytest.param(
        Demo(("matrix_free", "navier_stokes")),
        marks=[pytest.mark.skipcomplex, pytest.mark.skipmumps, pytest.mark.skipvtk],
    ),
    pytest.param(Demo(("matrix_free", "poisson"))),
    pytest.param(
        Demo(("matrix_free", "rayleigh-benard")),
        marks=[pytest.mark.skipcomplex, pytest.mark.skiphypre, pytest.mark.skipmumps, pytest.mark.skipvtk],
    ),
    pytest.param(
        Demo(("matrix_free", "stokes")),
        marks=[pytest.mark.skipcomplex, pytest.mark.skiphypre, pytest.mark.skipmumps, pytest.mark.skipvtk],
    ),
    pytest.param(
        Demo(("multicomponent", "multicomponent")),
        marks=[pytest.mark.skipcomplex, pytest.mark.skipnetgen, pytest.mark.skipvtk],
    ),
    pytest.param(
        Demo(("multigrid", "geometric_multigrid")),
        marks=[pytest.mark.skipcomplex, pytest.mark.skipvtk],
    ),
    pytest.param(
        Demo(("netgen", "netgen_mesh")),
        marks=[pytest.mark.skipcomplex, pytest.mark.skipmumps, pytest.mark.skipnetgen, pytest.mark.skipslepc, pytest.mark.skipvtk],
    ),
    pytest.param(
        Demo(("nonlinear_QG_winddrivengyre", "qg_winddrivengyre")),
        marks=[pytest.mark.skipcomplex, pytest.mark.skipvtk],
    ),
    pytest.param(
        Demo(("parallel-printing", "parprint")),
        marks=pytest.mark.skipcomplex,
    ),
    pytest.param(
        Demo(("poisson", "poisson_mixed")),
        marks=[pytest.mark.skipcomplex, pytest.mark.skipvtk],
    ),
    pytest.param(
        Demo(("poisson_adaptive_eigenvalue", "poisson_adaptive_eigenvalue")),
        marks=[pytest.mark.skipcomplex, pytest.mark.skipnetgen, pytest.mark.skipslepc, pytest.mark.skipvtk],
    ),
    pytest.param(
        Demo(("patch", "poisson_mg_patches")),
        marks=pytest.mark.skipcomplex,
    ),
    pytest.param(
        Demo(("patch", "stokes_vanka_patches")),
        marks=pytest.mark.skipcomplex,
    ),
    pytest.param(
        Demo(("patch", "hcurl_riesz_star")),
        marks=pytest.mark.skipcomplex,
    ),
    pytest.param(
        Demo(("patch", "hdiv_riesz_star")),
        marks=pytest.mark.skipcomplex,
    ),
    pytest.param(
        Demo(("quasigeostrophy_1layer", "qg_1layer_wave")),
        marks=[pytest.mark.skipcomplex, pytest.mark.skiphypre, pytest.mark.skipvtk],
    ),
    pytest.param(
        Demo(("saddle_point_pc", "saddle_point_systems")),
        marks=[pytest.mark.skipcomplex, pytest.mark.skiphypre, pytest.mark.skipmumps],
    ),
    pytest.param(
        Demo(("fast_diagonalisation", "fast_diagonalisation_poisson")),
        marks=[pytest.mark.skipcomplex, pytest.mark.skipmumps],
    ),
    pytest.param(
        Demo(("goal_oriented_nonlinear_p_laplacian", "goal_oriented_nonlinear_p_laplacian")),
        marks=[pytest.mark.skipcomplex, pytest.mark.skipplot],
    ),
    pytest.param(
        Demo(("vlasov_poisson_1d", "vp1d")),
        marks=[pytest.mark.skipcomplex, pytest.mark.skipvtk],
    ),
    pytest.param(
        Demo(("shape_optimization", "shape_optimization")),
        marks=[pytest.mark.skipcomplex, pytest.mark.skipvtk],
    ),
    pytest.param(
        Demo(("submesh_reaction_diffusion", "submesh_reaction_diffusion")),
        marks=[pytest.mark.skipcomplex, pytest.mark.skipnetgen, pytest.mark.skipvtk],
    ),
    pytest.param(
        Demo(("nonlinear_pc", "nonlinear_pc_allen_cahn")),
        marks=pytest.mark.skipcomplex,
    ),
    pytest.param(
        Demo(("nonlinear_pc", "nonlinear_fieldsplit"), files=("docs/source/images/david_talking.jpg",)),
        marks=[pytest.mark.skipcomplex, pytest.mark.skipplot, pytest.mark.skipmumps],
    ),
    pytest.param(
        Demo(("reynolds_robust_navier_stokes_hdiv", "reynolds_robust_navier_stokes_hdiv")),
        marks=[pytest.mark.skipcomplex, pytest.mark.skipvtk],
    ),
    pytest.param(
        Demo(("complex_shifted_helmholtz", "complex_shifted_helmholtz")),
        marks=[pytest.mark.skipreal, pytest.mark.skipplot, pytest.mark.skipmumps],
    ),
    pytest.param(
        Demo(("full_waveform_inversion", "full_waveform_inversion")),
        marks=[pytest.mark.skipcomplex, pytest.mark.parallel(2)],
    ),
    pytest.param(
        Demo(('plate_bending', 'plate_bending')),
        marks=[pytest.mark.skipcomplex, pytest.mark.skipplot],
    ),
]

DEMOS = [dp.values[0] for dp in DEMO_PARAMS]


@pytest.fixture
def env():
    env = os.environ.copy()
    env["MPLBACKEND"] = "pdf"
    return env


def test_no_missing_demos():
    all_demo_locs = {
        demo.loc
        for demo in DEMOS
    }
    for rst_file in glob.glob(f"{DEMO_DIR}/*/*.py.rst"):
        rst_path = Path(rst_file)
        demo_dir = rst_path.parent.name
        demo_name, _, _ = rst_path.name.split(".")
        demo_loc = (demo_dir, demo_name)
        assert demo_loc in all_demo_locs
        all_demo_locs.remove(demo_loc)
    assert not all_demo_locs, "Unrecognised demos listed"


def _prepare_demo(demo, monkeypatch, tmpdir):
    # Change to the temporary directory (monkeypatch ensures that this
    # is undone when the fixture usage disappears)
    monkeypatch.chdir(tmpdir)

    demo_dir, demo_name = demo.loc
    rst_file = f"{DEMO_DIR}/{demo_dir}/{demo_name}.py.rst"

    for filename in demo.files:
        shutil.copy(Path(DEMO_DIR).parent / filename, tmpdir)

    # Check if we need to generate any meshes
    geos = glob.glob(f"{dirname(rst_file)}/*.geo")
    for geo in geos:
        name = f"{splitext(basename(geo))[0]}.msh"
        if os.path.exists(name):
            # No need to generate if it's already there
            continue
        try:
            subprocess.check_call(["gmsh", geo, "-format", "msh2", "-3", "-o", str(tmpdir.join(name))])
        except (subprocess.CalledProcessError, OSError):
            # Skip if unable to make mesh
            pytest.skip("Unable to generate mesh file, skipping test")

    # Get the name of the python file that pylit will make
    name = splitext(basename(rst_file))[0]
    py_file = str(tmpdir.join(name))
    # Convert rst demo to runnable python file
    subprocess.check_call(["pylit", "--code-block-marker", ".. code-block:: python", rst_file, py_file])
    return Path(py_file)


def _exec_file(py_file):
    # To execute a file we import it. We therefore need to modify sys.path so the
    # tempdir can be found.
    sys.path.insert(0, str(py_file.parent))
    importlib.import_module(py_file.with_suffix("").name)
    sys.path.pop(0)  # cleanup


@pytest.mark.parametrize(
    "demo", DEMO_PARAMS, ids=["/".join(d.loc) for d in DEMOS]
)
def test_demo(demo, env, monkeypatch, tmpdir):
    py_file = _prepare_demo(demo, monkeypatch, tmpdir)
    _exec_file(py_file)

    pyadjoint.pause_annotation()
    if tape := pyadjoint.get_working_tape():
        tape.clear_tape()
