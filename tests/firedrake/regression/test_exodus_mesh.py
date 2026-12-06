from os.path import abspath, dirname, join
import pytest
from firedrake import *

pytestmark = pytest.mark.skipexodusii

cwd = abspath(dirname(__file__))


@pytest.fixture
def exodus_mesh():
    return Mesh(join(cwd, "..", "meshes", "brick.e"))


@pytest.mark.parallel(nprocs=2)
def test_create_from_file(exodus_mesh):
    assert exodus_mesh


@pytest.mark.parallel(nprocs=2)
def test_sidesets(exodus_mesh):
    assert (exodus_mesh.facet_markers == [200, 201]).all()
