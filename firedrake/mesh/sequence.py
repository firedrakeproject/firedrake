from __future__ import annotations

from collections.abc import Sequence
from functools import cached_property
from typing import TYPE_CHECKING
import weakref

import finat.ufl
import pyop3 as op3
import ufl
from ufl.cell import CellSequence

from firedrake.exceptions import NonUniqueMeshSequenceError
from firedrake.mesh.geometry import MeshGeometry
from firedrake.mesh.topology import AbstractMeshTopology, MeshTopology

if TYPE_CHECKING:
    from firedrake.cofunction import Cofunction
    from firedrake.function import CoordinatelessFunction


def mesh_sequence_topology(topologies: Sequence[AbstractMeshTopology]) -> MeshSequenceTopology:
    """Return the unique MeshSequenceTopology for the sequence of topologies in ``topologies``.

    Mixed function spaces defined on the same meshes share one topology, and thus also share the caches
    that are stored on it.
    """
    key = tuple(t._uid for t in topologies)
    try:
        return _mesh_sequence_topologies[key]
    except KeyError:
        topology = MeshSequenceTopology(topologies)
        _mesh_sequence_topologies[key] = topology
        return topology


class MeshSequenceGeometry(ufl.MeshSequence):
    """A representation of mixed mesh geometry."""

    def __init__(self, meshes: Sequence[MeshGeometry], set_hierarchy=True):
        """Initialise.

        Parameters
        ----------
        meshes : collections.abc.Sequence[firedrake.mesh.geometry.MeshGeometry]
            `MeshGeometry`s to make `MeshSequenceGeometry` with.
        set_hierarchy : bool
            Flag for making hierarchy.

        """
        for m in meshes:
            if not isinstance(m, MeshGeometry):
                raise ValueError(f"Got {type(m)}")
        super().__init__(meshes)
        self.comm = meshes[0].comm
        self.topology = mesh_sequence_topology([m.topology for m in meshes])
        # Only set hierarchy at top level.
        if set_hierarchy:
            self.set_hierarchy()

    @property
    def topological(self):
        """Return an alias of topology.

        This is to ensure consistent naming for some multigrid codes.
        """
        return self.topology

    def __eq__(self, other):
        if type(other) != type(self):
            return False
        if len(other) != len(self):
            return False
        for o, s in zip(other, self):
            if o is not s:
                return False
        return True

    def __ne__(self, other):
        return not self.__eq__(other)

    def __hash__(self):
        return hash(self._meshes)

    def __len__(self):
        return len(self._meshes)

    def __iter__(self):
        return iter(self._meshes)

    def __getitem__(self, i):
        return self._meshes[i]

    @cached_property
    def extruded(self):
        m = self.unique()
        return m.extruded

    def unique(self):
        """Return a single component or raise exception."""
        if len(set(self._meshes)) > 1:
            raise NonUniqueMeshSequenceError(f"Found multiple meshes in {self} where a single mesh is expected")
        m, = set(self._meshes)
        return m

    def set_hierarchy(self):
        """Set mesh hierarchy if needed."""
        from firedrake.mg.utils import set_level, get_level, has_level

        # TODO: Think harder on how mesh hierarchy should work with mixed meshes.
        if all(not has_level(m) for m in self._meshes):
            return
        else:
            if not all(has_level(m) for m in self._meshes):
                raise RuntimeError("Found inconsistent component meshes")
        hierarchy_list = []
        level_list = []
        for m in self:
            hierarchy, level = get_level(m)
            hierarchy_list.append(hierarchy)
            level_list.append(level)
        nlevels, = set(len(hierarchy) for hierarchy in hierarchy_list)
        level, = set(level_list)
        result = []
        for ilevel in range(nlevels):
            if ilevel == level:
                result.append(self)
            else:
                meshes = [hierarchy[ilevel] for hierarchy in hierarchy_list]
                result.append(MeshSequenceGeometry(meshes, set_hierarchy=False))
        result = tuple(result)
        for i, m in enumerate(result):
            set_level(m, result, i)


class MeshSequenceTopology:
    """A representation of mixed mesh topology."""

    def __init__(self, meshes):
        """Initialise.

        Parameters
        ----------
        meshes : collections.abc.Sequence[firedrake.mesh.topology.AbstractMeshTopology]
            `MeshTopology`s to make `MeshSequenceTopology` with.

        """
        for m in meshes:
            if not isinstance(m, AbstractMeshTopology):
                raise ValueError(f"Got {type(m)}")
        self._meshes = tuple(meshes)
        self.comm = meshes[0].comm

    @property
    def topology(self):
        """Return the underlying mesh topology object."""
        return self

    @property
    def _topology_version(self):
        """Return the sum of the topology versions of the component meshes."""
        return sum(mesh._topology_version for mesh in self._meshes)

    @property
    def topological(self):
        """Return an alias of topology.

        This is to ensure consistent naming for some multigrid codes.
        """
        return self

    def ufl_cell(self):
        return CellSequence([m.ufl_cell() for m in self._meshes])

    def ufl_mesh(self):
        dim = self.ufl_cell().topological_dimension
        return ufl.MeshSequence(
            [ufl.Mesh(finat.ufl.VectorElement("Lagrange", cell, 1, dim=dim))
             for cell in self.ufl_cell().cells]
        )

    def __eq__(self, other):
        if type(other) != type(self):
            return False
        if len(other) != len(self):
            return False
        for o, s in zip(other, self):
            if o is not s:
                return False
        return True

    def __ne__(self, other):
        return not self.__eq__(other)

    def __hash__(self):
        return hash(self._meshes)

    def __len__(self):
        return len(self._meshes)

    def __iter__(self):
        return iter(self._meshes)

    def __getitem__(self, i):
        return self._meshes[i]

    @cached_property
    def extruded(self):
        m = self.unique()
        return m.extruded

    def unique(self):
        """Return a single component or raise exception."""
        if len(set(self._meshes)) > 1:
            raise NonUniqueMeshSequenceError(f"Found multiple meshes in {self} where a single mesh is expected")
        m, = set(self._meshes)
        return m

    def _register_function(self, function: "CoordinatelessFunction | Cofunction") -> None:
        """Record a function that is defined on this topology.

        Functions on a mesh sequence cannot be migrated, so this method does not record the function.

        Parameters
        ----------
        function : firedrake.function.CoordinatelessFunction | firedrake.cofunction.Cofunction
            The function to record.
        """


def extract_mesh_topologies(mesh) -> frozenset[MeshTopology]:
    if isinstance(mesh, MeshSequenceTopology | MeshSequenceGeometry):
        return op3.collections.OrderedFrozenSet([m.topology for m in mesh])
    else:
        return op3.collections.OrderedFrozenSet([mesh.topology])


_mesh_sequence_topologies = weakref.WeakValueDictionary()
