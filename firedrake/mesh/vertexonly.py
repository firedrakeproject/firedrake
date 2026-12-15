from __future__ import annotations

from collections.abc import Generator, Sequence
from contextlib import contextmanager
import enum
from functools import cached_property
import warnings
import weakref

import finat.ufl
from immutabledict import immutabledict as idict
import numpy as np
from numpy.typing import ArrayLike
import petsctools
import pyop3 as op3
from pyop3.mpi import MPI
import ufl

from firedrake import utils
from firedrake.cython import dmcommon, rtree
from firedrake.cython.dmcommon import DistributedMeshOverlapType
from firedrake.exceptions import FunctionMigrationError, VertexOnlyMeshMissingPointsError
from firedrake.parameters import parameters
from firedrake.petsc import PETSc
from firedrake.utils import IntType, RealType
from firedrake.mesh.geometry import MeshGeometry, coordinates_from_topology
from firedrake.mesh.topology import (
    AbstractMeshTopology, _cells, _generate_default_mesh_topology_name,
    cached_property_until_topology_changes,
)


# TODO: Could this be merged with MeshTopology given that dmcommon.pyx
# now covers DMSwarms and DMPlexes?
class VertexOnlyMeshTopology(AbstractMeshTopology):
    """
    Representation of a vertex-only mesh topology immersed within
    another mesh.
    """

    @PETSc.Log.EventDecorator()
    def __init__(self, swarm, parentmesh, name, reorder, input_ordering_swarm=None, perm_is=None, distribution_name=None, permutation_name=None):
        """Initialise a mesh topology.

        Parameters
        ----------
        swarm : ``FiredrakeDMSwarm``
            DMSwarm representing particle-in-cell vertices immersed within a
            PETSc DM stored in ``parentmesh``.
        parentmesh : firedrake.mesh.topology.AbstractMeshTopology
            Mesh topology within which the vertex-only mesh topology is immersed.
        name : str
            Name of the mesh topology.
        reorder : bool
            Whether to reorder the mesh entities.
        input_ordering_swarm : ``FiredrakeDMSwarm``
            The swarm from which the input-ordering vertex-only mesh is constructed.
        perm_is : petsc4py.PETSc.IS
            `PETSc.IS` that is used as ``_dm_renumbering``; only
            makes sense if we know the exact parallel distribution of ``plex``
            at the time of mesh topology construction like when we load mesh
            along with its distribution. If given, ``reorder`` param will be ignored.
        distribution_name : str
            Name of the parallel distribution; if `None`, automatically generated.
        permutation_name : str
            Name of the entity permutation (reordering); if `None`, automatically generated.

        """
        if MPI.Comm.Compare(parentmesh.comm, swarm.comm.tompi4py()) not in {MPI.CONGRUENT, MPI.IDENT}:
            raise ValueError("Parent mesh communicator and swarm communicator are not congruent")
        self._distribution_parameters = {"partition": False,
                                         "partitioner_type": None,
                                         "overlap_type": (DistributedMeshOverlapType.NONE, 0)}
        self.input_ordering_swarm = input_ordering_swarm
        self._parent_mesh = parentmesh

        # Define a dictionary for storing SFs that map each topology version to the version before it,
        # keyed by the newer version.
        # NOTE: SF-based migration is currently used for fields defined on VOMs only.
        # For other meshes, we may possibly consider another (non SF-based) migration mechanism.
        self._topology_step_sfs = {}

        # Define a dictionary for storing all Functions defined on this VOM, keyed by their ``uid``.
        self._live_functions = weakref.WeakValueDictionary()

        super().__init__(swarm, name, reorder, None, perm_is, distribution_name, permutation_name, parentmesh.comm)
        self._init_particle_ids()

    @property
    def dimension(self):
        return 0

    def _distribute(self):
        pass

    def _add_overlap(self):
        pass

    def _init_particle_ids(self):
        from firedrake.functionspace import FunctionSpace
        from firedrake.function import CoordinatelessFunction

        # Attach persistent IDs to VOM points
        P0 = FunctionSpace(self, "DG", 0)
        pid = CoordinatelessFunction(P0, dtype=IntType, name="firedrake_particle_ids")
        n_owned = self.cells.owned.local_size
        offset = self.comm.scan(n_owned) - n_owned
        pid.dat.data_wo[:] = np.arange(offset, offset + n_owned, dtype=IntType)
        self._particle_ids = pid

    def _compute_new_to_old_point_numbering(self, reorder: bool) -> np.ndarray:
        """Compute the (old) DMSwarm point number of each (new) VOM point."""
        if reorder:
            swarm = self.topology_dm
            cell_id_name = swarm.getCellDMActive().getCellID()
            parent_pt_nums = self._parent_mesh._old_to_new_point_numbering
            with (
                swarm.field(cell_id_name) as swarm_parent_cell_nums,
                swarm.field("globalindex") as swarm_global_indices,
            ):
                parent_order = parent_pt_nums[swarm_parent_cell_nums.ravel()]
                # Sort by parent cell order, and break ties with the global index of the point.
                return np.lexsort((swarm_global_indices.ravel(), parent_order)).astype(IntType)
        else:
            return dmcommon.compute_dm_renumbering(self.topology_dm, None)

    def _recompute_point_numbering(self) -> None:
        """Recompute the point numbering after the swarm has mutated."""
        new_to_old_point_numbering = self._compute_new_to_old_point_numbering(self._did_reordering)
        self._new_to_old_point_numbering = new_to_old_point_numbering
        self._old_to_new_point_numbering = utils.invert(new_to_old_point_numbering)

    @cached_property
    def _ufl_cell(self):
        return ufl.Cell(_cells[0][0])

    @cached_property
    def _ufl_mesh(self):
        cell = self._ufl_cell
        return ufl.Mesh(finat.ufl.VectorElement("DG", cell, 0, dim=cell.topological_dimension))

    @property
    def dm_cell_types(self):
        """Return all DM.PolytopeTypes of cells in the mesh."""
        return (PETSc.DM.PolytopeType.POINT,)

    entity_orientations = None

    @cached_property  # TODO: Recalculate if mesh moves
    def cell_closure(self):
        """Return a 2D array of ordered cell closures

        Each row contains ordered cell entities for a cell, one row per cell.
        """
        swarm = self.topology_dm
        tdim = 0

        # Cell numbering and global vertex numbering
        cell_numbering = self._cell_numbering
        vertex_numbering = self._vertex_numbering.createGlobalSection(swarm.getPointSF())

        cell = self.ufl_cell()
        assert tdim == cell.topological_dimension
        assert cell.is_simplex

        import FIAT
        topology = FIAT.ufc_cell(cell).get_topology()
        entity_per_cell = np.zeros(len(topology), dtype=IntType)
        for d, ents in topology.items():
            entity_per_cell[d] = len(ents)

        return dmcommon.closure_ordering(swarm, vertex_numbering,
                                         cell_numbering, entity_per_cell)

    entity_orientations = None

    @property
    def local_cell_orientation_dat(self):
        """Return the local cell orientation dat."""
        raise NotImplementedError("Not implemented for VertexOnlyMeshTopology")

    def _facets(self, kind):
        """Raise an AttributeError since cells in a
        `VertexOnlyMeshTopology` have no facets.
        """
        if kind not in ["interior", "exterior"]:
            raise ValueError(f"Unknown facet type '{kind}'")
        raise AttributeError("Cells in a VertexOnlyMeshTopology have no facets.")

    @property
    def num_points(self) -> int:
        return self.num_vertices()

    def num_cells(self) -> int:
        return self.num_vertices()

    def num_facets(self):
        return 0

    def num_faces(self):
        return 0

    def num_edges(self):
        return 0

    def num_vertices(self):
        return self.topology_dm.getLocalSize()

    def num_entities(self, d):
        if d > 0:
            return 0
        else:
            return self.num_vertices()

    # TODO: Clean this all up
    def entity_count(self, dim):
        if dim == 0:
            return self.num_vertices()
        else:
            return 0

    @cached_property_until_topology_changes
    @utils.deprecated_rename("cells.owned")
    def cell_set(self):
        return self.cells.owned

    @property
    def exterior_facets(self) -> op3.IndexedAxisTree:
        raise AttributeError("Should be empty")

    @property
    def interior_facets(self):
        raise AttributeError("Should be empty")

    @property
    def cell_label(self) -> int:
        return self.dimension

    @property
    def facet_label(self):
        raise RuntimeError

    @property
    def edge_label(self):
        raise RuntimeError

    @property
    def vertex_label(self) -> int:
        return 0

    @cached_property_until_topology_changes
    def point_sf(self) -> op3.LocalStarForest:
        # Until ghost VoM points will be supported,
        # each point is owned by exactly one rank,
        # so the pointSF has no leaves on any rank.
        _, ilocal, _ = self.topology_dm.getPointSF().getGraph()
        assert len(ilocal) == 0
        return op3.LocalStarForest(self.num_points, self.comm)

    @cached_property_until_topology_changes
    def _composed_topology_migration_sfs(self) -> dict[int, PETSc.SF]:
        "Stores a SF to current topology version, keyed by their source version"
        return {}

    @cached_property_until_topology_changes
    def cell_parent_cell_dat(self):
        """Return the Dat that stores the parent cell numbers behind ``cell_parent_cell_map``."""
        with self.topology_dm.field("parentcellnum") as parentcellnum_field:
            swarm_parent_cells = parentcellnum_field.ravel().copy()
        parent_cells = swarm_parent_cells[utils.invert(self._old_to_new_cell_numbering)]
        return op3.Dat(self.points, data=parent_cells)

    @cached_property_until_topology_changes
    def cell_parent_cell_list(self):
        """Return the parent-mesh cell number of each point, in the point ordering of this mesh."""
        return self.cell_parent_cell_dat.data_ro

    @cached_property_until_topology_changes
    def cell_parent_cell_map(self):
        """Return the :class:`pyop3.index_tree.tree.ScalarMap` from vertex only mesh cells to
        parent mesh cells.
        """
        dest_axis = self._parent_mesh._uid
        dest_stratum = self._parent_mesh.cell_label

        dat = self.cell_parent_cell_dat
        return op3.ScalarMap(
            {
                idict({self._uid: self.cell_label}): [
                    op3.TabulatedMapComponent(dest_axis, dest_stratum, dat, label=None),
                ]
            },
        )

    def mark_entities(self, tf, label_value, label_name=None):
        raise NotImplementedError("Currently not implemented for VertexOnlyMesh")

    @cached_property_until_topology_changes
    def cell_global_index(self):
        """Return a list of unique cell IDs in vertex only mesh cell order."""
        with self.topology_dm.field("globalindex") as globalindex_field:
            cell_global_index = globalindex_field.ravel().copy()
        return cell_global_index

    @cached_property  # cached once and never changed so that we always have a link to the original input ordering
    def input_ordering(self):
        """
        Return the input ordering of the mesh vertices as a
        :class:`~.VertexOnlyMeshTopology` whilst preserving other information, such as
        the global indices and parent mesh cell information.

        Notes
        -----
        If ``redundant=True`` at mesh creation, all the vertices will
        be returned on rank 0.

        Any points that were not found in the original mesh when it was created
        will still be present here in their originally supplied order.
        """
        if not isinstance(self.topology, VertexOnlyMeshTopology):
            raise AttributeError("Input ordering is only defined for vertex-only meshes.")
        # Make the VOM which uses the original ordering of the points
        if self.input_ordering_swarm:
            return VertexOnlyMeshTopology(
                self.input_ordering_swarm,
                self,
                name=self.input_ordering_swarm.getName(),
                reorder=False,
            )

    @staticmethod
    def _make_input_ordering_sf(swarm, nroots, ilocal):
        # ilocal = None -> leaves are swarm points [0, 1, 2, ...).
        # ilocal can also be Firedrake cell numbers.
        sf = PETSc.SF().create(comm=swarm.comm)
        with (
            swarm.field("inputrank") as input_ranks,
            swarm.field("inputindex") as input_indices,
        ):
            input_ranks = input_ranks.ravel()
            input_indices = input_indices.ravel()
            nleaves = len(input_ranks)
            if ilocal is not None and nleaves != len(ilocal):
                raise RuntimeError(f"Mismatching leaves: nleaves {nleaves} != len(ilocal) {len(ilocal)}")
            input_ranks_and_idxs = np.empty(2 * nleaves, dtype=IntType)
            input_ranks_and_idxs[0::2] = input_ranks
            input_ranks_and_idxs[1::2] = input_indices
        sf.setGraph(nroots, ilocal, input_ranks_and_idxs)
        return sf

    @cached_property_until_topology_changes
    def input_ordering_sf(self):
        """
        Return a PETSc SF which has :func:`~.VertexOnlyMesh` input ordering
        vertices as roots and this mesh's vertices as leaves.
        """
        if not isinstance(self.topology, VertexOnlyMeshTopology):
            raise AttributeError("Input ordering is only defined for vertex-only meshes.")
        nroots = self.input_ordering.num_cells()
        e_p_map = self._new_to_old_cell_numbering  # cell-entity -> swarm-point map
        ilocal = np.empty_like(e_p_map)
        if len(e_p_map) > 0:
            cStart = e_p_map.min()  # smallest swarm point number
            ilocal[e_p_map - cStart] = np.arange(len(e_p_map))
        return VertexOnlyMeshTopology._make_input_ordering_sf(self.topology_dm, nroots, ilocal)

    @cached_property_until_topology_changes
    def input_ordering_without_halos_sf(self):
        """
        Return a PETSc SF which has :func:`~.VertexOnlyMesh` input ordering
        vertices as roots and this mesh's non-halo vertices as leaves.
        """
        warnings.warn(
            "The property `input_ordering_without_halos_sf` has been deprecated. "
            "VertexOnlyMeshes now do not include halo points. Access `input_ordering_sf` "
            "for the underlying PETScSF. ", FutureWarning
        )
        return self.input_ordering_sf

    def _register_function(self, function):
        self._live_functions[function.uid] = function

    def _check_mutation_support(self) -> None:
        """Raise an error if the vertex-only mesh cannot be mutated in-place.

        Raises
        ------
        NotImplementedError
            If the parent mesh is extruded.
        """
        if self._parent_mesh.extruded:
            raise NotImplementedError(
                "The mutation of vertex-only meshes is not yet supported "
                "for extruded parent-mesh topologies."
            )

    def _migration_sf_from(self, source_version: int) -> PETSc.SF:
        """Return the SF that moves cell data from an older topology version to the current one.

        Parameters
        ----------
        source_version : int
            The topology version on which the data is stored.

        Raises
        ------
        FunctionMigrationError
            If the step SF for one of the intermediate versions is not available.
        """
        target_version = self._topology_version
        if not source_version < target_version:
            raise ValueError(
                f"Expected a source version older than {target_version}, got {source_version}.")
        composed = self._composed_topology_migration_sfs
        if source_version not in composed:
            # Start from the nearest newer version whose SF (to current topology) has already been composed,
            # or from the current version at worse.
            version = source_version + 1
            while version < target_version and version not in composed:
                version += 1
            migration_sf = composed.get(version)
            # Compose backwards all the down to ``source_version``.
            for v in range(version-1, source_version-1, -1):
                try:
                    step_sf = self._topology_step_sfs[v+1]  # v -> v+1
                except KeyError as err:
                    raise FunctionMigrationError(f"The step SF to topology version {v+1} could not be found.") from err
                migration_sf = step_sf if migration_sf is None else step_sf.compose(migration_sf)
                composed[v] = migration_sf
        return composed[source_version]

    def _migrate_all_functions(self) -> None:
        """Move the data of every live function on this topology to the current version.

        Every rank must call this method, because data migration is collective.
        Only the functions that are alive on every rank are migrated.
        """
        # NOTE: migration is collective since it relies on SF.bcast and SF.compose which
        # are collective operations.
        # To migrate consistently, we need all ranks to migrate the same functions in the same order.
        # Sorting by ``uid`` guarantees a consistent migration order since ``uid`` is built out of a communicator-level counter
        # and creating Functions is collective in Firedrake.

        # ``dict`` copies weak references into ordinary ones:
        # no function can be freed from this point until the method returns.
        # This keeps every function alive until migration is complete
        live_functions = dict(self._live_functions.items())
        common_uids = sorted(self.comm.allreduce(frozenset(live_functions), op=MPI.BAND))

        # Do a safeguard check: make sure every rank agrees on the topology version of every function
        live_topo_versions = [live_functions[uid]._mesh_topology_version for uid in common_uids]
        if self.comm.allreduce(live_topo_versions != self.comm.bcast(live_topo_versions, root=0), op=MPI.LOR):
            raise FunctionMigrationError(
                "A function defined on this vertex-only mesh has been found to have different topology versions on different ranks. "
                "This may be caused by accessing the function's Dat non-collectively."
            )

        # Migrate the functions
        # This composes and caches the SFs needed for the migration
        for uid in common_uids:
            live_functions[uid]._migrate_to_current_topology()

        # Every live function is now on the current version, so no step SF is needed any more.
        self._topology_step_sfs.clear()
        self._composed_topology_migration_sfs.clear()

    def update_parent_cells(self, parent_cells: np.ndarray) -> None:
        """Update the parent cell of each locally owned point.

        Parameters
        ----------
        parent_cells : numpy.ndarray
            The parent-mesh cell number of each locally owned point, in the
            current VOM ordering. The shape is expected to be ``(n_owned,)``.
        """
        self._check_mutation_support()
        parent_cells = np.asarray(parent_cells, dtype=IntType)
        n_owned = self.cells.owned.local_size
        if parent_cells.shape != (n_owned,):
            raise ValueError("Expected the parent cells to be supplied as a 1D array of shape (n_owned,)")
        self.cell_parent_cell_dat.data_wo[:n_owned] = parent_cells

    def _migrate_swarm_and_recompute_point_numbering(self, coordinates: np.ndarray, reference_coordinates: np.ndarray, absorbed: ArrayLike | None = None) -> None:
        """Migrate the DMSwarm and recompute the vertex-only mesh point numbering given updated point coordinates and,
        optionally, a set of particles to be removed.

        Parameters
        ----------
        coordinates : numpy.ndarray
            The new physical coordinates of the locally owned points, provided in the current VOM ordering.

        reference_coordinates : numpy.ndarray
            The new reference coordinates of the locally owned points, provided in the current VOM ordering.

        absorbed : :data:`numpy.typing.ArrayLike` | None
            Local VOM indices of the particles to remove. By default, no particles are removed.
        """
        swarm = self.topology_dm
        n_owned = self.cells.owned.local_size

        # Read data from the current topology
        parent_cell_nums_local = self.cell_parent_cell_list[:n_owned].copy()

        # Read data from the parent DMPlex
        parent_plex = self._parent_mesh.topology_dm
        plex_parent_cells_local = self._parent_mesh._new_to_old_cell_numbering[parent_cell_nums_local]

        # Figure out where each VOM point needs to go.
        owner_ranks_local = np.full(n_owned, self.comm.rank, dtype=IntType)
        owner_plex_parent_cells_local = plex_parent_cells_local.copy()
        # The pointSF of the parent DMPlex is not set up in serial so use it only in parallel
        if self.comm.size > 1:
            # PointSF example:
            # ----------------
            # On rank 0:
            # leaf 37  <-  (1, 12) -> plex point 37 on rank 0 is a copy of rank 1's plex point 12
            # leaf 41  <-  (1, 15) -> plex point 41 on rank 0 is a copy of rank 1's plex point 15
            # ...
            nroots, ilocal, iremote = parent_plex.getPointSF().getGraph()
            vom_cell_owner_ranks = np.full(self._parent_mesh.num_points, self.comm.rank, dtype=IntType)
            vom_cell_owner_indices = np.arange(self._parent_mesh.num_points, dtype=IntType)

            vom_cell_owner_ranks[ilocal] = iremote[:, 0]
            vom_cell_owner_indices[ilocal] = iremote[:, 1]

            owner_ranks_local = vom_cell_owner_ranks[plex_parent_cells_local]
            owner_plex_parent_cells_local = vom_cell_owner_indices[plex_parent_cells_local]

        # Get the global index of each particle in the current version.
        offset = self.comm.exscan(n_owned) or 0  # offset for this rank in global arrays
        global_idxs_local = np.arange(offset, offset + n_owned, dtype=IntType)  # indices for this rank's owned particles in global arrays

        # Keep the position (rank, index) of each VOM cell in the (original) input-ordering VOM
        # Read from the swarm then reorder the values to match the current VOM order
        vom_to_swarm = self._new_to_old_point_numbering[:n_owned]
        with swarm.field("inputrank") as input_ranks, swarm.field("inputindex") as input_indices:
            input_ranks_local = input_ranks.ravel()[vom_to_swarm].copy()
            input_indices_local = input_indices.ravel()[vom_to_swarm].copy()

        # Remove cells from the VOM
        absorbed = (
            np.empty(0, dtype=IntType)
            if absorbed is None
            else np.asarray(absorbed, dtype=IntType)
        )

        survivors = np.ones(n_owned, dtype=bool)
        survivors[absorbed] = False
        n_survivors_local = int(survivors.sum())  # total number of survivors on this rank

        # Mutate the DMSwarm in-place
        # First compact the swarm to the new particles count
        swarm.setLocalSizes(n_survivors_local, 0)

        # Rewrite the swarm's fields using data read from the current VOM topology
        # NOTE: The result is that the mutated swarm's point order now becomes the current VOM order
        cell_id_name = swarm.getCellDMActive().getCellID()  # returns the name of the swarm field that stores each particle's parent cell number (in the old ordering)
        swarm.set_field("DMSwarmPIC_coor", coordinates[survivors])
        swarm.set_field(cell_id_name, owner_plex_parent_cells_local[survivors])
        swarm.set_field("globalindex", global_idxs_local[survivors])
        swarm.set_field("refcoord", reference_coordinates[survivors])
        swarm.set_field("DMSwarm_rank", owner_ranks_local[survivors])
        swarm.set_field("inputrank", input_ranks_local[survivors])
        swarm.set_field("inputindex", input_indices_local[survivors])

        # A particle's old local index is its position in the current VOM's order
        # This is valid since the swarm's been rewritten with data listed in the current VOM's order
        origin = np.column_stack([
            np.full(n_owned, self.comm.rank, dtype=IntType),
            np.arange(n_owned, dtype=IntType)
        ])
        swarm.set_field("migration_origin", origin[survivors])

        # Redistribute particles across ranks
        # TODO: change the swarm's migration type to ``DMSWARM_MIGRATE_BASIC``
        # so that particles are sent to the destination ranks set in ``DMSwarm_rank``.
        # See https://github.com/firedrakeproject/firedrake/issues/5592.
        swarm.migrate(remove_sent_points=True)

        # Convert the received plex cell numbers to Firedrake cell numbers
        with swarm.field(cell_id_name) as swarm_plex_parent_cells:
            plex_parent_cells = swarm_plex_parent_cells.ravel().copy()
            swarm.set_field("parentcellnum", self._parent_mesh._old_to_new_cell_numbering[plex_parent_cells])

        # NOTE: with `remove_sent_points=True`, the previous owning rank deletes its local copy of the particle
        # so each point ends up exactly on one rank.
        # The pointSF of the DMSwarm is therefore empty.
        empty = np.empty(0, dtype=IntType)
        swarm.set_halo_sf(swarm.getLocalSize(), empty, empty)

        # Rebuild the point numbering after swarm migration.
        self._recompute_point_numbering()

        self._topology_version += 1

    def _build_topology_step_sf(self, old_local_size: int) -> PETSc.SF:
        """Create and record the SF for the latest topology change.

        Parameters
        ----------
        old_local_size : int
            Number of VOM cells on this rank before swarm migration.

        Returns
        -------
        PETSc.SF
            SF with the cells of the rebuilt topology as leaves and the cells
            of the previous topology as roots.
        """
        swarm = self.topology_dm

        with swarm.field("migration_origin") as origin:
            remote = origin.ravel().copy()  # (origin rank, origin index) pairs in swarm order (which is the previous VOM's order)
            step_sf = PETSc.SF().create(comm=self.comm)
            # SF: iremote[j] -> ilocal[j]
            # - iremote = (origin rank, origin index) -> old VOM cell on the old rank
            # - ilocal -> new VOM cell
            step_sf.setGraph(old_local_size, self._old_to_new_point_numbering, remote)

        #  The SF stored under key k maps VOM version k-1 (roots) to VOM version k (leaves).
        self._topology_step_sfs[self._topology_version] = step_sf
        return step_sf

    def _rebuild(self, coordinates: np.ndarray, reference_coordinates: np.ndarray, absorbed: ArrayLike | None = None) -> None:
        """Rebuild the vertex-only mesh in-place following a topological change (e.g., a change in the number of particles
        or a redistribution of particles across ranks).

        Parameters
        ----------
        coordinates : numpy.ndarray
            The new physical coordinates of the locally owned points, provided in the current VOM ordering.

        reference_coordinates : numpy.ndarray
            The new reference coordinates of the locally owned points, provided in the current VOM ordering.

        absorbed : :data:`numpy.typing.ArrayLike` | None
            1D array containing the local indices of VOM points to remove.
            Indices are assumed to be in the current (pre-rebuild) VOM ordering.
            By default, no particles are removed.
        """
        self._check_mutation_support()
        old_local_size = self.cells.owned.local_size
        self._migrate_swarm_and_recompute_point_numbering(coordinates, reference_coordinates, absorbed)
        self._build_topology_step_sf(old_local_size)


class MissingPointsBehaviour(enum.Enum):
    IGNORE = "ignore"
    ERROR = "error"
    WARN = "warn"


@PETSc.Log.EventDecorator()
def VertexOnlyMesh(mesh, vertexcoords, reorder=None, missing_points_behaviour='error',
                   tolerance=None, redundant=True, name=None):
    """
    Create a vertex only mesh, immersed in a given mesh, with vertices defined
    by a list of coordinates.

    Parameters
    ----------
    mesh : firedrake.mesh.geometry.MeshGeometry
        The unstructured mesh in which to immerse the vertex only mesh.
    vertexcoords : :data:`numpy.typing.ArrayLike`
        A list of coordinate tuples which defines the vertices.
    reorder : bool | None
        optional flag indicating whether to reorder
        meshes for better cache locality.  If not supplied the
        default value in ``parameters["reorder_meshes"]``
        is used.
    missing_points_behaviour : str
        optional string argument for what to do
        when vertices which are outside of the mesh are discarded. If
        ``'warn'``, will print a warning. If ``'error'`` will raise a
        :class:`~.VertexOnlyMeshMissingPointsError`. If ``'ignore'``, will do
        nothing. Default is ``'error'``.
    tolerance : float | None
        The relative tolerance (i.e. as defined on the reference
        cell) for the distance a point can be from a mesh cell and still be
        considered to be in the cell. Note that this tolerance uses an L1
        distance (aka 'manhattan', 'taxicab' or rectilinear distance) so
        will scale with the dimension of the mesh. The default is the parent
        mesh's ``tolerance`` property. Changing this from default will
        cause the parent mesh's rtree to be rebuilt which can take some
        time.
    redundant : bool
        If True, the mesh will be built using just the vertices
        which are specified on rank 0. If False, the mesh will be built using
        the vertices specified by each rank. Care must be taken when using
        ``redundant = False``: see the note below for more information.
    name : str | None
        Optional name for the new ``VertexOnlyMesh``. If none is
        specified a name will be generated from the parent mesh name.

    Notes
    -----
    .. note::

        The vertex only mesh uses the same communicator as the input ``mesh``.

    .. note::
        When running in parallel with ``redundant = False``, ``vertexcoords``
        will redistribute to the mesh partition where they are located. This
        means that if rank A has ``vertexcoords`` {X} that are not found in the
        mesh cells owned by rank A but are found in the mesh cells owned by
        rank B, then they will be moved to rank B.

    .. note::
        If the same coordinates are supplied more than once, they are always
        assumed to be a new vertex.
    """
    petsctools.cite("nixonhill2023consistent")

    if mesh.topological_dimension == 0:
        raise NotImplementedError(
            "A vertex-only mesh cannot be immersed in a mesh of topological dimension 0."
        )

    if tolerance is None:
        tolerance = mesh.tolerance
    else:
        mesh.tolerance = tolerance

    vertexcoords = np.asarray(vertexcoords, dtype=RealType)

    if reorder is None:
        reorder = parameters["reorder_meshes"]

    gdim = mesh.geometric_dimension
    _, pdim = vertexcoords.shape

    if not np.isclose(np.sum(abs(vertexcoords.imag)), 0):
        raise ValueError("Point coordinates must have zero imaginary part")
    if pdim != gdim:
        raise ValueError(f"Mesh geometric dimension {gdim} must match point list dimension {pdim}")

    swarm, input_ordering_swarm, n_missing_points = _pic_swarm_in_mesh(
        mesh, vertexcoords, tolerance=tolerance, redundant=redundant
    )

    missing_points_behaviour = MissingPointsBehaviour(missing_points_behaviour)
    if missing_points_behaviour != MissingPointsBehaviour.IGNORE:
        n_missing_points_global = mesh.comm.allreduce(n_missing_points, op=MPI.SUM)
        if n_missing_points_global:
            error = VertexOnlyMeshMissingPointsError(n_missing_points_global)
            if missing_points_behaviour == MissingPointsBehaviour.ERROR:
                raise error
            elif missing_points_behaviour == MissingPointsBehaviour.WARN:
                from warnings import warn
                warn(str(error))
            else:
                raise ValueError("missing_points_behaviour must be IGNORE, ERROR or WARN")

    name = name if name is not None else mesh.name + "_immersed_vom"
    swarm.setName(_generate_default_mesh_topology_name(name))
    input_ordering_swarm.setName(_generate_default_mesh_topology_name(name) + "_input_ordering")

    topology = VertexOnlyMeshTopology(
        swarm,
        mesh.topology,
        name=swarm.getName(),
        reorder=reorder,
        input_ordering_swarm=input_ordering_swarm,
    )
    vmesh_out = make_vom_from_vom_topology(topology, name, tolerance)
    vmesh_out._parent_mesh = mesh

    return vmesh_out


class VertexOnlyMeshSF:
    """A PETSc.SF to use for VertexOnlyMesh. Provides convenience
    methods of constructing and broadcasting/reducing using a star forest."""

    def __init__(self, sf: PETSc.SF) -> None:
        if not isinstance(sf, PETSc.SF):
            raise TypeError(f"`sf` must be a `PETSc.SF`, not a {type(sf).__name__}")

        self.sf = sf

    @cached_property
    def graph(self) -> tuple[int, np.ndarray, np.ndarray]:
        """Return the graph defining the star forest."""
        nroots, ilocal, iremote = self.sf.getGraph()
        ilocal.setflags(write=False)
        iremote.setflags(write=False)
        return nroots, ilocal, iremote

    @property
    def nroots(self) -> int:
        """Return the number of root vertices on this rank."""
        return self.graph[0]

    @property
    def leaf_indices(self) -> np.ndarray:
        """Return local indices into the leafdata buffer."""
        return self.graph[1]

    @property
    def remote(self) -> np.ndarray:
        """Return the remote array defining the connectivity of the star forest.
        These are (rank, index) pairs determining the root associated with each leaf.
        """
        return self.graph[2]

    @property
    def nleaves(self) -> int:
        """Return the number of leaves, equal to len(self.leaf_indices)."""
        return len(self.leaf_indices)

    @property
    def input_ranks(self) -> np.ndarray:
        """Return MPI ranks owning the corresponding roots."""
        return self.remote[:, 0]

    @property
    def input_indices(self) -> np.ndarray:
        """Return indices of the input roots, local to `self.input_ranks`."""
        return self.remote[:, 1]

    @cached_property
    def leaf_buffer_size(self) -> int:
        """Return the length required for a buffer for broadcasting to leaves."""
        # implemented here since petsc4py doesn't expose `PetscSFGetLeafRange`.
        return 0 if self.nleaves == 0 else int(self.leaf_indices.max()) + 1

    @classmethod
    @PETSc.Log.EventDecorator()
    def candidate_sf(cls, parent_mesh: MeshGeometry, root_coordinates: np.ndarray) -> "VertexOnlyMeshSF":
        """Return the candidate star forest used for embedding a VertexOnlyMesh.
        This is star forest which maps input coordinates (the `root_coordinates`)
        to candidate points on MPI ranks determined by the parent mesh's partition R-tree.

        Parameters
        ----------
        parent_mesh : firedrake.mesh.geometry.MeshGeometry
            The parent mesh of the VertexOnlyMesh.
        root_coordinates : numpy.ndarray
            The coordinates of the input points.
        """
        root_coordinates = np.asarray(
            root_coordinates.real,
            dtype=np.float64,
            order="C",
        )
        remote = rtree.discover_remote_roots(
            parent_mesh.partition_rtree,
            root_coordinates,
            parent_mesh.comm,
        )
        sf = PETSc.SF().create(comm=parent_mesh.comm)
        sf.setGraph(len(root_coordinates), None, remote)

        return cls(sf)

    @contextmanager
    def _mpi_unit(self, values: np.ndarray):
        item_count = np.prod(values.shape[1:])

        try:
            base_type = MPI._typedict[values.dtype.char]
        except KeyError:
            base_type = MPI.BYTE
            item_count *= values.dtype.itemsize

        if item_count == 1:
            # No need to create contiguous unit
            # freeing is handled automatically
            yield base_type
            return

        unit = base_type.Create_contiguous(item_count)
        unit.Commit()
        try:
            yield unit
        finally:
            unit.Free()

    def _check_arrays(
        self,
        root_values: np.ndarray,
        leaf_values: np.ndarray,
    ) -> None:
        if root_values.shape[0] != self.nroots:
            raise ValueError("Number of root values does not match number of roots in the SF.")
        if not root_values.flags.c_contiguous:
            raise ValueError("`root_values` must have row-major ordering, do not pass a transposed view")
        if leaf_values.shape[0] < self.leaf_buffer_size:
            raise ValueError("Leaf array is too small for the SF leaf indices.")
        if leaf_values.shape[1:] != root_values.shape[1:]:
            raise ValueError("`leaf_values` shape does not match `root_values`.")
        if leaf_values.dtype != root_values.dtype:
            raise TypeError("`leaf_values` dtype does not match `root_values`.")
        if not leaf_values.flags.c_contiguous:
            raise ValueError("`leaf_values` must have row-major ordering, do not pass a transposed view")

    def broadcast(
        self,
        root_values: np.ndarray,
        leaf_values: np.ndarray | None = None,
        op: MPI.Op = MPI.REPLACE,
    ) -> np.ndarray:
        if leaf_values is None:
            leaf_shape = (self.leaf_buffer_size,) + root_values.shape[1:]
            leaf_values = np.empty(leaf_shape, dtype=root_values.dtype)

        self._check_arrays(root_values, leaf_values)

        with self._mpi_unit(root_values) as unit:
            self.sf.bcastBegin(unit, root_values, leaf_values, op)
            self.sf.bcastEnd(unit, root_values, leaf_values, op)
        return leaf_values

    def reduce(
        self,
        leaf_values: np.ndarray,
        root_values: np.ndarray,
        op: MPI.Op = MPI.REPLACE,
    ) -> np.ndarray:
        self._check_arrays(root_values, leaf_values)

        with self._mpi_unit(root_values) as unit:
            self.sf.reduceBegin(unit, leaf_values, root_values, op)
            self.sf.reduceEnd(unit, leaf_values, root_values, op)
        return root_values

    def create_embedded_leaf_sf(
        self,
        mask: np.ndarray,
    ) -> "VertexOnlyMeshSF":
        if mask.shape != (self.nleaves,):
            raise ValueError("mask must contain one entry per leaf")
        selected_leaf_indices = self.leaf_indices[mask]
        return type(self)(self.sf.createEmbeddedLeafSF(selected_leaf_indices))


class FiredrakeDMSwarm(PETSc.DMSwarm):
    """A DMSwarm for use with :func:`VertexOnlyMesh`. This class provides
    convenience methods for creating the swarm, and accessing fields defined
    on the swarm.
    """
    @classmethod
    def from_fields(
        cls,
        cell_dm: PETSc.DM,
        gdim: int,
        fields: dict[str, np.ndarray],
    ) -> "FiredrakeDMSwarm":
        """Create a Firedrake DMSwarm and populate its fields from numpy arrays.

        Parameters
        ----------
        cell_dm : petsc4py.PETSc.DM
            The PETSc DM containing the cells in which the swarm is embedded.
        gdim : int
            The geometric dimension of the embedding mesh.
        fields : dict[str, numpy.ndarray]
            Fields to register on the DMSwarm. Size and dtype is determined
            automatically from the arrays.

        Returns
        -------
        FiredrakeDMSwarm
            The swarm with all supplied field values copied into it.
        """
        swarm = cls()
        PETSc.DMSwarm.create(swarm, comm=cell_dm.comm)

        swarm.setDimension(gdim)
        swarm.setCoordinateDim(gdim)
        swarm.setCellDM(cell_dm)
        if not isinstance(cell_dm, PETSc.DMSwarm):
            swarm.setType(PETSc.DMSwarm.Type.PIC)

        # PETSc registers these fields automatically when creating a DMSWarm, so skip
        # registering them here.
        builtin_fields = {"DMSwarmPIC_coor", "DMSwarm_rank", f"{cell_dm.getName()}_cellid"}
        for name, values in fields.items():
            if name not in builtin_fields:
                size = int(np.prod(values.shape[1:]))
                swarm.registerField(name, size, dtype=values.dtype)

        swarm.finalizeFieldRegister()
        swarm.setLocalSizes(len(fields["DMSwarmPIC_coor"]), -1)
        for name, values in fields.items():
            swarm.set_field(name, values)
        return swarm

    def set_halo_sf(
        self,
        n_owned: int,
        owner_ranks: np.ndarray,
        owner_indices: np.ndarray,
    ) -> None:
        """Set the point SF connecting halo points to their owners.

        Parameters
        ----------
        n_owned : int
            Number of owned points, which precede halo points in the swarm.
        owner_ranks : numpy.ndarray
            Owning MPI rank for each halo point.
        owner_indices : numpy.ndarray
            Local index on the owning rank for each halo point.
        """
        npoints = self.getLocalSize()
        local = np.arange(n_owned, npoints, dtype=IntType)
        remote = np.empty((len(owner_ranks), 2), dtype=IntType)
        remote[:, 0] = owner_ranks
        remote[:, 1] = owner_indices

        sf = self.getPointSF()
        sf.setGraph(npoints, local, remote)
        self.setPointSF(sf)

    @contextmanager
    def field(self, name: str) -> Generator[np.ndarray]:
        """Yield a field on the DMSwarm.

        Parameters
        ----------
        name : str
            The name of the field to access.

        Yields
        ------
        numpy.ndarray
            The field as a NumPy array. The array and views derived from it
            must not be used after leaving the context.
        """
        # petsc4py will error if you try to access an active field without first restoring it.
        values = self.getField(name)
        try:
            yield values
        finally:
            self.restoreField(name)

    def set_field(self, name: str, values: np.ndarray) -> None:
        """Set the values of a DMSwarm field.

        Parameters
        ----------
        name : str
            Name of the field.
        values : numpy.ndarray
            Values to copy into the field.
        """
        with self.field(name) as field:
            field[...] = np.asarray(values).reshape(field.shape)

    def getDepthStratum(self, dimension: int) -> tuple[int, int]:
        assert dimension == 0
        return (0, self.getLocalSize())

    def getHeightStratum(self, dimension: int) -> tuple[int, int]:
        return self.getDepthStratum(dimension)

    def getTransitiveClosure(self, point: int) -> tuple[np.ndarray, np.ndarray]:
        return (np.asarray([point], dtype=IntType), [0])

    def getChart(self):
        return self.getDepthStratum(0)


@PETSc.Log.EventDecorator()
def _pic_swarm_in_mesh(
    parent_mesh: MeshGeometry,
    coords: np.ndarray,
    fields: Sequence[tuple] = (),
    tolerance: float | None = None,
    redundant: bool = True,
) -> tuple[FiredrakeDMSwarm, FiredrakeDMSwarm, int]:
    """Create the immersed and input-ordering DMSwarms of the given `coords` in
    the `parent_mesh`.

    Parameters
    ----------
    parent_mesh : firedrake.mesh.geometry.MeshGeometry
        The mesh in which to immerse the points.
    coords : numpy.ndarray
        Point coordinates with shape ``(npoints, gdim)``.
    fields : collections.abc.Sequence[tuple]
        Additional ``(name, block_size, dtype)`` fields to register on the
        distributed swarm.
    tolerance : float | None
        Reference-cell tolerance used when locating points.
    redundant : bool
        If true, use only the coordinates supplied on MPI rank zero.

    Returns
    -------
    FiredrakeDMSwarm
        The swarm distributed according to the parent mesh.
    FiredrakeDMSwarm
        A swarm preserving the input rank and point ordering, including
        points not found in the parent mesh.
    int
        Number of input points not found in the parent mesh on this rank.

    Notes
    -----
    The input-ordering swarm uses the distributed swarm's PETSc DM as its
    CellDM. Its cell IDs are therefore local indices into the distributed
    swarm rather than parent-mesh cell numbers.
    """

    if tolerance is None:
        tolerance = parent_mesh.tolerance
    else:
        parent_mesh.tolerance = tolerance

    coords = np.asarray(coords, dtype=RealType)
    gdim = parent_mesh.geometric_dimension
    # in the redundant=True case we discard all the points not on rank zero
    # TODO: Here rank 0 queries the partition rtree while all other ranks wait.
    # We should load balance this by scattering chunks from rank 0 to all other ranks.
    # This would change the semantics of the input-ordering, however, so we would
    # need a 'work-to-input' SF which we would compose with the candidate SF.
    if redundant and parent_mesh.comm.rank != 0:
        coords = np.empty((0, gdim), dtype=RealType)

    (
        winner_sf,
        winner_cells,
        winner_ref_coords,
        winner_ranks,
        parent_cell_nums,
        reference_coords,
        physical_coords,
    ) = _parent_mesh_embedding(
        parent_mesh,
        coords,
        tolerance,
    )

    nroots = len(winner_cells)
    missing_roots = winner_ranks == -1
    n_missing_points = int(np.count_nonzero(missing_roots))
    input_owner_ranks = np.where(
        missing_roots, parent_mesh.comm.size + 1, winner_ranks
    )  # missing points receive an invalid rank

    # assign global indices
    start_idx = parent_mesh.comm.exscan(nroots) or 0
    global_idxs = start_idx + np.arange(nroots, dtype=IntType)
    global_idxs_leaves = winner_sf.broadcast(global_idxs)[winner_sf.leaf_indices]

    n_owned = winner_sf.nleaves
    cell_numbers = parent_cell_nums
    # convert firedrake local cell numbering into DMPlex numbering
    cell_ids = parent_mesh._new_to_old_cell_numbering[cell_numbers]

    # Create and populate the immersed DMSwarm.
    cell_dm = parent_mesh.topology.topology_dm
    swarm_fields = {
        "DMSwarmPIC_coor": physical_coords,
        f"{cell_dm.getName()}_cellid": cell_ids,  # Stores DMPlex numbering
        "parentcellnum": parent_cell_nums,  # Stores firedrake cell numbering
        "refcoord": reference_coords,
        "globalindex": global_idxs_leaves,
        "DMSwarm_rank": np.full(n_owned, parent_mesh.comm.rank, dtype=IntType),
        "inputrank": winner_sf.input_ranks.astype(IntType),
        "inputindex": winner_sf.input_indices.astype(IntType),
        "migration_origin": np.column_stack([
            np.full(n_owned, parent_mesh.comm.rank, dtype=IntType),
            np.arange(n_owned, dtype=IntType)
        ])  # Stores the pair (origin rank, origin local index) of each particle in the previous topology
    }
    for name, size, dtype in fields:
        swarm_fields[name] = np.empty((n_owned, size), dtype=dtype)
    swarm = FiredrakeDMSwarm.from_fields(cell_dm, gdim, swarm_fields)

    # The distributed swarm contains owned points only.
    empty = np.empty(0, dtype=IntType)
    swarm.set_halo_sf(n_owned, empty, empty)

    # Send each winner's local swarm index to its input root.
    # The input-ordering swarm uses these as cell IDs into the distributed swarm.
    winner_swarm_idx_buf = np.full(winner_sf.leaf_buffer_size, -1, dtype=IntType)
    winner_swarm_idx_buf[winner_sf.leaf_indices] = np.arange(n_owned, dtype=IntType)
    winner_swarm_idx_roots = np.full(nroots, -1, dtype=IntType)
    winner_sf.reduce(winner_swarm_idx_buf, winner_swarm_idx_roots, op=MPI.MAX)

    # Create the corresponding input-ordering swarm.
    input_fields = {
        "DMSwarmPIC_coor": coords,
        f"{swarm.getName()}_cellid": winner_swarm_idx_roots,
        "parentcellnum": winner_cells,
        "refcoord": winner_ref_coords,
        "globalindex": global_idxs,
        "DMSwarm_rank": input_owner_ranks.astype(IntType),
        "inputrank": np.full(nroots, parent_mesh.comm.rank, dtype=IntType),
        "inputindex": np.arange(nroots, dtype=IntType),
    }
    original_ordering_swarm = FiredrakeDMSwarm.from_fields(swarm, gdim, input_fields)
    original_ordering_swarm.set_halo_sf(nroots, empty, empty)
    return swarm, original_ordering_swarm, n_missing_points


@PETSc.Log.EventDecorator()
def _parent_mesh_embedding(
    parent_mesh,
    coords,
    tolerance,
):
    """Find the parent mesh cells containing the given coordinates.

    Uses a distributed R-tree to identify candidate ranks for each point,
    then assigns owning cells using sparse communication.

    Parameters
    ----------
    parent_mesh : firedrake.mesh.geometry.MeshGeometry
        The parent mesh to embed in.
    coords : numpy.ndarray
        The coordinates to embed, of shape `(npoints, dim)`.
    tolerance : float
        The relative tolerance (i.e. as defined on the reference cell) for the
        distance a point can be from a cell and still be considered to be in
        the cell. Note that this tolerance uses an L1
        distance (aka 'manhattan', 'taxicab' or rectilinear distance) so
        will scale with the dimension of the mesh. The default is the parent
        mesh's `tolerance` property. Changing this from default will
        cause the parent mesh's rtree to be rebuilt which can take some
        time.

    Returns
    -------
    winner_sf : firedrake.mesh.vertexonly.VertexOnlyMeshSF
        The star forest connecting each located root point to its unique winning
        leaf on the rank owning the selected parent cell.
    winner_cells : numpy.ndarray
        An array of shape `(nroots,)` containing the Firedrake cell number on
        the winner rank for each root point. -1 for missing points.
    winner_ref_coords : numpy.ndarray
        An array of shape `(nroots, ref_dim)`, containing the reference
        coordinates inside the winner cell of each point. NaN for missing points.
    winner_ranks : numpy.ndarray
        An array of shape `(nroots,)` containing the MPI ranks that own the winning
        cells for each point. -1 for missing points.
    parent_cell_nums : numpy.ndarray
        Firedrake parent cell numbers for the embedded leaves.
    reference_coords : numpy.ndarray
        Reference coordinates for the embedded leaves.
    physical_coords : numpy.ndarray
        Physical coordinates for the winning leaves.
    """
    # `candidate_sf` is a star forest where each root is an input point,
    # and its leaves are candidate points on ranks which may own the point
    candidate_sf = VertexOnlyMeshSF.candidate_sf(parent_mesh, coords)
    nroots = candidate_sf.nroots  # nroots == coords.shape[0]

    # send coords to the candidates, and locate each candidate point
    coords = candidate_sf.broadcast(coords)
    parent_cell_nums, ref_coords, ref_cell_dists = (
        parent_mesh.locate_cells_ref_coords_and_dists(coords, tolerance)
    )
    # Immersed manifold case: the reference coords have an extra dimension we can safely drop
    if parent_mesh.geometric_dimension > parent_mesh.topological_dimension:
        ref_coords = np.ascontiguousarray(ref_coords[:, :parent_mesh.topological_dimension])

    # Keep candidates which are found in a cell locally.
    keep = parent_cell_nums != -1
    # Keep candidates which attain the minimum L1 distance.
    # TODO: try packing these next two reductions into (distance, -owner_rank) and reduce with MPI.MINLOC
    root_distance_min = np.full(nroots, np.inf, dtype=RealType)
    candidate_sf.reduce(
        np.where(keep, ref_cell_dists, np.inf),
        root_distance_min,
        op=MPI.MIN,
    )
    keep &= ref_cell_dists == candidate_sf.broadcast(root_distance_min)

    # Multiple ranks may own cells at the minimum distance.
    # Break ties by choosing the highest rank.
    winner_ranks = np.full(nroots, -1, dtype=IntType)
    candidate_sf.reduce(
        np.where(keep, parent_mesh.comm.rank, -1).astype(IntType),
        winner_ranks,
        op=MPI.MAX,
    )
    keep &= parent_mesh.comm.rank == candidate_sf.broadcast(winner_ranks)

    # This SF maps every located root to its unique winning owned leaf.
    winner_sf = candidate_sf.create_embedded_leaf_sf(keep)

    # send winning cell number and ref coords to roots
    # TODO: Fuse these into a single reduction.
    winner_cells = np.full(nroots, -1, dtype=IntType)
    winner_sf.reduce(parent_cell_nums, winner_cells)

    winner_ref_coords = np.full((nroots, ref_coords.shape[1]), np.nan, dtype=RealType)
    winner_sf.reduce(ref_coords, winner_ref_coords)

    return (
        winner_sf,
        winner_cells,
        winner_ref_coords,
        winner_ranks,
        parent_cell_nums[winner_sf.leaf_indices],
        ref_coords[winner_sf.leaf_indices],
        coords[winner_sf.leaf_indices],
    )


@PETSc.Log.EventDecorator()
def make_vom_from_vom_topology(topology, name, tolerance=0.5):
    """Make `VertexOnlyMesh` from a mesh topology.

    Parameters
    ----------
    topology : firedrake.mesh.vertexonly.VertexOnlyMeshTopology
        The `VertexOnlyMeshTopology`.
    name : str
        The name of the mesh.
    tolerance : numbers.Number
        The tolerance; see `Mesh`.

    Returns
    -------
    MeshGeometry
        The mesh.

    """
    import firedrake.functionspaceimpl as functionspaceimpl
    import firedrake.functionspace as functionspace
    import firedrake.function as function

    gdim = topology.topology_dm.getCoordinateDim()
    cell = topology.ufl_cell()
    element = finat.ufl.VectorElement("DG", cell, 0, dim=gdim)
    coords = coordinates_from_topology(topology, element)
    vmesh = MeshGeometry(coords)
    vmesh.name = name
    vmesh._tolerance = tolerance

    # Save vertex reference coordinate (within reference cell) in function
    parent_tdim = topology._parent_mesh.ufl_cell().topological_dimension
    if parent_tdim > 0:
        reference_coordinates_fs = functionspace.VectorFunctionSpace(topology, "DG", 0, dim=parent_tdim)
        reference_coordinates_data = dmcommon.reordered_coords(topology.topology_dm, reference_coordinates_fs.dm.getLocalSection(),
                                                               (topology.num_vertices(), parent_tdim),
                                                               reference_coord=True)
        reference_coordinates = function.CoordinatelessFunction(reference_coordinates_fs, name=_generate_default_mesh_reference_coordinates_name(name))
        reference_coordinates.dat.data_wo_with_halos[...] = reference_coordinates_data
        refCoordV = functionspaceimpl.WithGeometry(reference_coordinates_fs, vmesh)
        vmesh.reference_coordinates = function.Function(refCoordV, val=reference_coordinates)
    else:
        # We can't do this in 0D so leave it undefined.
        # NOTE: We only hit this case when creating the input-ordering VOM.
        vmesh.reference_coordinates = None
    return vmesh


def _generate_default_mesh_reference_coordinates_name(name):
    """Generate the default mesh reference coordinates name from the mesh name.

    Parameters
    ----------
    name : str
        the mesh name.

    Returns
    -------
    str
        the default mesh reference coordinates name.
    """
    return "_".join([name, "reference_coordinates"])
