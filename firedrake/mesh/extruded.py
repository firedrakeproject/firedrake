from __future__ import annotations

from collections import defaultdict
from functools import cached_property
import numbers
from typing import Literal

import finat.ufl
from immutabledict import immutabledict as idict
import numpy as np
import petsctools
import pyop3 as op3
from pyop3.cache import cached_method
from pyop3.mpi import MPI
import ufl

from firedrake import extrusion_utils as eutils, utils
from firedrake.cython import dmcommon
from firedrake.petsc import PETSc
from firedrake.utils import IntType
from firedrake.mesh.geometry import MeshGeometry, _generate_default_mesh_coordinates_name, make_mesh_from_coordinates
from firedrake.mesh.topology import MeshTopology
from firedrake.mesh.vertexonly import VertexOnlyMeshTopology


class ExtrudedMeshTopology(MeshTopology):
    """Representation of an extruded mesh topology."""

    extruded = True

    @PETSc.Log.EventDecorator()
    def __init__(self, mesh, layers, periodic=False, name=None):
        """Build an extruded mesh topology from an input mesh topology

        :arg mesh:           the unstructured base mesh topology
        :arg layers:         number of occurence of base layer in the "vertical" direction.
        :arg periodic:       the flag for periodic extrusion; if True, only constant layer extrusion is allowed.
        :arg name:           optional name of the extruded mesh topology.
        """

        # TODO: refactor to call super().__init__

        # Set this before any versioned cache is read. It can be removed once super().__init__ is called.
        self._topology_version = 0

        petsctools.cite("McRae2016")
        petsctools.cite("Bercea2016")

        if not isinstance(layers, numbers.Integral):
            raise TypeError("Variable layer extrusion is no longer supported")

        if isinstance(mesh.topology, VertexOnlyMeshTopology):
            raise NotImplementedError("Extrusion not implemented for VertexOnlyMeshTopology")

        self._base_mesh = mesh
        self.layers = layers
        self.user_comm = mesh.comm
        if name is not None and name == mesh.name:
            raise ValueError("Extruded mesh topology and base mesh topology can not have the same name")
        self.name = name if name is not None else mesh.name + "_extruded"

        # TODO: These attributes are copied so that FunctionSpaceBase can
        # access them directly.  Eventually we would want a better refactoring
        # of responsibilities between mesh and function space.
        # self.topology_dm = mesh.topology_dm
        base_dm = mesh.topology_dm.clone()
        topology_dm, extr_to_base_pt, extr_to_off = dmcommon.extrude_mesh(base_dm, layers-1, 666, periodic=periodic)
        topology_dm.setName(self.name)

        self.topology_dm = topology_dm
        self._extruded_to_base_point_map = extr_to_base_pt
        self._extruded_to_offset_map = extr_to_off
        r"The PETSc DM representation of the mesh topology."
        self._did_reordering = mesh._did_reordering
        self._distribution_parameters = mesh._distribution_parameters
        self._subsets = {}
        self.periodic = periodic
        # submesh
        self.submesh_parent = None

        # To get the right facet orientation for periodic extrusion we have to
        # invert the support for the periodic horizontal facet
        if periodic:
            for p in self._entity_dm_indices("exterior_facet_bottom"):
                support = self.topology_dm.getSupport(p)
                assert len(support) == 2
                self.topology_dm.setSupport(p, support[::-1])

        self.topology_dm.createLabel("exterior_facets_top")
        self.topology_dm.getLabel("exterior_facets_top").setStratumIS(
            1, _make_is_general(self._entity_dm_indices("exterior_facet_top"))
        )
        self.topology_dm.createLabel("exterior_facets_bottom")
        self.topology_dm.getLabel("exterior_facets_bottom").setStratumIS(
            1, _make_is_general(self._entity_dm_indices("exterior_facet_bottom"))
        )
        dmcommon.complete_facet_labels(self.topology_dm)

        # A cache of shared function space data on this mesh, we need to
        # set this here because ExtrudedMeshTopology doesn't call
        # AbstractMeshTopology.__init__
        self._shared_data_cache = defaultdict(dict)
        self._max_work_functions = {}

        # needed because we don't call super().__init__
        self._uid = f"mesh_{next(self.counter)}"

    @cached_property
    def _ufl_cell(self):
        return ufl.TensorProductCell(self._base_mesh.ufl_cell(), ufl.interval)

    @cached_property
    def _ufl_mesh(self):
        cell = self._ufl_cell
        return ufl.Mesh(finat.ufl.VectorElement("Lagrange", cell, 1, dim=cell.topological_dimension))

    @property
    def dm_cell_types(self):
        """All DM.PolytopeTypes of cells in the mesh."""
        raise NotImplementedError("'dm_cell_types' is not implemented for ExtrudedMeshTopology")

    @cached_property
    def flat_points(self):
        n_extr_cells = int(self.layers) - 1

        column_height = 2 * n_extr_cells
        if not self.periodic:
            column_height += 1

        base_mesh_axis = self._base_mesh.flat_points
        npoints = base_mesh_axis.component.local_size * column_height

        point_sf = self.point_sf.sf
        point_sf_renum = op3.sf.renumber_petsc_sf(point_sf, self._new_to_old_point_numbering)
        point_sf_renum = op3.StarForest(point_sf_renum, self.comm)

        return op3.Axis(
            [op3.AxisComponent(npoints, sf=point_sf_renum)],
            label="mesh",
        )

    @property
    def cell_label(self):
        return (self._base_mesh.cell_label, 1)

    @property
    def facet_label(self):
        raise TypeError("Extruded meshes do not have a unique facet label")

    @property
    def facet_horiz_label(self):
        return (self._base_mesh.cell_label, 0)

    @property
    def facet_vert_label(self):
        return (self._base_mesh.facet_label, 1)

    @property
    def edge_label(self):
        raise NotImplementedError

    @property
    def vertex_label(self) -> tuple:
        return (self._base_mesh.vertex_label, 0)

    def num_cells(self) -> int:
        nlayers = int(self.layers) - 1
        return self._base_mesh.num_cells() * nlayers

    def num_facets(self) -> int:
        raise TypeError

    def num_faces(self):
        raise TypeError

    def num_edges(self):
        raise TypeError

    def num_vertices(self):
        nlayers = int(self.layers) - 1
        return self._base_mesh.num_vertices() * (nlayers+1)

    @cached_property
    def _new_to_old_point_numbering(self) -> PETSc.IS:
        return utils.invert(self._old_to_new_point_numbering)

    @cached_property
    def _old_to_new_point_numbering(self) -> np.ndarray:
        """
        Consider

              x-----x-----x
              2  0  3  1  4
             (1  0  2  3  4)   going to

        When we extrude it will have the following numbering:

              5--2--8-11-14
              |     |     |
              4  1  7 10 13
              |     |     |
              3--0--6--9-12

        whilst the DMPlex will think it is:

              3--9--5-11--7
              |     |     |
             12  0 13  1 14
              |     |     |
              2--8--4-10--6

        (To see this recall that points are numbered cells then vertices then edges.)

        """
        # we always have 2n+1 entities when we extrude
        base_indices = self._base_mesh._old_to_new_point_numbering

        return dmcommon.extrude_point_numbering(
            self.topology_dm,
            self._base_mesh.topology_dm,
            base_indices,
            self.layers-1,
            self.periodic,
            self._extruded_to_base_point_map,
            self._extruded_to_offset_map,
        )

    @cached_method()
    def _dim_indices_renum(self, dim):
        # First get the indices of the right entity type. This is more complicated
        # for extruded meshes because the different facet types are not natively
        # distinguished.
        base_dim_label = self.topology_dm.getLabel("base_dim")

        base_dim, extr_dim = dim

        # Get all points that were originally a vertex, say
        dm_idxs = utils.safe_is(base_dim_label.getStratumIS(base_dim)).indices

        # Filter out the extruded dimension that we don't want
        p_start, p_end = self.topology_dm.getDepthStratum(base_dim+extr_dim)
        dm_idxs = dm_idxs[np.logical_and(p_start <= dm_idxs, dm_idxs < p_end)]
        # Finally do the renumbering
        return utils.readonly(
            np.sort(self._old_to_new_point_numbering[dm_idxs])
        )

    @property
    def _plex_strata_ordering(self):
        return tuple(
            (base_dim, extr_dim)
            for base_dim in self._base_mesh._plex_strata_ordering
            for extr_dim in range(2)
        )

    @cached_property
    def entity_orientations(self):
        # As an example, consider extruding a single-cell interval mesh:
        #
        #     x-----x-----x
        #    o1    o3    o2
        #
        # where 'o1', 'o2', and 'o3' are the orientations of the points in the
        # cell closure. Note that we are ignoring the fact that vertices only
        # have a single orientation.
        #
        # If we extrude this mesh once then we have a new cell with the following
        # orientations:
        #
        #    o1    o3    o2
        #     x-----------x
        #     |           |
        #  o1 |    o3     | o2
        #     |           |
        #     x-----------x
        #    o1    o3    o2
        #
        # The base mesh here has 'entity_orientations' as [o1, o2, o3] but we
        # need the extruded counterpart which looks like:
        #
        #     [ o1, o1, o2, o2 | o1, o2 | o3, o3 |  o3 ]
        #           (0, 0)       (0, 1)   (1, 0)  (1, 1)
        orientationss = []
        base_closure_sizes = self._base_mesh._closure_sizes[self._base_mesh.cell_label]
        base_orientations = self._base_mesh.entity_orientations
        start = 0
        for base_dim, closure_size in base_closure_sizes.items():
            base_entity_selector = slice(start, start+closure_size)

            vert_orientations = (
                np.repeat(base_orientations[:, base_entity_selector], 2).reshape((-1, closure_size*2))
            )
            edge_orientations = base_orientations[:, base_entity_selector]
            orientationss.extend([vert_orientations, edge_orientations])

            start += closure_size
        orientationss = np.concatenate(orientationss, axis=1)

        # We now have the orientation for a single extruded cell, now blow this
        # up for the whole column
        return np.repeat(orientationss, self.layers-1, axis=0)

    # {{{ facet iteration

    @cached_property
    def exterior_facets_top(self) -> op3.IndexedAxisTree:
        return self._entity_axes("exterior_facet_top")

    @cached_property
    def exterior_facets_bottom(self) -> op3.IndexedAxisTree:
        return self._entity_axes("exterior_facet_bottom")

    @cached_property
    def exterior_facets_vert(self) -> op3.IndexedAxisTree:
        return self._entity_axes("exterior_facet_vert")

    @cached_property
    def interior_facets_horiz(self) -> op3.IndexedAxisTree:
        return self._entity_axes("interior_facet_horiz")

    @cached_property
    def interior_facets_vert(self) -> op3.IndexedAxisTree:
        return self._entity_axes("interior_facet_vert")

    # }}}

    @cached_property
    def _plex_closures(self) -> tuple[np.ndarray, ...]:
        raise NotImplementedError

    @cached_property
    def _plex_closures_renumbered(self) -> tuple[np.ndarray, ...]:
        raise NotImplementedError

    @cached_property
    def _plex_closures_localized(self) -> tuple[tuple[np.ndarray, ...], ...]:
        raise NotImplementedError

    @cached_property
    def _fiat_cell_closures(self) -> np.ndarray:
        assert False, "not needed for extruded meshes"

    @cached_property
    def _fiat_cell_closures_renumbered(self) -> np.ndarray:
        assert False, "not needed for extruded meshes"

    # TODO: I think I should be able to avoid a lot of this if the base closure ordering can be expressed as a permutation
    @cached_property
    def _fiat_cell_closures_localized(self) -> tuple[np.ndarray, ...]:
        nlayers = int(self.layers) - 1

        closures = {}
        for base_dest_dim in range(self._base_mesh.dimension+1):
            base_closures = self._base_mesh._fiat_cell_closures_localized[base_dest_dim]
            for extr_dest_dim in range(2):
                dest_dim = (base_dest_dim, extr_dest_dim)
                closure_size = self._closure_sizes[self.cell_label][dest_dim]

                n_base_cells = base_closures.shape[0]  # always the same
                idxs = np.empty((n_base_cells, nlayers, closure_size), dtype=base_closures.dtype)

                num_extr_pts = nlayers+1 if extr_dest_dim == 0 else nlayers
                if self.periodic and extr_dest_dim == 0:
                    real_column_height = num_extr_pts - 1
                else:
                    real_column_height = num_extr_pts

                if extr_dest_dim == 0:
                    # 'vertex' extrusion, twice as many points in the closure
                    for ci in range(n_base_cells):
                        for j in range(nlayers):
                            for k in range(base_closures.shape[1]):
                                idxs[ci, j, 2*k] = base_closures[ci, k] * real_column_height + j
                                idxs[ci, j, 2*k+1] = base_closures[ci, k] * real_column_height + ((j + 1) % real_column_height)
                else:
                    # 'edge' extrusion, only one point in the closure
                    for ci in range(n_base_cells):
                        for j in range(nlayers):
                            # for k in range(closure_size):
                            for k in range(base_closures.shape[1]):
                                idxs[ci, j, k] = base_closures[ci, k] * num_extr_pts + j
                closures[dest_dim] = idxs.reshape((-1, closure_size))
        return closures

    @cached_property
    def extr_cell_to_base_cell_map(self) -> op3.Map:
        """Return the map from extruded cells to cells of the base mesh."""
        base_cell_nums = np.arange(
            self._base_mesh.cells.local_size, dtype=IntType
        )
        extr_base_cell_nums = base_cell_nums.repeat(self.layers-1)

        dest_axis = self._base_mesh._uid
        dest_stratum = self._base_mesh.cell_label

        map_axes = op3.AxisTree.from_iterable([
            self.cells.root, op3.Axis(1, "extr_cell_base_cell")
        ])
        dat = op3.Dat(map_axes, data=extr_base_cell_nums)
        map_cpt = op3.TabulatedMapComponent(dest_axis, dest_stratum, dat, label=None)

        connectivity = {idict({self._uid: self.cell_label}): [[map_cpt]]}

        # In serial there is no need to differentiate between owned and owned+ghost
        if self.comm.size > 1:
            owned_map_axes = op3.AxisTree.from_iterable([
                self.cells.owned.root, op3.Axis(1, "extr_cell_base_cell")
            ])
            owned_dat = op3.Dat(owned_map_axes, data=dat.data_ro.copy())
            owned_map_cpt = op3.TabulatedMapComponent(dest_axis, dest_stratum, owned_dat, label=None)
            connectivity[idict({f"{self._uid}_owned": self.cell_label})] = [[owned_map_cpt]]

        # TODO: This could be a ScalarMap
        return op3.Map(connectivity)

    def make_dofs_per_plex_entity(self, entity_dofs):
        """Returns the number of DoFs per plex entity for each stratum,
        i.e. [#dofs / plex vertices, #dofs / plex edges, ...].

        each entry is a 2-tuple giving the number of dofs on, and
        above the given plex entity.

        :arg entity_dofs: FInAT element entity DoFs

        """
        dofs_per_entity = np.zeros((1 + self._base_mesh.cell_dimension(), 2), dtype=IntType)
        for (b, v), entities in entity_dofs.items():
            dofs_per_entity[b, v] += len(entities[0])

        # Convert to a tuple of tuples with int (not numpy.intXX) values. This is
        # to give us a string representation like ((0, 1), (2, 3)) instead of
        # ((numpy.int32(0), numpy.int32(1)), (numpy.int32(2), numpy.int32(3))).
        return tuple(
            tuple(int(d_) for d_ in d)
            for d in dofs_per_entity
        )

    @cached_property
    def num_cells_per_column(self) -> op3.Scalar:
        """The number of cells in each column."""
        return op3.Scalar(self.layers-1, self.comm, constant=True)

    @cached_property
    def cell_column_nums(self) -> op3.Dat:
        """The number of each cell up the column."""
        column_nums = np.concatenate(
            [np.arange(self.layers-1, dtype=np.int32)]*self._base_mesh.num_cells(),
        )
        return op3.Dat(self.cells.materialize(), data=column_nums, constant=True)

    def cell_dimension(self):
        """Returns the cell dimension."""
        return (self._base_mesh.cell_dimension(), 1)

    def facet_dimension(self):
        """Returns the facet dimension.

        .. note::

            This only returns the dimension of the "side" (vertical) facets,
            not the "top" or "bottom" (horizontal) facets.

        """
        return (self._base_mesh.facet_dimension(), 1)

    def _order_data_by_cell_index(self, column_list, cell_data):
        assert False, "old code"
        cell_list = []
        for col in column_list:
            cell_list += list(range(col, col + (self.layers - 1)))
        return cell_data[cell_list]

    @property
    def _distribution_name(self):
        return self._base_mesh._distribution_name

    @property
    def _permutation_name(self):
        return self._base_mesh._permutation_name

    def mark_entities(self, tf, label_value, label_name=None):
        raise NotImplementedError("Currently not implemented for ExtrudedMesh")


@PETSc.Log.EventDecorator("CreateExtMesh")
def ExtrudedMesh(
    mesh: MeshGeometry,
    layers: numbers.Integral,
    layer_height: numbers.Number | np.ndarray | None = None,
    extrusion_type: Literal["uniform", "radial", "radial_hedgehog", "custom"] = "uniform",
    periodic: bool = False,
    kernel=None,
    gdim=None,
    name=None,
    tolerance=0.5,
):
    """Build an extruded mesh from an input mesh.

    Parameters
    ----------
    mesh : firedrake.mesh.MeshGeometry
        The unstructured base mesh.
    layers : numbers.Integral
        The number of extruded cell layers in the "vertical" direction.
    layer_height : numbers.Number | numpy.ndarray | None
        The layer height. A scalar value will result in evenly-spaced layers,
        whereas an array of values will vary the layer height through the extrusion.
        If this is omitted, the value defaults to 1/layers (i.e. the extruded mesh
        has total height 1.0) unless a custom kernel is used.
    extrusion_type : str
        The algorithm to employ to calculate the extruded coordinates. One of
        "uniform", "radial", "radial_hedgehog" or "custom". See below.

        The various values of ``extrusion_type`` have the following meanings:

        ``"uniform"``
            the extruded mesh has an extra spatial
            dimension compared to the base mesh. The layers exist
            in this dimension only.

        ``"radial"``
            the extruded mesh has the same number of
            spatial dimensions as the base mesh; the cells are
            radially extruded outwards from the origin. This
            requires the base mesh to have topological dimension
            strictly smaller than geometric dimension.

        ``"radial_hedgehog"``
            similar to `radial`, but the cells
            are extruded in the direction of the outward-pointing
            cell normal (this produces a P1dgxP1 coordinate field).
            In this case, a radially extruded coordinate field
            (generated with ``extrusion_type="radial"``) is
            available in the ``radial_coordinates`` attribute.

        ``"custom"``
            use a custom kernel to generate the extruded coordinates
    periodic : bool
        The flag for periodic extrusion. Can be used with any ``extrusion_type``
        to make annulus, torus, etc.
    kernel : pyop3.insn.base.Function | None
        A :class:`pyop3.insn.base.Function` to produce coordinates for the extruded mesh.
        See :func:`firedrake.extrusion_utils.make_extruded_coords` for more details.
    gdim : int | None
        The number of spatial dimensions of the resulting mesh (this is only used
        if a custom kernel is provided).
    name : str | None
        Optional name for the extruded mesh.
    tolerance : float
        The relative tolerance (i.e. as defined on the reference cell) for the
        distance a point can be from a cell and still be considered to be in the
        cell. Note that this tolerance uses an L1 distance (a.k.a. 'manhattan',
        'taxicab' or rectilinear distance) so will scale with the dimension of the
        mesh.

    Notes
    -----
    For more details see the :doc:`manual section on extruded meshes </extruded-meshes>`.

    """
    import firedrake.functionspace as functionspace
    import firedrake.function as function

    if name is not None and name == mesh.name:
        raise ValueError("Extruded mesh and base mesh can not have the same name")
    name = name if name is not None else mesh.name + "_extruded"
    layers = np.asarray(layers, dtype=IntType)
    if layer_height is None:
        # Default to unit
        layer_height = 1 / layers

    num_layers = layers

    # All internal logic works with layers of base mesh (not layers of cells)
    layers = layers + 1

    try:
        assert num_layers == len(layer_height)
    except TypeError:
        # layer_height is a scalar; equi-distant layers are fine
        pass

    topology = ExtrudedMeshTopology(mesh.topology, layers, periodic=periodic)

    if extrusion_type == "uniform":
        pass
    elif extrusion_type in ("radial", "radial_hedgehog"):
        # do not allow radial extrusion if tdim = gdim
        if mesh.geometric_dimension == mesh.topological_dimension:
            raise RuntimeError("Cannot radially-extrude a mesh with equal geometric and topological dimension")
    else:
        # check for kernel
        if kernel is None:
            raise RuntimeError("If the custom extrusion_type is used, a kernel must be provided")
        # otherwise, use the gdim that was passed in
        if gdim is None:
            raise RuntimeError("The geometric dimension of the mesh must be specified if a custom extrusion kernel is used")

    helement = mesh._coordinates.ufl_element().sub_elements[0]
    if extrusion_type == 'radial_hedgehog':
        helement = helement.reconstruct(family="DG", variant="equispaced")
    if periodic:
        velement = finat.ufl.FiniteElement("DP", ufl.interval, 1, variant="equispaced")
    else:
        velement = finat.ufl.FiniteElement("Lagrange", ufl.interval, 1)
    element = finat.ufl.TensorProductElement(helement, velement)

    if gdim is None:
        gdim = mesh.geometric_dimension + (extrusion_type == "uniform")
    coordinates_fs = functionspace.VectorFunctionSpace(topology, element, dim=gdim)

    coordinates = function.CoordinatelessFunction(coordinates_fs, name=_generate_default_mesh_coordinates_name(name))

    eutils.make_extruded_coords(topology, mesh._coordinates, coordinates,
                                layer_height, extrusion_type=extrusion_type, kernel=kernel)

    self = make_mesh_from_coordinates(coordinates, name)
    self._base_mesh = mesh

    if extrusion_type == "radial_hedgehog":
        helement = mesh._coordinates.ufl_element().sub_elements[0].reconstruct(family="CG")
        element = finat.ufl.TensorProductElement(helement, velement)
        fs = functionspace.VectorFunctionSpace(self, element, dim=gdim)
        self.radial_coordinates = function.Function(fs, name=name + "_radial_coordinates")
        eutils.make_extruded_coords(topology, mesh._coordinates, self.radial_coordinates,
                                    layer_height, extrusion_type="radial", kernel=kernel)
    self._tolerance = tolerance
    return self


def _make_is_general(indices):
    return PETSc.IS().createGeneral(indices, comm=MPI.COMM_SELF)
