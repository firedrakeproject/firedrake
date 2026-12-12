from __future__ import annotations

from collections import OrderedDict, defaultdict
from collections.abc import Mapping, Sequence
import ctypes
import dataclasses
from functools import cached_property
import numbers
import os
from pathlib import Path
import sys
from textwrap import dedent
from typing import TYPE_CHECKING, Any
import warnings
import weakref

import finat.ufl
import firedrake_rtree
import numpy as np
from numpy.typing import ArrayLike
import petsctools
import pyop3 as op3
from pyop3.cache import cached_property_until
from pyop3.mpi import COMM_WORLD, MPI, collective, temp_internal_comm
import ufl
from ufl.classes import ReferenceGrad

from firedrake import utils
from firedrake.adjoint_utils import MeshGeometryMixin
from firedrake.cython import dmcommon, rtree
from firedrake.exceptions import CellOrientationError
from firedrake.mesh.io import _from_cgns, _from_exodus, _from_gmsh, _from_netgen, _from_triangle
from firedrake.mesh.topology import DISTRIBUTION_PARAMETERS_NOOP, MeshTopology, _generate_default_mesh_topology_name
from firedrake.parameters import parameters
from firedrake.petsc import PETSc
from firedrake.utils import IntType, IntType_c, RealType, RealType_c, as_ctypes

if TYPE_CHECKING:
    from firedrake.function import CoordinatelessFunction, Function
    from firedrake.mesh.topology import AbstractMeshTopology


try:
    import netgen
except ImportError:
    netgen = None


DEFAULT_MESH_NAME = "firedrake_default"
"""The default name of the mesh."""


_supported_embedded_cell_types_and_gdims = [('interval', 2),
                                            ('interval', 3),
                                            ('triangle', 3),
                                            ("quadrilateral", 3),
                                            ("interval * interval", 3)]


def _generate_default_mesh_coordinates_name(name):
    """Generate the default mesh coordinates name from the mesh name.

    :arg name: the mesh name.
    :returns: the default mesh coordinates name.
    """
    return "_".join([name, "coordinates"])


class MeshGeometry(ufl.Mesh, MeshGeometryMixin):
    """A representation of mesh topology and geometry."""

    @MeshGeometryMixin._ad_annotate_init
    def __init__(self, coordinates):
        """Initialise a mesh geometry from coordinates.

        Parameters
        ----------
        coordinates : CoordinatelessFunction
            The `CoordinatelessFunction` containing the coordinates.

        """
        import firedrake.functionspaceimpl as functionspaceimpl
        import firedrake.function as function

        element = coordinates.ufl_element()
        uid = utils._new_uid(coordinates.comm)
        super().__init__(element, ufl_id=uid)

        if isinstance(coordinates, _MultiCellTypeDummyCoordinates):
            topology = coordinates.topology
        else:
            topology = coordinates.function_space().mesh()

        # this is codegen information so we attach it to the MeshGeometry rather than its cargo
        self.extruded = topology.extruded
        self.variable_layers = self.extruded and topology.variable_layers
        self._base_mesh = None  # this is set by extruded meshes in a later step
        # these are set by firedrake.adapt.refine_marked_elements
        self._adaptive_parent = None
        self._adaptive_fine_to_coarse_points = None

        self.topology = topology
        self.geometric_shared_data_cache = defaultdict(dict)

        # A lot of the infrastructure of MeshGeometry does not work for meshes
        # with multiple cell types
        if isinstance(coordinates, _MultiCellTypeDummyCoordinates):
            return

        # submesh
        self.submesh_parent = None

        # Cache mesh object on the coordinateless coordinates function
        coordinates._as_mesh_geometry = weakref.ref(self)

        # Save the coordinates as a 'CoordinatelessFunction' and as a 'Function'
        self._coordinates = coordinates
        V = functionspaceimpl.WithGeometry(coordinates.function_space(), self)
        self._coordinates_function = function.Function(V, val=coordinates)

    def __eq__(self, other: object) -> bool:
        return other is self

    # Defining __eq__ disables inherited hashing, but mesh objects are used as
    # keys in Firedrake and UFL caches. Use the matching identity hash.
    __hash__ = object.__hash__

    def _ufl_signature_data_(self, *args, **kwargs):
        return (type(self), self.extruded, self.variable_layers,
                super()._ufl_signature_data_(*args, **kwargs))

    @property
    def topological(self):
        """Alias of topology.

        This is to ensure consistent naming for some multigrid codes."""
        return self.topology

    @property
    def coordinates(self) -> "Function":
        """The coordinates of the mesh."""
        return self._coordinates_function

    @coordinates.setter
    def coordinates(self, value):
        if value is self.coordinates:
            return
        message = """Cannot re-assign the coordinates.

You are free to change the coordinate values, but if you need a
different coordinate function space, use Mesh(f) to create a new mesh
object whose coordinates are f's values.  (This will not copy the
values from f.)"""

        raise AttributeError(message)

    @cached_property
    def cell_sizes(self):
        """A :class:`firedrake.function.Function` in the :math:`P^1` space containing the local mesh size.

        This is computed by the :math:`L^2` projection of the local mesh element size."""
        from firedrake.ufl_expr import CellSize
        from firedrake.functionspace import FunctionSpace
        from firedrake.projection import project
        P1 = FunctionSpace(self, "Lagrange", 1)
        return project(CellSize(self), P1)

    def clear_cell_sizes(self):
        """Reset the :attr:`cell_sizes` field on this mesh geometry.

        Use this if you move the mesh.
        """
        try:
            del self.cell_size
        except AttributeError:
            pass

    @property
    def tolerance(self):
        """The relative tolerance (i.e. as defined on the reference cell) for
        the distance a point can be from a cell and still be considered to be
        in the cell.

        Increase this if points at mesh boundaries (either rank local or
        global) are reported as being outside the mesh, for example when
        creating a :func:`~firedrake.mesh.vertexonly.VertexOnlyMesh`. Note that this tolerance uses an L1
        distance (aka 'manhattan', 'taxicab' or rectilinear distance) so will
        scale with the dimension of the mesh.

        If this property is not set (i.e. set to ``None``) no tolerance is
        added to the bounding box and points deemed at all outside the mesh,
        even by floating point error distances, will be deemed to be outside
        it.

        Notes
        -----
        After changing tolerance any requests for :attr:`rtree` or
        :attr:`partition_rtree` will cause the tree to be rebuilt with the
        new tolerance which may take some time.
        """
        return self._tolerance

    @tolerance.setter
    def tolerance(self, value):
        if not isinstance(value, numbers.Number):
            raise TypeError("tolerance must be a number")
        if value != self._tolerance:
            self._tolerance = value

    def clear_rtree(self):
        """Reset the :attr:`rtree` on this mesh geometry.

        Use this if you move the mesh (for example by reassigning to
        the coordinate field)."""
        warnings.warn(
            "The ``clear_rtree`` method is deprecated and will be removed in a future release. "
            "There is no need to manually clear the rtree after changing the mesh coordinates;"
            "the rtree will be automatically rebuilt.", FutureWarning
        )
        # `cached_property_until` stores the cached rtree in self._rtree_cache
        # setting it to None will force the rtree to be rebuilt on next access.
        self._rtree_cache = None

    @cached_property_until(lambda self: self.coordinates.dat.dat_version)
    @PETSc.Log.EventDecorator()
    def bounding_box_coords(self) -> tuple:
        """Calculates bounding boxes of owned cells for the mesh rtree.

        Returns
        -------
        Tuple of arrays of shape (num_cells, gdim) containing
        the minimum and maximum coordinates of each cell's bounding box.

        Notes
        -----
        If we have a higher-order (bendy) mesh we project the mesh coordinates into
        a Bernstein finite element space. Functions on a Bernstein element are
        Bezier curves and are completely contained in the convex hull of the mesh nodes.
        Hence the bounding box will contain the entire element.
        """
        from firedrake import function, functionspace

        coord_element = self.ufl_coordinate_element()
        coord_degree = coord_element.degree()
        if np.all(np.asarray(coord_degree) == 1):
            mesh = self
        elif coord_element.family() == "Bernstein":
            # Already have Bernstein coordinates, no need to project
            mesh = self
        else:
            # For bendy meshes we project the coordinate function onto Bernstein
            if self.extruded:
                bernstein_fs = functionspace.VectorFunctionSpace(
                    self, "Bernstein", coord_degree[0], vfamily="Bernstein", vdegree=coord_degree[1]
                )
            else:
                bernstein_fs = functionspace.VectorFunctionSpace(self, "Bernstein", coord_degree)
            f = function.Function(bernstein_fs)
            f.interpolate(self.coordinates)
            mesh = Mesh(f)

        if utils.complex_mode:
            if not np.allclose(mesh.coordinates.dat.data_ro.imag, 0):
                raise ValueError("Coordinate field has non-zero imaginary part")
            coords = function.Function(mesh.coordinates.function_space(),
                                       val=mesh.coordinates.dat.data_ro_with_halos.real.copy(),
                                       dtype=RealType)
        else:
            coords = mesh.coordinates

        cell_node_list = mesh.coordinates.function_space().cell_node_list
        n_owned_cells = mesh.cells.owned.local_size
        all_coords = coords.dat.data_ro_with_halos[cell_node_list[:n_owned_cells]]
        return np.min(all_coords, axis=1), np.max(all_coords, axis=1)

    @cached_property_until(lambda self: (self.coordinates.dat.dat_version, self.tolerance))
    @PETSc.Log.EventDecorator()
    def rtree(self):
        """Builds an rtree from bounding box coordinates, expanding
        the bounding boxes by the mesh tolerance.

        The Rtree is build from bounding boxes of owned cells only.

        Returns
        -------
        :class:`~.rtree.RTree`

        Notes
        -----
        If this mesh has a :attr:`tolerance` property, which
        should be a float, this tolerance is added to the extrema of the
        rtree so that points just outside the mesh, within tolerance,
        can be found.

        """
        # Change min and max to refer to an n-hypercube, where n is the
        # geometric dimension of the mesh, centred on the midpoint of the
        # bounding box. Its side length is the L1 diameter of the bounding box.
        # This aids point evaluation on immersed manifolds and other cases
        # where points may be just off the mesh but should be evaluated.
        # TODO: This is perhaps unnecessary when we aren't in these special
        # cases.
        # We also push max and min out so we can find points on the boundary
        # within the mesh tolerance.
        # NOTE: getattr doesn't work here due to the inheritance games that are
        # going on in getattr.
        coords_min, coords_max = self.bounding_box_coords
        if self.geometric_dimension == 1:
            coords_min = coords_min.reshape(-1, 1)
            coords_max = coords_max.reshape(-1, 1)

        tolerance = self.tolerance if hasattr(self, "tolerance") else 0.0
        if self.topological_dimension < self.geometric_dimension:
            # Immersed manifold case: Change min and max to refer to an n-hypercube,
            # where n is the geometric dimension of the mesh, centred on the midpoint of the
            # bounding box. Its side length is the L1 diameter of the bounding box.
            # This aids point evaluation where points may be just off the mesh but should be evaluated.
            # We also push max and min out so we can find points on the boundary
            # within the mesh tolerance.
            coords_mid = (coords_max + coords_min) / 2
            d = np.max(coords_max - coords_min, axis=1)[:, None]
            coords_min = coords_mid - (tolerance + 0.5) * d
            coords_max = coords_mid + (tolerance + 0.5) * d
        else:
            coords_extent = coords_max - coords_min
            coords_min = coords_min - tolerance * coords_extent
            coords_max = coords_max + tolerance * coords_extent
        with PETSc.Log.Event("rtree_build"):
            return rtree.build_from_aabb(coords_min, coords_max)

    def _bounding_boxes_total_volume(self, bounding_boxes: np.ndarray):
        side_lengths = bounding_boxes[:, 1, :] - bounding_boxes[:, 0, :]
        return np.prod(side_lengths, axis=1).sum()

    @cached_property_until(lambda self: (self.coordinates.dat.dat_version, self.tolerance))
    @PETSc.Log.EventDecorator()
    def _box_ratio_heuristic(self):
        """Return partition bounding boxes at some 'optimal' Rtree level.

        Descends the local Rtree top-down breadth-first, stopping when the total
        bounding box volume stops decreasing (ratio of next level to current
        level >= 1).

        Returns
        -------
        numpy.ndarray
            Array of shape `(n_boxes, 2, gdim)` containing bounding boxes
        """
        tree_depth = rtree.tree_depth(self.rtree)
        if tree_depth == 0:
            # This indicates an empty tree, which can happen if the mesh has no cells on this rank.
            return np.empty((0, 2, self.geometric_dimension), dtype=utils.RealType)
        gdim = self.geometric_dimension
        prev_bboxes = rtree.bounding_boxes_at_level(self.rtree, 0, gdim)
        prev_vol = self._bounding_boxes_total_volume(prev_bboxes)

        for level in range(1, tree_depth):
            next_bboxes = rtree.bounding_boxes_at_level(self.rtree, level, gdim)
            next_vol = self._bounding_boxes_total_volume(next_bboxes)

            if next_vol >= prev_vol:
                break

            prev_bboxes = next_bboxes
            prev_vol = next_vol
        return prev_bboxes

    @cached_property_until(lambda self: (self.coordinates.dat.dat_version, self.tolerance))
    @PETSc.Log.EventDecorator()
    def partition_rtree(self):
        """Build a global Rtree from all ranks' partition bounding boxes.

        Each rank contributes bounding boxes chosen by `box_ratio_heuristic`.
        The boxes are gathered from all ranks and a single Rtree is built
        on every rank. The owning MPI rank is stored as the id of each leaf,
        so querying the tree with a point will return a list of candidate ranks
        who may have a cell containing that point.

        Returns
        -------
        :class:`~firedrake.cython.rtree.RTree`
            A global Rtree whose leaf ids are MPI rank numbers.
        """
        gdim = self.geometric_dimension

        local_bboxes = self._box_ratio_heuristic  # (n_local, 2, gdim)
        n_local = local_bboxes.shape[0]

        with temp_internal_comm(self.comm) as comm:
            # Allgather per-rank box counts
            counts = np.empty(comm.size, dtype=IntType)
            comm.Allgather(np.array([n_local], dtype=IntType), counts)
            n_total = int(counts.sum())

            # Allgatherv the bbox data
            all_bboxes_flat = np.empty(n_total * 2 * gdim, dtype=RealType)
            comm.Allgatherv(sendbuf=local_bboxes.ravel(), recvbuf=(all_bboxes_flat, counts * 2 * gdim))

        # Reshape to (n_total, 2, gdim) and split into lo/hi corner arrays.
        all_bboxes = all_bboxes_flat.reshape(n_total, 2, gdim)
        regions_lo = np.ascontiguousarray(all_bboxes[:, 0, :])  # (n_total, gdim)
        regions_hi = np.ascontiguousarray(all_bboxes[:, 1, :])  # (n_total, gdim)

        # Set the owning rank as the leaf id so queries return rank numbers.
        ids = np.repeat(np.arange(self.comm.size, dtype=np.int64), counts)

        return rtree.build_from_aabb(regions_lo, regions_hi, ids)

    @PETSc.Log.EventDecorator()
    def locate_cell(self, x, tolerance=None, cell_ignore=None):
        """Locate cell containing a given point.

        :arg x: point coordinates
        :kwarg tolerance: Tolerance for checking if a point is in a cell.
            Default is this mesh's :attr:`tolerance` property. Changing
            this from default will cause the rtree to be rebuilt which
            can take some time.
        :kwarg cell_ignore: Cell number to ignore in the search.
        :returns: cell number (int), or None (if the point is not
            in the domain)
        """
        return self.locate_cell_and_reference_coordinate(x, tolerance=tolerance, cell_ignore=cell_ignore)[0]

    def locate_reference_coordinate(self, x, tolerance=None, cell_ignore=None):
        """Get reference coordinates of a given point in its cell. Which
        cell the point is in can be queried with the locate_cell method.

        :arg x: point coordinates
        :kwarg tolerance: Tolerance for checking if a point is in a cell.
            Default is this mesh's :attr:`tolerance` property. Changing
            this from default will cause the rtree to be rebuilt which
            can take some time.
        :kwarg cell_ignore: Cell number to ignore in the search.
        :returns: reference coordinates within cell (numpy array) or
            None (if the point is not in the domain)
        """
        return self.locate_cell_and_reference_coordinate(x, tolerance=tolerance, cell_ignore=cell_ignore)[1]

    def locate_cell_and_reference_coordinate(self, x, tolerance=None, cell_ignore=None):
        """Locate cell containing a given point and the reference
        coordinates of the point within the cell.

        :arg x: point coordinates
        :kwarg tolerance: Tolerance for checking if a point is in a cell.
            Default is this mesh's :attr:`tolerance` property. Changing
            this from default will cause the rtree to be rebuilt which
            can take some time.
        :kwarg cell_ignore: Cell number to ignore in the search.
        :returns: tuple either
            (cell number, reference coordinates) of type (int, numpy array),
            or, when point is not in the domain, (None, None).
        """
        x = np.asarray(x)
        if x.size != self.geometric_dimension:
            raise ValueError("Point must have the same geometric dimension as the mesh")
        x = x.reshape((1, self.geometric_dimension))
        cells, ref_coords, _ = self.locate_cells_ref_coords_and_dists(x, tolerance=tolerance, cells_ignore=[[cell_ignore]])
        if cells[0] == -1:
            return None, None
        return cells[0], ref_coords[0]

    @PETSc.Log.EventDecorator()
    def locate_cells_ref_coords_and_dists(self, xs, tolerance=None, cells_ignore=None):
        """Locate cell containing a given a point, the reference coordinates w.r.t this cell,
        and the L^1 distance of the point to this cell. Searches through owned cells only.

        Parameters
        ----------
        xs : numpy.ndarray
            Array of points to locate, of shape (npoints, gdim)
        tolerance : float
            Tolerance for determining if a point is in a cell. By default this is the
            mesh's :attr:`tolerance` property.
        cells_ignore : numpy.ndarray
            Array of cell IDs to ignore in the cell location, of shape (npoints, n_points_ignore).
            Each column corresponds to a single coordinate in xs. By default, we don't ignore any cells.

        Returns
        -------
        tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]
            An array of cell IDs containing each point, an array containing the reference coordinates of each point,
            and an array containing reference L^1 distances to the cell.
            If the point is not found, then the cell ID will be -1.
        """
        if tolerance is None:
            tolerance = self.tolerance
        else:
            self.tolerance = tolerance
        # `xs` are the physical coordinates we query the rtree with.
        # firedrake-rtree requires these to be of type double
        xs = np.asarray(xs).real.astype(np.float64, order="C")
        if xs.shape[1] != self.geometric_dimension:
            raise ValueError("Point coordinate dimension does not match mesh geometric dimension")
        Xs = np.empty_like(xs, dtype=RealType)
        npoints = len(xs)
        if cells_ignore is None or cells_ignore[0][0] is None:
            cells_ignore = np.full((npoints, 1), -1, dtype=IntType, order="C")
        else:
            cells_ignore = np.asarray(cells_ignore, dtype=IntType, order="C")
        if cells_ignore.shape[0] != npoints:
            raise ValueError("Number of cells to ignore does not match number of points")
        assert cells_ignore.shape == (npoints, cells_ignore.shape[1])
        ref_cell_dists_l1 = np.empty(npoints, dtype=RealType)
        cells = np.empty(npoints, dtype=IntType)
        assert xs.size == npoints * self.geometric_dimension
        run_c = self._c_locator(tolerance=tolerance)
        cells_data = cells.ctypes.data_as(ctypes.POINTER(as_ctypes(IntType)))
        ref_cells_dists = ref_cell_dists_l1.ctypes.data_as(ctypes.POINTER(as_ctypes(RealType)))
        xs_data = xs.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        Xs_data = Xs.ctypes.data_as(ctypes.POINTER(as_ctypes(RealType)))
        with PETSc.Log.Event("c_locator_run"):
            err = run_c(
                self.coordinates._ctypes,
                xs_data,
                Xs_data,
                ref_cells_dists,
                cells_data,
                npoints,
                cells_ignore.shape[1],
                cells_ignore,
            )
        if err != 0:
            raise RuntimeError(f"C locator failed with error code {err}")
        return cells, Xs, ref_cell_dists_l1

    @PETSc.Log.EventDecorator()
    def _c_locator(self, tolerance=None):
        """Generates C code to compute containing cells and reference coordinates for a set of points.

        First, the rtree is queried to find candidate cells for each point. Then, for each point, we locate
        the cell which is closest to the point in the L1 norm in reference coordinates.
        """
        import firedrake.function as function
        import firedrake.pointquery_utils as pq_utils

        cache = self.__dict__.setdefault("_c_locator_cache", {})
        try:
            return cache[tolerance]
        except KeyError:
            src = pq_utils.src_locate_cell(self, tolerance=tolerance)
            src += dedent(f"""
                PetscErrorCode locator(struct Function *f,
                                       double *x,
                                       {RealType_c} *X,
                                       {RealType_c} *ref_cell_dists_l1,
                                       {IntType_c} *cells,
                                       size_t npoints,
                                       size_t ncells_ignore,
                                       {IntType_c} *cells_ignore)
                {{
                    PetscErrorCode locate_err = PETSC_SUCCESS;
                    int64_t *candidate_ids = NULL;
                    size_t *candidate_offsets = NULL;

                    RTreeError rtree_err = rtree_locate_all_at_points(
                        (const struct RTreeH *)f->rtree, x, npoints, &candidate_ids, &candidate_offsets);
                    if (rtree_err != Success) {{
                        fputs("ERROR: rtree_locate_all_at_points failed.\\n", stderr);
                        return PETSC_ERR_LIB;
                    }}

                    size_t j = 0;  /* index into x and X */
                    for(size_t i=0; i<npoints; i++) {{
                        /* i is the index into cells and ref_cell_dists_l1 */

                        /* The type definitions and arguments used here are defined as
                        statics in pointquery_utils.py */
                        struct ReferenceCoords temp_reference_coords, found_reference_coords;

                        size_t nids_i = candidate_offsets[i + 1] - candidate_offsets[i];
                        int64_t *ids_i = candidate_ids + candidate_offsets[i];

                        /* to_reference_coords is defined in
                        pointquery_utils.py. If they contain python calls, this loop will
                        not run at c-loop speed. */
                        /* cells_ignore has shape (npoints, ncells_ignore) - find the ith row */
                        {IntType_c} *cells_ignore_i = cells_ignore + i*ncells_ignore;

                        locate_err = locate_cell_from_candidates(
                            f, &x[j], &to_reference_coords,
                            &temp_reference_coords, &found_reference_coords,
                            &ref_cell_dists_l1[i], nids_i, ids_i,
                            ncells_ignore, cells_ignore_i, &cells[i]);

                        if (locate_err != PETSC_SUCCESS) {{
                            break;
                        }}

                        for (int k = 0; k < {self.geometric_dimension}; k++) {{
                            X[j] = found_reference_coords.X[k];
                            j++;
                        }}
                    }}
                    rtree_free_ids(candidate_ids, candidate_offsets[npoints]);
                    rtree_free_offsets(candidate_offsets, npoints + 1);
                    return locate_err;
                }}
            """)

            dll = op3.cc.load(
                src, "c",
                cppargs=[
                    f"-I{os.path.dirname(__file__)}",
                    f"-I{sys.prefix}/include",
                    f"-I{firedrake_rtree.get_include()}",
                    *petsctools.get_petsc_dirs(prefix="-I", subdir="include"),
                ],
                ldargs=[
                    f"-L{sys.prefix}/lib",
                    f"-L{firedrake_rtree.get_library().parent}",
                    "-lfiredrake_rtree",
                    f"-Wl,-rpath,{sys.prefix}/lib",
                    f"-Wl,-rpath,{firedrake_rtree.get_library().parent}"
                ],
                comm=self.comm
            )
            locator = getattr(dll, "locator")
            locator.argtypes = [ctypes.POINTER(function._CFunction),
                                ctypes.POINTER(ctypes.c_double),
                                ctypes.POINTER(as_ctypes(RealType)),
                                ctypes.POINTER(as_ctypes(RealType)),
                                ctypes.POINTER(as_ctypes(IntType)),
                                ctypes.c_size_t,
                                ctypes.c_size_t,
                                np.ctypeslib.ndpointer(as_ctypes(IntType), flags="C_CONTIGUOUS")]
            locator.restype = ctypes.c_int
            return cache.setdefault(tolerance, locator)

    @cached_property  # TODO: Recalculate if mesh moves. Extend this for regular meshes.
    def input_ordering(self):
        """
        Return the input ordering of the mesh vertices as a
        :func:`~.VertexOnlyMesh` whilst preserving other information, such as
        the global indices and parent mesh cell information.

        Notes
        -----
        If ``redundant=True`` at mesh creation, all the vertices will
        be returned on rank 0.

        Any points that were not found in the original mesh when it was created
        will still be present here in their originally supplied order.

        """
        from firedrake.mesh.vertexonly import VertexOnlyMeshTopology, make_vom_from_vom_topology

        if not isinstance(self.topology, VertexOnlyMeshTopology):
            raise AttributeError("Input ordering is only defined for vertex-only meshes.")
        _input_ordering = make_vom_from_vom_topology(self.topology.input_ordering, self.name + "_input_ordering")
        if _input_ordering:
            _input_ordering._parent_mesh = self
            return _input_ordering

    def cell_orientations(self):
        """Return the orientation of each cell in the mesh.

        Use :meth:`.init_cell_orientations` to initialise."""
        # View `_cell_orientations` (`CoordinatelessFunction`) as a property of
        # `MeshGeometry` as opposed to one of `MeshTopology`, and treat it just like
        # `_coordinates` (`CoordinatelessFunction`) so that we have:
        # -- Regular MeshGeometry  = MeshTopology + `_coordinates`,
        # -- Immersed MeshGeometry = MeshTopology + `_coordinates` + `_cell_orientations`.
        # Here, `_coordinates` and `_cell_orientations` both represent some geometric
        # properties (i.e., "coordinates" and "cell normals").
        #
        # Two `MeshGeometry`s can share the same `MeshTopology` and `_coordinates` while
        # having distinct definition of "cell normals"; they are then simply regarded as two
        # distinct meshes as `dot(expr, cell_normal) * dx` in general gives different results.
        #
        # Storing `_cell_orientations` in `MeshTopology` would make the `MeshTopology`
        # object only useful for specific definition of "cell normals".
        if not hasattr(self, '_cell_orientations'):
            raise CellOrientationError("No cell orientations found, did you forget to call init_cell_orientations?")
        return self._cell_orientations

    @PETSc.Log.EventDecorator()
    def init_cell_orientations(self, expr):
        """Compute and initialise meth:`cell_orientations` relative to a specified orientation.

        Parameters
        ----------
        expr : ufl.core.expr.Expr
            A UFL expression for the reference direction. This is a normal
            direction, except for intervals embedded in 3D, where it is a
            tangent direction because a curve in 3D has no unique normal.

        """
        import firedrake.function as function
        import firedrake.functionspace as functionspace

        if (self.ufl_cell().cellname, self.geometric_dimension) not in _supported_embedded_cell_types_and_gdims:
            raise NotImplementedError('Only implemented for intervals embedded in 2d or 3d and triangles and quadrilaterals embedded in 3d')

        if hasattr(self, '_cell_orientations'):
            raise CellOrientationError("init_cell_orientations already called, did you mean to do so again?")

        if not isinstance(expr, ufl.classes.Expr):
            raise TypeError("UFL expression expected!")

        if expr.ufl_shape != (self.geometric_dimension, ):
            raise ValueError(f"Mismatching shapes: expr.ufl_shape ({expr.ufl_shape}) != (self.geometric_dimension, ) (({self.geometric_dimension}, ))")

        fs = functionspace.FunctionSpace(self, 'DG', 0)
        x = ufl.SpatialCoordinate(self)
        f = function.Function(fs)

        if self.topological_dimension == 1 and self.geometric_dimension == 3:
            normal = ReferenceGrad(x)[:, 0]
        elif self.topological_dimension == 1:
            normal = ufl.as_vector((-ReferenceGrad(x)[1, 0], ReferenceGrad(x)[0, 0]))
        else:  # self.topological_dimension == 2
            normal = ufl.cross(ReferenceGrad(x)[:, 0], ReferenceGrad(x)[:, 1])

        f.interpolate(ufl.dot(expr, normal))

        cell_orientations = function.Function(fs, name="cell_orientations", dtype=np.int32)
        cell_orientations.dat.data[:] = (f.dat.data_ro < 0)
        self._cell_orientations = cell_orientations.topological

    def __getattr__(self, name):
        return getattr(self.topology, name)

    def __dir__(self):
        current = super(MeshGeometry, self).__dir__()
        return list(OrderedDict.fromkeys(dir(self.topology) + current))

    _reserved_subdomain_names = frozenset({"on_boundary", "everywhere", "otherwise", "top", "bottom"})

    def _check_entity_dimension(self, dim):
        dim = int(dim)
        mesh_dim = self.topological_dimension
        if not 0 <= dim <= mesh_dim:
            raise ValueError(f"Invalid entity dimension {dim} for mesh of dimension {mesh_dim}")
        return dim

    def parse_subdomain_id(self, dim: int, subdomain_id: Any) -> Any:
        """Resolve subdomain names for an entity dimension.

        Expand names in the outer collection and keep names that resolve to
        several ids grouped inside intersections.

        Parameters
        ----------
        dim
            The topological dimension of the entities.
        subdomain_id
            An integer id, a name, or a collection of ids and names.

        Returns
        -------
        object
            The resolved id or collection of ids.
        """
        dim = self._check_entity_dimension(dim)
        names = self.topology.subdomain_names.get(dim, {})

        def resolve(value: Any, *, top: bool = False) -> Any:
            if isinstance(value, str) and value not in self._reserved_subdomain_names:
                ids = names.get(value)
                if ids is None:
                    raise ValueError(f"Subdomain {value!r} not found in dimension {dim}. Available names: {sorted(names)}")
                return utils.as_tuple(ids)
            items = utils.as_tuple(value)
            if len(items) == 1 and items[0] is value:
                return value

            resolved = []
            for item in items:
                ids = resolve(item)
                expand = isinstance(item, str) and isinstance(ids, tuple) and (top or len(ids) == 1)
                resolved.extend(ids if expand else (ids,))
            return tuple(resolved)

        return resolve(subdomain_id, top=True)

    def mark_entities(self, f, label_value, label_name=None):
        """Mark selected entities.

        :arg f: The :class:`firedrake.function.Function` object that marks
            selected entities as 1. f.function_space().ufl_element()
            must be "DP" or "DQ" (degree 0) to mark cell entities and
            "P" (degree 1) in 1D or "HDiv Trace" (degree 0) in 2D or 3D
            to mark facet entities.
            Can use "Q" (degree 2) functions for 3D hex meshes until
            we support "HDiv Trace" elements on hex.
        :arg lable_value: The value used in the label.
        :arg label_name: The name of the label to store entity selections.

        All entities must live on the same topological dimension. Currently,
        one can only mark cell or facet entities.
        """
        self.topology.mark_entities(f.topological, label_value, label_name)

    def __iter__(self):
        yield self

    def unique(self):
        return self

    @PETSc.Log.EventDecorator()
    def refine_marked_elements(self, mark):
        """Adaptively refine a mesh using a DG0 marking function.

        Parameters
        ----------
        mark
            A DG0 `~firedrake.function.Function` on this mesh: cells
            with a positive value ``n`` are refined ``n`` times.

        Returns
        -------
        MeshGeometry
            The adaptively refined mesh, recording this mesh as its
            ``_adaptive_parent`` and the DMPlex points relative to it as its
            ``_adaptive_fine_to_coarse_points``, ready to be passed to
            :meth:`~firedrake.mg.mesh.HierarchyBase.add_mesh`.
        """
        from firedrake.adapt import refine_marked_elements
        return refine_marked_elements(self, mark)

    @PETSc.Log.EventDecorator()
    def curve_field(self, order, permutation_tol=None, cg_field=None):
        '''Return a function containing the curved coordinates of the mesh.

        This method requires that the mesh has been constructed from a
        netgen mesh.

        :arg order: the order of the curved mesh.
        :arg permutation_tol: ignored.
        :arg cg_field: return a CG function field representing the mesh, as opposed to a DG field.
            Defaults to the continuity of the coordinates of the original mesh.

        '''
        utils.check_netgen_installed()
        from firedrake.netgen import find_permutation, netgen_distribute
        from firedrake.functionspace import FunctionSpace
        from firedrake.function import Function

        if not hasattr(self, "netgen_mesh"):
            raise ValueError("Cannot curve a mesh that has not been generated by netgen.")
        if permutation_tol is not None:
            warnings.warn(
                "permutation_tol is no longer required to obtain the curved coordinates. "
                "This kwarg will be removed in a future release.",
                FutureWarning,
            )

        if cg_field is None:
            cg_field = not self.coordinates.function_space().finat_element.is_dg()

        # Check if the mesh is a surface mesh or two dimensional mesh
        if self.topological_dimension == 2:
            ng_element = self.netgen_mesh.Elements2D()
        else:
            ng_element = self.netgen_mesh.Elements3D()
        ng_dimension = len(ng_element)

        # Construct the coordinates as a Firedrake function
        coords_space = self.coordinates.function_space().reconstruct(degree=order)
        broken_space = coords_space.broken_space()
        if not cg_field:
            coords_space = broken_space
        new_coordinates = Function(coords_space).interpolate(self.coordinates)

        # Compute reference points using fiat
        fiat_element = new_coordinates.function_space().finat_element.fiat_equivalent
        nodes = fiat_element.dual_basis()
        ref_pts = []
        entity_ids = fiat_element.entity_dofs()
        for dim in sorted(entity_ids):
            for entity in sorted(entity_ids[dim]):
                for i in entity_ids[dim][entity]:
                    # Assert singleton point for each node.
                    pt, = nodes[i].get_point_dict().keys()
                    ref_pts.append(pt)
        reference_points = np.array(ref_pts)

        # Construct numpy arrays for physical domain data
        physical_points = np.zeros(
            (ng_dimension, reference_points.shape[0], self.geometric_dimension)
        )
        curved_points = np.zeros(
            (ng_dimension, reference_points.shape[0], self.geometric_dimension)
        )
        self.netgen_mesh.Curve(1)
        self.netgen_mesh.CalcElementMapping(reference_points, physical_points)
        self.netgen_mesh.Curve(order)
        self.netgen_mesh.CalcElementMapping(reference_points, curved_points)
        curved = ng_element.NumPy()["curved"]

        # Distribute curved cell data
        cell_node_map = new_coordinates.function_space().cell_node_list
        num_cells = cell_node_map.shape[0]
        DG0 = FunctionSpace(self, "DG", 0)
        own_curved = netgen_distribute(DG0, DG0, curved)
        own_curved = np.flatnonzero(own_curved[:num_cells])

        # Distribute coordinate data
        # Create a scalar broken space because we want the scalar section
        # from it
        scalar_broken_space = broken_space.reconstruct(
            element=broken_space.ufl_element().sub_elements[0]
        )
        own_curved_points = netgen_distribute(broken_space, scalar_broken_space, curved_points)[own_curved]
        own_physical_points = netgen_distribute(broken_space, scalar_broken_space, physical_points)[own_curved]

        # Get broken indices
        cstart, cend = self.topology_dm.getHeightStratum(0)
        cellNum = np.array(list(map(self._dm_to_entity_numbering_sec("cell").getOffset, range(cstart, cend))))
        broken_indices = cell_node_map[cellNum[own_curved]]

        # Find the correct coordinate permutation for each cell
        permutation = find_permutation(
            own_physical_points,
            new_coordinates.dat.data_ro_with_halos[broken_indices].real,
        )
        self.comm.Barrier()
        # Apply the permutation to each cell in turn
        for i in range(own_curved_points.shape[0]):
            own_curved_points[i] = own_curved_points[i, permutation[i]]

        # Assign the curved coordinates to the dat
        new_coordinates.dat.buffer.sync_roots()
        new_coordinates.dat.data_wo_with_halos[broken_indices] = own_curved_points
        return new_coordinates

    @collective
    def _rebuild(self, absorbed: ArrayLike | None = None) -> None:
        """Rebuild the topology of this mesh in-place.

        This method is currently only supported for vertex-only meshes where the topology is rebuilt
        following a change in the point set and/or a redistribution of points across ranks.

        Rebuilding the topology of a VOM is done via the following steps:
            1. Updating the underlying DMSwam
                - Removing the points listed in ``absorbed`` (if any).
                - Migrating the DMSwarm i.e., sending each remaining point to its new destination rank.
            2. Recomputing the point numbering at the level of the `MeshTopology`.
            3. Eagerly migrating the coordinate fields over to the new topology.
                Every other function on the mesh keeps its values and migrates lazily the next time its data is accessed.

        This method does not locate points and/or update the coordinates of the mesh.
        If the points of a vertex-only mesh have moved, do these steps before you call this method:
            1. Write the new positions of the points into :attr:`coordinates`.
            2. Locate the points in the parent mesh, e.g., by calling :meth:`locate_cells_ref_coords_and_dists`.
            3. Call :meth:`VertexOnlyMeshTopology.update_parent_cells` with the parent cells that step 2 gives.
            4. Write the reference coordinates that step 2 gives into :attr:`reference_coordinates`.

        Parameters
        ----------
        absorbed
            The local indices of the points to remove, in the current point ordering.

        Raises
        ------
        NotImplementedError
            If this mesh is not a vertex-only mesh.
        """
        from firedrake.mesh.vertexonly import VertexOnlyMeshTopology

        if not isinstance(self.topology, VertexOnlyMeshTopology):
            raise NotImplementedError("In-place mutation is currently supported only for vertex-only meshes.")

        self.topology._rebuild(self.coordinates.dat.data_ro, self.reference_coordinates.dat.data_ro, absorbed)

        # Migrate coordinate fields
        self.coordinates._migrate_to_current_topology()
        self.reference_coordinates._migrate_to_current_topology()


@dataclasses.dataclass(frozen=True)
class _MultiCellTypeDummyCoordinates:
    """Placeholder object for the coordinates of a mesh with >1 cell types."""
    topology: AbstractMeshTopology
    _ufl_element: finat.ufl.FiniteElementBase

    def ufl_element(self) -> finat.ufl.FiniteElementBase:
        return self._ufl_element

    @property
    def comm(self) -> MPI.Comm:
        return self.topology.comm


@PETSc.Log.EventDecorator()
def make_mesh_from_coordinates(coordinates, name, tolerance=0.5):
    """Given a coordinate field build a new mesh, using said coordinate field.

    Parameters
    ----------
    coordinates : CoordinatelessFunction
        The `CoordinatelessFunction` from which mesh is made.
    name : str
        The name of the mesh.
    tolerance : numbers.Number
        The tolerance; see `Mesh`.
    comm: mpi4py.MPI.Intracomm
        Communicator.

    Returns
    -------
    MeshGeometry
        The mesh.

    """
    if hasattr(coordinates, '_as_mesh_geometry'):
        mesh = coordinates._as_mesh_geometry()
        if mesh is not None:
            return mesh

    V = coordinates.function_space()
    element = coordinates.ufl_element()
    if V.rank != 1 or len(element.reference_value_shape) != 1:
        raise ValueError("Coordinates must be from a rank-1 FunctionSpace with rank-1 value_shape.")
    orig_mesh = V.mesh()
    assert orig_mesh.ufl_cell().topological_dimension <= V.value_size

    mesh = MeshGeometry(coordinates)
    mesh.name = name
    # Mark mesh as being made from coordinates
    mesh._made_from_coordinates = True
    mesh._tolerance = tolerance
    mesh._did_reordering = orig_mesh._did_reordering
    mesh._distribution_parameters = orig_mesh._distribution_parameters
    return mesh


# TODO: should this go in cython?
def _fully_localize_coordinates(dm):
    """Expand sparsely localized coordinates to cover all cells.

    For file-based periodic meshes (e.g. Gmsh), PETSc only creates
    cell-local (DG) coordinates for cells touching the periodic
    boundary. This fills in the remaining cells using CG vertex
    coordinates via ``vecGetClosure``.
    """
    gdim = dm.getCoordinateDim()
    cStart, cEnd = dm.getHeightStratum(0)
    cell_sec = dm.getCellCoordinateSection()
    coord_sec = dm.getCoordinateSection()
    coord_vec = dm.getCoordinatesLocal()
    old_cell_vec = dm.getCellCoordinatesLocal()

    # Find dofs_per_cell from an existing cell entry
    dofs_per_cell = None
    for c in range(cStart, cEnd):
        dof = cell_sec.getDof(c)
        if dof > 0:
            dofs_per_cell = dof
            break
    if dofs_per_cell is None:
        return

    # Build new section and vector covering all cells
    new_sec = PETSc.Section().create(comm=PETSc.COMM_SELF)
    new_sec.setNumFields(1)
    new_sec.setFieldComponents(0, gdim)
    new_sec.setChart(cStart, cEnd)
    for c in range(cStart, cEnd):
        new_sec.setDof(c, dofs_per_cell)
        new_sec.setFieldDof(c, 0, dofs_per_cell)
    new_sec.setUp()

    new_vec = PETSc.Vec().create(comm=PETSc.COMM_SELF)
    new_vec.setSizes((new_sec.getStorageSize(), PETSc.DETERMINE), gdim)
    new_vec.setType(coord_vec.getType())

    arr = new_vec.array
    old_arr = old_cell_vec.array
    for c in range(cStart, cEnd):
        off = new_sec.getOffset(c)
        old_dof = cell_sec.getDof(c)
        if old_dof > 0:
            old_off = cell_sec.getOffset(c)
            arr[off:off + dofs_per_cell] = old_arr[old_off:old_off + old_dof]
        else:
            arr[off:off + dofs_per_cell] = dm.vecGetClosure(
                coord_sec, coord_vec, c)[:dofs_per_cell]

    coord_dm = dm.getCoordinateDM()
    dm.setCellCoordinateDM(coord_dm.clone())
    dm.setCellCoordinateSection(gdim, new_sec)
    dm.setCellCoordinatesLocal(new_vec)


def make_mesh_from_mesh_topology(topology, name, tolerance=0.5):
    """Make mesh from topology.

    Parameters
    ----------
    topology : MeshTopology
        The `MeshTopology` from which mesh is made.
    name : str
        The name of the mesh.
    tolerance : numbers.Number
        The tolerance; see `Mesh`.

    Returns
    -------
    MeshGeometry
        The mesh.

    """
    # Construct coordinate element
    # TODO: meshfile might indicates higher-order coordinate element
    cell = topology.ufl_cell()
    dm = topology.topology_dm
    geometric_dim = dm.getCoordinateDim()
    # For periodic meshes loaded from file (e.g. Gmsh), PETSc creates
    # cell-local (DG) coordinates only for cells touching the periodic
    # boundary (sparse localization). Firedrake needs every cell to
    # have an entry, so we expand to full localization.
    if dm.getCoordinatesLocalized():
        _fully_localize_coordinates(dm)
    if not dm.getCoordinatesLocalized():
        element = finat.ufl.VectorElement("Lagrange", cell, 1, dim=geometric_dim)
    else:
        element = finat.ufl.VectorElement("DQ" if cell in [ufl.quadrilateral, ufl.hexahedron] else "DG", cell, 1, dim=geometric_dim, variant="equispaced")

    coords = coordinates_from_topology(topology, element)
    mesh = MeshGeometry(coords)
    mesh.name = name
    mesh._tolerance = tolerance
    return mesh


def coordinates_from_topology(topology: AbstractMeshTopology, element: finat.ufl.FiniteElement) -> "CoordinatelessFunction":
    """Convert DMPlex coordinates into Firedrake coordinates.

    Parameters
    ----------
    topology :
        The mesh topology.
    element :
        The finite element defining the coordinate function space.

    Returns
    -------
    CoordinatelessFunction :
        The coordinates of the DMPlex reordered to agree with Firedrake's
        element numbering.

    """
    import firedrake.functionspace as functionspace
    import firedrake.function as function

    if not topology.extruded and len(topology.dm_cell_types) > 1:
        return _MultiCellTypeDummyCoordinates(topology, element)

    (gdim,) = element.reference_value_shape
    coordinates_fs = functionspace.FunctionSpace(topology, element)
    coordinates_data = dmcommon.reordered_coords(topology.topology_dm, coordinates_fs.dm.getLocalSection(),
                                                 (topology.num_vertices(), gdim))
    coords = function.CoordinatelessFunction(coordinates_fs, name=_generate_default_mesh_coordinates_name(topology.name))
    coords.dat.data_wo_with_halos[...] = coordinates_data
    return coords


@PETSc.Log.EventDecorator("CreateMesh")
def Mesh(
    meshfile,
    *,
    name: str = DEFAULT_MESH_NAME,
    dim: int | None = None,
    reorder: bool | None = None,
    distribution_parameters: dict | None = None,
    distribution_name: str | None = None,
    permutation_name: str | None = None,
    comm: MPI.Comm = COMM_WORLD,
    tolerance: float = 0.5,
    netgen_flags: dict | None = None,
    submesh_parent: MeshGeometry | None = None,
    cell_subdomain_names: Mapping[str, int | Sequence[int]] | None = None,
    facet_subdomain_names: Mapping[str, int | Sequence[int]] | None = None,
) -> MeshGeometry:
    """Construct a mesh object.

    Meshes may either be created by reading from a mesh file, or by
    providing a PETSc DMPlex object defining the mesh topology.

    Parameters
    ----------
    meshfile : str | pathlib.Path | PETSc.DMPlex | ``netgen.meshing.Mesh`` | firedrake.function.Function | firedrake.function.CoordinatelessFunction
        The mesh file name, a DMPlex object or a Netgen mesh object defining
        mesh topology.  See below for details on supported mesh
        formats.

    Other Parameters
    ----------------
    name : str
        Optional name of the mesh object.
    dim : int | None
        Optional specification of the geometric dimension
        of the mesh (ignored if not reading from mesh file).
        If not supplied the geometric dimension is deduced from
        the topological dimension of entities in the mesh.
    reorder : bool | None
        Optional flag indicating whether to reorder
        meshes for better cache locality.  If not supplied the
        default value in ``parameters["reorder_meshes"]``
        is used.
    distribution_parameters : dict | None
        An optional dictionary of options for parallel mesh distribution.
        Supported keys are

        - ``"partition"``, which may take the value ``None`` (use
          the default choice), ``False`` (do not), ``True``
          (do), or a 2-tuple that specifies a partitioning of
          the cells (only really useful for debugging).
        - ``"partitioner_type"``, which may take ``"chaco"``,
          ``"ptscotch"``, ``"parmetis"``, or ``"shell"``.
        - ``"overlap_type"``, a 2-tuple indicating how to grow
          the mesh overlap.  The first entry should be a
          :class:`firedrake.cython.dmcommon.DistributedMeshOverlapType` instance, and the
          second the number of levels of overlap.
    distribution_name : str | None
        The name of parallel distribution used when checkpointing.
        If not given, the name is automatically generated.
    permutation_name : str | None
        The name of entity permutation (reordering) used when checkpointing.
        If not given, the name is automatically generated.
    comm : mpi4py.MPI.Comm
        The communicator to use when creating the mesh.  If
        not supplied, then the mesh will be created on COMM_WORLD.
        If ``meshfile`` is a DMPlex object, the communicator must be identical
        to or congruent with the DMPlex communicator.
    tolerance : float
        The relative tolerance (i.e. as defined on the reference
        cell) for the distance a point can be from a cell and still be
        considered to be in the cell. Defaults to 0.5. Increase
        this if point at mesh boundaries (either rank local or global) are
        reported as being outside the mesh, for example when creating a
        :func:`~firedrake.mesh.vertexonly.VertexOnlyMesh`. Note that this tolerance uses an L1
        distance (aka 'manhattan', 'taxicab' or rectilinear distance) so
        will scale with the dimension of the mesh.
    netgen_flags : dict | None
        The dictionary of flags to be passed to ngsPETSc. If not given,
        ``{"quad": False, "transform": None, "purify_to_tets": False}``
        is used.
    cell_subdomain_names : collections.abc.Mapping[str, int | collections.abc.Sequence[int]] | None
        A map from a name to the cell subdomain id, or ids, that the name
        will refer to. For example, ``{"fluid": 1, "solid": [2, 3]}`` lets
        ``dx("solid")`` integrate over the cells with subdomain id 2 or 3.
    facet_subdomain_names : collections.abc.Mapping[str, int | collections.abc.Sequence[int]] | None
        A map from a name to the facet subdomain id, or ids, that the name
        will refer to. For example, ``{"walls": [1, 2]}`` lets
        ``DirichletBC(V, 0, "walls")`` apply on the facets with subdomain id
        1 or 2.
    submesh_parent : MeshGeometry | None
        The mesh that this mesh is a submesh of. :func:`.Submesh` sets it.

    Returns
    -------
    MeshGeometry
        The mesh.

    Notes
    -----
    When the mesh is read from a file the following mesh formats
    are supported (determined, case insensitively, from the
    filename extension):

    * Gmsh: with extension `.msh`
    * Exodus: with extension `.e`, `.exo`
    * CGNS: with extension `.cgns`
    * Triangle: with extension `.node`
    * HDF5: with extension `.h5`, `.hdf5`
      (Can only load HDF5 files created by
      :meth:`~.CheckpointFile.save_mesh` method.)

    Subdomain names are loaded from Gmsh physical groups and Netgen regions
    for all entity dimensions. Subdomain names are loaded from Exodus side
    sets for facets only. Currently, subdomain names are not loaded from
    CGNS, Triangle and HDF5 files. Use ``cell_subdomain_names`` and
    ``facet_subdomain_names`` to assign more subdomain names. If a name is
    loaded from the file and also given in these arguments, the name refers
    to the ids from both.

    When ``meshfile`` is a coordinate field, the mesh shares the mesh
    topology of the coordinate field. If ``meshfile`` is the coordinate
    field of an existing mesh, :func:`.Mesh` returns that mesh. Subdomain
    names are stored on the mesh topology, thus the names also apply to
    the meshes that share it.

    .. note::

        When the mesh is created directly from a DMPlex object or a Netgen
        mesh object, the ``dim`` parameter is ignored (the DMPlex already
        knows its geometric and topological dimensions).

    """
    import firedrake.function as function

    if reorder is None:
        reorder = parameters["reorder_meshes"]
    if distribution_parameters is None:
        distribution_parameters = {}
    cell_subdomain_names = cell_subdomain_names or {}
    facet_subdomain_names = facet_subdomain_names or {}

    def add_subdomain_names(
        mesh: MeshGeometry, subdomain_names: list[tuple[int, int, str]],
    ) -> MeshGeometry:
        """Add imported and user-supplied subdomain names to the mesh topology."""
        tdim = mesh.topological_dimension
        for dim, names in ((tdim, cell_subdomain_names), (tdim - 1, facet_subdomain_names)):
            for subdomain_name, subdomain_id in names.items():
                if not isinstance(subdomain_name, str):
                    raise TypeError(f"Expected a string subdomain name, got {subdomain_name!r}")
                for sid in utils.as_tuple(subdomain_id):
                    if not isinstance(sid, numbers.Integral):
                        raise TypeError(f"Expected an integer subdomain id for {subdomain_name!r}, got {sid!r}")
                    subdomain_names.append((dim, int(sid), subdomain_name))
        for dim, subdomain_id, subdomain_name in subdomain_names:
            named_ids = mesh.topology.subdomain_names.setdefault(dim, {}).setdefault(subdomain_name, [])
            # A mesh made from a coordinate field shares the mesh topology, and
            # thus the subdomain names, of the mesh of that field. Skip the ids
            # that the name already refers to, so that each id occurs once.
            if subdomain_id not in named_ids:
                named_ids.append(subdomain_id)
        return mesh

    if isinstance(meshfile, Path):
        meshfile = str(meshfile)
    # The dimension, subdomain id and name of each named subdomain
    subdomain_names = []
    if isinstance(meshfile, str) and \
       any(meshfile.lower().endswith(ext) for ext in ['.h5', '.hdf5']):
        from firedrake.output import CheckpointFile

        with CheckpointFile(meshfile, 'r', comm=comm) as afile:
            mesh = afile.load_mesh(name=name, reorder=reorder,
                                   distribution_parameters=distribution_parameters)
        return add_subdomain_names(mesh, subdomain_names)
    if isinstance(meshfile, (function.Function, function.CoordinatelessFunction)):
        mesh = make_mesh_from_coordinates(meshfile.topological, name, tolerance=tolerance)
        return add_subdomain_names(mesh, subdomain_names)

    from_netgen = netgen and isinstance(meshfile, netgen.libngpy._meshing.Mesh)

    # We don't need to worry about using a user comm in these cases as
    # they all immediately call a petsc4py which in turn uses a PETSc
    # internal comm
    if isinstance(meshfile, PETSc.DMPlex):
        plex = meshfile
        if MPI.Comm.Compare(comm, plex.comm.tompi4py()) not in {MPI.CONGRUENT, MPI.IDENT}:
            raise ValueError("Communicator used to create `plex` must be at least congruent to the communicator used to create the mesh")
    elif from_netgen:
        if netgen_flags is None:
            netgen_flags = {"quad": False, "transform": None, "purify_to_tets": False}
        plex, netgen_mesh, subdomain_names = _from_netgen(meshfile, netgen_flags, comm)
        plex.setName(_generate_default_mesh_topology_name(name))

    else:
        basename, ext = os.path.splitext(meshfile)
        if ext.lower() in ['.e', '.exo']:
            plex, subdomain_names = _from_exodus(meshfile, comm)
        elif ext.lower() == '.cgns':
            plex = _from_cgns(meshfile, comm)
        elif ext.lower() == '.msh':
            plex, subdomain_names = _from_gmsh(meshfile, comm, dim)
        elif ext.lower() == '.node':
            plex = _from_triangle(meshfile, dim, comm)
        else:
            raise RuntimeError(f"Mesh file {meshfile} has unknown format '{ext[1:]}'.")
        plex.setName(_generate_default_mesh_topology_name(name))
    # Create mesh topology
    topology = MeshTopology(plex, name=plex.getName(), reorder=reorder,
                            distribution_parameters=distribution_parameters,
                            distribution_name=distribution_name,
                            permutation_name=permutation_name,
                            submesh_parent=submesh_parent.topology if submesh_parent else None,
                            comm=comm)
    mesh = make_mesh_from_mesh_topology(topology, name)

    if from_netgen:
        mesh.netgen_mesh = netgen_mesh
        mesh.netgen_flags = netgen_flags

        # Curve the mesh, if requested
        degree = netgen_flags.get("degree", 1)
        if degree != 1:
            permutation_tol = netgen_flags.get("permutation_tol", None)
            cg = netgen_flags.get("cg", None)
            coordinates = mesh.curve_field(
                order=degree,
                permutation_tol=permutation_tol,
                cg_field=cg,
            )
            # Do not redistribute the mesh
            reorder_noop = None
            temp = Mesh(coordinates,
                        reorder=reorder_noop,
                        distribution_parameters=DISTRIBUTION_PARAMETERS_NOOP,
                        comm=mesh.comm)
            temp.netgen_mesh = mesh.netgen_mesh
            temp.netgen_flags = mesh.netgen_flags
            temp.sfBC = mesh.sfBC
            temp.sfBC_orig = mesh.sfBC_orig
            temp._distribution_parameters = mesh._distribution_parameters
            temp._did_reordering = mesh._did_reordering
            mesh = temp

    # Each rank only reads the names of its own subdomains. Sort the union
    # over all ranks so that every rank names the subdomains in the same order.
    with temp_internal_comm(mesh.comm) as icomm:
        subdomain_names = sorted(set().union(*icomm.allgather(subdomain_names)))

    mesh.submesh_parent = submesh_parent
    mesh._tolerance = tolerance

    return add_subdomain_names(mesh, subdomain_names)
