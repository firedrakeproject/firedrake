import numpy as np
import warnings
from fractions import Fraction
from collections import defaultdict
from collections.abc import Sequence
from functools import cached_property

import petsctools
import pyop3 as op3

import firedrake
from firedrake import utils
from firedrake.cython import mgimpl as impl
import firedrake.cython.dmcommon as dmcommon
from .utils import set_level
from pyop3.dtypes import IntType

__all__ = ("HierarchyBase", "MeshHierarchy", "ExtrudedMeshHierarchy", "NonNestedHierarchy",
           "SemiCoarsenedExtrudedHierarchy", "SubmeshHierarchy")


def make_unoverlapped_dm(dm):
    """Effectively invert dm.distributeOverlap().

    The resulting plex has the identical data structure as the one before
    distributeOverlap(). This is algorithmically guaranteed.
    """
    tdim = dm.getDimension()
    dm = dmcommon.submesh_create(dm, tdim, "depth", tdim, ignore_label_halo=True)
    dm.removeLabel("firedrake_is_ghost")
    return dm


class HierarchyBase(object):
    """An encapsulation of a hierarchy of meshes.

    Parameters
    ----------
    meshes : collections.abc.Sequence[firedrake.mesh.geometry.MeshGeometry]
        List of meshes (coarse to fine).
    coarse_to_fine_cells : dict[int | fractions.Fraction, numpy.ndarray | None] | None
        Optional dictionary of numpy arrays keyed by level pair, mapping each
        coarse cell to its fine children. Every row is as wide as the busiest
        coarse cell's count. After adaptive refinement, a coarse cell that
        was not refined has fewer children, so its row is right-padded with
        -1. Here -1 is only padding. Omit this and ``fine_to_coarse_cells``
        together to derive both maps from ``fine_to_coarse_points``.
    fine_to_coarse_cells : dict[int | fractions.Fraction, numpy.ndarray | None] | None
        Optional dictionary of numpy arrays keyed by level, mapping each fine
        cell to its coarse parent cell. Here -1 marks a fine cell that has
        no parent in the coarse mesh. This happens in a `SubmeshHierarchy`
        that contains interior facets. A fine facet inside a coarse cell
        comes from that volume cell, which is not a cell of the coarse
        submesh. Omit this and ``coarse_to_fine_cells`` together to derive
        both maps from ``fine_to_coarse_points``.
    refinements_per_level : int
        Number of mesh refinements each multigrid level should "see".
    nested : bool
        Is this mesh hierarchy nested?
    fine_to_coarse_points : dict[int | fractions.Fraction, numpy.ndarray | None] | None
        Dict of numpy arrays for each level that was refined from the level
        below it. Each array maps fine DMPlex points to their coarse DMPlex
        source points, or to -1 when no corresponding coarse point is present.
        Cell maps derived from this point map follow Firedrake cell numbering.
        For a redistributed level, the fine points and cells use the numbering
        of the mesh before redistribution.
    redistribute : bool
        Whether to redistribute each new level if a rank owns no cells.

    Notes
    -----
    Most of the time, you do not need to create this object yourself, instead
    using `MeshHierarchy`, `ExtrudedMeshHierarchy`, or `NonNestedHierarchy`.
    """
    def __init__(self, meshes, coarse_to_fine_cells=None, fine_to_coarse_cells=None,
                 refinements_per_level=1, nested=False,
                 fine_to_coarse_points=None, redistribute: bool = True):
        petsctools.cite("Mitchell2016")
        self._meshes = list(meshes)
        self.meshes = self._meshes[::refinements_per_level]
        self._original_meshes = {}
        self.refinements_per_level = refinements_per_level
        self.nested = nested
        self.redistribute = redistribute
        self.fine_to_coarse_points = dict(fine_to_coarse_points or {})
        if (coarse_to_fine_cells is None) != (fine_to_coarse_cells is None):
            raise ValueError("coarse_to_fine_cells and fine_to_coarse_cells must be provided together")
        for i, m in enumerate(self._meshes):
            self._set_level(m, i)
        if coarse_to_fine_cells is None:
            coarse_to_fine_cells = {}
            fine_to_coarse_cells = {Fraction(0, 1): None}
            for i, (coarse, fine) in enumerate(zip(self._meshes[:-1], self._meshes[1:])):
                level = Fraction(i+1, refinements_per_level)
                c2f, f2c = impl.coarse_to_fine_cells(
                    coarse, self._original_meshes.get(level, fine), self.fine_to_coarse_points[level])
                coarse_to_fine_cells[Fraction(i, refinements_per_level)] = c2f
                fine_to_coarse_cells[level] = f2c
        self.coarse_to_fine_cells = coarse_to_fine_cells
        self.fine_to_coarse_cells = fine_to_coarse_cells
        self._shared_data_cache = defaultdict(dict)

    def _set_level(self, mesh: firedrake.MeshGeometry, refinement: int) -> None:
        """Give both partitions of a refined mesh the same multigrid level.

        Parameters
        ----------
        mesh : firedrake.mesh.geometry.MeshGeometry
            The mesh after refinement and any redistribution.
        refinement : int
            The number of refinements from the coarsest mesh.
        """
        level, remainder = divmod(refinement, self.refinements_per_level)
        if remainder:
            level = Fraction(refinement, self.refinements_per_level)
        set_level(mesh, self, level)
        if refinement and mesh.submesh_point_sf is not None:
            # The refinement maps use the partition before redistribution.
            original = mesh.submesh_parent
            self._original_meshes[level] = original
            original.topology_dm.setRefineLevel(refinement)
            set_level(original, self, level)

    @cached_property
    def comm(self):
        comm = self[0].comm
        if not all(m.comm == comm for m in self):
            raise NotImplementedError("All meshes in hierarchy must be on same communicator")
        return comm

    def __iter__(self):
        """Iterate over the hierarchy of meshes from coarsest to finest."""
        for m in self.meshes:
            yield m

    def __len__(self):
        """Return the size of hierarchy."""
        return len(self.meshes)

    def __getitem__(self, idx):
        """Return a mesh in the hierarchy.

        Parameters
        ----------
        idx : int | slice
            The index or slice of meshes to return.
        """
        return self.meshes[idx]

    def add_mesh(self, mesh, coarse_to_fine_cells=None, fine_to_coarse_cells=None):
        """Add a mesh on top of the finest level of the hierarchy.

        Only supported for hierarchies with ``refinements_per_level == 1``.

        Parameters
        ----------
        mesh : firedrake.mesh.geometry.MeshGeometry
            The mesh to add, usually obtained by calling
            :meth:`~firedrake.mesh.geometry.MeshGeometry.refine_marked_elements` on the
            current finest mesh.
        coarse_to_fine_cells : numpy.ndarray | None
            Map from the cells of the current finest mesh to the cells of
            ``mesh``. Defaults to the map ``mesh`` recorded when it was
            adaptively refined.
        fine_to_coarse_cells : numpy.ndarray | None
            Map from the cells of ``mesh`` to the cells of the current finest
            mesh. Defaults the same way as ``coarse_to_fine_cells``.

        Returns
        -------
        firedrake.mesh.geometry.MeshGeometry
            The mesh that was added.
        """
        if self.refinements_per_level != 1:
            raise NotImplementedError("Cannot add a mesh to a hierarchy with "
                                      "refinements_per_level > 1")
        fine_to_coarse_points = None
        if mesh._adaptive_parent is self[-1]:
            fine_to_coarse_points = mesh._adaptive_fine_to_coarse_points
        need_maps = coarse_to_fine_cells is None or fine_to_coarse_cells is None
        if need_maps and fine_to_coarse_points is None and self.nested:
            raise ValueError("Expecting a mesh adaptively refined from the finest "
                             "level of this hierarchy, or explicit cell maps")

        level = len(self.meshes)
        self._set_level(mesh, level)
        if need_maps and fine_to_coarse_points is not None:
            coarse_to_fine_cells, fine_to_coarse_cells = impl.coarse_to_fine_cells(
                self[-1], self._original_meshes.get(level, mesh), fine_to_coarse_points)
        self._meshes.append(mesh)
        self.meshes.append(mesh)
        mesh.topology_dm.setRefineLevel(level)
        self.coarse_to_fine_cells[Fraction(level - 1, 1)] = coarse_to_fine_cells
        self.fine_to_coarse_cells[Fraction(level, 1)] = fine_to_coarse_cells
        self.fine_to_coarse_points[Fraction(level, 1)] = fine_to_coarse_points
        return mesh

    def adapt(self, eta, theta: float):
        """Add a new mesh to the hierarchy by locally refining the finest mesh
        with a simplified variant of Dorfler marking.

        Parameters
        ----------
        eta : firedrake.function.Function
            A DG0 :class:`~firedrake.function.Function` with the local error estimator.
        theta : float
            The threshold for marking as a fraction of the maximum error.

        Returns
        -------
        firedrake.mesh.geometry.MeshGeometry
            The mesh that was added.

        Notes
        -----
        Dorfler marking involves sorting all of the elements by decreasing
        error estimator and taking the minimal set that exceeds some fixed
        fraction of the total error. What this code implements is the simpler
        variant that doesn't have a proof of convergence (as far as I know)
        but works as well in practice.
        """
        if not isinstance(eta, (firedrake.Function, firedrake.Cofunction)):
            raise TypeError(f"eta must be a Function or Cofunction, not a {type(eta).__name__}")
        M = eta.function_space()
        if M.finat_element.space_dimension() != 1:
            raise ValueError("eta must be a Function or Cofunction in DG0")
        mesh = self[-1]
        if M.mesh() is not mesh:
            raise ValueError("eta must be defined on the finest mesh of the hierarchy")

        # Take the maximum over all processes
        with eta.dat.vec_ro as evec:
            _, eta_max = evec.max()

        markers = firedrake.Function(M)
        markers.dat.data_wo[eta.dat.data_ro > theta * eta_max] = 1
        return self.add_mesh(
            mesh.refine_marked_elements(markers, redistribute=self.redistribute))


def MeshHierarchy(mesh, refinement_levels=0,
                  refinements_per_level=1,
                  netgen_flags=None,
                  reorder=None,
                  distribution_parameters=None, callbacks=None,
                  mesh_builder=firedrake.Mesh, nested=True,
                  redistribute: bool = True):
    """Build a hierarchy of meshes by uniformly refining a coarse mesh.

    Parameters
    ----------
    mesh : firedrake.mesh.geometry.MeshGeometry
        The coarse mesh to refine.
    refinement_levels : int
        The number of levels of uniform refinement. This may be dynamically
        increased by :meth:`HierarchyBase.adapt` or
        :meth:`HierarchyBase.add_mesh`.
    refinements_per_level : int
        The number of refinements for each level in the hierarchy.
        Adaptive refinement only supports one refinement per level.
    netgen_flags : dict | None
        Options for a mesh generated by Netgen. If ``mesh`` was generated by
        Netgen and this value is ``None``, the hierarchy reuses its Netgen
        flags. The vertices of each refined mesh are snapped onto the Netgen
        geometry. The ``"degree"`` option sets the degree of the curved
        coordinates, either as an integer or as a sequence with one entry per
        level in the hierarchy. The ``"cg"`` option sets their continuity.
    reorder : bool | None
        Optional flag indicating whether to reorder the
        refined meshes.
    distribution_parameters : dict | None
        Options controlling mesh distribution, see :py:func:`.Mesh`
        for details.  If ``None``, use the same distribution
        parameters as were used to distribute the coarse mesh,
        otherwise, these options override the default.
    callbacks : tuple[collections.abc.Callable, collections.abc.Callable] | None
        A 2-tuple of callbacks to call before and
        after refinement of the DM.  The before callback receives
        the DM to be refined (and the current level), the after
        callback receives the refined DM (and the current level).
    mesh_builder : collections.abc.Callable
        Function to turn a DM into a ``Mesh``. Used by pyadjoint.
    nested : bool
        Are the meshes added to this hierarchy required to be nested? If
        `False`, :meth:`HierarchyBase.add_mesh` accepts a mesh that was not
        adaptively refined from the finest level.
    redistribute : bool
        Whether to redistribute each refined mesh if a rank owns no cells.
        Set this option to ``False`` if you need explicit prolongation matrices
        or want to build an extruded hierarchy or a hierarchy of submeshes.

    Returns
    -------
    firedrake.mg.mesh.HierarchyBase
        The mesh hierarchy.
    """

    nlevels = refinement_levels + 1
    is_netgen = hasattr(mesh, "netgen_mesh")
    if netgen_flags is not None and not isinstance(netgen_flags, dict):
        raise TypeError("netgen_flags must be a dictionary or None")
    if netgen_flags is not None and not is_netgen:
        raise RuntimeError("Cannot pass netgen_flags to a mesh that was not generated by Netgen.")
    if is_netgen:
        utils.check_netgen_installed()
        from firedrake.netgen import _snap_to_netgen, _curve_netgen_mesh
        if netgen_flags is None:
            netgen_flags = mesh.netgen_flags
        degree = netgen_flags.get("degree", 1)
        if isinstance(degree, int):
            degree = (degree,) * nlevels
        if len(degree) != nlevels:
            raise ValueError(f"Expecting one coordinate degree per level in the hierarchy ({nlevels}), "
                             f"got {len(degree)}.")
        cg_field = netgen_flags.get("cg")
        ngmeshes = [mesh.netgen_mesh]
        mesh = _curve_netgen_mesh(mesh, degree[0], cg_field=cg_field)

    if callbacks is not None:
        before, after = callbacks
    else:
        before = after = lambda dm, i: None

    if distribution_parameters is None:
        distribution_parameters = mesh._distribution_parameters
    parameters = dict(distribution_parameters, partition=False)

    meshes = [mesh]
    fine_to_coarse_points = {}
    nref = refinement_levels * refinements_per_level
    dms = []
    for i in range(nref):
        if not dms:
            dms.append(make_unoverlapped_dm(meshes[-1].topology_dm))
            dms[0].setRefinementUniform(True)

        cdm = dms[-1]
        if i % refinements_per_level == 0:
            before(cdm, i)
        cdm.setSaveTransform()
        rdm = cdm.refine()
        if i % refinements_per_level == 0:
            after(rdm, i)
        if is_netgen:
            ngmeshes.append(_snap_to_netgen(rdm, mesh.netgen_mesh))
        # Fix up coords if refining embedded circle or sphere
        if hasattr(mesh, '_radius'):
            # FIXME, really we need some CAD-like representation
            # of the boundary we're trying to conform to.  This
            # doesn't DTRT really for cubed sphere meshes (the
            # refined meshes are no longer gnonomic).
            coords = rdm.getCoordinatesLocal().array.reshape(-1, mesh.geometric_dimension)
            scale = mesh._radius / np.linalg.norm(coords, axis=1).reshape(-1, 1)
            coords *= scale

        dms.append(rdm)

        # Uniform refinement preserves the set of ranks that own cells.
        # Defer mesh construction until redistribution or the last refinement.
        redistribute_level = redistribute and meshes[-1].has_empty_rank
        if not redistribute_level and i + 1 < nref:
            continue

        # Save the point numberings before mesh_builder adds overlap in place.
        lgmaps = [impl.create_lgmap(dm) for dm in dms]
        points = [impl.transform_source_points(dm) for dm in dms[1:]]
        start = len(meshes) - 1
        for j, dm in enumerate(dms[1:], start + 1):
            fmesh = mesh_builder(
                dm,
                dim=mesh.geometric_dimension,
                distribution_parameters=parameters,
                reorder=reorder,
                comm=mesh.comm,
            )
            if is_netgen:
                fmesh.netgen_mesh = ngmeshes[j]
                fmesh.netgen_flags = netgen_flags
                level, remainder = divmod(j, refinements_per_level)
                if remainder == 0:
                    fmesh = _curve_netgen_mesh(fmesh, degree[level], cg_field=cg_field)
            meshes.append(fmesh)

        with op3.mpi.temp_internal_comm(mesh.comm) as icomm:
            num_halo_cells = icomm.allreduce(
                sum(m.cells.local_size - m.cells.owned.local_size for m in meshes[start:])
            )
        if not num_halo_cells:
            lgmaps = [None] * len(dms)
        for j, source_points in enumerate(points):
            level = Fraction(start + j + 1, refinements_per_level)
            fine_to_coarse_points[level] = impl.overlapped_fine_to_coarse_points(
                meshes[start + j], meshes[start + j + 1], source_points, lgmaps[j], lgmaps[j + 1])

        if redistribute_level:
            meshes[-1] = firedrake.Submesh(meshes[-1], redistribute=True)
            if is_netgen:
                meshes[-1].netgen_mesh = ngmeshes[-1]
                meshes[-1].netgen_flags = netgen_flags
        dms.clear()

    for i, m in enumerate(meshes):
        # Firedrake counts multigrid levels, PETSc counts refinements
        m.topology_dm.setRefineLevel(i)

    return HierarchyBase(meshes, refinements_per_level=refinements_per_level,
                         nested=nested, fine_to_coarse_points=fine_to_coarse_points,
                         redistribute=redistribute)


def ExtrudedMeshHierarchy(base_hierarchy: HierarchyBase,
                          height: float,
                          base_layer: int = -1,
                          refinement_ratio: int = 2,
                          layers: Sequence[int] | None = None,
                          kernel=None,
                          extrusion_type: str = 'uniform',
                          periodic: bool = False,
                          gdim: int | None = None,
                          mesh_builder=firedrake.ExtrudedMesh
                          ) -> HierarchyBase:
    """Build a hierarchy of extruded meshes by extruding a hierarchy of meshes.

    Parameters
    ----------
    base_hierarchy : firedrake.mg.mesh.HierarchyBase
        The unextruded base mesh hierarchy to extrude.
    height : float
        The height of the domain to extrude to. This is in contrast to the
        extrusion routines, which take ``layer_height``, the height of an
        individual layer. The height of an individual layer varies when the
        hierarchy is refined in the extruded dimension.
    base_layer : int
        The number of layers to use for the coarsest grid.
    refinement_ratio : int
        The ratio by which to increase ``base_layer`` at every refinement. A
        value of 2 gives standard uniform refinement, and a value of 1 does
        not refine in the extruded dimension, which gives a semicoarsened
        hierarchy.
    layers : collections.abc.Sequence[int] | None
        An alternative to specifying ``base_layer`` and ``refinement_ratio``.
        This sequence gives the number of layers at each level in the
        extruded hierarchy. Do not combine this option with ``base_layer`` and
        ``refinement_ratio``. The ratio of successive entries must be an
        integer for the multigrid transfer operators to work.
    kernel : pyop3.insn.base.Function | None
        An optional kernel that computes the coordinates of the extruded mesh.
    extrusion_type : str
        The algorithm that computes the extruded coordinates. Supported
        values include ``"uniform"``, ``"radial"``,
        ``"radial_hedgehog"``, and ``"custom"``.
    periodic : bool
        Whether to identify the top and bottom boundaries of each extruded
        mesh. Periodic extrusion requires a constant number of layers.
    gdim : int | None
        The number of spatial dimensions in the resulting mesh. This value is
        used only when ``kernel`` is provided.
    mesh_builder : collections.abc.Callable
        The function that turns a ``Mesh`` into an extruded mesh. This is used
        by pyadjoint.

    Returns
    -------
    firedrake.mg.mesh.HierarchyBase
        The hierarchy of extruded meshes.
    """
    if not isinstance(base_hierarchy, HierarchyBase):
        raise ValueError(f"Expecting a HierarchyBase, not a {type(base_hierarchy)!r}")
    if any(m.extruded for m in base_hierarchy):
        raise ValueError("Meshes in base hierarchy must not be extruded")

    if base_hierarchy._original_meshes:
        raise NotImplementedError("Extrusion requires local cell maps. Build the base hierarchy with redistribute=False.")

    if layers is None:
        if base_layer == -1:
            raise ValueError("Must specify number of layers for coarsest grid with base_layer=N")
        layers = [base_layer * refinement_ratio**idx for idx in range(len(base_hierarchy._meshes))]
    else:
        if base_layer != -1:
            raise ValueError("Can't specify both layers and base_layer")

    meshes = [mesh_builder(m, layer, kernel=kernel,
                           layer_height=height/layer,
                           extrusion_type=extrusion_type,
                           periodic=periodic,
                           gdim=gdim)
              for (m, layer) in zip(base_hierarchy._meshes, layers)]

    # fine_to_coarse has an extra 'None' prepended to it
    f2c_keys = list(base_hierarchy.fine_to_coarse_cells.keys())

    coarse_to_fine_cells = {}
    fine_to_coarse_cells = {f2c_keys[0]: None}
    for coarse_mesh, fine_mesh, c2f_key, f2c_key, base_coarse_to_fine_cells_per_layer in zip(
        meshes[:-1],
        meshes[1:],
        base_hierarchy.coarse_to_fine_cells.keys(),
        f2c_keys[1:],
        base_hierarchy.coarse_to_fine_cells.values(),
        strict=True,
    ):
        c2f, f2c = _make_extruded_cell_maps(coarse_mesh, fine_mesh, base_coarse_to_fine_cells_per_layer)
        coarse_to_fine_cells[c2f_key] = c2f
        fine_to_coarse_cells[f2c_key] = f2c

    return HierarchyBase(meshes,
                         coarse_to_fine_cells,
                         fine_to_coarse_cells,
                         refinements_per_level=base_hierarchy.refinements_per_level,
                         nested=base_hierarchy.nested)


def SemiCoarsenedExtrudedHierarchy(base_mesh, height, nref=1, base_layer=-1, refinement_ratio=2, layers=None,
                                   kernel=None, extrusion_type='uniform', gdim=None,
                                   mesh_builder=firedrake.ExtrudedMesh):
    """Build a hierarchy of extruded meshes with refinement only in the extruded dimension.

    Parameters
    ----------
    base_mesh : firedrake.mesh.geometry.MeshGeometry
        The unextruded base mesh to extrude.
    height : float
        The height of the domain to extrude to. This is in contrast
        to the extrusion routines, which take in layer_height, the height of
        an individual layer. This is because when refining in the extruded
        dimension, the height of an individual layer will vary.
    nref : int
        Number of refinements.
    base_layer : int
        The number of layers to use the extrusion of the coarsest
        grid.
    refinement_ratio : int
        The ratio by which base_layer should be increased
        on every refinement. refinement_ratio = 2 means standard uniform
        refinement. refinement_ratio = 1 means to not refine in the extruded
        dimension, i.e. the multigrid hierarchy will use semicoarsening.
    layers : collections.abc.Sequence[int] | None
        As an alternative to specifying base_layer and refinement_ratio,
        one may specify directly the number of layers to be used by each level
        in the extruded hierarchy. This option cannot be combined with base_layer
        and refinement_ratio. Note that the ratio of successive entries in this
        iterable must be an integer for the multigrid transfer operators to work.
    kernel : pyop3.insn.base.Function | None
        An optional kernel that computes the coordinates of the extruded mesh.
    extrusion_type : str
        The algorithm that computes the extruded coordinates.
    gdim : int | None
        The number of spatial dimensions in the resulting mesh.
    mesh_builder : collections.abc.Callable
        Function used to turn a ``Mesh`` into an
        extruded mesh. Used by pyadjoint.

    Notes
    -----
    See :func:`~.ExtrudedMesh` for the meaning of the remaining parameters.

    See also :func:`~.ExtrudedMeshHierarchy` if you want to extrude a
    hierarchy of unstructured meshes.
    """
    if not isinstance(base_mesh, firedrake.mesh.MeshGeometry):
        raise ValueError(f"Can only extruded a mesh, not a {type(base_mesh)}")
    if base_mesh.extruded:
        raise ValueError("Base mesh must not be extruded")
    if layers is None:
        if base_layer == -1:
            raise ValueError("Must specify number of layers for coarsest grid with base_layer=N")
        layers = [base_layer * refinement_ratio**idx for idx in range(nref+1)]
    else:
        if base_layer != -1:
            raise ValueError("Can't specify both layers and base_layer")
        if len(layers) == nref+1:
            raise ValueError("Need to provide a number of layers for every refined mesh. "
                             f"Got {len(layers)}, needed {nref+1}")

    meshes = [mesh_builder(base_mesh, layer, kernel=kernel,
                           layer_height=height/layer,
                           extrusion_type=extrusion_type,
                           gdim=gdim)
              for layer in layers]

    f2c_keys = [Fraction(i, 1) for i in range(len(layers))]
    c2f_keys = f2c_keys

    coarse_to_fine_cells = {}
    fine_to_coarse_cells = {f2c_keys[0]: None}
    for meshc, meshf, c2f_key, f2c_key in zip(
        meshes[:-1],
        meshes[1:],
        c2f_keys[:-1],
        f2c_keys[1:],
        strict=True,
    ):
        # we don't refine in this direction so the map is identity
        base_c2f_cells_per_layer = np.arange(meshc.cells.local_size, dtype=IntType)
        base_c2f_cells_per_layer = base_c2f_cells_per_layer.reshape((-1, 1))
        c2f, f2c = _make_extruded_cell_maps(meshc, meshf, base_c2f_cells_per_layer)
        coarse_to_fine_cells[c2f_key] = c2f
        fine_to_coarse_cells[f2c_key] = f2c

    return HierarchyBase(meshes, coarse_to_fine_cells, fine_to_coarse_cells,
                         refinements_per_level=1,
                         nested=True)


def _make_extruded_cell_maps(coarse_mesh, fine_mesh, base_coarse_to_fine_cells_per_layer):
    # Consider the following case (assume a zero cell too)
    #
    #     x-----------x   ->   x-----x-----x
    #           1                 2     3
    #
    # c2f : {1: [2, 3]}
    # f2c : {2: 1, 3: 1}
    #
    # If we extrude it
    #
    #     x-----------x        x-----x-----x
    #     |           |        | 11  | 15  |
    #     |     3     |        x-----x-----x
    #     |           |        | 10  | 14  |
    #     x-----------x   ->   x-----x-----x
    #     |           |        |  9  | 13  |
    #     |     2     |        x-----x-----x
    #     |           |        |  8  | 12  |
    #     x-----------x        x-----x-----x
    #
    # c2f : {2: [8, 9, 12, 13], 3: [10, 11, 14, 15]}
    # f2c : {8: 2, 9: 2, 10: 3, 11:3, 12:2, 13:2, 14: 3, 15: 3}
    num_coarse_layers = coarse_mesh.layers - 1
    num_fine_layers = fine_mesh.layers - 1
    num_fine_cells_per_coarse_cell_vert = num_fine_layers // num_coarse_layers
    num_base_cells, num_fine_cells_per_coarse_cell_horiz = \
        base_coarse_to_fine_cells_per_layer.shape
    num_coarse_cells = num_base_cells * num_coarse_layers
    num_fine_cells = (
        num_coarse_cells
        * num_fine_cells_per_coarse_cell_horiz
        * num_fine_cells_per_coarse_cell_vert
    )

    coarse_to_fine_cells_per_refinement = np.empty(
        (
            num_coarse_cells,
            num_fine_cells_per_coarse_cell_horiz,
            num_fine_cells_per_coarse_cell_vert,
        ),
        dtype=IntType,
    )
    fine_to_coarse_cells_per_refinement = np.empty(num_fine_cells, dtype=IntType)
    # e.g. ..., (1, [2, 3]), ...
    for coarse_base_cell, fine_base_cells in enumerate(base_coarse_to_fine_cells_per_layer):
        for i in range(num_coarse_layers):  # e.g. 0..2
            # e.g. 2 (i=0) or 3 (i=1)
            coarse_cell = coarse_base_cell * num_coarse_layers + i
            # e.g. 2 (i=0) or 3 (i=1)
            for j, fine_base_cell in enumerate(fine_base_cells):
                # e.g. 2*4+0*2 or 2*4+1*2 or 3*4+0*2 or 3*4+1*2
                start = fine_base_cell*num_fine_layers + i*num_fine_cells_per_coarse_cell_vert
                fine_cells_vert = range(start, start+num_fine_cells_per_coarse_cell_vert)
                coarse_to_fine_cells_per_refinement[coarse_cell, j, :] = fine_cells_vert
                fine_to_coarse_cells_per_refinement[fine_cells_vert] = coarse_cell

    coarse_to_fine_cells = \
        coarse_to_fine_cells_per_refinement.reshape((num_coarse_cells, -1))
    fine_to_coarse_cells = \
        fine_to_coarse_cells_per_refinement.reshape((-1, 1))
    return coarse_to_fine_cells, fine_to_coarse_cells


def AdaptiveMeshHierarchy(*args, **kwargs):
    """Deprecated alias for `MeshHierarchy`."""
    warnings.warn(
        "The ``AdaptiveMeshHierarchy`` constructor is deprecated and will be removed in a future "
        "release. Please use the ``MeshHierarchy`` constructor instead.", FutureWarning
    )
    return MeshHierarchy(*args, **kwargs)


def NonNestedHierarchy(*meshes):
    return HierarchyBase(meshes, [None for _ in meshes], [None for _ in meshes],
                         nested=False)


def SubmeshHierarchy(parent_hierarchy: HierarchyBase,
                     subdim: int | None = None,
                     subdomain_id: int | Sequence | None = None,
                     label_name: str | None = None,
                     name: str | None = None,
                     ignore_halo: bool = False,
                     reorder: bool | None = None,
                     comm=None):
    """Build a hierarchy of submeshes from an existing mesh hierarchy.

    Parameters
    ----------
    parent_hierarchy : firedrake.mg.mesh.HierarchyBase
        Parent mesh hierarchy.
    subdim : int | None
        Topological dimension of the submesh.
        Defaults to ``mesh.topological_dimension``.
    subdomain_id : int | collections.abc.Sequence[int] | None
        Subdomain ID representing the submesh.
        If `None` the submesh will cover the entire domain.
        This is useful to obtain a codim-1 submesh over all facets or
        a submesh over a different communicator.
    label_name : str | None
        Name of the label to search ``subdomain_id`` in.
        Defaults to ``'Cell Sets'`` or ``'Face Sets'`` depending on ``subdim``.
    name : str | None
        Name of the submesh.
        Defaults to ``mesh.name + "_submesh"``.
    ignore_halo : bool
        Whether to exclude the halo from the submesh.
    reorder : bool | None
        Whether to reorder the mesh entities. By default,
        the submesh will be reordered if the parent mesh was reordered.
    comm : mpi4py.MPI.Comm | petsc4py.PETSc.Comm | None
        An optional sub-communicator to define the submesh.
        By default, the submesh is defined on `mesh.comm`.

    Returns
    -------
    firedrake.mg.mesh.HierarchyBase
        The submesh hierarchy.

    Notes
    -----
    A facet submesh that contains interior facets, such as the skeleton
    obtained with ``subdim=tdim-1`` and ``subdomain_id=None``, is only
    partially nested. A fine facet inside a coarse cell has no parent in the
    coarse submesh.
    Injection is still possible, because the fine children of each coarse
    facet cover it. `prolong` and `restrict` raise `NotImplementedError`
    when a fine node lies only on facets without a parent.
    """
    if parent_hierarchy._original_meshes:
        raise NotImplementedError("SubmeshHierarchy requires local point maps. Build the parent hierarchy with redistribute=False.")
    meshes = [firedrake.Submesh(mesh,
                                subdim=subdim, subdomain_id=subdomain_id,
                                label_name=label_name, name=name,
                                ignore_halo=ignore_halo, reorder=reorder,
                                comm=comm)
              for mesh in parent_hierarchy._meshes]

    refinements_per_level = parent_hierarchy.refinements_per_level
    fine_to_coarse_points = {}
    for i, (coarse, fine) in enumerate(zip(meshes[:-1], meshes[1:])):
        level = Fraction(i+1, refinements_per_level)
        parent_points = parent_hierarchy.fine_to_coarse_points.get(level)
        if parent_points is None:
            raise ValueError("SubmeshHierarchy requires a hierarchy whose DMPlex "
                             f"points on level {level} are refined from the level below")
        # Map fine submesh points through the parent hierarchy, then translate
        # them into coarse-submesh numbering. A source outside the coarse
        # submesh remains -1; for example, a new interior facet can have a
        # coarse volume cell as its source.
        coarse_subpoints = coarse.topology_dm.getSubpointIS().indices
        parent_to_coarse = np.full(parent_hierarchy._meshes[i].topology_dm.getChart()[1], -1, dtype=IntType)
        parent_to_coarse[coarse_subpoints] = np.arange(len(coarse_subpoints), dtype=IntType)
        points = impl.compose_points(parent_points, fine.topology_dm.getSubpointIS().indices)
        fine_to_coarse_points[level] = impl.compose_points(parent_to_coarse, points)

    for i, m in enumerate(meshes):
        m.topology_dm.setRefineLevel(i)
    return HierarchyBase(meshes, refinements_per_level=refinements_per_level,
                         nested=parent_hierarchy.nested,
                         fine_to_coarse_points=fine_to_coarse_points)
