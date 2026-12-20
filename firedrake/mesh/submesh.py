from collections.abc import Sequence
import numbers
from typing import Literal

import numpy as np
import petsctools
import pyop3 as op3
from pyop3.mpi import temp_internal_comm
import ufl
from ufl.domain import extract_unique_domain

from firedrake import utils
from firedrake.cython import dmcommon
from firedrake.petsc import PETSc
from firedrake.utils import IntType
from firedrake.mesh.extruded import ExtrudedMeshTopology
from firedrake.mesh.geometry import DEFAULT_MESH_NAME, Mesh, MeshGeometry, _generate_default_mesh_coordinates_name
from firedrake.mesh.topology import DISTRIBUTION_PARAMETERS_NOOP, MeshTopology, _generate_default_mesh_topology_name
from firedrake.mesh.vertexonly import VertexOnlyMeshTopology


def RelabeledMesh(mesh, indicator_functions, subdomain_ids, **kwargs):
    """Construct a new mesh that has new subdomain ids.

    Parameters
    ----------
    mesh : firedrake.mesh.geometry.MeshGeometry
        Base :class:`~.MeshGeometry` object using which the
        new one is constructed.
    indicator_functions : collections.abc.Sequence[firedrake.function.Function]
        List of indicator functions that mark
        selected entities (cells or facets) as 1; must use
        "DP"/"DQ" (degree 0) functions to mark cell entities and
        "P" (degree 1) functions in 1D or "HDiv Trace" (degree 0) functions
        in 2D or 3D to mark facet entities.
        Can use "Q" (degree 2) functions for 3D hex meshes until
        we support "HDiv Trace" elements on hex.
    subdomain_ids : collections.abc.Sequence[int]
        List of subdomain ids associated with
        the indicator functions in indicator_functions; thus,
        must have the same length as indicator_functions.
    name : str | None
        Optional name of the output mesh object.
    """
    import firedrake.function as function

    if not isinstance(mesh, MeshGeometry):
        raise TypeError(f"mesh must be a MeshGeometry, not a {type(mesh)}")
    tmesh = mesh.topology
    if isinstance(tmesh, VertexOnlyMeshTopology):
        raise NotImplementedError("Currently does not work with VertexOnlyMesh")
    elif isinstance(tmesh, ExtrudedMeshTopology):
        raise NotImplementedError("Currently does not work with ExtrudedMesh; use RelabeledMesh() on the base mesh and then extrude")
    if not isinstance(indicator_functions, Sequence) or \
       not isinstance(subdomain_ids, Sequence):
        raise ValueError("indicator_functions and subdomain_ids must be `list`s or `tuple`s of the same length")
    if len(indicator_functions) != len(subdomain_ids):
        raise ValueError("indicator_functions and subdomain_ids must be `list`s or `tuple`s of the same length")
    if len(indicator_functions) == 0:
        raise RuntimeError("At least one indicator function must be given")
    for f in indicator_functions:
        if not isinstance(f, function.Function):
            raise TypeError(f"indicator functions must be instances of function.Function: got {type(f)}")
        if f.function_space().mesh() is not mesh:
            raise ValueError(f"indicator functions must be defined on {mesh}")
    for subid in subdomain_ids:
        if not isinstance(subid, numbers.Integral):
            raise TypeError(f"subdomain id must be an integer: got {subid}")
    name1 = kwargs.get("name", DEFAULT_MESH_NAME)
    plex = tmesh.topology_dm
    # Clone plex: plex1 will share topology with plex.
    plex1 = plex.clone()
    plex1.setName(_generate_default_mesh_topology_name(name1))
    # Remove pyop2 labels.
    plex1.removeLabel("firedrake_is_ghost")
    # Do not remove "exterior_facets" and "interior_facets" labels;
    # those should be reused as the mesh has already been distributed (if size > 1).
    for label_name in [dmcommon.CELL_SETS_LABEL, dmcommon.FACE_SETS_LABEL]:
        if not plex1.hasLabel(label_name):
            plex1.createLabel(label_name)
    for f, subid in zip(indicator_functions, subdomain_ids):
        elem = f.topological.function_space().ufl_element()
        if elem.reference_value_shape != ():
            raise RuntimeError(f"indicator functions must be scalar: got {elem.reference_value_shape} != ()")
        if elem.family() in {"Discontinuous Lagrange", "DQ"} and elem.degree() == 0:
            # cells
            height = 0
            dmlabel_name = dmcommon.CELL_SETS_LABEL
        elif (elem.family() == "HDiv Trace" and elem.degree() == 0 and mesh.topological_dimension > 1) or \
                (elem.family() == "Lagrange" and elem.degree() == 1 and mesh.topological_dimension == 1) or \
                (elem.family() == "Q" and elem.degree() == 2 and mesh.topology.ufl_cell().cellname == "hexahedron"):
            # facets
            height = 1
            dmlabel_name = dmcommon.FACE_SETS_LABEL
        else:
            raise ValueError(f"indicator functions must be 'DP' or 'DQ' (degree 0) to mark cells and 'P' (degree 1) in 1D or 'HDiv Trace' (degree 0) in 2D or 3D to mark facets: got (family, degree) = ({elem.family()}, {elem.degree()})")
        # Clear label stratum; this is a copy, so safe to change.
        plex1.clearLabelStratum(dmlabel_name, subid)
        dmlabel = plex1.getLabel(dmlabel_name)
        section = f.topological.function_space().local_section
        dmcommon.mark_points_with_function_array(plex, section, height, f.dat.data_ro_with_halos.real.astype(IntType), dmlabel, subid)
    reorder_noop = None
    tmesh1 = MeshTopology(plex1, name=plex1.getName(), reorder=reorder_noop,
                          distribution_parameters=DISTRIBUTION_PARAMETERS_NOOP,
                          perm_is=tmesh._new_to_old_point_numbering_is,
                          distribution_name=tmesh._distribution_name,
                          permutation_name=tmesh._permutation_name,
                          comm=tmesh.comm)

    # Create a new coordinates function with the same values as before but
    # living on the new topology
    coordinates_fs = mesh.coordinates.function_space().reconstruct(mesh=tmesh1)
    relabeled_coordinates = function.CoordinatelessFunction(
        coordinates_fs,
        val=mesh.coordinates.dat.data_rw_with_halos,
        name=_generate_default_mesh_coordinates_name(tmesh1.name),
    )
    rmesh = MeshGeometry(relabeled_coordinates)
    rmesh.name = name1
    rmesh._tolerance = mesh.tolerance

    # Tag the relabeled mesh with the original distribution parameters
    rmesh._distribution_parameters = mesh._distribution_parameters
    rmesh._did_reordering = mesh._did_reordering
    return rmesh


@PETSc.Log.EventDecorator()
def SubDomainData(geometric_expr):
    """Create a subdomain data object from a boolean-valued UFL expression.

    The result can be attached as the subdomain_data field of a
    :class:`ufl.Measure`. For example:

    .. code-block:: python

        x = mesh.coordinates
        sd = SubDomainData(x[0] < 0.5)
        assemble(f*dx(subdomain_data=sd))

    """
    import firedrake.functionspace as functionspace
    import firedrake.projection as projection

    # Find domain from expression
    m = extract_unique_domain(geometric_expr)

    # Find selected cells
    fs = functionspace.FunctionSpace(m, 'DG', 0)
    f = projection.project(ufl.conditional(geometric_expr, 1, 0), fs)

    # FIXME: This is nearly there, expecting a mesh IterationSpec
    # Create cell subset
    indices, = np.nonzero(f.dat.data_ro_with_halos > 0.5)
    subset_dat = op3.Dat.from_array(indices, prefix="subset")
    return m.cells.owned[subset_dat]


def Submesh(mesh, subdim=None, subdomain_id=None, label_name=None, name=None, ignore_halo=False, reorder=None, comm=None):
    """Construct a submesh from a given mesh.

    Parameters
    ----------
    mesh : firedrake.mesh.geometry.MeshGeometry
        Parent mesh (`MeshGeometry`).
    subdim : int | None
        Topological dimension of the submesh.
        Defaults to ``mesh.topological_dimension``.
    subdomain_id : int | Sequence | None
        Subdomain ID representing the submesh.
        If multiple subdomain IDs are provided, their union is taken.
        If `None` the submesh will cover the entire domain,
        this is useful to obtain a codim-1 submesh over all facets or
        a submesh over a different communicator.
    label_name : str | None
        Name of the label to search ``subdomain_id`` in.
        Defaults to ``'Cell Sets'`` or ``'Face Sets'`` depending on ``subdim``.
    name : str |  None
        Name of the submesh.
        Defaults to ``mesh.name + "_submesh"``.
    ignore_halo : bool
        Whether to exclude the halo from the submesh.
    reorder : bool | None
        Whether to reorder the mesh entities. By default,
        the submesh will be reordered if the parent mesh was reordered.
    comm : mpi4py.MPI.Comm | None
        An optional sub-communicator to define the submesh.
        By default, the submesh is defined on `mesh.comm`.

    Returns
    -------
    MeshGeometry
        Submesh.

    Notes
    -----
    Currently, one can only make submeshes of co-dimension 0 or 1.

    To make a submesh of co-dimension 1, the parent mesh must have
    been overlapped with :class:`firedrake.cython.dmcommon.DistributedMeshOverlapType` of
    {``None``, `VERTEX``, ``RIDGE``}; see ``distribution_parameters``
    kwarg of :func:`~.Mesh`.

    To use interior facet integration on a submesh of co-dimension 1,
    the parent mesh must have been overlapped with
    ``DistributedMeshOverlapType`` of {`VERTEX``, ``RIDGE``}, and the
    facets of the parent mesh must have been labeled such that the
    ridges (entities of co-dim 2) to be contained in the submesh are
    shared by at most two facets.

    Currently, to make a quadrilateral submesh from a hexahedral mesh,
    the facets of the hex mesh must have been labeled such that the
    ridges to be contained in the quad mesh are shared by at most two
    facets to make the quad mesh orientation algorithm work.

    Examples
    --------
    >>> mesh = UnitSquareMesh(4, 4)
    >>> x, y = SpatialCoordinate(mesh)
    >>> DG = FunctionSpace(mesh, "DG", 0)
    >>> DGT = FunctionSpace(mesh, "DGT", 0)

    Mark a cell subdomain and construct a codim-0 submesh from all cells in the subdomain

    >>> cell_marker = assemble(interpolate(conditional(lt(x, 0.5), 1, 0), DG))
    >>> mesh.mark_entities(cell_marker, 111)
    >>> submesh = Submesh(mesh, subdomain_id=111)

    Mark a facet subdomain and construct a codim-1 submesh from all facets in the subdomain

    >>> facet_marker = assemble(interpolate(conditional(lt(abs(x-0.5), 1E-12), 1, 0), DGT))
    >>> mesh.mark_entities(facet_marker, 222)
    >>> submesh = Submesh(mesh, subdim=mesh.topological_dimension-1, subdomain_id=222)

    Construct a codim-0 submesh of the union of multiple subdomains by passing a list

    >>> mesh.mark_entities(assemble(interpolate(conditional(lt(x, 0.5), 1, 0), DG)), 1)
    >>> mesh.mark_entities(assemble(interpolate(conditional(lt(y, 0.5), 1, 0), DG)), 2)
    >>> submesh = Submesh(mesh, subdomain_id=[1, 2])

    Construct a codim-1 submesh of all the facets (the skeleton mesh)

    >>> submesh = Submesh(mesh, subdim=1)

    Construct a codim-1 submesh of the entire boundary

    >>> submesh = Submesh(mesh, subdomain_id="on_boundary")

    Construct a codim-1 submesh of the union of multiple boundaries

    >>> submesh = Submesh(mesh, subdim=mesh.topological_dimension-1, subdomain_id=[1, 2, 3])

    Construct a codim-0 submesh of the part of the mesh owned by each MPI rank

    >>> submesh = Submesh(mesh, ignore_halo=True, comm=COMM_SELF)

    """
    if not isinstance(mesh, MeshGeometry):
        raise TypeError("Parent mesh must be a `MeshGeometry`")
    if isinstance(mesh.topology, ExtrudedMeshTopology):
        raise NotImplementedError("Can not create a submesh of an ``ExtrudedMesh``")
    elif isinstance(mesh.topology, VertexOnlyMeshTopology):
        raise NotImplementedError("Can not create a submesh of a ``VertexOnlyMesh``")

    subplex = dmcommon.submesh_create(mesh.topology_dm, subdim, label_name, subdomain_id, ignore_halo, comm=comm)

    comm = comm or mesh.comm
    name = name or _generate_default_submesh_name(mesh.name)
    subplex.setName(_generate_default_mesh_topology_name(name))
    if reorder is None:
        # Ideally we should set perm_is = mesh._dm_renumbering[label_indices]
        reorder = mesh._did_reordering

    submesh = Mesh(
        subplex,
        submesh_parent=mesh,
        name=name,
        comm=comm,
        reorder=reorder,
        distribution_parameters=DISTRIBUTION_PARAMETERS_NOOP,
    )
    # Tag the relabeled mesh with the original distribution parameters
    submesh._distribution_parameters = mesh._distribution_parameters
    return submesh


def BrokenMesh(mesh: MeshGeometry, subdomain_id: int | Sequence[int],
               label_name: str | None = None,
               name: str | None = None, reorder: bool | None = None,
               junctions: Literal["split", "unsplit"] | None = None) -> MeshGeometry:
    """Construct the mesh obtained by opening a labelled surface.

    Parameters
    ----------
    mesh : firedrake.mesh.geometry.MeshGeometry
        Parent mesh.
    subdomain_id : int | collections.abc.Sequence[int]
        Value or values in ``label_name`` that mark the surface facets.
    label_name : str | None
        Name of the label that marks the surface facets. Defaults to the
        parent mesh facet label.
    name : str | None
        Name of the broken mesh. Defaults to ``mesh.name + "_broken"``.
    reorder : bool | None
        Whether to reorder mesh entities. By default, use the parent mesh
        setting.
    junctions : str | None
        How to break surfaces that meet at a junction, where more than two
        labelled facets share a ridge. If ``None``, all the values in
        ``subdomain_id`` mark one surface, which must not have a junction.
        Otherwise, each value marks a separate surface, and the surfaces are
        broken one after the other. A surface is not split where it ends,
        which includes where it ends on another surface. With ``"split"``,
        a surface that passes through a junction splits it, as for faults.
        With ``"unsplit"``, no surface splits a junction, as for rivers.

    Returns
    -------
    MeshGeometry
        A mesh with a separate copy of each side of the labelled surfaces.

    Notes
    -----
    The parent mesh is available as ``submesh_parent`` on the returned mesh.
    To construct a mesh of the surface, use :func:`Submesh` on the parent.
    In parallel, ``mesh`` must use ``RIDGE`` or ``VERTEX`` overlap so that both cells
    incident to every labelled facet are visible in the inherited halo.

    PETSc temporarily orients the labelled surfaces to determine which cells
    lie on each side.
    """
    if not isinstance(mesh, MeshGeometry):
        raise TypeError("Parent mesh must be a `MeshGeometry`")
    label_name = label_name or dmcommon.FACE_SETS_LABEL
    subdomain_ids = utils.unique(utils.as_tuple(subdomain_id))
    if junctions is None:
        surfaces = (subdomain_ids,)
    elif junctions in ("split", "unsplit"):
        surfaces = tuple((subid,) for subid in subdomain_ids)
    else:
        raise ValueError(f'junctions must be "split", "unsplit", or None: got {junctions!r}')
    if mesh.extruded:
        raise NotImplementedError("Can not create a broken mesh from an ``ExtrudedMesh``")
    if isinstance(mesh.topology, VertexOnlyMeshTopology):
        raise NotImplementedError("Can not create a broken mesh from a ``VertexOnlyMesh``")
    plex = mesh.topology_dm
    local_label_names = {plex.getLabelName(i) for i in range(plex.getNumLabels())}
    with temp_internal_comm(mesh.comm) as icomm:
        label_names = set().union(*icomm.allgather(local_label_names))
    cohesive_label_names = tuple(utils.unique_name("firedrake_cohesive_label", label_names) for _ in surfaces)
    # Each transform carries the labels of the remaining surfaces to its output.
    broken_plex = plex
    parent_point_map = np.arange(*plex.getChart(), dtype=IntType)
    try:
        with dmcommon.orient_cohesive_surfaces(
            plex, label_name, surfaces, cohesive_label_names, junctions == "unsplit"
        ):
            for cohesive_label_name in cohesive_label_names:
                transform = PETSc.DMPlexTransform().create(comm=plex.comm)
                try:
                    petsctools.set_from_options(transform, {"dm_plex_transform_type": "cohesive_extrude"})
                    transform.setDM(broken_plex)
                    transform.setActive(broken_plex.getLabel(cohesive_label_name))
                    transform.setUp()
                    with petsctools.inserted_options(transform):
                        transformed_plex = transform.apply(broken_plex)
                    source_points = dmcommon.transform_source_points(transformed_plex, transform)
                finally:
                    transform.destroy()

                # A cohesive cell comes from a facet. Keep the cells that come from cells.
                source_start, source_end = broken_plex.getHeightStratum(0)
                cell_start, cell_end = transformed_plex.getHeightStratum(0)
                sources = source_points[cell_start:cell_end]
                cells = (cell_start + np.flatnonzero((source_start <= sources) & (sources < source_end))).astype(IntType)
                cell_label = PETSc.DMLabel().create("parent_cells", comm=PETSc.COMM_SELF)
                cell_label.setStratumIS(1, PETSc.IS().createGeneral(cells, comm=PETSc.COMM_SELF))
                broken_plex, _ = transformed_plex.filter(
                    label=cell_label, value=1, sanitizeSubMesh=True, comm=transformed_plex.comm,
                )
                subpoints = utils.safe_is_indices(broken_plex.getSubpointIS())
                source_points = source_points[subpoints]
                parent_point_map = parent_point_map[source_points]
                broken_plex.removeLabel(cohesive_label_name)
    finally:
        for label in cohesive_label_names:
            plex.removeLabel(label)

    # Recompute the entity classes because the transforms copy the parent
    # ghost label to the new points, and filtering can change which rank owns a point.
    broken_plex.removeLabel("firedrake_is_ghost")
    name = name or f"{mesh.name}_broken"
    broken_plex.setName(_generate_default_mesh_topology_name(name))
    broken_mesh = Mesh(
        broken_plex,
        submesh_parent=mesh,
        name=name,
        comm=mesh.comm,
        reorder=mesh._did_reordering if reorder is None else reorder,
        distribution_parameters=DISTRIBUTION_PARAMETERS_NOOP,
        submesh_parent_point_map=parent_point_map,
    )
    # Use the original distribution parameters when refining the broken mesh.
    broken_mesh._distribution_parameters = mesh._distribution_parameters
    return broken_mesh


def _generate_default_submesh_name(name):
    """Generate the default submesh name from the mesh name.

    Parameters
    ----------
    name : str
        Name of the parent mesh.

    Returns
    -------
    str
        Default submesh name.

    """
    return "_".join([name, "submesh"])
