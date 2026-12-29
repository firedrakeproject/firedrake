from collections.abc import Sequence
import numbers

from mpi4py import MPI
import numpy as np
import pyop3 as op3
import ufl
from ufl.domain import extract_unique_domain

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


def Submesh(mesh: MeshGeometry, subdim: int | None = None, subdomain_id: int | str | Sequence | None = None,
            label_name: str | None = None, name: str | None = None, ignore_halo: bool = False,
            reorder: bool | None = None, comm: MPI.Comm | None = None, redistribute: bool = False) -> MeshGeometry:
    """Construct a submesh from a given mesh.

    Parameters
    ----------
    mesh : firedrake.mesh.geometry.MeshGeometry
        Parent mesh (`MeshGeometry`).
    subdim : int | None
        Topological dimension of the submesh.
        Defaults to ``mesh.topological_dimension``.
    subdomain_id : int | str | collections.abc.Sequence | None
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
    redistribute : bool
        Whether to redistribute the selected cells on the parent communicator.
        This option implies ``ignore_halo=True`` and requires codimension zero.
        Use :meth:`~.Function.assign` to transfer values between the two meshes.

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

    if redistribute and comm is not None:
        raise NotImplementedError("Redistribution requires the parent communicator")
    subplex = dmcommon.submesh_create(mesh.topology_dm, subdim, label_name, subdomain_id,
                                      ignore_halo or redistribute, comm=comm)
    if redistribute and subplex.getDimension() != mesh.topological_dimension:
        raise NotImplementedError("Redistribution requires a submesh of codimension zero")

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
        distribution_parameters=(dict(mesh._distribution_parameters, partition=True)
                                 if redistribute else DISTRIBUTION_PARAMETERS_NOOP),
        tolerance=mesh.tolerance,
    )
    # The plex only stores the original vertex coordinates. Transfer the
    # coordinate field when it has a different finite element.
    if len(mesh.topology.dm_cell_types) == 1:
        element = submesh.coordinates.ufl_element().reconstruct(cell=mesh.ufl_cell())
        if mesh.coordinates.ufl_element() != element:
            from firedrake.function import Function
            V = mesh.coordinates.function_space().reconstruct(mesh=submesh)
            submesh = Mesh(Function(V).assign(mesh.coordinates), name=name)
            submesh.submesh_parent = mesh
            submesh.tolerance = mesh.tolerance
    if not redistribute:
        submesh._distribution_parameters = mesh._distribution_parameters
    return submesh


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
