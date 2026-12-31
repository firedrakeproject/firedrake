"""
This module implements the user-visible API for constructing
:class:`.FunctionSpace` and :class:`.MixedFunctionSpace` objects.  The
API is functional, rather than object-based, to allow for simple
backwards-compatibility, argument checking, and dispatch.
"""
import itertools
import ufl
import finat.ufl

from pyop3.pyop2_utils import flatten

from firedrake import functionspaceimpl as impl
from firedrake.petsc import PETSc

import numbers


@PETSc.Log.EventDecorator()
def make_scalar_element(mesh, family, degree, vfamily, vdegree, variant, quad_scheme):
    """Build a scalar :class:`finat.ufl.finiteelement.FiniteElement`.

    Parameters
    ----------
    mesh : firedrake.mesh.geometry.MeshGeometry | firedrake.mesh.sequence.MeshSequenceGeometry
        The mesh to determine the cell from.
    family : str | finat.ufl.finiteelementbase.FiniteElementBase
        The finite element family.
    degree : int | tuple[int, ...] | None
        The degree of the finite element. If unspecified this will default
        to the lowest degree available for the given family.
    vfamily : str | None
        The finite element in the vertical dimension (extruded meshes
        only).
    vdegree : int | None
        The degree of the element in the vertical dimension (extruded
        meshes only).
    variant : str | None
        The variant of the finite element.
    quad_scheme : str | None
        The quadrature scheme used to evaluate integral-type degrees of freedom.

    Notes
    -----
    The ``family`` argument may be an existing
    :class:`finat.ufl.finiteelementbase.FiniteElementBase`, in which case all
    other arguments are ignored and the element is returned immediately.
    """
    topology = mesh.topology
    cell = topology.ufl_cell()
    if isinstance(family, finat.ufl.FiniteElementBase):
        return family.reconstruct(cell=cell)

    if family in {"Real", "R"} and degree is None:
        degree = 0

    if isinstance(cell, ufl.TensorProductCell) \
       and vfamily is not None and vdegree is not None:
        la = finat.ufl.FiniteElement(family,
                                     cell=cell.sub_cells[0],
                                     degree=degree,
                                     variant=variant,
                                     quad_scheme=quad_scheme)
        # If second element was passed in, use it
        lb = finat.ufl.FiniteElement(vfamily,
                                     cell=ufl.interval,
                                     degree=vdegree,
                                     variant=variant,
                                     quad_scheme=quad_scheme)
        # Now make the TensorProductElement
        return finat.ufl.TensorProductElement(la, lb)
    else:
        return finat.ufl.FiniteElement(family, cell=cell, degree=degree, variant=variant, quad_scheme=quad_scheme)


@PETSc.Log.EventDecorator("CreateFunctionSpace")
def FunctionSpace(mesh, family, degree=None, name=None,
                  vfamily=None, vdegree=None, variant=None, quad_scheme=None, _labels=None):
    """Create a :class:`.FunctionSpace`.

    Parameters
    ----------
    mesh : firedrake.mesh.geometry.MeshGeometry | firedrake.mesh.sequence.MeshSequenceGeometry
        The mesh to determine the cell from.
    family : str | finat.ufl.finiteelementbase.FiniteElementBase
        The finite element family.
    degree : int | tuple[int, ...] | None
        The degree of the finite element. If unspecified this will default
        to the lowest degree available for the given family.
    name : str | None
        An optional name for the function space.
    vfamily : str | None
        The finite element in the vertical dimension (extruded meshes
        only).
    vdegree : int | None
        The degree of the element in the vertical dimension (extruded
        meshes only).
    variant : str | None
        The variant of the finite element.
        For more details see the :ref:`manual section on element variants <element_variants>`.
    quad_scheme : str | None
        The quadrature scheme used to evaluate integral-type degrees of freedom.
        For more details see the :ref:`manual section on quadrature schemes <element_quad_scheme>`.

    Notes
    -----
    The ``family`` argument may be an existing
    :class:`finat.ufl.finiteelementbase.FiniteElementBase`, in which case all other arguments
    are ignored and the appropriate :class:`.FunctionSpace` is returned.
    """
    element = make_scalar_element(mesh, family, degree, vfamily, vdegree, variant, quad_scheme)
    return impl.WithGeometry.make_function_space(mesh, element, name=name, _labels=_labels)


@PETSc.Log.EventDecorator()
def DualSpace(mesh, family, degree=None, name=None,
              vfamily=None, vdegree=None, variant=None, quad_scheme=None):
    """Create a :class:`.FunctionSpace`.

    Parameters
    ----------
    mesh : firedrake.mesh.geometry.MeshGeometry | firedrake.mesh.sequence.MeshSequenceGeometry
        The mesh to determine the cell from.
    family : str | finat.ufl.finiteelementbase.FiniteElementBase
        The finite element family.
    degree : int | tuple[int, ...] | None
        The degree of the finite element. If unspecified this will default
        to the lowest degree available for the given family.
    name : str | None
        An optional name for the function space.
    vfamily : str | None
        The finite element in the vertical dimension (extruded meshes
        only).
    vdegree : int | None
        The degree of the element in the vertical dimension (extruded
        meshes only).
    variant : str | None
        The variant of the finite element.
        For more details see the :ref:`manual section on element variants <element_variants>`.
    quad_scheme : str | None
        The quadrature scheme used to evaluate integral-type degrees of freedom.
        For more details see the :ref:`manual section on quadrature schemes <element_quad_scheme>`.

    Notes
    -----
    The ``family`` argument may be an existing
    :class:`finat.ufl.finiteelementbase.FiniteElementBase`, in which case all
    other arguments are ignored and the appropriate :class:`.FunctionSpace` is
    returned.
    """
    element = make_scalar_element(mesh, family, degree, vfamily, vdegree, variant, quad_scheme)
    return impl.FiredrakeDualSpace.make_function_space(mesh, element, name=name)


@PETSc.Log.EventDecorator()
def VectorFunctionSpace(mesh, family, degree=None, dim=None, name=None,
                        vfamily=None, vdegree=None, variant=None, quad_scheme=None):
    """Create a rank-1 :class:`.FunctionSpace`.

    Parameters
    ----------
    mesh : firedrake.mesh.geometry.MeshGeometry | firedrake.mesh.sequence.MeshSequenceGeometry
        The mesh to determine the cell from.
    family : str | finat.ufl.finiteelementbase.FiniteElementBase
        The finite element family.
    degree : int | tuple[int, ...] | None
        The degree of the finite element. If unspecified this will default
        to the lowest degree available for the given family.
    dim : int | None
        An optional number of degrees of freedom per function space
        node (defaults to the geometric dimension of the mesh).
    name : str | None
        An optional name for the function space.
    vfamily : str | None
        The finite element in the vertical dimension (extruded meshes
        only).
    vdegree : int | None
        The degree of the element in the vertical dimension (extruded
        meshes only).
    variant : str | None
        The variant of the finite element.
        For more details see the :ref:`manual section on element variants <element_variants>`.
    quad_scheme : str | None
        The quadrature scheme used to evaluate integral-type degrees of freedom.
        For more details see the :ref:`manual section on quadrature schemes <element_quad_scheme>`.

    Notes
    -----
    The ``family`` argument may be an existing
    :class:`finat.ufl.finiteelementbase.FiniteElementBase`, in which case all other arguments
    are ignored and the appropriate :class:`.FunctionSpace` is returned.
    The element that you provide need be a scalar element, however, it should not be an existing
    :class:`finat.ufl.mixedelement.VectorElement`.  If you already have an
    existing :class:`finat.ufl.mixedelement.VectorElement`, you should
    pass it to :class:`.FunctionSpace` directly instead.
    """
    sub_element = make_scalar_element(mesh, family, degree, vfamily, vdegree, variant, quad_scheme)
    if dim is None:
        dim = mesh.geometric_dimension
    if not isinstance(dim, numbers.Integral) and dim > 0:
        raise ValueError(f"Can't make VectorFunctionSpace with dim={dim}")
    element = finat.ufl.VectorElement(sub_element, dim=dim)
    return FunctionSpace(mesh, element, name=name)


@PETSc.Log.EventDecorator()
def TensorFunctionSpace(mesh, family, degree=None, shape=None,
                        symmetry=None, name=None, vfamily=None,
                        vdegree=None, variant=None, quad_scheme=None):
    """Create a rank-2 FunctionSpace.

    Parameters
    ----------
    mesh : firedrake.mesh.geometry.MeshGeometry | firedrake.mesh.sequence.MeshSequenceGeometry
        The mesh to determine the cell from.
    family : str | finat.ufl.finiteelementbase.FiniteElementBase
        The finite element family.
    degree : int | tuple[int, ...] | None
        The degree of the finite element. If unspecified this will default
        to the lowest degree available for the given family.
    shape : tuple[int, ...] | None
        An optional shape for the tensor-valued degrees of freedom at
        each function space node (defaults to a square tensor using the
        geometric dimension of the mesh).
    symmetry : bool | dict[tuple[int, ...], tuple[int, ...]] | None
        Optional symmetries in the tensor value.
    name : str | None
        An optional name for the function space.
    vfamily : str | None
        The finite element in the vertical dimension (extruded meshes
        only).
    vdegree : int | None
        The degree of the element in the vertical dimension (extruded
        meshes only).
    variant : str | None
        The variant of the finite element.
        For more details see the :ref:`manual section on element variants <element_variants>`.
    quad_scheme : str | None
        The quadrature scheme used to evaluate integral-type degrees of freedom.
        For more details see the :ref:`manual section on quadrature schemes <element_quad_scheme>`.

    Notes
    -----
    The ``family`` argument may be an existing
    :class:`finat.ufl.finiteelementbase.FiniteElementBase`, in which case all other arguments
    are ignored and the appropriate `FunctionSpace` is
    returned.

    The element that you provide must be a scalar element.  If you already have an existing
    :class:`finat.ufl.mixedelement.TensorElement`, you should pass it to
    `FunctionSpace` directly instead.
    """
    sub_element = make_scalar_element(mesh, family, degree, vfamily, vdegree, variant, quad_scheme)
    if shape is None:
        shape = (mesh.geometric_dimension,) * 2
    element = finat.ufl.TensorElement(sub_element, shape=shape, symmetry=symmetry)
    return FunctionSpace(mesh, element, name=name)


@PETSc.Log.EventDecorator()
def MixedFunctionSpace(spaces, name=None, mesh=None, _labels=None):
    """Create a MixedFunctionSpace.

    Parameters
    ----------
    spaces : collections.abc.Iterable[firedrake.functionspaceimpl.WithGeometryBase] | finat.ufl.mixedelement.MixedElement
        An iterable of constituent spaces, or a
        :class:`finat.ufl.mixedelement.MixedElement`.
    name : str | None
        An optional name for the mixed function space.
    mesh : firedrake.mesh.geometry.MeshGeometry | firedrake.mesh.sequence.MeshSequenceGeometry | None
        An optional mesh.  Must be provided if spaces is a
        :class:`finat.ufl.mixedelement.MixedElement`, ignored otherwise.
    """
    from firedrake.mesh import MeshSequenceGeometry

    if isinstance(spaces, finat.ufl.FiniteElementBase):
        # Build the spaces if we got a mixed element
        assert type(spaces) is finat.ufl.MixedElement and mesh is not None
        sub_elements = []

        def rec(eles):
            for ele in eles:
                # Only want to recurse into MixedElements
                if type(ele) is finat.ufl.MixedElement:
                    rec(ele.sub_elements)
                else:
                    sub_elements.append(ele)
        rec(spaces.sub_elements)
        spaces = [FunctionSpace(mesh, element) for element in sub_elements]
    # Flatten MeshSequences.
    meshes = list(itertools.chain(*[space.mesh() for space in spaces]))
    try:
        cls, = set(type(s) for s in spaces)
    except ValueError:
        # Neither primal nor dual
        # We had not implemented something in between, so let's make it primal
        cls = impl.WithGeometry

    # Get topological spaces
    spaces = tuple(s.topological for s in flatten(spaces))
    # Error checking
    for space in spaces:
        if type(space) in (impl.FunctionSpace, impl.RealFunctionSpace, impl.RestrictedFunctionSpace):
            continue
        elif type(space) in (impl.ProxyFunctionSpace, impl.ProxyRestrictedFunctionSpace):
            if space.component is not None:
                raise ValueError(f"Can't make mixed space with {space}")
            continue
        else:
            raise ValueError(f"Can't make mixed space with {type(space)}")

    mixed_mesh_geometry = MeshSequenceGeometry(meshes)
    new = impl.MixedFunctionSpace(spaces, mixed_mesh_geometry.topology, name=name, _labels=_labels)
    return cls(new, mixed_mesh_geometry)


@PETSc.Log.EventDecorator("CreateFunctionSpace")
def RestrictedFunctionSpace(function_space, boundary_set=frozenset(), name=None):
    """Create a :class:`.RestrictedFunctionSpace`.

    Parameters
    ----------
    function_space : firedrake.functionspaceimpl.WithGeometryBase
        FunctionSpace object to restrict.
    boundary_set : collections.abc.Iterable[int | str | tuple[int | str, ...]]
        The facet markers on which Dirichlet boundary conditions will be
        applied. A tuple of markers selects the intersection of the closures
        of these facets. For example, ``[(1, 3)]`` selects the common edge or
        corner of the facets marked ``1`` and ``3``, and ``[1, 3]`` selects
        both sets of facets.
    name : str | None
        An optional name for the function space.
    """
    if not isinstance(function_space, (impl.WithGeometry, impl.FiredrakeDualSpace)):
        raise TypeError(f"Can't make restricted space with {type(function_space).__name__}")

    make_space = type(function_space)
    mesh = function_space.mesh()

    if function_space.boundary_set:
        boundary_set = frozenset(boundary_set) | function_space.boundary_set
        function_space = function_space.function_space

    return make_space(impl.RestrictedFunctionSpace(function_space.topological,
                                                   boundary_set=boundary_set,
                                                   name=name),
                      mesh)
