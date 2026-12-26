r"""
This module provides the implementations of :class:`~.FunctionSpace`
and :class:`~.MixedFunctionSpace` objects, along with some utility
classes for attaching extra information to instances of these.
"""
from __future__ import annotations

import abc
import collections
import dataclasses
import functools
import itertools
import warnings
from collections import OrderedDict, defaultdict
from collections.abc import Mapping, Sequence, Set
from dataclasses import dataclass
from functools import cached_property
from immutabledict import immutabledict as idict
from typing import Any, Literal, Self
from mpi4py import MPI

import finat.ufl
from finat.element_factory import create_element as _create_element

import numpy
import pyop3 as op3
import ufl
from pyop3 import mpi
from pyop3.utils import single_valued
from pyop3.cache import cached_on, with_heavy_caches, cached_method, cached_property_until, cached_method_until
from pyop3.device import on_host
from finat.quadrature import QuadratureRule

from ufl.cell import CellSequence
from ufl.duals import is_dual, is_primal
from pyop3.pyop2_utils import as_tuple

import firedrake.logging
from firedrake import dmhooks, utils
from firedrake.cython import dmcommon
from firedrake.mesh import MeshTopology, ExtrudedMeshTopology, VertexOnlyMeshTopology, extract_mesh_topologies
from firedrake.mesh import MeshGeometry, MeshSequenceTopology, MeshSequenceGeometry
from firedrake.petsc import PETSc
from firedrake.utils import IntType

from firedrake._functionspaceimpl_cy import _get_ndofs_extruded, _partition_constrained_points

cached_property_until_mesh_topology_changes = cached_property_until(
    lambda self: self.mesh().topology._topology_version
)
cached_method_until_mesh_topology_changes = cached_method_until(
    lambda self: self.mesh().topology._topology_version
)


def check_element(element, top=True):
    """Run some checks on the provided element.

    The :class:`finat.ufl.mixedelement.VectorElement` and
    :class:`finat.ufl.mixedelement.TensorElement` modifiers must be "outermost"
    for function space construction to work, excepting that they
    should not wrap a :class:`finat.ufl.mixedelement.MixedElement`.  Similarly,
    a base :class:`finat.ufl.mixedelement.MixedElement` must be outermost (it
    can contain :class:`finat.ufl.mixedelement.MixedElement` instances, provided
    they satisfy the other rules). This function checks that.

    Parameters
    ----------
    element : finat.ufl.finiteelementbase.FiniteElementBase
        The :class:`UFL element
        <finat.ufl.finiteelementbase.FiniteElementBase>` to check.
    top : bool
        Are we at the top element (in which case the modifier is legal)?

    Returns
    -------
    None
        ``None`` if the element is legal.

    Raises
    ------
    ValueError
        If the element is illegal.
    """
    if isinstance(element.cell, CellSequence) and \
       type(element) is not finat.ufl.MixedElement:
        raise ValueError("MixedElement modifier must be outermost")
    if element.cell.cellname == "hexahedron" and \
       element.family() not in ["Q", "DQ", "Real"]:
        raise NotImplementedError("Currently can only use 'Q', 'DQ', and/or 'Real' elements on hexahedral meshes, not", element.family())
    if type(element) in (finat.ufl.BrokenElement, finat.ufl.RestrictedElement,
                         finat.ufl.HDivElement, finat.ufl.HCurlElement):
        inner = (element._element, )
    elif type(element) is finat.ufl.EnrichedElement:
        inner = element._elements
    elif type(element) is finat.ufl.TensorProductElement:
        inner = element.factor_elements
    elif isinstance(element, finat.ufl.MixedElement):
        if not top:
            raise ValueError(f"{type(element).__name__} modifier must be outermost")
        else:
            inner = element.sub_elements
    else:
        inner = ()
    for e in inner:
        check_element(e, top=False)


def create_element(ufl_element):
    finat_element = _create_element(ufl_element)
    if isinstance(finat_element, finat.TensorFiniteElement):
        # Retrieve scalar element
        finat_element = finat_element.base_element
    return finat_element


@functools.singledispatch
def scalar_element(element: finat.ufl.FiniteElementBase) -> finat.ufl.FiniteElementBase:
    """Unwrap vector shape."""
    assert not isinstance(element, finat.ufl.MixedElement)
    return element


@scalar_element.register
def _(element: finat.ufl.VectorElement | finat.ufl.TensorElement) -> finat.ufl.FiniteElementBase:
    """Unwrap vector shape."""
    return utils.single_valued(element.sub_elements)


def unrestrict_element(element: finat.ufl.FiniteElementBase) -> finat.ufl.FiniteElementBase:
    """Remove entity restrictions from an element and its subelements.

    Parameters
    ----------
    element : finat.ufl.finiteelementbase.FiniteElementBase
        The element to examine.

    Returns
    -------
    finat.ufl.finiteelementbase.FiniteElementBase
        The unrestricted element with the same block structure.
    """
    if isinstance(element, finat.ufl.VectorElement | finat.ufl.TensorElement):
        return element.reconstruct(sub_element=unrestrict_element(scalar_element(element)))
    if isinstance(element, finat.ufl.MixedElement):
        return type(element)(*(unrestrict_element(e) for e in element.sub_elements))
    if isinstance(element, finat.ufl.RestrictedElement):
        return unrestrict_element(element.sub_element())
    return element


def entity_dofs_key(entity_dofs):
    """Provide a canonical key for an entity_dofs dict.

    Parameters
    ----------
    entity_dofs : dict
        The FInAT entity_dofs.

    Returns
    -------
    tuple
        A tuple of canonicalised entity_dofs (suitable for
        caching).
    """
    key = []
    for k in sorted(entity_dofs.keys()):
        sub_key = [k]
        for sk in sorted(entity_dofs[k]):
            sub_key.append(tuple(entity_dofs[k][sk]))
        key.append(tuple(sub_key))
    key = tuple(key)
    return key


def entity_permutations_key(entity_permutations):
    """Provide a canonical key for an entity_permutations dict.

    Parameters
    ----------
    entity_permutations : dict
        The FInAT entity_permutations.

    Returns
    -------
    tuple
        A tuple of canonicalised entity_permutations (suitable for
        caching).
    """
    key = []
    for k in sorted(entity_permutations.keys()):
        sub_key = [k]
        for sk in sorted(entity_permutations[k]):
            subsub_key = [sk]
            for ssk in sorted(entity_permutations[k][sk]):
                subsub_key.append((ssk, tuple(entity_permutations[k][sk][ssk])))
            sub_key.append(tuple(subsub_key))
        key.append(tuple(sub_key))
    key = tuple(key)
    return key


def _mesh_cached(hashkey=lambda *a: a):
    def wrapper(func):
        return cached_on(
            lambda self: extract_mesh_topologies(self.mesh()), multi=True,
            get_key=hashkey,
            get_version=lambda self: self._topology_version
        )(func)
    return wrapper


# legacy for pyop2 persistence things
def _dof_dset_cached(func):
    def hashkey(self):
        # return (self.mesh(), self.mesh().make_dofs_per_plex_entity(self.finat_element.entity_dofs()), self.boundary_set)
        # return (self.mesh(), self.ufl_element(), self.boundary_set)
        return (self,)

    return _mesh_cached(hashkey)(func)


_with_mesh_heavy_cache = with_heavy_caches(lambda self, *a, **kw: extract_mesh_topologies(self.mesh()))


@functools.lru_cache()
def _num_entity_dofs(element):
    ndofs = {}
    for entity_key, entities in element.entity_dofs().items():
        ndofs[entity_key] = utils.single_valued(map(len, entities.values()))
    return ndofs


class WithGeometryBase:
    r"""Geometric information attached to a :class:`~.FunctionSpace`.

    Function spaces on meshes with different geometry but the same
    topology can share data, except for their UFL cell.  This class
    facilitates that.

    Parameters
    ----------
    function_space : firedrake.functionspaceimpl.FunctionSpace | firedrake.functionspaceimpl.MixedFunctionSpace
        Topological function space to attach geometry to.
    mesh : firedrake.mesh.geometry.MeshGeometry | firedrake.mesh.sequence.MeshSequenceGeometry
        Mesh with geometric information to use.
    parent : firedrake.functionspaceimpl.WithGeometryBase | None
        Parent geometric function space, if one exists.
    """
    node_label = "nodes"

    def __init__(self, function_space, mesh, parent=None):
        if isinstance(function_space, MixedFunctionSpace):
            if not isinstance(mesh, MeshSequenceGeometry):
                raise TypeError(f"Can only use MixedFunctionSpace with MeshSequenceGeometry: got {type(mesh)}")

        function_space = function_space.topological
        assert mesh.topology == function_space.mesh()
        assert mesh.topology != mesh

        if function_space.parent is not None:
            if parent is None:
                raise ValueError("Must pass parent if function_space.parent is not None")
        else:
            parent = None

        element = function_space.ufl_element().reconstruct(cell=mesh.ufl_cell())
        if type(element) is finat.ufl.MixedElement:
            if not isinstance(mesh, MeshSequenceGeometry):
                raise TypeError(f"Can only use MixedElement with MeshSequenceGeometry: got {type(mesh)}")
        assert function_space.component is None or isinstance(function_space.component, tuple)

        self.topological = function_space
        self.parent = parent
        self.component = function_space.component
        self.comm = mesh.comm
        super().__init__(mesh, element, label=function_space._label or "")

    @classmethod
    def create(cls, function_space, mesh, parent=None):
        """Create a :class:`WithGeometry`.

        This factory function is deprecated. Use the `WithGeometry` constructor
        instead.

        Parameters
        ----------
        function_space : firedrake.functionspaceimpl.FunctionSpace | firedrake.functionspaceimpl.MixedFunctionSpace
            Topological function space to attach geometry to.
        mesh : firedrake.mesh.geometry.MeshGeometry | firedrake.mesh.sequence.MeshSequenceGeometry
            Mesh with geometric information to use.
        parent : firedrake.functionspaceimpl.WithGeometryBase | None
            Parent geometric function space, if one exists.
        """
        warnings.warn(
            "'WithGeometry.create' is deprecated, instantiate them directly instead",
            FutureWarning,
        )
        return cls(function_space, mesh, parent=parent)

    def _ufl_signature_data_(self, *args, **kwargs):
        return (type(self), self.component,
                super()._ufl_signature_data_(*args, **kwargs))

    @cached_property
    def subspaces(self):
        r"""Split into a tuple of constituent spaces."""
        if isinstance(self.topological, MixedFunctionSpace):
            return tuple(
                type(self)(subspace, mesh, parent=self)
                for mesh, subspace in zip(self.mesh(), self.topological.subspaces, strict=True)
            )
        else:
            return (self, )

    mesh = ufl.FunctionSpace.ufl_domain

    @property
    def _ad_parent_space(self):
        return self.parent

    def ufl_function_space(self):
        r"""Return the :class:`~ufl.classes.FunctionSpace` this object represents."""
        return self

    def ufl_cell(self):
        r"""Return the :class:`~ufl.classes.Cell` this FunctionSpace is defined on."""
        return self.mesh().ufl_cell()

    @cached_property
    def _components(self):
        components = numpy.empty(self.shape, dtype=object)
        for ix in numpy.ndindex(self.shape):
            components[ix] = type(self)(self.topological.sub(ix), self.mesh(), parent=self)
        return utils.readonly(components)

    @PETSc.Log.EventDecorator()
    def sub(self, indices):
        if type(self.ufl_element()) is finat.ufl.MixedElement:
            return self.subspaces[indices]
        else:
            indices = parse_component_indices(indices, self.shape)
            return self._components[indices]

    @cached_property_until_mesh_topology_changes
    def dm(self):
        dm = self._dm()
        dmhooks.set_function_space(dm, self)
        return dm

    @property
    def num_work_functions(self):
        r"""Return the number of checked out work functions."""
        cache = self.mesh().get_work_function_cache(self.ufl_element())
        return sum(cache.values())

    @property
    def max_work_functions(self):
        r"""Return the maximum number of work functions this :class:`FunctionSpace` supports.

        See :meth:`get_work_function` for obtaining work functions.
        """
        return self.mesh().get_max_work_functions(self)

    @max_work_functions.setter
    def max_work_functions(self, val):
        r"""Set the number of work functions this :class:`FunctionSpace` supports.

        Parameters
        ----------
        val : int
            The new maximum number of work functions.

        Raises
        ------
        ValueError
            If the provided value is smaller than the
            number of currently checked out work functions.
        """
        # Clear cache
        cache = self.mesh().get_work_function_cache(self.ufl_element())
        if val < len(cache):
            for k in list(cache.keys()):
                if not cache[k]:
                    del cache[k]
            if val < len(cache):
                raise ValueError(f"Can't set work function cache smaller ({int(val)}) than current checked out functions ({len(cache)})")
        self.mesh().set_max_work_functions(self, val)

    def get_work_function(self, zero=True):
        r"""Get a temporary work :class:`firedrake.function.Function` on this :class:`FunctionSpace`.

        Parameters
        ----------
        zero : bool
            Should the :class:`firedrake.function.Function` be guaranteed zero?
            If ``zero`` is ``False`` the returned function may or may
            not be zeroed, and the user is responsible for appropriate
            zeroing.

        Raises
        ------
        ValueError
            If :attr:`max_work_functions` are already
            checked out.

        Notes
        -----
        .. note::

            This method is intended to be used for short-lived work
            functions, if you actually need a function for general
            usage use the :class:`firedrake.function.Function` constructor.

            When you are finished with the work function, you should
            restore it to the pool of available functions with
            :meth:`restore_work_function`.
        """
        cache = self.mesh().get_work_function_cache(self.ufl_element())
        for function in cache.keys():
            # Check if we've got a free work function available
            out = cache[function]
            if not out:
                cache[function] = True
                if zero:
                    function.dat.zero(eager=True)
                return function
        if len(cache) == self.max_work_functions:
            raise ValueError(f"Can't check out more than {self.max_work_functions} work functions.")
        from firedrake import Function
        function = Function(self)
        cache[function] = True
        return function

    def restore_work_function(self, function):
        r"""Restore a work function obtained with :meth:`get_work_function`.

        Parameters
        ----------
        function : firedrake.function.Function
            The work function to restore.

        Raises
        ------
        ValueError
            If the provided function was not obtained
            with :meth:`get_work_function` or it has already been restored.

        Notes
        -----
        .. warning::

           This does *not* invalidate the name in the calling scope,
           it is the user's responsibility not to use a work function
           after restoring it.
        """
        cache = self.mesh().get_work_function_cache(self.ufl_element())
        try:
            out = cache[function]
        except KeyError:
            raise ValueError(f"Function {function} is not a work function")

        if not out:
            raise ValueError(f"Function {function} is not checked out, cannot restore")
        cache[function] = False

    def __eq__(self, other):
        if is_primal(self) != is_primal(other) or \
                is_dual(self) != is_dual(other):
            return False
        try:
            return self.topological == other.topological and \
                self.mesh() == other.mesh()
        except AttributeError:
            return False

    def __ne__(self, other):
        return not self.__eq__(other)

    def __hash__(self):
        return hash((self.mesh(), self.topological))

    def __len__(self):
        return len(self.topological)

    def __repr__(self):
        return f"{self.__class__.__name__}({self.topological!r}, {self.mesh()!r})"

    def __str__(self):
        return f"{self.__class__.__name__}({self.topological}, {self.mesh()})"

    def __iter__(self):
        return iter(self.subspaces)

    def __getitem__(self, i):
        return self.subspaces[i]

    def __mul__(self, other):
        r"""Create a :class:`.MixedFunctionSpace` composed of this
        :class:`.FunctionSpace` and other"""
        from firedrake.functionspace import MixedFunctionSpace
        return MixedFunctionSpace((self, other))

    def __getattr__(self, name):
        val = getattr(self.topological, name)
        return val

    def __dir__(self):
        current = super().__dir__()
        return list(OrderedDict.fromkeys(dir(self.topological) + current))

    def boundary_nodes(self, sub_domain):
        r"""Return the boundary nodes for this :class:`~.FunctionSpace`.

        Parameters
        ----------
        sub_domain : int | str | tuple[int, ...]
            The mesh marker selecting which subset of facets to consider.

        Returns
        -------
        numpy.ndarray
            A numpy array of the unique function space nodes on
            the selected portion of the boundary.

        Notes
        -----
        See also :class:`~.DirichletBC` for details of the arguments.
        """
        if sub_domain in ["bottom", "top"] and not self.extruded:
            raise ValueError(f"Invalid subdomain '{sub_domain}' for non-extruded mesh")

        if sub_domain in {"on_boundary", "top", "bottom"}:
            sdkey = sub_domain
        else:
            sdkey = as_tuple(sub_domain)
        key = (entity_dofs_key(self.finat_element.entity_dofs()), sdkey, self.boundary_set)
        return self.get_facet_closure_nodes(self.mesh(), key)

    @cached_on(lambda self, mesh, key: mesh.topology, lambda self, mesh, key: key, get_version=lambda mesh_topology: mesh_topology._topology_version)
    def get_facet_closure_nodes(self, mesh, key):
        """Return function space nodes in the closure of facets with a given marker.

        Parameters
        ----------
        mesh : firedrake.mesh.geometry.MeshGeometry | firedrake.mesh.sequence.MeshSequenceGeometry
            Mesh to cache on.
        key : tuple
            ``(edofs, sub_domain, boundary_set)`` tuple.

        Returns
        -------
        numpy.ndarray
            A NumPy array of unique nodes in the closure of facets
            with provided markers (both interior and exterior).
        """
        _, sub_domain, boundary_set = key
        if sub_domain not in {"on_boundary", "top", "bottom"}:
            valid = set(self._mesh.facet_markers)
            invalid = set(sub_domain) - valid
            if invalid:
                raise LookupError(f"BC construction got invalid markers {invalid}. "
                                  f"Valid markers are '{valid}'")
        return dmcommon.facet_closure_nodes(self, sub_domain)

    def collapse(self):
        return type(self)(self.topological.collapse(), self.mesh())

    @classmethod
    def make_function_space(cls, mesh, element, name=None, _labels=None, **kwargs):
        r"""Create a :class:`.WithGeometryBase`."""
        topology = mesh.topology
        # Create a new abstract (Mixed/Real)FunctionSpace, these are neither primal nor dual.
        if type(element) is finat.ufl.MixedElement:
            if isinstance(mesh, MeshGeometry):
                mesh = MeshSequenceGeometry([mesh for _ in element.sub_elements])
                topology = mesh.topology
            else:
                if not isinstance(mesh, MeshSequenceGeometry):
                    raise TypeError(f"mesh must be MeshSequenceGeometry: got {mesh}")
            spaces = [cls.make_function_space(topo, e) for topo, e in zip(topology, element.sub_elements, strict=True)]
            new = MixedFunctionSpace(spaces, topology, name=name, _labels=_labels)
        else:
            assert _labels is None
            if isinstance(mesh, MeshSequenceGeometry):
                raise TypeError(f"mesh must not be MeshSequenceGeometry: got {mesh}")
            # Check that any Vector/Tensor/Mixed modifiers are outermost.
            check_element(element)
            if element.family() == "Real":
                new = RealFunctionSpace(topology, element, name=name, **kwargs)
            else:
                new = FunctionSpace(topology, element, name=name, **kwargs)
        # Skip this if we are just building subspaces of an abstract MixedFunctionSpace
        if mesh is not topology:
            # Create a concrete WithGeometry or FiredrakeDualSpace on this mesh
            new = cls(new, mesh)
        return new

    def broken_space(self):
        """Return a :class:`.WithGeometryBase` with a :class:`finat.ufl.brokenelement.BrokenElement`
        constructed from this function space's FiniteElement.

        Returns
        -------
        firedrake.functionspaceimpl.WithGeometryBase
            The new function space with a :class:`~finat.ufl.brokenelement.BrokenElement`.
        """
        return type(self).make_function_space(
            self.mesh(), finat.ufl.BrokenElement(self.ufl_element()),
            name=f"{self.name}_broken" if self.name else None)

    @cached_property
    def quadrature_space(self):
        """Return a :class:`.WithGeometryBase` with a ``Quadrature`` element
        defined on the point set required for interpolating external data into this space.
        """
        ufl_element = self.ufl_element()
        if not self.finat_element.has_pointwise_dual_basis:
            # Grab the point set for interpolation
            _, ps = self.finat_element.dual_basis
            # Invalidate the weights. This quadrature scheme is not for integration.
            weights = numpy.full(len(ps.points), numpy.nan)
            quad_scheme = QuadratureRule(ps, weights, self.finat_element.cell)

            ufl_element = finat.ufl.FiniteElement("Quadrature",
                                                  cell=ufl_element.cell,
                                                  degree=self.finat_element.degree,
                                                  quad_scheme=quad_scheme)
            if self.value_shape:
                ufl_element = finat.ufl.TensorElement(ufl_element, shape=self.value_shape)
        return self.collapse().reconstruct(element=ufl_element)

    @cached_method()
    def reconstruct(
        self,
        mesh: MeshGeometry | None = None,
        element: finat.ufl.FiniteElement | None = None,
        name: str | None = None,
        **kwargs,
    ) -> "WithGeometryBase":
        """Return a new function space with modified fields.

        Parameters
        ----------
        mesh : firedrake.mesh.geometry.MeshGeometry | firedrake.mesh.sequence.MeshSequenceGeometry | None
            The mesh (defaults to same mesh).
        element : finat.ufl.finiteelementbase.FiniteElementBase | None
            The finite element (defaults to same element).
        name : str | None
            The name (defaults to `None`).
        **kwargs
            Any extra kwargs are used to reconstruct the finite element.
            For details see `finat.ufl.finiteelement.FiniteElement.reconstruct`.

        Returns
        -------
        firedrake.functionspaceimpl.WithGeometryBase
            The new function space of the same class as ``self``.
        """
        from firedrake.bcs import restricted_function_space
        V_parent = self

        # Deal with ProxyFunctionSpace
        indices = []
        while True:
            if V_parent.index is not None:
                indices.append(V_parent.index)
            if V_parent.component is not None:
                indices.append(V_parent.component)
            if V_parent.parent is not None:
                V_parent = V_parent.parent
            else:
                break

        if mesh is None:
            mesh = V_parent.mesh()
        if element is None:
            element = V_parent.ufl_element()

        cell = mesh.topology.ufl_cell()
        if len(kwargs) > 0 or element.cell != cell:
            element = element.reconstruct(cell=cell, **kwargs)

        # Reconstruct the parent space
        V = type(self).make_function_space(mesh, element, name=name)

        # Deal with RestrictedFunctionSpace
        boundary_sets = [V_.boundary_set for V_ in V_parent]
        if any(boundary_sets):
            V = restricted_function_space(V, boundary_sets)

        for i in reversed(indices):
            V = V.sub(i)
        return V


class WithGeometry(WithGeometryBase, ufl.functionspace.FunctionSpace):

    def dual(self):
        parent = None if self.parent is None else self.parent.dual()
        return FiredrakeDualSpace(self.topological, self.mesh(), parent=parent)


class FiredrakeDualSpace(WithGeometryBase, ufl.functionspace.DualSpace):

    def dual(self):
        parent = None if self.parent is None else self.parent.dual()
        return WithGeometry(self.topological, self.mesh(), parent=parent)


@dataclass(frozen=True)
class AxisConstraint:
    """An axis constraint.

    Parameters
    ----------
    axis : pyop3.axis_tree.tree.Axis
        The axis.
    within_axes : collections.abc.Mapping[str, str]
        Axis, component label pairs that this axis must be beneath. For instance
        the cell DoF axis must be beneath the cell component of the mesh axis to
        be valid.
    """

    axis: op3.Axis
    within_axes: Mapping[str, str] = dataclasses.field(default_factory=idict)

    def with_constraint(self, constraint) -> AxisConstraint:
        return type(self)(self.axis, self.within_axes | constraint)


class AbstractFunctionSpace:

    # {{{ data layout

    @property
    @abc.abstractmethod
    def plex_axes(self) -> op3.IndexedAxisTree:
        pass

    @property
    @abc.abstractmethod
    def nodal_axes(self) -> op3.AxisTree | op3.IndexedAxisTree:
        pass

    @property
    def nodes(self) -> op3.Axis:
        if is_mixed(self):
            return op3.AxisTree.from_nest({
                self.field_axis: [
                    subspace.nodes for subspace in self
                ]
            })
        else:
            return self.nodal_axes.root

    @cached_property_until_mesh_topology_changes
    @_dof_dset_cached
    def axes(self) -> op3.AxisForest:
        # TODO: The nodal axis tree for restricted function spaces is wrong
        # because it doesn't respect the new ordering. I haven't seen where
        # this becomes an issue though yet. The solution is to fake it using
        # an indexed axis tree.
        # In general we need to revisit the code for all combinations of
        # restricted, mixed, Real, and Real tensor product spaces. All data
        # layouts are in principle expressible, but the composition isn't
        # currently right.
        forest = op3.AxisForest([self.plex_axes, self.nodal_axes])
        assert forest.comm == self.comm
        return forest

    @property
    @abc.abstractmethod
    def layout(self):
        pass

    @property
    @abc.abstractmethod
    def dm_axis_constraints(self) -> tuple[AxisConstraint, ...]:
        pass

    @property
    @abc.abstractmethod
    def nodal_axis_constraints(self) -> tuple[AxisConstraint, ...]:
        pass

    @cached_property_until_mesh_topology_changes
    @_dof_dset_cached
    def dm_axes(self) -> op3.AxisTree:
        """Return the axis tree describing the 'true' data layout in a DM (pointwise) sense.

        This is what ``plex_axes`` targets.
        """
        # idea is to define this for this and mixed function space etc - this is the
        # *data layout* which is different to .axes (which is always the same for a
        # given space regardless of the data layout).
        # We can build this up dynamically by do a pre-order traversal of some tree spec
        # and building things up.
        # E.g.: ["mesh", {0: ["dof", {"XXX": "dim"}], 1: ...] and so on. Go down this tree
        # thing and attach axes on the way.
        # This could also just be ["mesh", "dof", "dim", "dof", "dim", "dof", "dim"] and
        # could just pop things off - but that's quite unclear...
        return layout_from_spec(self.layout, self.dm_axis_constraints, self.comm)

    @cached_property_until_mesh_topology_changes
    @_dof_dset_cached
    def nodal_layout_axes(self) -> op3.AxisTree:
        """Return the axis tree describing the 'true' data layout in a nodal sense.

        This is what ``nodal_axes`` targets.
        """
        # NOTE: There are some data layouts that can be expressed with dm_axes
        # that can't with this attribute. For example if we wanted to store,
        # per point, all x coords for each node attached to the point before
        # the y coords. This is fine, we just can't reason in terms of nodes.
        # Here we have to parse 'self.layout' and turn all instances of
        # ['mesh', 'dof'] into ['nodes']. If 'mesh' and 'dof' aren't
        # immediately after each other then we have an incompatible layout
        # as described.
        nodal_layout = self._parse_nodal_layout(self.layout)
        return layout_from_spec(nodal_layout, self.nodal_axis_constraints, self.comm)

    @classmethod
    def _parse_nodal_layout(cls, layout):
        new_layout = []
        layout_mut = list(layout)
        while layout_mut:
            item1 = layout_mut.pop(0)
            if item1 == "mesh":
                item2 = layout_mut.pop(0)
                assert item2 == "dof", "invalid layout otherwise"
                # new_layout.append("nodes")
                new_layout.append("layoutnodes")
            elif isinstance(item1, tuple):
                new_layout.append(cls._parse_nodal_layout(item1))
            else:
                new_layout.append(item1)
        return tuple(new_layout)

    @property
    def _is_real_tensor_product(self) -> bool:
        elem = scalar_element(self.ufl_element())
        if (
            isinstance(elem, finat.ufl.TensorProductElement)
            and any(e.family() == "Real" for e in elem.factor_elements)
        ):
            *other_factors, last_factor = elem.factor_elements
            if any(e.family() == "Real" for e in other_factors):
                raise NotImplementedError
            assert last_factor.family() == "Real"

            if len(other_factors) != 1:
                raise NotImplementedError

            return True
        else:
            return False

    # TODO: not yet used, needed if we have repeated Real
    @property
    def _real_factors(self):
        return tuple(
            e.family() == "Real"
            for e in scalar_element(self.ufl_element()).factor_elements
        )

    # }}}

    # {{{ PETSc

    @cached_property_until_mesh_topology_changes
    def dm(self):
        r"""Return a PETSc DM describing the data layout for this FunctionSpace."""
        dm = self._dm()
        dmhooks.set_function_space(dm, self)
        return dm

    def _dm(self):
        from firedrake.mg.utils import get_level

        if is_mixed(self):
            sf = None
            section = None
        else:
            sf = self.mesh().topology_dm.getPointSF()
            section = self.section

        dm = self._cached_dm()
        _, level = get_level(self.mesh())
        dmhooks.attach_hooks(dm, level=level, sf=sf, section=section)
        # Remember the function space so we can get from DM back to FunctionSpace.
        dmhooks.set_function_space(dm, self)
        return dm

    @_dof_dset_cached
    def _cached_dm(self):
        dm = PETSc.DMShell().create(comm=self.comm)
        dm.setGlobalVector(self.template_vec)
        return dm

    @property
    @abc.abstractmethod
    def section(self) -> PETSc.Section:
        """Return the section (deprecated; prefer the local section)."""

    @property
    def local_section(self):
        return self.section

    @cached_property_until_mesh_topology_changes
    @_dof_dset_cached
    def template_vec(self):
        if is_mixed(self):
            block_shape = ()
        else:
            block_shape = self.shape
        return self.dm_axes.template_vec(block_shape)

    def lgmap(self, bcs=()) -> PETSc.LGMap:
        """Return a map from process-local to global DoF numbering.

        Parameters
        ----------
        bcs : collections.abc.Iterable[firedrake.bcs.DirichletBC]
            Optional iterable of boundary conditions. If provided these DoFs
            are masked out (set to -1) in the returned map.

        Returns
        -------
        petsc4py.PETSc.LGMap
            The local-to-global mapping.
        """
        # Partition the boundary conditions by which element of the mixed
        # space they correspond to.
        # TODO: we should check that the function spaces are compatible
        split_bcs = collections.defaultdict(list)
        if self.index is not None:
            # We are an indexed component of a mixed space. The lgmap is therefore
            # only for the current block and thus we don't need a field index here.
            for bc in bcs:
                assert bc.function_space_index() == self.index
                split_bcs[None].append(bc)
        else:
            for bc in bcs:
                split_bcs[bc.function_space_index()].append(bc)

        lgmap_axes = self.axes
        if is_mixed(self) or any(bc.function_space().component is not None for bc in bcs):
            block_size = 1
        else:
            lgmap_axes = lgmap_axes.blocked(self.shape)
            block_size = numpy.prod(self.shape)
        lgmap_dat = lgmap_axes.global_numbering.copy(constant=False)

        for field_idx, bcs_per_field in split_bcs.items():
            if field_idx is not None:
                field_label = (self._labels[field_idx],)
            else:
                field_label = ()
            for bc in bcs_per_field:
                component_idx = bc.function_space().component or ()
                lgmap_dat[*field_label, bc.node_set, *component_idx].assign(-1, eager=True)

        return PETSc.LGMap().create(lgmap_dat.data_ro_with_halos, bsize=block_size, comm=self.comm)

    # }}}

    # {{{ maps

    @cached_property_until_mesh_topology_changes
    def cell_node_map(self) -> op3.Map:
        return self._iterset_to_node_map("cell")

    @cached_property
    def interior_facet_node_map(self) -> op3.Map:
        return self._iterset_to_node_map("interior_facet")

    @cached_property
    def exterior_facet_node_map(self) -> op3.Map:
        return self._iterset_to_node_map("exterior_facet")

    @cached_method_until_mesh_topology_changes
    def _iterset_to_node_map(self, iter_type):
        map_dat = self._iterset_to_node_map_dat(iter_type)

        src_axis, dest_axis = map_dat.axes.axes
        return op3.Map(
            {
                idict({src_axis.label: src_axis.component.label}): [
                    [op3.TabulatedMapComponent("nodes", None, map_dat)]
                ],
            },
        )

    @cached_property_until_mesh_topology_changes
    def cell_node_map_dat(self) -> op3.Dat:
        return self._iterset_to_node_map_dat("cell")

    @cached_property
    def exterior_facet_node_map_dat(self) -> op3.Dat:
        return self._iterset_to_node_map_dat("exterior_facet")

    @cached_property
    def interior_facet_node_map_dat(self) -> op3.Dat:
        return self._iterset_to_node_map_dat("interior_facet")

    @property
    def cell_node_list(self) -> numpy.ndarray:
        if is_mixed(self) or self.parent:
            warnings.warn(
                "For mixed spaces it is no longer the case that offset=node*bsize, "
                "use a DoF list instead."
            )
        return self.cell_node_map_dat.data_ro

    @property
    def exterior_facet_node_list(self) -> numpy.ndarray:
        if is_mixed(self) or self.parent:
            warnings.warn(
                "For mixed spaces it is no longer the case that offset=node*bsize, "
                "use a DoF list instead."
            )
        return self.exterior_facet_node_map_dat.data_ro

    @property
    def interior_facet_node_list(self) -> numpy.ndarray:
        if is_mixed(self) or self.parent:
            warnings.warn(
                "For mixed spaces it is no longer the case that offset=node*bsize "
                "because the strides between nodes are not constant as they are "
                "interleaved with the nodes of other spaces. Use a dof_map_array instead."
            )
        return self.interior_facet_node_map_dat.data_ro

    @cached_method_until_mesh_topology_changes
    @_with_mesh_heavy_cache
    def _iterset_to_node_map_dat(
        self,
        iter_type: Literal["cell", "exterior_facet", "interior_facet"],
    ) -> op3.Dat:
        # To convert between the fully unrolled DoF map and a node-wise one
        # we just need to stride and divide by the block size.
        dof_map_dat = self._iterset_to_dof_map_dat(iter_type)
        node_map_dat = op3.Dat.empty(
            dof_map_dat.axes[:, ::self.block_size].materialize(),
            dtype=IntType,
        )
        node_map_dat.assign(
            dof_map_dat[:, ::self.block_size] // self.block_size,
            eager=True,
            eager_strategy="compile",
        )
        return node_map_dat

    @property
    def cell_dof_map_dat(self) -> op3.Dat:
        return self._iterset_to_dof_map_dat("cell")

    @property
    def exterior_facet_dof_map_dat(self) -> op3.Dat:
        return self._iterset_to_dof_map_dat("exterior_facet")

    @property
    def interior_facet_dof_map_dat(self) -> op3.Dat:
        return self._iterset_to_dof_map_dat("interior_facet")

    @cached_method_until_mesh_topology_changes
    def _iterset_to_dof_map_dat(
        self,
        iter_type: Literal["cell", "exterior_facet", "interior_facet"],
    ) -> op3.Dat:
        """Return a dat mapping iteration entities to offsets."""
        from firedrake import pack

        # When we build maps we discard parent information because everything is
        # done relative to the current space. For example, the map could be between
        # point 5 and node 8 of *this space*. It makes no sense at this point to
        # be mapping point 5 to node 17 of the full mixed space.
        space = self.collapse() if self.parent else self

        # Create an array of offsets
        offsets = op3.Dat(
            space.plex_axes,
            data=numpy.arange(space.plex_axes.buffer_size(include_ghosts=True), dtype=IntType),
        )

        # Now pack this for use in a parloop
        loop_index = space.mesh().unique().iter(iter_type, include_ghosts=True)
        packed_offsets = pack(offsets, loop_index, space)

        # Create the array to store the indirection map. If mixed then this stores
        # offsets per iteration entity then per field.
        #
        #     {iterset: ...}
        #     └──➤ {field: [{functionspace0: 1}, {functionspace1: 1}]}
        #          ├──➤ {closure: [{0: 2}, {1: 1}]}
        #          │    ├──➤ {dof0: 1}
        #          │    └──➤ {dof1: 0}
        #          └──➤ {closure: [{0: 2}, {1: 1}]}
        #               ├──➤ {dof0: 0}
        #               └──➤ {dof1: 1}
        iterset_axes = loop_index.iterset.materialize().regionless()  # outer axis is cells etc
        map_plex_axes = iterset_axes.add_subtree(None, packed_offsets.axes.materialize().regionless())
        map_plex = op3.Dat.empty(map_plex_axes, dtype=IntType, prefix="map")

        op3.loop(
            p := loop_index,
            map_plex[p].assign(packed_offsets),
            eager=True,
        )

        # Lastly reshape things because we want to have fewer axes: iterset, (maybe) field, and DoFs
        #
        #     {iterset: ...}
        #     └──➤ {field: [{functionspace0: 1}, {functionspace1: 1}]}
        #          ├──➤ {some_label: 2}
        #          └──➤ {some_label: 1}
        if is_mixed(self):
            map_dof_axes = iterset_axes.add_axis(None, packed_offsets.axes.root)
            for label, subspace in zip(self._labels, self):
                path = iterset_axes.leaf_path | {"field": label}
                map_dof_axes = map_dof_axes.add_axis(
                    path,
                    op3.Axis(packed_offsets.axes[label].size),
                )
        else:
            map_dof_axes = iterset_axes.add_axis(None, op3.Axis(packed_offsets.size))
        return op3.Dat(map_dof_axes, buffer=map_plex.buffer, prefix="map")

    # }}}

    # {{{ submesh

    @abc.abstractmethod
    def _with_mesh(self, mesh) -> Self:
        """Reconstruct the function space on the new mesh."""
        # This is functionally the same kind of thing as WithGeometry.reconstruct
        # but that is really tangled and I need something very specific.

    @cached_method()
    def _submesh_dof_sf(self, source: AbstractFunctionSpace) -> PETSc.SF:
        """Map the owned degrees of freedom that two spaces share.

        Parameters
        ----------
        source : firedrake.functionspaceimpl.AbstractFunctionSpace
            The space from which to assign.

        Returns
        -------
        petsc4py.PETSc.SF
            The star forest from the source space to this space.
        """
        target_mesh = self.mesh()
        source_mesh = source.mesh()
        ancestor = target_mesh.submesh_youngest_common_ancestor(source_mesh)
        if ancestor is None:
            raise ValueError("The meshes must have a common submesh ancestor")

        points = target_mesh._ancestor_point_sf(ancestor)
        if source_mesh is not ancestor:
            points = source_mesh._ancestor_point_sf(ancestor).createInverse().compose(points)

        if self.ufl_element() != source.ufl_element():
            # Compare the elements on the common ancestor. For example, a
            # trace on the boundary has a different reference cell.
            cell = ancestor.ufl_cell()
            target_element = unrestrict_element(self.ufl_element()).reconstruct(cell=cell)
            source_element = unrestrict_element(source.ufl_element()).reconstruct(cell=cell)
            if self.block_size != source.block_size or target_element != source_element:
                raise ValueError("Assignment requires restrictions of the same element on the common ancestor")

            # PETSc expands each point by the number of DoFs in the leaf
            # section. Exclude points where the source has no nodes.
            source_counts = _num_entity_dofs(source.finat_element)
            shared = numpy.zeros(target_mesh.num_points, dtype=bool)
            for dim, count in _num_entity_dofs(self.finat_element).items():
                if not count or not source_counts.get(dim, 0):
                    continue
                if count != source_counts[dim]:
                    raise ValueError("The elements have different numbers of nodes on a shared entity")
                shared[target_mesh._entity_dm_indices(dim)] = True
            _, leaves, _ = points.getGraph()
            points = points.createEmbeddedLeafSF(numpy.flatnonzero(shared[leaves]).astype(IntType))

        # Include constrained values. The distributed section starts at
        # the first leaf, but the target section starts at point zero.
        roots = source._restricted_section
        offsets, section = points.distributeSection(roots)
        remote = numpy.empty(target_mesh.num_points, dtype=IntType)
        remote[slice(*section.getChart())] = offsets
        return points.createSectionSF(roots, remote, self._restricted_section)

    @cached_property
    def submesh_parent_to_child_map(self) -> op3.ScalarMap:
        """Return the map between parent and child meshes.

        This method augments the existing point to point maps stored on the
        mesh with an additional node to node map.

        """
        mesh_pt_to_pt_map = self.mesh().submesh_parent_to_child_map
        node_to_node_map_connectivity = self._make_submesh_node_to_node_map("parent_to_child")
        connectivity = mesh_pt_to_pt_map.connectivity | node_to_node_map_connectivity
        return op3.ScalarMap(connectivity)

    @cached_property
    def submesh_child_to_parent_map(self) -> op3.ScalarMap:
        """Return the map between child and parent meshes.

        This method augments the existing point to point maps stored on the
        mesh with an additional node to node map.

        """
        mesh_pt_to_pt_map = self.mesh().submesh_child_to_parent_map
        node_to_node_map_connectivity = self._make_submesh_node_to_node_map("child_to_parent")
        connectivity = mesh_pt_to_pt_map.connectivity | node_to_node_map_connectivity
        return op3.ScalarMap(connectivity)

    def _make_submesh_node_to_node_map(
        self, direction: Literal["parent_to_child", "child_to_parent"]
    ) -> dict:
        parent_space = self._with_mesh(self.mesh().submesh_parent)

        if direction == "parent_to_child":
            plex_indices = self.mesh()._parent_to_submesh_plex_index_map
            from_section = parent_space.local_section
            to_section = self.local_section
            nodes_axis = parent_space.nodes
        else:
            plex_indices = self.mesh()._submesh_to_parent_plex_index_map
            from_section = self.local_section
            to_section = parent_space.local_section
            nodes_axis = self.nodes

        node_to_node_map_array = dmcommon.make_node_to_node_map(
            plex_indices, from_section, to_section, self.block_size
        )
        node_to_node_map_dat = op3.Dat(nodes_axis, data=node_to_node_map_array)
        return {
            idict({"nodes": None}): [
                op3.TabulatedMapComponent("nodes", None, node_to_node_map_dat, label=None)
            ]
        }

    # }}}


class FunctionSpace(AbstractFunctionSpace):
    r"""A representation of a function space.

    A :class:`FunctionSpace` associates degrees of freedom with
    topological mesh entities.  The degree of freedom mapping is
    determined from the provided element.

    Parameters
    ----------
    mesh : firedrake.mesh.topology.AbstractMeshTopology
        The :func:`~.Mesh` to build the function space on.
    element : finat.ufl.finiteelementbase.FiniteElementBase
        The :class:`finat.ufl.finiteelementbase.FiniteElementBase` describing the
        degrees of freedom.
    name : str | None
        An optional name for this :class:`FunctionSpace`,
        useful for later identification.

    Notes
    -----
    The element can be essentially any
    :class:`finat.ufl.finiteelementbase.FiniteElementBase`, except for a
    :class:`finat.ufl.mixedelement.MixedElement`, for which one should use the
    :class:`MixedFunctionSpace` constructor.

    To determine whether the space is scalar-, vector- or
    tensor-valued, one should inspect the :attr:`rank` of the
    resulting object.  Note that function spaces created on
    *intrinsically* vector-valued finite elements (such as the
    Raviart-Thomas space) have ``rank`` 0.

    .. warning::

       Users should not build a :class:`FunctionSpace` directly, instead
       they should use the utility :func:`~.FunctionSpace` function,
       which provides extra error checking and argument sanitising.
    """

    boundary_set = frozenset()

    @PETSc.Log.EventDecorator()
    def __init__(self, mesh, element, name=None, *, layout=None):
        super().__init__()
        if type(element) is finat.ufl.MixedElement:
            raise ValueError("Can't create FunctionSpace for MixedElement")

        # The function space shape is the number of dofs per node,
        # hence it is not always the value_shape.  Vector and Tensor
        # element modifiers *must* live on the outside!
        if type(element) in {finat.ufl.TensorElement, finat.ufl.VectorElement} \
           or (isinstance(element, finat.ufl.WithMapping)
               and type(element.wrapee) in {finat.ufl.TensorElement, finat.ufl.VectorElement}):
            # The number of "free" dofs is given by reference_value_shape,
            # not value_shape due to symmetry specifications
            rvs = element.reference_value_shape
            # This requires that the sub element is not itself a
            # tensor element (which is checked by the top level
            # constructor of function spaces)
            shape_element = element
            if isinstance(element, finat.ufl.WithMapping):
                shape_element = element.wrapee
            sub = shape_element.sub_elements[0].reference_value_shape
            self.shape = rvs[:len(rvs) - len(sub)]
        else:
            self.shape = ()
        self._label = ""
        self._ufl_function_space = ufl.FunctionSpace(mesh.ufl_mesh(), element, label=self._label)
        self._mesh = mesh

        self.value_size = self._ufl_function_space.value_size
        r"""The number of scalar components of this :class:`FunctionSpace`."""

        self.rank = len(self.shape)
        r"""The rank of this :class:`FunctionSpace`.  Spaces where the
        element is scalar-valued (or intrinsically vector-valued) have rank
        zero.  Spaces built on :class:`finat.ufl.mixedelement.VectorElement` or
        :class:`finat.ufl.mixedelement.TensorElement` have rank 1 and 2
        respectively."""

        self.name = name
        r"""The (optional) descriptive name for this space."""
        self.comm = mesh.comm

        self.element = element
        self.finat_element = create_element(element)

        if layout is None:
            # NOTE: Indicates bad inheritance
            if isinstance(self, RealFunctionSpace):
                layout = ("dof",)
            else:
                layout = ("mesh", "dof") + tuple(f"dim{i}" for i in range(self.rank))

        self._layout = layout
        self.extruded = isinstance(mesh, ExtrudedMeshTopology)

    @property
    def layout(self):
        return self._layout

    @cached_property
    def cell_boundary_masks(self):
        edofs_key = entity_dofs_key(self.finat_element.entity_dofs())
        return self.get_boundary_masks(self.mesh(), (edofs_key, "cell"), self.finat_element)

    def get_boundary_masks(self, mesh, key, finat_element):
        """Get masks for facet dofs.

        Parameters
        ----------
        mesh : firedrake.mesh.geometry.MeshGeometry | firedrake.mesh.topology.AbstractMeshTopology
            The mesh to use.
        key : tuple
            Canonicalised entity_dofs (see :func:`entity_dofs_key`).
        finat_element : finat.finiteelementbase.FiniteElementBase
            The FInAT element.

        Returns
        -------
        tuple[petsc4py.PETSc.Section, numpy.ndarray, numpy.ndarray] | None
            ``None`` or a 3-tuple of a Section, an array of indices, and
            an array indicating which points in the Section correspond to
            the facets of the cell.  If section.getDof(p) is non-zero,
            then there are ndof basis functions topologically associated
            with points in the closure of point p.  The basis function
            indices are in the index array, starting at section.getOffset(p).
        """
        if not isinstance(mesh.topology, ExtrudedMeshTopology):
            return None
        _, kind = key
        assert kind in {"cell", "interior_facet"}
        dim = finat_element.cell.get_spatial_dimension()
        ecd = finat_element.entity_closure_dofs()
        # Number of entities on cell excepting the cell itself.
        chart = sum(map(len, ecd.values())) - 1
        closure_section = PETSc.Section().create(comm=PETSc.COMM_SELF)
        # Double up for interior facets.
        if kind == "cell":
            ncell = 1
        else:
            ncell = 2
        closure_section.setChart(0, ncell*chart)
        closure_indices = []
        facet_points = []
        p = 0

        offset = finat_element.space_dimension()
        for cell in range(ncell):
            for ent in sorted(ecd.keys()):
                # Never need closure of cell
                if sum(ent) == dim:
                    continue
                for key in sorted(ecd[ent].keys()):
                    closure_section.setDof(p, len(ecd[ent][key]))
                    vals = numpy.asarray(sorted(ecd[ent][key]), dtype=IntType)
                    closure_indices.extend(vals + cell*offset)
                    if sum(ent) == dim - 1:
                        facet_points.append(p)
                    p += 1
        closure_section.setUp()
        closure_indices = numpy.asarray(closure_indices, dtype=IntType)
        facet_points = numpy.asarray(facet_points, dtype=IntType)
        return (closure_section, closure_indices, facet_points)

    @cached_property_until_mesh_topology_changes
    @_dof_dset_cached
    @_with_mesh_heavy_cache
    def dm_axis_constraints(self) -> tuple[AxisConstraint, ...]:
        if self._is_real_tensor_product:
            # TODO: introduce 'mesh._product_meshes'
            # What if the 'R' dimension is on the base mesh?
            # What if we extrude multiple times?
            base_mesh = self._mesh._base_mesh

        else:
            base_mesh = self._mesh

        mesh_axis = base_mesh.flat_points
        num_points = mesh_axis.local_size

        constraints = [AxisConstraint(mesh_axis)]

        # Create an (unpermuted) mapping from plex point to number of DoFs
        ndofs_array = numpy.empty(num_points, dtype=IntType)
        entity_dofs = _num_entity_dofs(self.finat_element)
        dm = base_mesh.topology_dm
        if type(base_mesh.topology) is MeshTopology:

            if self._is_real_tensor_product:
                flattened_entity_dofs = {}
                for base_dim in range(dm.getDimension()+1):
                    assert entity_dofs[base_dim, 0] == 0, "If the vertical direction is R cannot have vertex dofs"
                    flattened_entity_dofs[base_dim] = entity_dofs[base_dim, 1]
                entity_dofs = flattened_entity_dofs

            for dim in range(dm.getDimension()+1):
                p_start, p_end = dm.getDepthStratum(dim)
                ndofs_array[p_start:p_end] = entity_dofs[dim]

        elif type(base_mesh.topology) is VertexOnlyMeshTopology:
            ndofs_array[...] = entity_dofs[0]

        else:
            assert self.extruded
            ndofs_array = _get_ndofs_extruded(self.mesh(), entity_dofs)

        # TODO: This logic needs cleaning up, we do the reordering inside this function
        # and we also always split into unconstrained and constrained even if we know
        # we don't have to (no boundary set).
        num_unconstrained_dofs, num_constrained_dofs = _partition_constrained_points(
            base_mesh, ndofs_array, self.boundary_set
        )

        unconstrained_dofs_dat = op3.Dat(
            mesh_axis, data=num_unconstrained_dofs, buffer_kwargs={"constant": True}
        )
        constrained_dofs_dat = op3.Dat(
            mesh_axis, data=num_constrained_dofs, buffer_kwargs={"constant": True}
        )
        unconstrained_dofs_expr = op3.as_linear_buffer_expression(unconstrained_dofs_dat)

        # TODO: ideally do this earlier but we have to do it here because we renumber inside
        # partition_constrained_points
        fulldofsdat = op3.Dat(mesh_axis, data=num_unconstrained_dofs+num_constrained_dofs)
        full_dofs_expr = op3.as_linear_buffer_expression(fulldofsdat)

        if self.boundary_set:
            constrained_dofs_expr = op3.as_linear_buffer_expression(constrained_dofs_dat)
            regions = [
                op3.AxisComponentRegion(unconstrained_dofs_expr, "unconstrained"),
                op3.AxisComponentRegion(constrained_dofs_expr, "constrained"),
            ]
        else:
            regions = [
                op3.AxisComponentRegion(unconstrained_dofs_expr),
            ]

        component = op3.AxisComponent(regions, size=full_dofs_expr)
        dof_axis = op3.Axis(component, "dof")

        constraint = AxisConstraint(
            dof_axis,
            idict({mesh_axis.label: mesh_axis.component.label})
        )
        constraints.append(constraint)

        for i, dim in enumerate(self.shape):
            shape_axis = op3.Axis([op3.AxisComponent(dim)], f"dim{i}")
            constraint = AxisConstraint(shape_axis)
            constraints.append(constraint)

        return tuple(constraints)

    @cached_property_until_mesh_topology_changes
    def nodal_axis_constraints(self) -> tuple[AxisConstraint, ...]:
        constraints = [AxisConstraint(self._nodes_axis)]
        for i, dim in enumerate(self.shape):
            shape_axis = op3.Axis([op3.AxisComponent(dim)], f"dim{i}")
            constraint = AxisConstraint(shape_axis)
            constraints.append(constraint)
        return tuple(constraints)

    @cached_property_until_mesh_topology_changes
    def plex_axes(self) -> op3.IndexedAxisTree:
        # NOTE: We now have different but very similar treatment for R and AxR spaces
        if self._is_real_tensor_product:
            return self._make_plex_axes_real_tensor_product("plex")
        else:
            return self._make_plex_axes_default()

    @_with_mesh_heavy_cache
    def _make_plex_axes_default(self) -> op3.IndexedAxisTree:
        strata_slice = self._mesh._strata_slice
        index_tree = op3.IndexTree(strata_slice)
        for slice_component in strata_slice.components:
            path = {strata_slice.label: slice_component.label}

            dim = slice_component.label
            ndofs = single_valued(len(v) for v in self.finat_element.entity_dofs()[dim].values())
            subslice = op3.Slice(
                "dof",
                op3.AffineSliceComponent(None, stop=ndofs),
                label=f"dof{slice_component.label}"
            )
            index_tree = index_tree.add_node(path, subslice)

            # same as in parloops.py
            if self.shape:
                shape_slices = op3.IndexTree.from_iterable([
                    op3.Slice(f"dim{i}", None)
                    for i, dim in enumerate(self.shape)
                ])

                index_tree = index_tree.add_subtree(path | {subslice.label: None}, shape_slices)
        return self.dm_axes[index_tree]

    @_with_mesh_heavy_cache
    def _make_plex_axes_real_tensor_product(self, mode: Literal["plex", "nodal"]) -> op3.IndexedAxisTree:
        # Very similar to what we do for purely Real function spaces except
        # the base mesh exists.

        # Create the pretend axis tree that includes the mesh axis. This is
        # just a DG0 function.
        def convert_real_to_dg(elem):
            assert not isinstance(elem, finat.ufl.MixedElement)
            assert isinstance(elem, finat.ufl.TensorProductElement)
            factor_elems = list(elem.factor_elements)
            factor_elems[-1] = factor_elems[-1].reconstruct(family="DG")
            return finat.ufl.TensorProductElement(*factor_elems)

        if isinstance(self.ufl_element(), finat.ufl.VectorElement | finat.ufl.TensorElement):
            dg_elem = self.ufl_element().reconstruct(convert_real_to_dg(self.ufl_element()._sub_element))
        else:
            dg_elem = convert_real_to_dg(self.ufl_element())

        dg_space = FunctionSpace(self._mesh, dg_elem)
        if mode == "plex":
            fake_axes = dg_space.plex_axes.materialize()
        else:
            assert mode == "nodal"
            fake_axes = dg_space.nodal_axes.materialize()

        # Now map the mesh-aware axis tree back to the actual one.
        #
        # Other elements of the tree (i.e. tensor shape) are the same and
        # can be left unchanged.
        targets = utils.StrictlyUniqueDefaultDict(list)
        for path, axis_targetss in fake_axes.targets.items():
            new_axis_targets = []
            axis_targets = utils.just_one(axis_targetss)
            if mode == "plex":
                for axis_target in axis_targets:
                    # make mesh things target the original mesh axis, and make dofs target dofs
                    if axis_target.axis == self._mesh._uid:
                        base_dim, extr_dim = axis_target.component
                        # hacky way to get the right entities
                        base_selector = utils.just_one(
                            sc.array.buffer
                            for sc in self.mesh()._base_mesh._strata_slice.components
                            if sc.label == base_dim
                        )

                        if extr_dim == 0:
                            selector = numpy.repeat(base_selector.data_ro, self.mesh().layers)
                        else:
                            assert extr_dim == 1
                            selector = numpy.repeat(base_selector.data_ro, self.mesh().layers-1)
                        selector = op3.ArrayBuffer(selector, prefix="map", constant=True)

                        target_expr = op3.LinearDatBufferExpression(
                            selector, axis_target.expr  # index using current axis var
                        )

                        axis_target = op3.AxisTarget("mesh", None, target_expr)
                    elif "dof" in axis_target.axis:
                        axis_target = op3.AxisTarget("dof", None, axis_target.expr)
                    else:
                        # keep target unchanged
                        pass
                    new_axis_targets.append(axis_target)
            else:
                assert mode == "nodal"
                for axis_target in axis_targets:
                    if axis_target.axis == "nodes":

                        num_nodes = fake_axes.root.local_size
                        num_base_nodes = self._nodes_axis.local_size
                        num_nodes_per_column = num_nodes // num_base_nodes

                        node_to_base_node_map = numpy.repeat(
                            numpy.arange(num_base_nodes, dtype=IntType),
                            num_nodes_per_column,
                        )
                        target_expr = op3.LinearDatBufferExpression(
                            op3.ArrayBuffer(
                                node_to_base_node_map, constant=True, prefix="map"
                            ),
                            axis_target.expr,  # index using current axis var
                        )

                        axis_target = op3.AxisTarget("layoutnodes", None, target_expr)
                    else:
                        # keep target unchanged
                        pass
                    new_axis_targets.append(axis_target)
            targets[path] = [new_axis_targets]
        targets = utils.freeze(targets)

        unindexed = self.dm_axes if mode == "plex" else self.nodal_layout_axes

        return op3.IndexedAxisTree(
            fake_axes, unindexed=unindexed, targets=targets,
        )

    @cached_property_until_mesh_topology_changes
    def _nodes_axis(self) -> op3.Axis:
        scalar_axis_tree = self.dm_axes.blocked(self.shape)

        if self.boundary_set:
            region_sets = [
                {a, b}
                for a in ["owned", "ghost"]
                for b in ["unconstrained", "constrained"]
            ]
        else:
            region_sets = [{"owned"}, {"ghost"}]

        regions = []
        for region_set in region_sets:
            region_size = scalar_axis_tree.with_region_labels(region_set).size
            regions.append(op3.AxisComponentRegion(region_size, frozenset(region_set)))

        return op3.Axis([op3.AxisComponent(regions, sf=scalar_axis_tree.sf, size=scalar_axis_tree.size)], "layoutnodes")

    @cached_property_until_mesh_topology_changes
    @_with_mesh_heavy_cache
    def nodal_axes(self) -> op3.IndexedAxisTree:
        if self._is_real_tensor_product:
            return self._make_plex_axes_real_tensor_product("nodal")

        # 'nodal_axes' is always an indexed axis tree mapping to 'layout_nodal_axes'
        # here we account for the different labeling
        # relabeling_slice = op3.Slice("layoutnodes", [op3.AffineSliceComponent(None, label=None)], label="nodes")
        relabeling_slice = op3.Slice("layoutnodes", None, label="nodes")
        return self.nodal_layout_axes[relabeling_slice]

    def _with_mesh(self, mesh):
        return type(self)(mesh, self.element, name=self.name, layout=self._layout)

    # These properties are overridden in ProxyFunctionSpaces, but are
    # provided by FunctionSpace so that we don't have to special case.
    index = None
    r"""The position of this space in its parent
    :class:`MixedFunctionSpace`, or ``None``."""

    parent = None
    r"""The parent space if this space was extracted from one, or ``None``."""

    component = None
    r"""The component of this space in its parent VectorElement space, or
    ``None``."""

    def __eq__(self, other):
        # NOTE: For equality checks we consider indexed subspaces to be
        # equal to the bare, unindexed space
        return (
            other.mesh() == self.mesh()
            and other.ufl_element() == self.ufl_element()
            and other.boundary_set == self.boundary_set
            and other.component == self.component
        )

    def __hash__(self):
        return hash((self.mesh(), self.ufl_element()))

    @cached_property
    def _ad_parent_space(self):
        return self.parent

    @property
    def block_shape(self):
        return self.shape

    @property
    def block_size(self):
        """Return the total number of degrees of freedom at each function space node."""
        return numpy.prod(self.shape, dtype=IntType)

    @cached_property
    def _base_mesh_section(self):
        """Return a PETSc section for this function space as seen by the base mesh."""
        assert isinstance(self.mesh(), ExtrudedMeshTopology)
        base_mesh = self.mesh()._base_mesh
        base_dm = self.mesh()._base_mesh.topology_dm

        base_point_label = self.mesh()._extruded_to_base_point_map

        extr_section = self.local_section
        base_section = PETSc.Section().create(comm=self.comm)
        base_section.setChart(*base_dm.getChart())
        for base_pt in range(*base_dm.getChart()):
            ndofs = 0
            for extr_pt in numpy.flatnonzero(base_point_label == base_pt):
                ndofs += extr_section.getDof(extr_pt)
            base_section.setDof(base_pt, ndofs)
        base_section.setPermutation(base_mesh._dm_renumbering)
        base_section.setUp()
        return base_section

    @cached_property_until_mesh_topology_changes
    @utils.deprecated_rename("field_ises")
    def _ises(self):
        """Return a tuple of PETSc ISes defining the global indices for each set in
        the DataSet.

        Used when extracting blocks from matrices for solvers.
        """
        return self.field_ises

    # TODO: rename 'global_field_ises' and 'local...'
    @cached_property_until_mesh_topology_changes
    @_dof_dset_cached
    def field_ises(self) -> tuple[PETSc.IS]:
        """Return a tuple of PETSc ISes defining the global indices for each set in
        the DataSet.

        Used when extracting blocks from matrices for solvers.
        """
        size = self.axes.free.buffer_size(include_ghosts=False)
        start = self.comm.exscan(size) or 0
        is_ = PETSc.IS().createStride(size, first=start, comm=self.comm)
        is_.setBlockSize(self.block_size)
        return (is_,)

    @cached_property_until_mesh_topology_changes
    @_dof_dset_cached
    def local_ises(self) -> tuple[PETSc.IS]:
        is_ = PETSc.IS().createStride(self.axes.buffer_size(include_ghosts=True), comm=MPI.COMM_SELF)
        is_.setBlockSize(self.block_size)
        return (is_,)

    # TODO: rename local section
    @cached_property_until_mesh_topology_changes
    @_dof_dset_cached
    def section(self):
        from firedrake import FunctionSpace

        # The section is defined as if the data exists in isolation, so we don't
        # care if it is an unmixed space or a component of a mixed space.

        if self.ufl_element().family() == "Real":
            ndofs = self.dm_axes.local_size
            section = PETSc.Section().create(comm=self.comm)
            p_start, p_end = self.mesh().topology_dm.getChart()
            section.setChart(p_start, p_end)
            section.setPermutation(self.mesh()._new_to_old_point_numbering_is)
            for pt in range(p_start, p_end):
                section.setDof(pt, ndofs)
                section.setOffset(pt, 0)
            return section

        if self._is_real_tensor_product:
            ndofs = self.dm_axes.local_size
            section = PETSc.Section().create(comm=self.comm)
            p_start, p_end = self.mesh().topology_dm.getChart()
            section.setChart(p_start, p_end)
            section.setPermutation(self.mesh()._new_to_old_point_numbering_is)

            def drop_last(elem):
                subelem, _ = elem.factor_elements
                return subelem

            if isinstance(self.ufl_element(), finat.ufl.VectorElement | finat.ufl.TensorElement):
                subelem = self.ufl_element().reconstruct(
                    drop_last(self.ufl_element()._sub_element)
                )
            else:
                subelem = drop_last(self.ufl_element())
            base_section = FunctionSpace(self.mesh()._base_mesh, subelem).section
            pt_to_base_pt = self.mesh()._extruded_to_base_point_map

            for pt in range(p_start, p_end):
                base_pt = pt_to_base_pt[pt]
                section.setDof(pt, base_section.getDof(base_pt))
                section.setOffset(pt, base_section.getOffset(base_pt))
            return section

        # TODO: This can be made generic to all layouts if we just specify the mesh axis here somehow
        # When this fails this means that we cannot validly create a section. Examples include for
        # mixed spaces if the field axis is outermost.
        # TODO: I would like this to work for Real too
        axis_section = self.dm_axes.section({}, None)

        # The section returned by pyop3 deals with mesh points according to their final
        # numbering. We want a section that thinks in terms of DMPlex points (i.e. the
        # old numbering).
        return dmcommon.section_permute(axis_section, self.mesh()._new_to_old_point_numbering)

    @cached_property_until_mesh_topology_changes
    def _restricted_section(self):
        """Return a PETSc section that stores restricted values at the end.

        This is different to the usual section where restricted values are
        skipped.

        This section numbers the DoFs in the same order as the nodal axis.
        Use it to find the nodes of a restricted function space, for example
        the nodes of a boundary condition.
        """
        if not self.boundary_set:
            return self.section

        return dmcommon.restrict_section(
            self.function_space.section,
            self.mesh().topology_dm,
            self.mesh().points.owned.local_size,
            self.boundary_set,
            self.extruded,
        )

    @cached_property
    def topological(self):
        r"""Return the function space on a mesh topology."""
        return self

    def mesh(self):
        return self._mesh

    def ufl_element(self):
        r"""Return the :class:`finat.ufl.finiteelementbase.FiniteElementBase` associated
        with this space.
        """
        return self.ufl_function_space().ufl_element()

    def ufl_function_space(self):
        r"""Return the :class:`~ufl.classes.FunctionSpace` associated with this space."""
        return self._ufl_function_space

    def label(self):
        return self._label

    def __len__(self):
        return 1

    def __iter__(self):
        yield self

    def __repr__(self):
        return f"FunctionSpace({self.mesh()!r}, {self.ufl_element()!r}, name={self.name!r})"

    def __str__(self):
        return self.__repr__()

    @cached_property
    def subspaces(self):
        """Split into a tuple of constituent spaces."""
        return (self,)

    def __getitem__(self, i):
        r"""Return the ith subspace."""
        if i != 0:
            raise IndexError("Only index 0 supported on a FunctionSpace")
        return self

    @cached_property
    def _components(self):
        if self.rank == 0:
            return self.subspaces
        else:
            components = numpy.empty(self.shape, dtype=object)
            for ix in numpy.ndindex(self.shape):
                components[ix] = ComponentFunctionSpace(self, ix)
            return utils.readonly(components)

    def sub(self, indices):
        r"""Return a view into the ith component."""
        indices = parse_component_indices(indices, self.shape)
        return self._components[indices or 0]

    def __mul__(self, other):
        r"""Create a :class:`.MixedFunctionSpace` composed of this
        :class:`.FunctionSpace` and other"""
        from firedrake.functionspace import MixedFunctionSpace
        return MixedFunctionSpace((self, other))

    @cached_property_until_mesh_topology_changes
    def node_count(self):
        r"""Return the number of nodes (includes halo nodes) of this function space on
        this process.  If the :class:`FunctionSpace` has :attr:`FunctionSpace.rank` 0, this
        is equal to the :attr:`FunctionSpace.dof_count`, otherwise the :attr:`FunctionSpace.dof_count` is
        :attr:`dim` times the :attr:`node_count`.
        """
        if self.boundary_set:
            raise NotImplementedError
        return self.nodal_axes.local_size

    @cached_property_until_mesh_topology_changes
    def dof_count(self):
        r"""Return the number of degrees of freedom (includes halo dofs) of this
        function space on this process. Cf. :attr:`FunctionSpace.node_count`.
        """
        return self.axes.local_size

    def dim(self):
        r"""Return the global number of degrees of freedom for this function space.

        See also :attr:`FunctionSpace.dof_count` and :attr:`FunctionSpace.node_count`.
        """
        return self.template_vec.getSize()

    # TODO: `on_host` decorator only exists while `compile` strategy does not work on device
    @on_host
    @_with_mesh_heavy_cache
    def make_dat(self, val=None, valuetype=None, name=None):
        """Return a new Dat storing DoFs for the function space."""
        if val is not None:
            if isinstance(val, numpy.ndarray):
                if valuetype is not None:
                    val = val.astype(valuetype, copy=False, casting="unsafe")
                data = val
            else:
                data = numpy.asarray(val, dtype=valuetype)
            return op3.Dat(self.axes, data=data.ravel(), name=name)
        else:
            return op3.Dat.zeros(self.axes, dtype=valuetype, name=name)

    # NOTE: superseded by .lgmap()
    @cached_property_until_mesh_topology_changes
    def _lgmap(self) -> PETSc.LGMap:
        """Return the mapping from process-local to global DoF numbering."""
        indices = self.axes.blocked(self.shape).global_numbering
        return PETSc.LGMap().create(indices.data_ro_with_halos.copy(), bsize=self.block_size, comm=self.comm)

    # NOTE: superseded by .lgmap()?
    @cached_property_until_mesh_topology_changes
    def _unblocked_lgmap(self) -> PETSc.LGMap:
        """Return the local-to-global mapping with a block size of 1."""
        if self.block_size == 1:
            return self.lgmap()
        else:
            indices = self.axes.global_numbering
            return PETSc.LGMap().create(indices.copy(), bsize=1, comm=self.comm)

    def collapse(self):
        return type(self)(self.mesh(), self.ufl_element(), name=self.name)


class RestrictedFunctionSpace(FunctionSpace):
    r"""A representation of a function space, with additional information
    about where boundary conditions are to be applied.

    If a :class:`FunctionSpace` is represented as V, we can decompose V into
    V = V0 + VΓ, where V0 contains functions in the basis of V that vanish on
    the boundary where a boundary condition is applied, and VΓ contains all
    other basis functions. The :class:`RestrictedFunctionSpace`
    corresponding to V takes functions only from V0 when solving problems, or
    when creating a TestFunction and TrialFunction. The values on the boundary
    set will remain constant when solving, but are present in the
    output of the solver.

    Parameters
    ----------
    function_space : firedrake.functionspaceimpl.FunctionSpace
        The :class:`FunctionSpace` to restrict.
    boundary_set : collections.abc.Iterable[int | str]
        A set of subdomains on which a DirichletBC will be applied.
    name : str | None
        An optional name for this :class:`RestrictedFunctionSpace`,
        useful for later identification.

    Notes
    -----
    If using this class to solve or similar, a list of DirichletBCs will still
    need to be specified on this space and passed into the function.
    """
    def __init__(self, function_space, boundary_set=frozenset(), name=None):
        label = ""
        boundary_set_ = []
        # NOTE: boundary_set must be deterministically ordered here to ensure
        # that the label is consistent between ranks.
        for boundary_domain in sorted(boundary_set, key=str):
            if isinstance(boundary_domain, str):
                boundary_set_.append(boundary_domain)
            else:
                # Currently, can not handle intersection of boundaries;
                # e.g., boundary_set = [(1, 2)], which is different from [1, 2].
                bd, = as_tuple(boundary_domain)
                boundary_set_.append(bd)
        boundary_set = boundary_set_
        for boundary_domain in boundary_set:
            label += str(boundary_domain)
            label += "_"
        self.boundary_set = frozenset(boundary_set)
        super().__init__(function_space._mesh.topology,
                         function_space.ufl_element(), function_space.name)
        self._label = label
        self._ufl_function_space = ufl.FunctionSpace(function_space._mesh.ufl_mesh(),
                                                     function_space.ufl_element(),
                                                     label=self._label)
        self.function_space = function_space
        self.topological = self
        self.name = name or function_space.name

    def __eq__(self, other):
        if not isinstance(other, RestrictedFunctionSpace):
            return False
        return self.function_space == other.function_space and \
            self.boundary_set == other.boundary_set

    def __repr__(self):
        return self.__class__.__name__ + f"({str(self.function_space)!r}, name={self.name!r}, boundary_set={self.boundary_set!r})"

    def __hash__(self):
        return hash((self.mesh(), self.layout, self.ufl_element(),
                     self.boundary_set))

    def collapse(self):
        return type(self)(self.function_space.collapse(), boundary_set=self.boundary_set)


class MixedFunctionSpace(AbstractFunctionSpace):
    r"""A function space on a mixed finite element.

    This is essentially just a bag of individual
    :class:`FunctionSpace` objects.

    Parameters
    ----------
    spaces : collections.abc.Sequence[firedrake.functionspaceimpl.FunctionSpace]
        The constituent spaces.
    mesh : firedrake.mesh.sequence.MeshSequenceTopology
        The mesh topology of the mixed space.
    name : str | None
        An optional name for the mixed space.

    Notes
    -----
    .. warning::

       Users should not build a :class:`MixedFunctionSpace` directly,
       but should instead use the functional interface provided by
       :func:`.MixedFunctionSpace`.
    """
    def __init__(self, spaces, mesh, name=None, *, layout=None, _labels=None):
        super().__init__()
        if not isinstance(mesh, MeshSequenceTopology):
            raise TypeError(f"mesh must be MeshSequenceTopology: got {mesh}")
        if len(mesh) != len(spaces):
            raise RuntimeError(f"len(mesh) ({len(mesh)}) != len(spaces) ({len(spaces)})")

        if _labels is None:
            _labels = []
            duplicate_labels = False
            for i, subspace in enumerate(spaces):
                label = subspace.name if subspace.name else f"functionspace{i}"
                if label in _labels:
                    duplicate_labels = True
                    # generate a unique label
                    for j in itertools.count():
                        if (label_ := f"{label}_{j}") not in _labels:
                            label = label_
                            break
                _labels.append(label)
            _labels = tuple(_labels)

            if duplicate_labels:
                firedrake.logging.info(
                    "Subspaces with the same name have been used to build a "
                    f"mixed space. The axis labels have been uniquified to: {_labels}."
                )
        else:
            _labels = tuple(_labels)
            if not utils.has_unique_entries(_labels):
                raise ValueError("_labels must be unique")

        # If 'layout' isn't provided then build from the subspaces
        if layout is None:
            layout = ("field", tuple(subspace.layout for subspace in spaces))

        self._layout = layout
        self._orig_spaces = spaces
        self._spaces = tuple(IndexedFunctionSpace(i, s, self)
                             for i, s in enumerate(spaces))
        self._ufl_function_space = ufl.FunctionSpace(mesh.ufl_mesh(),
                                                     finat.ufl.MixedElement(*[s.ufl_element() for s in spaces]))
        self.name = name or "_".join(str(s.name) for s in spaces)
        label = ""
        for s in spaces:
            label += "(" + s._label + ")_"
        self._label = label
        self._labels = _labels
        self.boundary_set = frozenset()
        self._subspaces = {}
        self._mesh = mesh

        self.comm = mesh.comm

    @property
    def layout(self):
        return self._layout

    # These properties are so a mixed space can behave like a normal FunctionSpace.
    index = None
    component = None
    parent = None
    rank = 1

    @cached_property_until_mesh_topology_changes
    def plex_axes(self) -> op3.IndexedAxisTree:
        return self._make_axes("plex")

    @cached_property_until_mesh_topology_changes
    def nodal_axes(self) -> op3.IndexedAxisTree:
        return self._make_axes("nodal")

    def _make_axes(self, mode: Literal["plex", "nodal"]) -> op3.IndexedAxisTree:
        axis_tree = op3.AxisTree(self.field_axis, comm=self.comm)
        targets = utils.StrictlyUniqueDict()
        for field_component, subspace in zip(
            self.field_axis.components, self._orig_spaces, strict=True
        ):
            if mode == "plex":
                subaxes = subspace.plex_axes
            else:
                assert mode == "nodal"
                subaxes = subspace.nodal_axes

            leaf_path = idict({self.field_axis.label: field_component.label})
            axis_tree = axis_tree.add_subtree(
                leaf_path, subaxes.materialize()
            )

            # Target a full slice of the 'field' component
            targets[leaf_path] = [[
                op3.AxisTarget(
                    self.field_axis.label,
                    field_component.label,
                    op3.AxisVar(self.field_axis.linearize(field_component.label)),
                ),
            ]]
            for subpath, subaxis_targets in subaxes.targets.items():
                if subpath:
                    targets[leaf_path | subpath] = subaxis_targets
                else:
                    assert subaxis_targets == ((),)

        if mode == "plex":
            unindexed = self.dm_axes
        else:
            unindexed = self.nodal_layout_axes
        targets = utils.freeze(targets)
        return op3.IndexedAxisTree(
            axis_tree, unindexed=unindexed, targets=targets
        )

    @cached_property_until_mesh_topology_changes
    def dm_axis_constraints(self) -> tuple[AxisConstraint, ...]:
        return merge_axis_constraints(
            self.field_axis,
            [space.dm_axis_constraints for space in self._orig_spaces],
        )

    @cached_property_until_mesh_topology_changes
    def nodal_axis_constraints(self) -> tuple[AxisConstraint, ...]:
        return merge_axis_constraints(
            self.field_axis,
            [space.nodal_axis_constraints for space in self._orig_spaces],
        )

    @cached_property
    def field_axis(self) -> op3.Axis:
        return op3.Axis(
            [op3.AxisComponent(1, label) for label in self._labels],
            "field",
        )

    @cached_property
    def section(self):
        raise NotImplementedError("Default data layout of mixed (fields outermost) "
                                  "prohibits making a section")

    def mesh(self):
        return self._mesh

    def _with_mesh(self, mesh):
        spaces = []
        for m, s in zip(mesh, self._orig_spaces, strict=True):
            spaces.append(s._with_mesh(m))
        return type(self)(spaces, mesh, name=self.name, layout=self._layout, _labels=self._labels)

    @property
    def topological(self):
        r"""Return the function space on a mesh topology."""
        return self

    def ufl_element(self):
        r"""Return the :class:`finat.ufl.mixedelement.MixedElement` associated with this space."""
        return self.ufl_function_space().ufl_element()

    def ufl_function_space(self):
        r"""Return the :class:`~ufl.classes.FunctionSpace` associated with this space."""
        return self._ufl_function_space

    def __eq__(self, other):
        if not isinstance(other, MixedFunctionSpace) or len(other) != len(self):
            return False
        return self._labels == other._labels and all(s == o for s, o in zip(self, other))

    def __ne__(self, other):
        return not self.__eq__(other)

    def __hash__(self):
        return hash((tuple(self), self._labels))

    @cached_property
    def subspaces(self):
        r"""Return the list of :class:`FunctionSpace`\s of which this
        :class:`MixedFunctionSpace` is composed.
        """
        return self._spaces

    def sub(self, i):
        r"""Return the `i`th :class:`FunctionSpace` in this
        :class:`MixedFunctionSpace`."""
        return self._spaces[i]

    def num_sub_spaces(self):
        r"""Return the number of :class:`FunctionSpace`\s of which this
        :class:`MixedFunctionSpace` is composed."""
        return len(self)

    def __len__(self):
        r"""Return the number of :class:`FunctionSpace`\s of which this
        :class:`MixedFunctionSpace` is composed."""
        return len(self._spaces)

    def __getitem__(self, i):
        r"""Return the `i`th :class:`FunctionSpace` in this
        :class:`MixedFunctionSpace`."""
        return self._spaces[i]

    def __iter__(self):
        return iter(self._spaces)

    def __repr__(self):
        return f"MixedFunctionSpace({', '.join(repr(s) for s in self)}, name={self.name!r})"

    def __str__(self):
        return f"MixedFunctionSpace({', '.join(str(s) for s in self)})"

    @cached_property
    def value_size(self):
        r"""Return the sum of the :attr:`FunctionSpace.value_size`\s of the
        :class:`FunctionSpace`\s this :class:`MixedFunctionSpace` is
        composed of."""
        return sum(fs.value_size for fs in self._spaces)

    @property
    def block_shape(self) -> tuple:
        return ()

    @property
    def block_size(self):
        return IntType.type(1)

    @cached_property
    def node_count(self):
        r"""Return a tuple of :attr:`FunctionSpace.node_count`\s of the
        :class:`FunctionSpace`\s of which this :class:`MixedFunctionSpace` is
        composed."""
        return tuple(fs.node_count for fs in self._spaces)

    @cached_property
    def dof_count(self):
        r"""Return a tuple of :attr:`FunctionSpace.dof_count`\s of the
        :class:`FunctionSpace`\s of which this :class:`MixedFunctionSpace` is
        composed."""
        return tuple(fs.dof_count for fs in self._spaces)

    def dim(self):
        r"""Return the global number of degrees of freedom for this function space.

        See also :attr:`FunctionSpace.dof_count` and :attr:`FunctionSpace.node_count`.
        """
        return self.template_vec.getSize()

    @cached_property_until_mesh_topology_changes
    @_dof_dset_cached
    def field_ises(self) -> tuple[PETSc.IS, ...]:
        """Return a tuple of PETSc ISes defining the global indices for each set in
        the DataSet.

        Used when extracting blocks from matrices for solvers.
        """
        with mpi.temp_internal_comm(self.comm) as icomm:
            start = icomm.exscan(self.axes.free.buffer_size(include_ghosts=False)) or 0

        ises = []
        for local_is, subspace in zip(self.local_ises, self):
            size = subspace.axes.free.buffer_size(include_ghosts=False)
            is_ = PETSc.IS().createGeneral(
                local_is.indices[:size]+start, comm=self.comm
            )
            ises.append(is_)
        return tuple(ises)

    @property
    @utils.deprecated_rename("field_ises")
    def _ises(self):
        """Return a tuple of PETSc ISes defining the global indices for each set in
        the DataSet.

        Used when extracting blocks from matrices for solvers.
        """
        return self.field_ises

    @cached_property_until_mesh_topology_changes
    @_dof_dset_cached
    def local_ises(self) -> tuple[PETSc.IS, ...]:
        """Return a tuple of PETSc ISes defining the local indices for each set in
        the DataSet.

        Used when extracting blocks from matrices for solvers.
        """
        ises = []
        for label in self._labels:
            idxs = self.axes[label]._buffer_indices(include_ghosts=True)
            is_ = PETSc.IS().createGeneral(idxs, comm=MPI.COMM_SELF)
            ises.append(is_)
        return tuple(ises)

    # NOTE: This function is exactly the same as make_dat for a non-mixed space
    @_with_mesh_heavy_cache
    def make_dat(self, val=None, valuetype=None, name=None):
        """Return a newly allocated :class:`pyop3.expr.tensor.dat.Dat` for this space."""
        if val is not None and val.size != self.axes.local_size:
            raise ValueError("Provided array has the wrong number of entries")

        if val is not None:
            if valuetype is not None:
                val = val.astype(valuetype, copy=False, casting="unsafe")
            return op3.Dat(self.axes, data=val.ravel(), name=name)
        else:
            return op3.Dat.zeros(self.axes, dtype=valuetype, name=name)

    def collapse(self):
        return type(self)([V_ for V_ in self], self.mesh(), _labels=self._labels)


class ProxyFunctionSpace(FunctionSpace):
    r"""A :class:`FunctionSpace` that one can attach extra properties to.

    Parameters
    ----------
    mesh : firedrake.mesh.geometry.MeshGeometry | firedrake.mesh.topology.AbstractMeshTopology
        The mesh to use.
    element : finat.ufl.finiteelementbase.FiniteElementBase
        The UFL element.
    name : str | None
        The name of the function space.

    Notes
    -----
    .. warning::

       Users should not build a :class:`ProxyFunctionSpace` directly,
       it is mostly used as an internal implementation detail.
    """
    def __new__(cls, mesh, element, name=None, **kwargs):
        topology = mesh.topology
        self = super(ProxyFunctionSpace, cls).__new__(cls)
        if mesh is not topology:
            return WithGeometry(self, mesh)
        else:
            return self

    def __repr__(self):
        return FunctionSpace.__repr__(self)

    def __str__(self):
        return f"{str(self.identifier).capitalize()}ProxyFunctionSpace({self.mesh()}, {self.ufl_element()}, name={self.name}, index={self.index}, component={self.component})"

    identifier = None
    r"""An optional identifier, for debugging purposes."""

    no_dats = False
    r"""Can this proxy make :class:`pyop3.expr.tensor.dat.Dat` objects"""

    def collapse(self) -> "FunctionSpace":
        """Drop the proxy metadata, returning a plain function space.

        Returns
        -------
        FunctionSpace
            An unindexed space equal to this one.
        """
        return FunctionSpace(self.mesh(), self.ufl_element(), name=self.name)

    @_with_mesh_heavy_cache
    def make_dat(self, *args, **kwargs):
        r"""Create a :class:`pyop3.expr.tensor.dat.Dat`.

        Raises
        ------
        ValueError
            If :attr:`no_dats` is ``True``.
        """
        if self.no_dats:
            raise ValueError(f"Can't build Function on {self.identifier} function space")
        return super(ProxyFunctionSpace, self).make_dat(*args, **kwargs)


class ProxyRestrictedFunctionSpace(RestrictedFunctionSpace):
    r"""A :class:`RestrictedFunctionSpace` that one can attach extra properties to.

    Parameters
    ----------
    function_space : firedrake.functionspaceimpl.FunctionSpace
        The function space to be restricted.
    boundary_set : collections.abc.Iterable[int | str]
        The boundary domains on which boundary conditions will
        be specified.
    name : str | None
        The name of the restricted function space.

    Notes
    -----
    .. warning::

       Users should not build a :class:`ProxyRestrictedFunctionSpace` directly,
       it is mostly used as an internal implementation detail.
    """
    def __new__(cls, function_space, boundary_set=frozenset(), name=None):
        topology = function_space._mesh.topology
        self = super(ProxyRestrictedFunctionSpace, cls).__new__(cls)
        if function_space._mesh is not topology:
            return WithGeometry(self, function_space._mesh)
        else:
            return self

    def __repr__(self):
        return RestrictedFunctionSpace.__repr__(self)

    def __str__(self):
        return self.__repr__()

    identifier = None
    r"""An optional identifier, for debugging purposes."""

    no_dats = False
    r"""Can this proxy make :class:`pyop3.expr.tensor.dat.Dat` objects"""

    def collapse(self) -> "RestrictedFunctionSpace":
        """Drop the proxy metadata, returning a plain restricted space.

        Returns
        -------
        RestrictedFunctionSpace
            An unindexed space equal to this one.

        See Also
        --------
        ProxyFunctionSpace.collapse
        """
        return RestrictedFunctionSpace(self.function_space.collapse(),
                                       boundary_set=self.boundary_set)

    @_with_mesh_heavy_cache
    def make_dat(self, *args, **kwargs):
        r"""Create a :class:`pyop3.expr.tensor.dat.Dat`.

        Raises
        ------
        ValueError
            If :attr:`no_dats` is ``True``.
        """
        if self.no_dats:
            raise ValueError(f"Can't build Function on {self.identifier} function space")
        return super(ProxyRestrictedFunctionSpace, self).make_dat(*args, **kwargs)


def IndexedFunctionSpace(index, space, parent):
    r"""Build a new FunctionSpace that remembers it is a particular
    subspace of a :class:`MixedFunctionSpace`.

    Parameters
    ----------
    index : int
        The index into the parent space.
    space : firedrake.functionspaceimpl.FunctionSpace
        The subspace to represent.
    parent : firedrake.functionspaceimpl.MixedFunctionSpace
        The parent mixed space.

    Returns
    -------
    firedrake.functionspaceimpl.ProxyFunctionSpace | firedrake.functionspaceimpl.ProxyRestrictedFunctionSpace | firedrake.functionspaceimpl.RealFunctionSpace
        A new :class:`ProxyFunctionSpace` with index and parent
        set.
    """
    if space.ufl_element().family() == "Real":
        new = RealFunctionSpace(space.mesh(), space.ufl_element(), name=space.name)
    elif len(space.boundary_set) > 0:
        new = ProxyRestrictedFunctionSpace(space.function_space, name=space.name, boundary_set=space.boundary_set)
    else:
        new = ProxyFunctionSpace(space.mesh(), space.ufl_element(), name=space.name)
    new.index = index
    new.parent = parent
    new.identifier = "indexed"

    return new


def ComponentFunctionSpace(parent, component):
    r"""Build a new FunctionSpace that remembers it represents a
    particular component.  Used for applying boundary conditions to
    components of a :func:`.VectorFunctionSpace` or :func:`.TensorFunctionSpace`.

    Parameters
    ----------
    parent : firedrake.functionspaceimpl.FunctionSpace
        The parent space (a FunctionSpace with a
        VectorElement or TensorElement).
    component : tuple[int, ...]
        The component to represent.

    Returns
    -------
    firedrake.functionspaceimpl.ProxyFunctionSpace
        A new :class:`ProxyFunctionSpace` with the component set.
    """
    element = parent.ufl_element()
    assert type(element) in frozenset([finat.ufl.VectorElement, finat.ufl.TensorElement])
    if component not in numpy.ndindex(parent.shape):
        raise IndexError(f"Invalid component 'component' not in '{parent.shape}'")
    new = ProxyFunctionSpace(parent.mesh(), element.sub_elements[0], name=parent.name)
    new.identifier = "component"
    new.component = component
    new.parent = parent
    return new


# TODO: inherit from AbstractFunctionSpace
class RealFunctionSpace(FunctionSpace):
    r""":class:`FunctionSpace` based on elements of family "Real". A
    :class:`RealFunctionSpace` only has a single global value for the
    whole mesh.

    This class should not be directly instantiated by users. Instead,
    FunctionSpace objects will transform themselves into
    :class:`RealFunctionSpace` objects as appropriate.
    """

    @cached_property_until_mesh_topology_changes
    def dm_axis_constraints(self) -> tuple[AxisConstraint]:
        # Get the number of DoFs per cell, it is illegal to have DoFs on
        # other entities.
        ndofs = None
        for dim, dim_ndofs in _num_entity_dofs(self.finat_element).items():
            if dim == self.mesh().cell_label:
                ndofs = dim_ndofs
            else:
                assert dim_ndofs == 0
        assert ndofs is not None

        # A nasty footgun for the Real space occurs if we try to create it
        # storing the global value on a rank where the mesh is actually empty
        # (this can happen for sparse vertex-only meshes). If this happens
        # then parloops will never visit the value on the rank where the data
        # resides, and will only modify the value where the data is ghost.
        # Depending on the access descriptor (esp. WRITE) this can mean that
        # the data is never actually modified.
        # To get us out of this hole we designate the rank owning the data as
        # the one with the greatest number of cells. If the mesh is globally
        # empty then we do allow the data to live on an empty rank because
        # the data should not ever be reachable.
        with op3.mpi.temp_internal_comm(self.comm) as icomm:
            ncells = self.mesh().cells.owned.local_size
            # FIXME: For DensePythonMatContext we assume that data lives on
            # rank 0, and therefore things break if we designate another rank
            # as the owner. To minimise the occurences of this we always prefer
            # rank 0 if it has any cells at all.
            if icomm.rank == 0 and ncells > 0:
                ncells = op3.dtypes.dtype_limits(IntType).max
            max_ncells, root = icomm.allreduce((ncells, icomm.rank), MPI.MAXLOC)

        dof_axis = op3.Axis(
            op3.AxisComponent(ndofs, None, sf=op3.single_star_sf(self.comm, ndofs, root=root)),
            "dof"
        )
        constraints = [AxisConstraint(dof_axis)]
        for i, dim in enumerate(self.shape):
            shape_axis = op3.Axis([op3.AxisComponent(dim)], f"dim{i}")
            constraint = AxisConstraint(shape_axis)
            constraints.append(constraint)
        return tuple(constraints)

    @cached_property_until_mesh_topology_changes
    def nodal_axis_constraints(self) -> tuple[AxisConstraint]:
        return self.dm_axis_constraints

    @cached_property_until_mesh_topology_changes
    def plex_axes(self) -> op3.IndexedAxisTree:
        return self._make_axes("plex")

    @cached_property_until_mesh_topology_changes
    def nodal_axes(self) -> op3.IndexedAxisTree:
        return self._make_axes("nodal")

    def _make_axes(self, mode: Literal["plex", "nodal"]) -> op3.IndexedAxisTree:
        # For real function spaces the mesh is conceptually non-existent as all
        # cells map to the same globally-defined DoFs. We can trick pyop3 into
        # pretending that a mesh axis exists though by careful construction of
        # an indexed axis tree. With this trick no special-casing of real spaces
        # should be necessary anywhere else.

        # Create the pretend axis tree that includes the mesh axis. This is
        # just a DG0 function.
        dg_space = FunctionSpace(self._mesh, self.element.reconstruct(family="DG"))
        if mode == "plex":
            fake_axes = dg_space.plex_axes.materialize()
        else:
            assert mode == "nodal"
            fake_axes = dg_space.nodal_axes.materialize()

        # Now map the mesh-aware axis tree back to the actual one. For the 'plex'
        # case this means mapping all of the mesh points to nothing, and the
        # (single) cell DoF to 0. For the 'nodal' case we have to map all the node
        # points to 0.
        #
        # Other elements of the tree (i.e. tensor shape) are the same and
        # can be left unchanged.
        targets = utils.StrictlyUniqueDefaultDict(list)
        for path, axis_targetss in fake_axes.targets.items():
            new_axis_targets = []
            axis_targets = utils.just_one(axis_targetss)
            if mode == "plex":
                if path.keys() == {self._mesh._uid}:
                    new_axis_targets = []
                else:
                    for axis_target in axis_targets:
                        if axis_target.axis.startswith("dof"):
                            axis_target = op3.AxisTarget("dof", None, 0)
                        new_axis_targets.append(axis_target)
            else:
                assert mode == "nodal"
                for axis_target in axis_targets:
                    if axis_target.axis == "nodes":
                        axis_target = op3.AxisTarget("dof", None, 0)
                    new_axis_targets.append(axis_target)
            targets[path] = [new_axis_targets]
        targets = utils.freeze(targets)

        unindexed = self.dm_axes if mode == "plex" else self.nodal_layout_axes

        return op3.IndexedAxisTree(
            fake_axes, unindexed=unindexed, targets=targets,
        )

    # used?
    global_numbering = None

    def __eq__(self, other):
        if not isinstance(other, RealFunctionSpace):
            return False
        # FIXME: Think harder about equality, for instance do we want a subspace
        # of a mixed space to compare equal to a space that doesn't originally come
        # from something mixed?
        return self.mesh() == other.mesh() and \
            self.ufl_element() == other.ufl_element()

    def __ne__(self, other):
        return not self.__eq__(other)

    def __hash__(self):
        return hash((self.mesh(), self.ufl_element()))


class InvalidFunctionSpaceLayoutException(Exception):
    pass


@functools.singledispatch
def layout_from_spec(layout_spec: Any, axis_constraints: Sequence, comm: MPI.Comm) -> op3.AxisTree:
    visited_axes = frozenset()
    axis_nest = _parse_layout_spec(layout_spec, axis_constraints, visited_axes)
    return op3.AxisTree.from_nest(axis_nest, comm=comm)


def _parse_layout_spec(layout_spec: Sequence[str], axis_specs: Sequence, visited_axes) -> idict:
    if len(layout_spec) == 0:
        return _axis_nest_from_constraints(axis_specs, visited_axes)

    axis_label = layout_spec[0]

    candidate_axis_specs = frozenset(
        axis_spec
        for axis_spec in axis_specs
        if axis_spec.axis.label == axis_label
    )
    try:
        selected_axis_spec = utils.just_one(
            axis_spec
            for axis_spec in candidate_axis_specs
            if axis_spec.within_axes.items() <= visited_axes
        )
    except ValueError:
        raise InvalidFunctionSpaceLayoutException(
            "Cannot construct a valid function space layout from the provided spec"
        )
    selected_axis = selected_axis_spec.axis

    # filter out axis specs that match the current axis so they can't get
    # reused further down
    axis_specs = tuple(
        axis_spec
        for axis_spec in axis_specs
        if axis_spec not in candidate_axis_specs
    )

    if axis_specs:  # are there any remaining axes to attach?
        axis_nest = {selected_axis: []}
        if len(layout_spec) > 1:
            # 'sub_layout_specs' can either be flat (e.g. '["axis1", "axis2"]')
            # or nested (e.g. '[["axis1", ["axis2"]], ["axis3"]]'). If the former
            # then the spec is broadcasted to all components. Otherwise we assume
            # that the spec is per-component.
            # Using the example from above, '["axis1", "axis2"]' gets exploded to
            # [["axis1", "axis2"], ["axis1", "axis2"]] (assuming there are two
            # components for the current axis).
            if isinstance(layout_spec[1], str):  # flat case
                sub_layout_specs = [layout_spec[1:]] * len(selected_axis.components)
            else:  # nested
                assert len(layout_spec) == 2
                sub_layout_specs = layout_spec[1]

            # NOTE: This is exactly the same as the nested case except for broadcasting
            for component, sub_layout_spec in zip(
                selected_axis.components, sub_layout_specs, strict=True
            ):
                # prune axis specs that go down different branches
                axis_specs_ = tuple(
                    axis_spec
                    for axis_spec in axis_specs
                    if selected_axis.label not in axis_spec.within_axes
                    or (selected_axis.label, component.label) in axis_spec.within_axes.items()
                )

                # FIXME: Not doing anything with visited_axes
                visited_axes_ = visited_axes | {(selected_axis.label, component.label)}

                sub_axis_nest = _parse_layout_spec(sub_layout_spec, axis_specs_, visited_axes_)
                axis_nest[selected_axis].append(sub_axis_nest)
        else:
            # at the bottom of the provided layout spec, populate the axis tree
            # with the remaining axes
            for component in selected_axis.components:
                axis_specs_ = tuple(
                    axis_spec
                    for axis_spec in axis_specs
                    if selected_axis.label not in axis_spec.within_axes
                    or (selected_axis.label, component.label) in axis_spec.within_axes.items()
                )

                # FIXME: Not doing anything with visited_axes
                visited_axes_ = visited_axes | {(selected_axis.label, component.label)}
                sub_axis_nest = _axis_nest_from_constraints(axis_specs_, visited_axes_)
                axis_nest[selected_axis].append(sub_axis_nest)

        return idict(axis_nest)
    else:
        assert not layout_spec[1:], "More layout information provided than available axes"
        return selected_axis


def _axis_nest_from_constraints(axis_constraints: Sequence[AxisConstraint], visited_axes: Set[tuple[str, str]]) -> idict | op3.Axis:
    constraint, *subconstraints = axis_constraints
    axis = constraint.axis

    # filter out axis specs that match the current axis so they can't get reused further down
    axis_constraints = tuple(axis_spec for axis_spec in axis_constraints if axis_spec.axis != axis)

    axis_nest = collections.defaultdict(list)

    for component in axis.components:
        subconstraints_ = tuple(
            subconstraint
            for subconstraint in subconstraints
            if axis.label not in subconstraint.within_axes
            or (axis.label, component.label) in subconstraint.within_axes.items()
        )
        if subconstraints_:
            # FIXME: Not doing anything with visited_axes
            subnest = _axis_nest_from_constraints(subconstraints_, visited_axes)
            axis_nest[axis].append(subnest)

    return idict(axis_nest) if axis_nest else axis


def merge_axis_constraints(root_axis: op3.Axis, axis_constraintss: Sequence[Sequence[AxisConstraint]]) -> tuple[AxisConstraint]:
    # start by collecting like axes
    axis_info: defaultdict[op3.Axis, dict[op3.types.AxisComponentLabelT, idict]] = \
        defaultdict(dict)
    for root_component, constraints in zip(root_axis.components, axis_constraintss, strict=True):
        for constraint in constraints:
            axis_info[constraint.axis][root_component.label] = constraint.within_axes

    # Now build the new set of constraints. To do this we inspect the
    # per-component constraints for each axis: if the constraints are all the
    # same then it is not necessary to specialise by component, otherwise an
    # extra constraint is needed. For example:
    #
    # * Consider the "dof" axis for a mixed space with identical subspaces:
    #
    #     {dof_axis: {0: {"mesh": None}, 1: {"mesh": None}}}
    #
    #   Here this is saying that 'dof_axis' exists under root components 0 and 1
    #   and each time must satisfy the constraint of having '{"mesh": None}'
    #   above them.
    #
    #   Since the constraints are identical for all components they do not need
    #   to be specialised. The final constraint is thus:
    #
    #     AxisConstraint(dof_axis, {"mesh": None})
    #
    # * Alternatively consider a mixed space of CG1 x Real:
    #
    #     {mesh_axis: {0: {}}}
    #
    #   The "mesh" axis only exists for the CG1 subspace and so a new constraint
    #   is needed:
    #
    #     AxisConstraint(mesh_axis, {"field": 0})
    constraints = [AxisConstraint(root_axis)]
    for axis, per_component_info in axis_info.items():
        if (
            per_component_info.keys() == set(root_axis.component_labels)
            and utils.is_single_valued(per_component_info.values())
        ):
            # Axis present for all components and constraints match: use as is
            within_axes = utils.single_valued(per_component_info.values())
            constraints.append(AxisConstraint(axis, within_axes))
        else:
            # Constraint mismatch: need to specialise by component
            for component_label, orig_within_axes in per_component_info.items():
                within_axes = orig_within_axes | {root_axis.label: component_label}
                constraints.append(AxisConstraint(axis, within_axes))
    return tuple(constraints)


@functools.singledispatch
def parse_component_indices(indices: Any, shape: tuple[int, ...]) -> tuple[int, ...]:
    raise TypeError


@parse_component_indices.register(tuple)
def _(indices: tuple[int, ...], shape: tuple[int, ...]) -> tuple[int, ...]:
    return indices


@parse_component_indices.register(int)
def _(index: int, shape: tuple[int, ...]) -> tuple[int, ...]:
    # Historically tensor-valued spaces would be addressed using a flat index
    # instead of a tuple. Here we convert the old-style flat index to a
    # nested one. Eventually we should be able to remove this and simply cast
    # an integer index to a tuple (e.g. '3' to '(3,)').
    if len(shape) > 1:
        warnings.warn(
            "Scalar indexing of a tensor-valued space is no longer recommended "
            "practice, please pass a tuple instead",
            FutureWarning,
        )
    return list(numpy.ndindex(shape))[index]


@functools.singledispatch
def is_mixed(obj) -> bool:
    raise TypeError


@is_mixed.register
def _(elem: finat.ufl.FiniteElementBase) -> bool:
    return type(elem) is finat.ufl.MixedElement


@is_mixed.register
def _(V: WithGeometryBase | AbstractFunctionSpace) -> bool:
    return is_mixed(V.ufl_element())


@is_mixed.register
def _(arg: ufl.argument.BaseArgument, /) -> bool:
    return is_mixed(arg.ufl_function_space())
