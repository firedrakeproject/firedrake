"""Functions to translate UFL finite element objects and reference
geometric quantities into GEM expressions."""

import collections
import itertools
from itertools import chain
from functools import cached_property, singledispatch, singledispatchmethod, partial

import finat
import gem
import numpy
import ufl
from FIAT.orientation_utils import Orientation as FIATOrientation
from FIAT.reference_element import UFCHexahedron, UFCQuadrilateral, UFCSimplex, make_affine_mapping
from FIAT.reference_element import TensorProductCell
from finat.physically_mapped import PhysicalGeometry
from finat.finiteelementbase import FiniteElementBase
from finat.point_set import PointSet, PointSingleton
from finat.point_set import AbstractPointSet, UnknownPointSet
from finat.quadrature import make_quadrature
from finat.element_factory import as_fiat_cell, create_element
from gem.node import traversal
from gem.optimise import constant_fold_zero, factorise_list_tensors, ffc_rounding
from gem.unconcatenate import split_contraction
from ufl.classes import (Argument, CellCoordinate, CellEdgeVectors,
                         CellFacetJacobian, CellOrientation, CellOrigin,
                         CellVertices, CellVolume, Coefficient, FacetArea,
                         FacetCoordinate, GeometricQuantity, Jacobian,
                         JacobianDeterminant, NegativeRestricted,
                         PositiveRestricted, QuadratureWeight,
                         ReferenceCellEdgeVectors, ReferenceCellVolume,
                         ReferenceFacetVolume, ReferenceNormal,
                         SpatialCoordinate)
from ufl.corealg.dag_traverser import DAGTraverser
from ufl.domain import extract_unique_domain, join_domains
from ufl.functionspace import AbstractFunctionSpace
from ufl.algorithms import extract_arguments

from tsfc.kernel_interface import ProxyKernelInterface
from tsfc.kernel_interface import common
from tsfc.modified_terminals import (analyse_modified_terminal,
                                     ModifiedTerminal,
                                     construct_modified_terminal,
                                     is_modified_terminal)
from tsfc.parameters import is_complex
from tsfc.ufl_utils import (PickRestriction,
                            TSFCConstantMixin, entity_avg, one_times,
                            preprocess_expression, simplify_abs)

from pyop3.cache import serial_cache


class ContextBase(ProxyKernelInterface):
    """Common UFL -> GEM translation context."""

    keywords: tuple[str, ...] = (
        'ufl_cell',
        'fiat_cell',
        'integration_dim',
        'argument_multiindices',
        'facetarea',
        'index_cache',
        'scalar_type',
        'use_canonical_quadrature_point_ordering',
    )

    def __init__(self, interface, **kwargs):
        ProxyKernelInterface.__init__(self, interface)

        invalid_keywords = set(kwargs.keys()) - set(self.keywords)
        if invalid_keywords:
            raise ValueError(f"unexpected keyword argument '{invalid_keywords.pop()}'")
        self.__dict__.update(kwargs)

    @cached_property
    def fiat_cell(self):
        return as_fiat_cell(self.ufl_cell)

    @cached_property
    def integration_dim(self):
        integration_dims = set()
        for domain, integral_type in self.domain_integral_type_map.items():
            cell = domain.ufl_cell()
            fiat_cell = as_fiat_cell(cell)
            integration_dim, _ = common.lower_integral_type(fiat_cell, integral_type)
            integration_dims.add(integration_dim)
        integration_dim, = integration_dims
        return integration_dim

    @cached_property
    def epsilon(self):
        return numpy.finfo(self.scalar_type).resolution

    @cached_property
    def complex_mode(self):
        return is_complex(self.scalar_type)

    def entity_selector(self, callback, domain, restriction):
        r"""
        Select code for the correct entity at run-time.  Callback
        generates code for a specified entity.

        This function passes ``callback`` the entity number.

        Parameters
        ----------
        callback : collections.abc.Callable
            A function to be called with an entity number that generates code for that entity.
        restriction : str | None
            Restriction of the modified terminal, used for entity selection.
        """
        if len(self.entity_ids(domain)) == 1:
            return callback(self.entity_ids(domain)[0])
        else:
            f = self.entity_number(domain, restriction)
            return gem.select_expression(list(map(callback, self.entity_ids(domain))), f)

    argument_multiindices = ()

    @cached_property
    def index_cache(self):
        return {}

    def dual_evaluation_config(self, domain, restriction):
        r"""
        Configure the kernel for dual-evaluating a nested Interpolate at ``domain``.

        Parameters
        ----------
        domain : ufl.domain.Mesh | None
            The domain the nested Interpolate is evaluated on.
        restriction : str | None
            Restriction of the modified terminal wrapping it.
        """
        return dict(
            interface=CellVolumeKernelInterface(self, domain, restriction),
            ufl_cell=domain.ufl_cell(),
            integration_dim=as_fiat_cell(domain.ufl_cell()).get_dimension(),
            argument_multiindices=self.argument_multiindices,
            index_cache=self.index_cache,
            scalar_type=self.scalar_type,
        )

    @cached_property
    def translator(self):
        # NOTE: reference cycle!
        return Translator(self)

    @cached_property
    def use_canonical_quadrature_point_ordering(self):
        # Directly set use_canonical_quadrature_point_ordering = False in context
        # for translation of special nodes, e.g., CellVolume, FacetArea, CellOrigin, and CellVertices,
        # as quadrature point ordering is not relevant for those node types.
        def _any(cell_type, integral_types):
            for d, it in self.domain_integral_type_map.items():
                if it is None:
                    continue
                c = as_fiat_cell(d.ufl_cell())
                if isinstance(c, cell_type) and it in integral_types:
                    return True
            return False
        if _any(UFCHexahedron, ['exterior_facet', 'interior_facet']):
            return True
        elif _any(UFCQuadrilateral, ['exterior_facet', 'interior_facet']) and _any(UFCSimplex, ['cell', 'exterior_facet', 'interior_facet']):
            return True
        else:
            return False


class CellKernelInterface(ProxyKernelInterface):
    # For a single-domain cell integration kernel.

    def __init__(self, wrapee, domain):
        super().__init__(wrapee)
        self._domain = domain

    def entity_ids(self, domain):
        if domain is not self._domain:
            raise ValueError(f"{domain} != {self._domain}")
        return (0,)

    @cached_property
    def domain_integral_type_map(self):
        return {self._domain: "cell"}


class CellVolumeKernelInterface(CellKernelInterface):
    # Since CellVolume is evaluated as a cell integral, we must ensure
    # that the right restriction is applied when it is used in an
    # interior facet integral.  This proxy diverts coefficient
    # translation to use a specified restriction.

    def __init__(self, wrapee, domain, restriction):
        super().__init__(wrapee, domain)
        self.restriction = restriction

    def coefficient(self, ufl_coefficient, r):
        assert r is None
        return self._wrapee.coefficient(ufl_coefficient, self.restriction)

    def coefficient_components(self, ufl_coefficient, r):
        assert r is None
        return self._wrapee.coefficient_components(ufl_coefficient, self.restriction)


class CoordinateMapping(PhysicalGeometry):
    r"""
    Callback class that provides physical geometry to FInAT elements.

    Required for elements whose basis transformation requires physical
    geometry such as Argyris and Hermite.

    Parameters
    ----------
    mt : tsfc.modified_terminals.ModifiedTerminal
        The modified terminal whose element will be tabulated.
    interface : tsfc.fem.PointSetContext
        The interface carrying information (generally a :class:`PointSetContext`).
    """
    def __init__(self, mt, interface):
        super().__init__()
        self.mt = mt
        self.interface = interface

    def preprocess(self, expr, context):
        r"""
        Preprocess a UFL expression for translation.

        Parameters
        ----------
        expr : ufl.core.expr.Expr
            A UFL expression.
        context : tsfc.fem.ContextBase
            The translation context.

        Returns
        -------
        ufl.core.expr.Expr
            A new UFL expression.
        """
        domain = extract_unique_domain(self.mt.terminal)
        ifacet = self.interface.domain_integral_type_map[domain].startswith("interior_facet")
        return preprocess_expression(expr, complex_mode=context.complex_mode,
                                     do_apply_restrictions=ifacet)

    @property
    def config(self):
        config = {name: getattr(self.interface, name)
                  for name in ["ufl_cell", "index_cache", "scalar_type"]}
        config["interface"] = self.interface
        return config

    def translate_point_expression(self, expr, point=None, interface=None):
        if self.mt.restriction == '+':
            expr = PositiveRestricted(expr)
        elif self.mt.restriction == '-':
            expr = NegativeRestricted(expr)

        cell = self.interface.fiat_cell
        sd = cell.get_spatial_dimension()
        if point is None:
            point, = cell.make_points(sd, 0, sd+1)
        config = {"point_set": PointSingleton(point)}
        config.update(self.config)
        config.update(use_canonical_quadrature_point_ordering=False)  # quad point ordering not relevant.
        if interface:
            config.update(interface=interface)
        context = PointSetContext(**config)
        expr = self.preprocess(expr, context)
        return context.translator(expr)

    def cell_size(self):
        return self.interface.cell_size(extract_unique_domain(self.mt.terminal), self.mt.restriction)

    def jacobian_at(self, point):
        domain = extract_unique_domain(self.mt.terminal)
        expr = Jacobian(domain)
        interface = CellKernelInterface(self.interface, domain)
        return self.translate_point_expression(expr, point=point, interface=interface)

    def detJ_at(self, point):
        domain = extract_unique_domain(self.mt.terminal)
        expr = JacobianDeterminant(domain)
        interface = CellKernelInterface(self.interface, domain)
        return self.translate_point_expression(expr, point=point, interface=interface)

    def reference_normals(self):
        cell = self.interface.fiat_cell
        sd = cell.get_spatial_dimension()
        num_faces = len(cell.get_topology()[sd-1])

        return gem.Literal(numpy.asarray([cell.compute_normal(i) for i in range(num_faces)]))

    def reference_edge_tangents(self):
        cell = self.interface.fiat_cell
        num_edges = len(cell.get_topology()[1])
        return gem.Literal(numpy.asarray([cell.compute_edge_tangent(i) for i in range(num_edges)]))

    def normalized_reference_edge_tangents(self):
        cell = self.interface.fiat_cell
        num_edges = len(cell.get_topology()[1])
        return gem.Literal(numpy.asarray([cell.compute_normalized_edge_tangent(i) for i in range(num_edges)]))

    def physical_tangents(self):
        cell = self.interface.fiat_cell
        sd = cell.get_spatial_dimension()
        num_edges = len(cell.get_topology()[1])
        els = self.physical_edge_lengths()
        rts = gem.ListTensor([cell.compute_tangents(1, i)[0] / els[i] for i in range(num_edges)])
        jac = self.jacobian_at(cell.make_points(sd, 0, sd+1)[0])

        return rts @ jac.T

    def physical_normals(self):
        domain = extract_unique_domain(self.mt.terminal)
        gdim = domain.geometric_dimension
        tdim = domain.topological_dimension
        cell = self.interface.fiat_cell
        num_faces = len(cell.get_topology()[tdim-1])
        if isinstance(cell, UFCSimplex) and tdim == 1:
            pts = self.physical_tangents()
            return gem.ListTensor([[pts[0, j] for j in range(gdim)] for i in range(num_faces)])
        elif isinstance(cell, UFCSimplex) and tdim == 2 and gdim == 2:
            pts = self.physical_tangents()
            return gem.ListTensor([[pts[i, 1], -pts[i, 0]] for i in range(num_faces)])
        elif isinstance(cell, UFCSimplex) and gdim == 3:
            t = ufl.classes.CellEdgeVectors(domain)
            normalize = lambda x: x / ufl.sqrt(ufl.dot(x, x))
            if tdim == 2:
                R = ufl.cross(t[0, :], t[1, :])
                exprs = [normalize(ufl.cross(t[i, :], R)) for i in range(num_faces)]
            else:
                edges = cell.get_connectivity()[(tdim-1, 1)]
                exprs = [-2.0*normalize(ufl.cross(t[edges[i][0], :], t[edges[i][1], :]))
                         for i in range(num_faces)]
            return self.translate_point_expression(ufl.as_tensor(exprs))
        else:
            raise NotImplementedError("Can't do physical normals on that cell yet")

    def physical_edge_lengths(self):
        expr = ufl.classes.CellEdgeVectors(extract_unique_domain(self.mt.terminal))
        expr = ufl.as_vector([ufl.sqrt(ufl.dot(expr[i, :], expr[i, :])) for i in range(expr.ufl_shape[0])])
        return self.translate_point_expression(expr)

    def physical_points(self, point_set, entity=None):
        r"""
        Converts point_set from reference to physical space.
        """
        expr = SpatialCoordinate(extract_unique_domain(self.mt.terminal))
        point_shape, = point_set.expression.shape
        if entity is not None:
            e, _ = entity
            assert point_shape == e
        else:
            assert point_shape == extract_unique_domain(expr).topological_dimension
        if self.mt.restriction == '+':
            expr = PositiveRestricted(expr)
        elif self.mt.restriction == '-':
            expr = NegativeRestricted(expr)
        config = {"point_set": point_set}
        config.update(self.config)
        if entity is not None:
            config.update({name: getattr(self.interface, name)
                           for name in ["integration_dim"]})
        config.update(use_canonical_quadrature_point_ordering=False)  # quad point ordering not relevant.
        context = PointSetContext(**config)
        expr = self.preprocess(expr, context)
        mapped = context.translator(expr)
        indices = tuple(gem.Index() for _ in mapped.shape)
        return gem.ComponentTensor(gem.Indexed(mapped, indices), point_set.indices + indices)

    def physical_vertices(self):
        vs = PointSet(self.interface.fiat_cell.vertices)
        return self.physical_points(vs)


def needs_coordinate_mapping(element):
    """Does this UFL element require a CoordinateMapping for translation?"""
    if element.family() == 'Real':
        return False
    return create_element(element).needs_coordinate_mapping


def dual_evaluate(operand: ufl.core.expr.Expr, dual_arg: ufl.Coargument | ufl.Cofunction,
                  to_element: FiniteElementBase,
                  kernel_cfg: dict) -> list[tuple[gem.Node, tuple, tuple]]:
    """Translate an interpolation operand and evaluate its target dual basis.

    Parameters
    ----------
    operand
        Expression to evaluate against the target dual basis.
    dual_arg
        Dual argument from the interpolation that owns ``operand``.
    to_element
        Target FInAT element.
    kernel_cfg
        Configuration for the point-evaluation translation context.

    Returns
    -------
    list[tuple]
        One triple for each summand of the dual basis: the GEM expression for
        the local interpolated values, the quadrature indices to sum it over,
        and the basis indices that remain uncontracted.

    """
    if isinstance(to_element, finat.QuadratureElement):
        kernel_cfg = dict(kernel_cfg, quadrature_rule=to_element._rule)

    fn = DualEvaluationCallable(operand, kernel_cfg)

    if to_element.needs_coordinate_mapping:
        ctx = PointSetContext(**kernel_cfg)
        coefficient = ufl.Coefficient(dual_arg.ufl_function_space().dual())
        coordinate_mapping = CoordinateMapping(analyse_modified_terminal(coefficient), ctx)
    else:
        coordinate_mapping = None
    if isinstance(dual_arg, ufl.Cofunction):
        gem_duals = kernel_cfg["interface"].coefficient_components(dual_arg, None)
    else:
        gem_duals = ()

    if not gem_duals:
        evaluation, quadrature_indices, basis_indices = to_element.dual_evaluation(fn, coordinate_mapping)
        return [(evaluation, tuple(quadrature_indices), basis_indices)]

    # A mixed dual argument has one component per sub-element.
    elements = to_element.elements if len(gem_duals) > 1 else (to_element,)
    evaluations = []
    for element, gem_dual in zip(elements, gem_duals, strict=True):
        evaluation, quadrature_indices, basis_indices = element.dual_evaluation(fn, coordinate_mapping)
        if is_complex(kernel_cfg["scalar_type"]):
            evaluation = gem.MathFunction("conj", evaluation)
        # The dual argument contracts over the nodes, so the basis indices
        # reduce here instead of indexing the return value.
        contraction = gem.Product(evaluation, gem_dual[basis_indices])
        for expr, indices in split_contraction(contraction, basis_indices, kernel_cfg["index_cache"]):
            evaluations.append((expr, tuple(quadrature_indices) + indices, ()))
    return evaluations


class DualEvaluationCallable:
    """Translate an expression at points requested by a FInAT dual basis."""

    def __init__(self, operand: ufl.core.expr.Expr, kernel_cfg: dict) -> None:
        self.operand = operand
        self.kernel_cfg = kernel_cfg

    def __call__(self, point_set: AbstractPointSet) -> gem.Node:
        if not isinstance(point_set, AbstractPointSet):
            raise ValueError("Callable argument not a point set!")

        kernel_cfg = self.kernel_cfg.copy()
        if isinstance(point_set, UnknownPointSet):
            kernel_cfg.update(point_indices=point_set.indices,
                              point_expr=point_set.expression)
            kernel_cfg.pop("quadrature_rule", None)
            translation_context = GemPointContext(**kernel_cfg)
        else:
            kernel_cfg.update(point_set=point_set)
            translation_context = PointSetContext(**kernel_cfg)

        gem_expr, = compile_ufl(self.operand, translation_context, point_sum=False)
        assert set(gem_expr.free_indices) <= set(chain(point_set.indices, *kernel_cfg["argument_multiindices"]))
        return gem_expr


@serial_cache(hashkey=lambda *args: args)
def get_quadrature_rule(fiat_cell, integration_dim, quadrature_degree, scheme):
    integration_cell = fiat_cell.construct_subcomplex(integration_dim)
    return make_quadrature(integration_cell, quadrature_degree, scheme=scheme)


class PointSetContext(ContextBase):
    """Context for compile-time known evaluation points."""

    keywords = ContextBase.keywords + (
        'quadrature_degree',
        'quadrature_rule',
        'point_set',
        'weight_expr',
    )

    @cached_property
    def quadrature_rule(self):
        return get_quadrature_rule(self.fiat_cell, self.integration_dim, self.quadrature_degree, "default")

    @cached_property
    def point_set(self):
        return self.quadrature_rule.point_set

    @cached_property
    def point_indices(self):
        return self.point_set.indices

    @cached_property
    def point_expr(self):
        return self.point_set.expression

    @cached_property
    def weight_expr(self):
        return self.quadrature_rule.weight_expression

    @cached_property
    def derivative_orders(self) -> dict[tuple[AbstractFunctionSpace, str | None], int]:
        r"""
        The highest derivative order requested for each space and facet restriction.
        """
        return {}

    @cached_property
    def _basis_evaluation_cache(self):
        return {}

    def basis_evaluation(self, finat_element: FiniteElementBase, mt: ModifiedTerminal,
                         entity_id: int) -> dict[tuple[int, ...], gem.Node]:
        r"""
        Tabulate the basis and its derivatives on one entity.

        Parameters
        ----------
        finat_element : finat.finiteelementbase.FiniteElementBase
            The element to tabulate.
        mt : tsfc.modified_terminals.ModifiedTerminal
            The modified terminal that specifies the derivatives and restriction.
        entity_id : int
            The local number of the entity.

        Returns
        -------
        dict[tuple[int, ...], gem.gem.Node]
            The tabulation for each derivative multi-index up to the requested order.
        """
        space = mt.terminal.ufl_function_space()
        order = max(mt.local_derivatives, self.derivative_orders.get((space, mt.restriction), 0))
        key = (space, mt.restriction, entity_id, order)
        if key not in self._basis_evaluation_cache:
            self._basis_evaluation_cache[key] = finat_element.basis_evaluation(
                order, self.point_set, (self.integration_dim, entity_id),
                coordinate_mapping=CoordinateMapping(mt, self),
            )
        return self._basis_evaluation_cache[key]


class GemPointContext(ContextBase):
    """Context for evaluation at arbitrary reference points."""

    keywords = ContextBase.keywords + (
        'point_indices',
        'point_expr',
        'weight_expr',
    )

    def basis_evaluation(self, finat_element, mt, entity_id):
        return finat_element.point_evaluation(mt.local_derivatives,
                                              self.point_expr,
                                              (self.integration_dim, entity_id),
                                              CoordinateMapping(mt, self))


def _apply_componentwise(operation, *operands):
    """Apply the scalar operation componentwise to the operands."""
    indices = gem.indices(len(operands[0].shape))
    components = (gem.Indexed(operand, indices) for operand in operands)
    return gem.ComponentTensor(operation(*components), indices)


class Translator(DAGTraverser):
    """Translate UFL expressions into GEM."""

    def __init__(self, context):
        super().__init__()
        self.context = context
        self.index_map = collections.defaultdict(gem.Index)

    @singledispatchmethod
    def process(self, o: ufl.classes.Expr):
        """Translate a UFL expression into GEM."""
        return super().process(o)

    @process.register(ufl.classes.ScalarValue)
    def _(self, o):
        return gem.Literal(o.value())

    @process.register(ufl.classes.Identity)
    def _(self, o):
        return gem.Identity(o._dim)

    @process.register(ufl.classes.Zero)
    def _(self, o):
        return gem.Zero(o.ufl_shape)

    @process.register(ufl.classes.Sum)
    @DAGTraverser.postorder
    def _(self, o, *ops):
        return _apply_componentwise(gem.Sum, *ops)

    @process.register(ufl.classes.Product)
    @DAGTraverser.postorder
    def _(self, o, *ops):
        assert o.ufl_shape == ()
        return gem.Product(*ops)

    @process.register(ufl.classes.Division)
    @DAGTraverser.postorder
    def _(self, o, numerator, denominator):
        return gem.Division(numerator, denominator)

    @process.register(ufl.classes.Real)
    @DAGTraverser.postorder
    def _(self, o, expr):
        return _apply_componentwise(partial(gem.MathFunction, "real"), expr)

    @process.register(ufl.classes.Imag)
    @DAGTraverser.postorder
    def _(self, o, expr):
        return _apply_componentwise(partial(gem.MathFunction, "imag"), expr)

    @process.register(ufl.classes.Conj)
    @DAGTraverser.postorder
    def _(self, o, expr):
        return _apply_componentwise(partial(gem.MathFunction, "conj"), expr)

    @process.register(ufl.classes.Abs)
    @DAGTraverser.postorder
    def _(self, o, expr):
        return _apply_componentwise(partial(gem.MathFunction, "abs"), expr)

    @process.register(ufl.classes.Power)
    @DAGTraverser.postorder
    def _(self, o, base, exponent):
        return gem.Power(base, exponent)

    @process.register(ufl.classes.MathFunction)
    @process.register(ufl.classes.BesselFunction)
    @DAGTraverser.postorder
    def _(self, o, *ops):
        return gem.MathFunction(o._name, *ops)

    @process.register(ufl.classes.Atan2)
    @DAGTraverser.postorder
    def _(self, o, y, x):
        return gem.MathFunction("atan2", y, x)

    @process.register(ufl.classes.MinValue)
    @DAGTraverser.postorder
    def _(self, o, *ops):
        return gem.MinValue(*ops)

    @process.register(ufl.classes.MaxValue)
    @DAGTraverser.postorder
    def _(self, o, *ops):
        return gem.MaxValue(*ops)

    @process.register(ufl.classes.BinaryCondition)
    @DAGTraverser.postorder
    def _(self, o, left, right):
        return gem.Comparison(o._name, left, right)

    @process.register(ufl.classes.NotCondition)
    @DAGTraverser.postorder
    def _(self, o, expr):
        return gem.LogicalNot(expr)

    @process.register(ufl.classes.AndCondition)
    @DAGTraverser.postorder
    def _(self, o, *ops):
        return gem.LogicalAnd(*ops)

    @process.register(ufl.classes.OrCondition)
    @DAGTraverser.postorder
    def _(self, o, *ops):
        return gem.LogicalOr(*ops)

    @process.register(ufl.classes.Conditional)
    @DAGTraverser.postorder
    def _(self, o, condition, then, else_):
        assert condition.shape == ()
        return _apply_componentwise(partial(gem.Conditional, condition), then, else_)

    @process.register(ufl.classes.MultiIndex)
    def _(self, o):
        indices = []
        for i in o:
            if isinstance(i, ufl.classes.FixedIndex):
                indices.append(int(i))
            elif isinstance(i, ufl.classes.Index):
                indices.append(self.index_map[i.count()])
        return tuple(indices)

    @process.register(ufl.classes.Indexed)
    @DAGTraverser.postorder
    def _(self, o, aggregate, index):
        return gem.Indexed(aggregate, index)

    @process.register(ufl.classes.ListTensor)
    @DAGTraverser.postorder
    def _(self, o, *ops):
        return gem.ListTensor(ops)

    @process.register(ufl.classes.ComponentTensor)
    @DAGTraverser.postorder
    def _(self, o, expression, index):
        return gem.ComponentTensor(expression, index)

    @process.register(ufl.classes.IndexSum)
    @DAGTraverser.postorder
    def _(self, o, summand, indices):
        # ufl.IndexSum technically has a MultiIndex, but it must have
        # exactly one index in it.
        index, = indices
        return _apply_componentwise(partial(gem.IndexSum, multiindex=(index,)), summand)

    @process.register(ufl.classes.Variable)
    def _(self, o):
        expression, _ = o.ufl_operands
        return self(expression)

    @process.register(ufl.classes.CellAvg)
    def _(self, o):
        domain = extract_unique_domain(o)
        integral_type = self.context.domain_integral_type_map[domain]
        if integral_type != "cell":
            # Need to create a cell-based quadrature rule and
            # translate the expression using that (c.f. CellVolume
            # below).
            raise NotImplementedError("CellAvg on non-cell integrals not yet implemented")
        integrand, = o.ufl_operands
        measure = ufl.Measure(integral_type, domain=domain)
        integrand, degree, argument_multiindices = entity_avg(integrand / CellVolume(domain), measure, self.context.argument_multiindices)

        config = {name: getattr(self.context, name)
                  for name in ["ufl_cell", "index_cache", "scalar_type"]}
        config.update(quadrature_degree=degree, interface=self.context,
                      argument_multiindices=argument_multiindices)
        expr, = compile_ufl(integrand, PointSetContext(**config), point_sum=True)
        return expr

    @process.register(ufl.classes.FacetAvg)
    def _(self, o):
        domain = extract_unique_domain(o)
        integral_type = self.context.domain_integral_type_map[domain]
        if integral_type == "cell":
            raise ValueError("Can't take FacetAvg in cell integral")
        integrand, = o.ufl_operands
        measure = ufl.Measure(integral_type, domain=domain)
        integrand, degree, argument_multiindices = entity_avg(integrand / FacetArea(domain), measure, self.context.argument_multiindices)

        config = {name: getattr(self.context, name)
                  for name in ["ufl_cell", "index_cache", "scalar_type",
                               "integration_dim"]}
        config.update(quadrature_degree=degree, interface=self.context,
                      argument_multiindices=argument_multiindices)
        expr, = compile_ufl(integrand, PointSetContext(**config), point_sum=True)
        return expr

    @process.register(ufl.classes.Terminal)
    @process.register(ufl.Interpolate)
    @process.register(ufl.classes.Restricted)
    @process.register(ufl.classes.ReferenceGrad)
    @process.register(ufl.classes.ReferenceValue)
    def _(self, o):
        assert is_modified_terminal(o)
        mt = analyse_modified_terminal(o)
        return translate(mt.terminal, mt, self.context)


@singledispatch
def translate(terminal, mt, ctx):
    r"""
    Translate modified terminals into GEM.

    Parameters
    ----------
    terminal : ufl.core.expr.Expr
        Terminal, for dispatching.
    mt : tsfc.modified_terminals.ModifiedTerminal
        Analysed modified terminal.
    ctx : object
        Translator context.

    Returns
    -------
    gem.node.Node
        GEM translation of the modified terminal.
    """
    raise AssertionError(f"Cannot handle terminal type: {type(terminal)}")


@translate.register(QuadratureWeight)
def translate_quadratureweight(terminal, mt, ctx):
    return ctx.weight_expr


@translate.register(GeometricQuantity)
def translate_geometricquantity(terminal, mt, ctx):
    raise NotImplementedError(f"Cannot handle geometric quantity type: {type(terminal)}")


@translate.register(CellOrientation)
def translate_cell_orientation(terminal, mt, ctx):
    return ctx.cell_orientation(extract_unique_domain(terminal), mt.restriction)


@translate.register(ReferenceCellVolume)
def translate_reference_cell_volume(terminal, mt, ctx):
    return gem.Literal(ctx.fiat_cell.volume())


@translate.register(ReferenceFacetVolume)
def translate_reference_facet_volume(terminal, mt, ctx):
    assert ctx.domain_integral_type_map[extract_unique_domain(terminal)] != "cell"
    # Sum of quadrature weights is entity volume
    return gem.optimise.aggressive_unroll(gem.index_sum(ctx.weight_expr,
                                                        ctx.point_indices))


@translate.register(CellFacetJacobian)
def translate_cell_facet_jacobian(terminal, mt, ctx):
    cell = ctx.fiat_cell
    facet_dim = ctx.integration_dim
    assert facet_dim != cell.get_dimension()

    def callback(entity_id):
        return gem.Literal(make_cell_facet_jacobian(cell, facet_dim, entity_id))
    return ctx.entity_selector(callback, extract_unique_domain(terminal), mt.restriction)


def make_cell_facet_jacobian(cell, facet_dim, facet_i):
    facet_cell = cell.construct_subelement(facet_dim)
    xs = facet_cell.get_vertices()
    ys = cell.get_vertices_of_subcomplex(cell.get_topology()[facet_dim][facet_i])

    # Use first 'dim' points to make an affine mapping
    dim = cell.get_spatial_dimension()
    A, b = make_affine_mapping(xs[:dim], ys[:dim])

    for x, y in zip(xs[dim:], ys[dim:]):
        # The rest of the points are checked to make sure the
        # mapping really *is* affine.
        assert numpy.allclose(y, A.dot(x) + b)

    return A


@translate.register(ReferenceNormal)
def translate_reference_normal(terminal, mt, ctx):
    domain = extract_unique_domain(terminal)
    fiat_cell = as_fiat_cell(domain.ufl_cell())

    def callback(facet_i):
        n = fiat_cell.compute_reference_normal(ctx.integration_dim, facet_i)
        return gem.Literal(n)
    return ctx.entity_selector(callback, domain, mt.restriction)


@translate.register(ReferenceCellEdgeVectors)
def translate_reference_cell_edge_vectors(terminal, mt, ctx):
    from FIAT.reference_element import \
        TensorProductCell as fiat_TensorProductCell
    fiat_cell = ctx.fiat_cell
    if isinstance(fiat_cell, fiat_TensorProductCell):
        raise NotImplementedError("ReferenceCellEdgeVectors not implemented on TensorProductElements yet")

    nedges = len(fiat_cell.get_topology()[1])
    vecs = numpy.vstack(map(fiat_cell.compute_edge_tangent, range(nedges)))
    assert vecs.shape == terminal.ufl_shape
    return gem.Literal(vecs)


@translate.register(CellCoordinate)
def translate_cell_coordinate(terminal, mt, ctx):
    if ctx.integration_dim == ctx.fiat_cell.get_dimension():
        return ctx.point_expr

    # This destroys the structure of the quadrature points, but since
    # this code path is only used to implement CellCoordinate in facet
    # integrals, hopefully it does not matter much.
    ps = ctx.point_set
    point_shape = tuple(index.extent for index in ps.indices)

    def callback(entity_id):
        t = ctx.fiat_cell.get_entity_transform(ctx.integration_dim, entity_id)
        data = numpy.asarray(list(map(t, ps.points)))
        return gem.Literal(data.reshape(point_shape + data.shape[1:]))

    return gem.partial_indexed(ctx.entity_selector(callback, extract_unique_domain(terminal), mt.restriction),
                               ps.indices)


@translate.register(FacetCoordinate)
def translate_facet_coordinate(terminal, mt, ctx):
    assert ctx.integration_dim != ctx.fiat_cell.get_dimension()
    return ctx.point_expr


@translate.register(SpatialCoordinate)
def translate_spatialcoordinate(terminal, mt, ctx):
    # Replace terminal with a Coefficient
    terminal = ctx.coordinate(extract_unique_domain(terminal))
    # Get back to reference space
    terminal = preprocess_expression(terminal, complex_mode=ctx.complex_mode)
    # Rebuild modified terminal
    expr = construct_modified_terminal(mt, terminal)
    # Translate replaced UFL snippet
    return ctx.translator(expr)


@translate.register(CellVolume)
def translate_cellvolume(terminal, mt, ctx):
    domain = extract_unique_domain(terminal)
    integrand, degree = one_times(ufl.dx(domain=domain))
    interface = CellVolumeKernelInterface(ctx, domain, mt.restriction)

    config = {name: getattr(ctx, name)
              for name in ["ufl_cell", "index_cache", "scalar_type"]}
    config.update(
        interface=interface,
        quadrature_degree=degree,
        use_canonical_quadrature_point_ordering=False,
    )
    expr, = compile_ufl(integrand, PointSetContext(**config), point_sum=True)
    return expr


@translate.register(FacetArea)
def translate_facetarea(terminal, mt, ctx):
    domain = extract_unique_domain(terminal)
    integral_type = ctx.domain_integral_type_map[domain]
    assert integral_type != 'cell'
    integrand, degree = one_times(ufl.Measure(integral_type, domain=domain))

    config = {name: getattr(ctx, name)
              for name in ["ufl_cell", "integration_dim", "scalar_type",
                           "index_cache"]}
    config.update(interface=ctx, quadrature_degree=degree, use_canonical_quadrature_point_ordering=False)
    expr, = compile_ufl(integrand, PointSetContext(**config), point_sum=True)
    return expr


@translate.register(CellOrigin)
def translate_cellorigin(terminal, mt, ctx):
    domain = extract_unique_domain(terminal)
    coords = SpatialCoordinate(domain)
    expression = construct_modified_terminal(mt, coords)
    point_set = PointSingleton((0.0,) * domain.topological_dimension)
    # The origin is a point of the cell, not of the facet, so evaluate the
    # coordinates as in a cell integral also in facet integrals.
    interface = CellKernelInterface(ctx, domain)

    config = {name: getattr(ctx, name)
              for name in ["ufl_cell", "index_cache", "scalar_type"]}
    config.update(interface=interface, point_set=point_set, use_canonical_quadrature_point_ordering=False)
    context = PointSetContext(**config)
    return context.translator(expression)


@translate.register(CellVertices)
def translate_cell_vertices(terminal, mt, ctx):
    domain = extract_unique_domain(terminal)
    coords = SpatialCoordinate(domain)
    ufl_expr = construct_modified_terminal(mt, coords)
    ps = PointSet(numpy.array(ctx.fiat_cell.get_vertices()))
    interface = CellKernelInterface(ctx, domain)
    config = {name: getattr(ctx, name)
              for name in ["ufl_cell", "index_cache", "scalar_type"]}
    config.update(
        interface=interface,
        point_set=ps,
        use_canonical_quadrature_point_ordering=False,
    )
    context = PointSetContext(**config)
    expr = context.translator(ufl_expr)

    # Wrap up point (vertex) index
    c = gem.Index()
    return gem.ComponentTensor(gem.Indexed(expr, (c,)), ps.indices + (c,))


@translate.register(CellEdgeVectors)
def translate_cell_edge_vectors(terminal, mt, ctx):
    # WARNING: Assumes straight edges!
    coords = CellVertices(extract_unique_domain(terminal))
    ufl_expr = construct_modified_terminal(mt, coords)
    cell_vertices = ctx.translator(ufl_expr)

    e = gem.Index()
    c = gem.Index()
    expr = gem.ListTensor([
        gem.Sum(gem.Indexed(cell_vertices, (u, c)),
                gem.Product(gem.Literal(-1),
                            gem.Indexed(cell_vertices, (v, c))))
        for _, (u, v) in sorted(ctx.fiat_cell.get_topology()[1].items())
    ])
    return gem.ComponentTensor(gem.Indexed(expr, (e,)), (e, c))


def fiat_to_ufl(fiat_dict, order):
    # All derivative multiindices must be of the same dimension.
    dimension, = set(len(alpha) for alpha in fiat_dict.keys())

    # All derivative tables must have the same shape.
    shape, = set(table.shape for table in fiat_dict.values())
    sigma = tuple(gem.Index(extent=extent) for extent in shape)

    # Convert from FIAT to UFL format
    eye = numpy.eye(dimension, dtype=int)
    tensor = numpy.empty((dimension,) * order, dtype=object)
    for multiindex in numpy.ndindex(tensor.shape):
        alpha = tuple(eye[multiindex, :].sum(axis=0))
        tensor[multiindex] = gem.Indexed(fiat_dict[alpha], sigma)
    delta = tuple(gem.Index(extent=dimension) for _ in range(order))
    if order > 0:
        tensor = gem.Indexed(gem.ListTensor(tensor), delta)
    else:
        tensor = tensor[()]
    return gem.ComponentTensor(tensor, sigma + delta)


@translate.register(Argument)
def translate_argument(terminal, mt, ctx):
    element = ctx.create_element(terminal.ufl_element(), restriction=mt.restriction)

    def callback(entity_id):
        finat_dict = ctx.basis_evaluation(element, mt, entity_id)
        # Filter out irrelevant derivatives
        filtered_dict = {alpha: finat_dict[alpha]
                         for alpha in finat_dict
                         if sum(alpha) == mt.local_derivatives}

        # Change from FIAT to UFL arrangement
        square = fiat_to_ufl(filtered_dict, mt.local_derivatives)

        # A numerical hack that FFC used to apply on FIAT tables still
        # lives on after ditching FFC and switching to FInAT.
        return ffc_rounding(square, ctx.epsilon)
    domain = extract_unique_domain(terminal)
    table = ctx.entity_selector(callback, domain, mt.restriction)
    if ctx.use_canonical_quadrature_point_ordering:
        quad_multiindex = ctx.quadrature_rule.point_set.indices
        quad_multiindex_permuted = _make_quad_multiindex_permuted(domain, mt, ctx)
        mapper = gem.node.MemoizerArg(gem.optimise.filtered_replace_indices)
        table = mapper(table, tuple(zip(quad_multiindex, quad_multiindex_permuted)))
    argument_multiindex = ctx.argument_multiindices[terminal.number()]
    return gem.partial_indexed(table, argument_multiindex)


@translate.register(TSFCConstantMixin)
def translate_constant_value(terminal, mt, ctx):
    return ctx.constant(terminal)


@translate.register(ufl.Interpolate)
def translate_interpolate(terminal: ufl.Interpolate, mt: ModifiedTerminal, ctx: ContextBase) -> gem.Node:
    dual_arg, operand = terminal.argument_slots()
    target_domain, = join_domains([dual_arg.ufl_domain()])
    source_domain = extract_unique_domain(operand) or target_domain
    ufl_element = dual_arg.ufl_element()
    element = ctx.create_element(ufl_element, restriction=mt.restriction)
    kernel_cfg = ctx.dual_evaluation_config(source_domain, mt.restriction)
    vec = gem.Sum(*(
        gem.ComponentTensor(evaluation, basis_indices)
        for evaluation, _, basis_indices
        in dual_evaluate(operand, dual_arg, element, kernel_cfg)
    ))
    return translate_ufl_element(ufl_element, target_domain, mt, ctx, vec)


@translate.register(Coefficient)
def translate_coefficient(terminal, mt, ctx):
    vec = ctx.coefficient(terminal, mt.restriction)
    return translate_ufl_element(terminal.ufl_element(), extract_unique_domain(terminal), mt, ctx, vec)


def translate_ufl_element(ufl_element: finat.ufl.FiniteElementBase,
                          domain: ufl.AbstractDomain,
                          mt: ModifiedTerminal,
                          ctx: ContextBase,
                          vec: gem.Node) -> gem.Node:
    """Tabulate the basis functions of ``ufl_element`` and contract them with ``vec``."""
    element = ctx.create_element(ufl_element, restriction=mt.restriction)

    # Collect FInAT tabulation for all entities
    per_derivative = collections.defaultdict(list)
    for entity_id in ctx.entity_ids(domain):
        finat_dict = ctx.basis_evaluation(element, mt, entity_id)
        for alpha, table in finat_dict.items():
            # Filter out irrelevant derivatives
            if sum(alpha) == mt.local_derivatives:
                # A numerical hack that FFC used to apply on FIAT
                # tables still lives on after ditching FFC and
                # switching to FInAT.
                table = ffc_rounding(table, ctx.epsilon)
                per_derivative[alpha].append(table)

    # Merge entity tabulations for each derivative
    if len(ctx.entity_ids(domain)) == 1:
        def take_singleton(xs):
            x, = xs  # asserts singleton
            return x
        per_derivative = {alpha: take_singleton(tables)
                          for alpha, tables in per_derivative.items()}
    else:
        f = ctx.entity_number(domain, mt.restriction)
        per_derivative = {alpha: gem.select_expression(tables, f)
                          for alpha, tables in per_derivative.items()}

    if ctx.use_canonical_quadrature_point_ordering:
        # Permute the tables from reference to physical quadrature point order
        # before they are contracted with ``vec``.
        # The facet orientation then does not change ``vec``.
        quad_multiindex = ctx.quadrature_rule.point_set.indices
        quad_multiindex_permuted = _make_quad_multiindex_permuted(domain, mt, ctx)
        mapper = gem.node.MemoizerArg(gem.optimise.filtered_replace_indices)
        per_derivative = {alpha: mapper(table, tuple(zip(quad_multiindex, quad_multiindex_permuted)))
                          for alpha, table in per_derivative.items()}

    # Coefficient evaluation
    beta = ctx.index_cache.setdefault(ufl_element, element.get_indices())
    zeta = element.get_value_indices()
    vec_beta = gem.Indexed(vec, beta)
    # The value indices, the form's own quadrature points and the argument
    # indices are bound outside this contraction, so they stay free.  An
    # interpolated value also carries its interpolation points, which are
    # summed here.
    unsummed_indices = set(chain(zeta, ctx.point_indices, *ctx.argument_multiindices))
    unsummed_indices.update(ctx.unsummed_coefficient_indices)
    value_dict = {}
    for alpha, table in per_derivative.items():
        table_qi = gem.Indexed(table, beta + zeta)
        summands = []
        for expr, indices in split_contraction(gem.Product(table_qi, vec_beta), beta, ctx.index_cache):
            indices += tuple(i for i in expr.free_indices
                             if i not in unsummed_indices and i not in indices)
            summands.append(gem.optimise.contraction(gem.IndexSum(expr, indices)))
        optimised_value = gem.optimise.make_sum(summands)
        value_dict[alpha] = gem.ComponentTensor(optimised_value, zeta)

    # Change from FIAT to UFL arrangement
    result = fiat_to_ufl(value_dict, mt.local_derivatives)
    assert result.shape == mt.expr.ufl_shape
    allowed_indices = set(chain(ctx.point_indices, *ctx.argument_multiindices))
    unexpected_indices = set(result.free_indices) - ctx.unsummed_coefficient_indices - allowed_indices
    assert not unexpected_indices

    # Detect Jacobian of affine cells
    if not result.free_indices and all(numpy.count_nonzero(node.array) <= 2
                                       for node in traversal((result,))
                                       if isinstance(node, gem.Literal)):
        result = gem.optimise.aggressive_unroll(result)

    return result


def _make_quad_multiindex_permuted(domain, mt, ctx):
    quad_rule = ctx.quadrature_rule
    # Note that each quad index here represents quad points on a physical
    # cell axis, but the table is indexed by indices representing the points
    # on each reference cell axis, so we need to apply permutation based on the orientation.
    cell = quad_rule.ref_el
    quad_multiindex = quad_rule.point_set.indices
    if isinstance(cell, TensorProductCell):
        for comp in set(cell.cells):
            extents = set(q.extent for c, q in zip(cell.cells, quad_multiindex) if c == comp)
            if len(extents) != 1:
                raise ValueError("Must have the same number of quadrature points in each symmetric axis")
    quad_multiindex_permuted = []
    o = ctx.entity_orientation(domain, mt.restriction)
    if not isinstance(o, FIATOrientation):
        raise ValueError(f"Expecting an instance of FIATOrientation : got {o}")
    eo = cell.extract_extrinsic_orientation(o)
    eo_perm_map = gem.Literal(quad_rule.extrinsic_orientation_permutation_map, dtype=gem.uint_type)
    for ref_axis in range(len(quad_multiindex)):
        io = cell.extract_intrinsic_orientation(o, ref_axis)
        io_perm_map = gem.Literal(quad_rule.intrinsic_orientation_permutation_map_tuple[ref_axis], dtype=gem.uint_type)
        if io_perm_map.shape[-1] == 1:
            # The only permutation of a single point is the identity.
            quad_multiindex_permuted.append(0)
            continue
        # Effectively swap axes if needed.
        ref_index = tuple((phys_index, gem.Indexed(eo_perm_map, (eo, ref_axis, phys_axis))) for phys_axis, phys_index in enumerate(quad_multiindex))
        quad_index_permuted = gem.VariableIndex(gem.FlexiblyIndexed(io_perm_map, ((0, ((io, 1), )), (0, ref_index))))
        quad_multiindex_permuted.append(quad_index_permuted)
    return tuple(quad_multiindex_permuted)


def compile_ufl(expression, context, point_sum=False):
    r"""
    Translate a UFL expression to GEM.

    Parameters
    ----------
    expression : ufl.core.expr.Expr
        The UFL expression to compile.
    context : tsfc.fem.ContextBase
        Translation context - either a :class:`GemPointContext` or :class:`PointSetContext`.
    point_sum : bool
        If ``true``, return a `gem.IndexSum` of the final gem expression along the ``context.point_indices`` (if present).
    """

    # Abs-simplification
    expression = simplify_abs(expression, context.complex_mode)
    arguments = extract_arguments(expression)
    domains = [extract_unique_domain(argument) for argument in arguments]
    integral_types = [context.domain_integral_type_map[domain] for domain in domains]
    rs_tuples = [("+", "-") if integral_type.startswith("interior_facet") else (None, ) for integral_type in integral_types]
    # For forms of arity zero or one, request the highest derivative
    # order for each space and restriction. FInAT can then use the
    # same basis indices for values and derivatives.
    orders = None
    if isinstance(context, PointSetContext) and len(context.argument_multiindices) <= 1:
        orders = context.derivative_orders
    expressions = [PickRestriction(*rs, derivative_orders=orders)(expression)
                   for rs in itertools.product(*rs_tuples)]
    # Translate UFL to GEM, lowering finite element specific nodes
    result = [context.translator(expr) for expr in expressions]
    if point_sum:
        result = [gem.index_sum(expr, context.point_indices) for expr in result]
    return factorise_list_tensors(constant_fold_zero(result))
