import collections
import operator
import string
from functools import cached_property, reduce
from itertools import chain, product
import copy

from ufl.algorithms.analysis import extract_base_form_operators, has_type
from ufl.classes import Cofunction, GeometricQuantity, Interpolate
from ufl.finiteelement import AbstractFiniteElement
from ufl.utils.sequences import max_degree
from ufl.domain import MeshSequence, extract_unique_domain
from ufl.algorithms.apply_coefficient_split import CoefficientSplitter

import gem
import petsctools
import numpy
from FIAT.reference_element import TensorProductCell
from finat.cell_tools import max_complex
from finat.duffy import DuffyElement
from finat.quadrature import AbstractQuadratureRule
from gem.gem import Constant
from gem.node import traversal
from gem.optimise import constant_fold_zero
from gem.optimise import remove_componenttensors as prune
from gem.unconcatenate import unconcatenate
from numpy import asarray
from tsfc import fem, impero_utils
from tsfc.parameters import is_complex
from tsfc.ufl_utils import preprocess_interpolate
from finat.element_factory import as_fiat_cell, create_element
from finat.ufl import MixedElement
from tsfc.kernel_interface import KernelInterface
from tsfc.logging import logger


class KernelBuilderBase(KernelInterface):
    """Helper class for building local assembly kernels."""

    def __init__(self, scalar_type):
        """Initialise a kernel builder."""
        self.scalar_type = scalar_type

        self.prepare = []
        self.finalise = []

        # Coordinates
        self.domain_coordinate = {}
        # Coefficients
        self.coefficient_map = collections.OrderedDict()
        self.coefficient_split = {}

        # Constants
        self.constant_map = collections.OrderedDict()

    @cached_property
    def unsummed_coefficient_indices(self):
        return frozenset()

    def coordinate(self, domain):
        return self.domain_coordinate[domain]

    def coefficient(self, ufl_coefficient, restriction):
        """A function that maps :class:`ufl.Coefficient`s to GEM
        expressions."""
        kernel_arg = self.coefficient_map[ufl_coefficient]
        domain = extract_unique_domain(ufl_coefficient)
        assert self._domain_integral_type_map[domain] is not None
        if not self._domain_integral_type_map[domain].startswith("interior_facet"):
            return kernel_arg
        else:
            return kernel_arg[{'+': 0, '-': 1}[restriction]]

    def coefficient_components(self, ufl_coefficient, restriction):
        """Return GEM expressions for a coefficient's stored components."""
        coefficients = self.coefficient_split.get(ufl_coefficient, (ufl_coefficient,))
        return tuple(self.coefficient(coefficient, restriction) for coefficient in coefficients)

    def constant(self, const):
        return self.constant_map[const]

    def cell_orientation(self, domain, restriction):
        """Cell orientation as a GEM expression."""
        if not hasattr(self, "_cell_orientations"):
            raise RuntimeError("Haven't called set_cell_orientations")
        f = {None: 0, '+': 0, '-': 1}[restriction]
        co_int = self._cell_orientations[domain][0][f]
        return gem.Conditional(gem.Comparison("==", co_int, gem.Literal(1)),
                               gem.Literal(-1),
                               gem.Conditional(gem.Comparison("==", co_int, gem.Zero()),
                                               gem.Literal(1),
                                               gem.Literal(numpy.nan)))

    def cell_size(self, domain, restriction):
        if not hasattr(self, "_cell_sizes"):
            raise RuntimeError("Haven't called set_cell_sizes")
        if self._domain_integral_type_map[domain].startswith("interior_facet"):
            return self._cell_sizes[domain][0][{'+': 0, '-': 1}[restriction]]
        else:
            return self._cell_sizes[domain][0]

    def entity_ids(self, domain):
        """Target indices of entity_number."""
        if not hasattr(self, "_entity_ids"):
            raise RuntimeError("Haven't called set_entity_numbers")
        return self._entity_ids[domain]

    def entity_number(self, domain, restriction):
        """Facet or vertex number as a GEM index."""
        if not hasattr(self, "_entity_numbers"):
            raise RuntimeError("Haven't called set_entity_numbers")
        return self._entity_numbers[domain][restriction]

    def entity_orientation(self, domain, restriction):
        """Facet orientation as a GEM index."""
        if not hasattr(self, "_entity_orientations"):
            raise RuntimeError("Haven't called set_entity_orientations")
        return self._entity_orientations[domain][restriction]

    def apply_glue(self, prepare=None, finalise=None):
        """Append glue code for operations that are not handled in the
        GEM abstraction.

        Current uses: mixed interior facet mess

        :arg prepare: code snippets to be prepended to the kernel
        :arg finalise: code snippets to be appended to the kernel
        """
        if prepare is not None:
            self.prepare.extend(prepare)
        if finalise is not None:
            self.finalise.extend(finalise)

    def register_requirements(self, ir):
        """Inspect what is referenced by the IR that needs to be
        provided by the kernel interface.

        :arg ir: multi-root GEM expression DAG
        """
        # Nothing is required by default
        pass

    @property
    def domain_integral_type_map(self):
        """domain integral_type map."""
        return self._domain_integral_type_map


class KernelBuilderMixin:
    """Mixin for KernelBuilder classes."""

    def compile_interpolate(self, ufl_interpolate: Interpolate,
                            target_element: AbstractFiniteElement,
                            params: dict, ctx: dict) -> list:
        """Compile UFL interpolate.

        Parameters
        ----------
        ufl_interpolate
            Unprocessed UFL interpolation.
        target_element
            UFL element of the interpolation target. This is not the dual
            argument's own element when the target is a point cloud: the
            points are then only known at run time, so the target is a
            quadrature element on the source cell.
        params
            Parameter dictionary containing ``"mode"``.
        ctx
            Context created with :meth:`create_context`.

        Returns
        -------
        list
            Integral representations for the interpolation.
        """
        preprocessed_interpolate = preprocess_interpolate(
            ufl_interpolate,
            target_element,
            self.integral_data_info.domain,
            complex_mode=is_complex(params["scalar_type"]),
        )
        dual_arg, operand = preprocessed_interpolate.argument_slots()
        operand = CoefficientSplitter(self.coefficient_split)(operand)

        elements = [f.ufl_element() for f in (*self.integral_data_info.coefficients,
                                              *self.integral_data_info.arguments)]
        needs_external_coords = bool(
            has_type(operand, GeometricQuantity)
            or any(map(fem.needs_coordinate_mapping, elements))
        )
        if needs_external_coords:
            self.set_coordinates(tuple(self.integral_data_info.domain_integral_type_map))
        try:
            target_element = self.create_element(target_element)
        except KeyError:
            # FInAT only elements
            raise NotImplementedError(f"Don't know how to create FIAT element for {target_element}")
        config = self.fem_config()
        config.update(argument_multiindices=self.argument_multiindices,
                      index_cache=ctx["index_cache"])
        evaluations = fem.dual_evaluate(operand, dual_arg, target_element, config)
        if not isinstance(dual_arg, Cofunction):
            evaluation, quadrature_indices, basis_indices = evaluations[0]
            # A dual Argument indexes the return value, so the dual basis must
            # tabulate onto the indices the output tensor was built with.
            output_indices = self.argument_multiindices[self.integral_data_info.arguments.index(dual_arg)]
            if tuple(i.extent for i in basis_indices) != tuple(i.extent for i in output_indices):
                raise ValueError("Interpolation output index shape mismatch")
            evaluation, = gem.optimise.remove_componenttensors([evaluation], tuple(zip(basis_indices, output_indices)))
            evaluations = [(evaluation, quadrature_indices, output_indices)]

        return_variables = []
        reps = []
        for evaluation, quadrature_indices, _ in evaluations:
            for variable, expr in unconcatenate(
                    [(self.return_variables[0], evaluation)], ctx["index_cache"]):
                summed_indices = tuple(
                    dict.fromkeys(chain(
                        (index for index in quadrature_indices
                         if index in expr.free_indices),
                        (index for index in expr.free_indices
                         if index not in variable.free_indices),
                    ))
                )
                ctx["quadrature_indices"].extend(summed_indices)
                return_variables.append(variable)
                reps.extend(self.construct_integrals(
                    [expr], params, summed_indices,
                    (variable.index_ordering(),)
                ))
        self.return_variables = tuple(return_variables)
        # Argument factorisation does not cancel every Delta here, so lower them.
        ctx["finalise_options"]["replace_delta"] = True
        return reps

    def compile_integrand(self, integrand, params, ctx):
        """Compile a UFL integrand to GEM and store its integral representations.

        :arg integrand: UFL integrand.
        :arg params: a dict containing "quadrature_rule".
        :arg ctx: context created with :meth:`create_context` method.

        See :meth:`create_context` for typical calling sequence.
        """
        # Compile: ufl -> gem
        info = self.integral_data_info
        functions = [*info.arguments, self.coordinate(info.domain), *info.coefficients]
        functions.extend(extract_base_form_operators(integrand))
        set_quad_rule(params, info.domain.ufl_cell(), info.integral_type, functions)
        quad_rule = params["quadrature_rule"]
        config = self.fem_config()
        config['argument_multiindices'] = self.argument_multiindices
        config['quadrature_rule'] = quad_rule
        config['index_cache'] = ctx['index_cache']
        config['factorise_lattice'] = params['mode'] in {'spectral', 'coffee'}

        context = fem.PointSetContext(**config)
        outputs = self.return_variables
        if (context.factorise_lattice and ctx['return_increments'] and not self.diagonal and info.integral_type == 'cell'
                and len(outputs) == 1 and not has_type(integrand, Interpolate)):
            raw, target, weight, slots = context.lattice_output(integrand, outputs[0])
            if slots:
                ctx['lattice_outputs'][raw] = target, weight, slots
            outputs = (raw,)
        expressions = fem.compile_ufl(integrand, context)
        ctx['quadrature_indices'].extend(quad_rule.point_set.indices)
        reps = self.construct_integrals(expressions, params,
                                        argument_multiindices=context.argument_multiindices)
        self.stash_integrals(reps, params, ctx, outputs=outputs)

    def construct_integrals(self, integrand_expressions, params,
                            quadrature_multiindex=None,
                            argument_multiindices=None):
        """Construct integrals from integrand expressions.

        :arg integrand_expressions: gem expressions for integrands.
        :arg params: a dict containing "mode" and "quadrature_rule".

        Integrand expressions must be indexed with :arg:`argument_multiindices`.

        quadrature_multiindex is the sequence of indices to contract. When it
        is not given, use the point indices from the quadrature rule.

        argument_multiindices are the free indices of the return variables.
        When they are not given, use the builder's argument multiindices.

        See :meth:`create_context` for typical calling sequence.
        """
        mode = pick_mode(params["mode"])
        if quadrature_multiindex is None:
            quadrature_multiindex = params["quadrature_rule"].point_set.indices
        if argument_multiindices is None:
            argument_multiindices = self.argument_multiindices
        return mode.Integrals(integrand_expressions,
                              quadrature_multiindex,
                              argument_multiindices,
                              params)

    def stash_integrals(self, reps, params, ctx, outputs=None):
        """Stash integral representations in ctx.

        :arg reps: integral representations.
        :arg params: a dict containing "mode".
        :arg ctx: context in which reps are stored.
        :arg outputs: the output variables for this integral.

        See :meth:`create_context` for typical calling sequence.
        """
        mode = pick_mode(params["mode"])
        mode_irs = ctx['mode_irs']
        mode_irs.setdefault(mode, collections.OrderedDict())
        if outputs is None:
            outputs = self.return_variables
        for var, rep in zip(outputs, reps):
            mode_irs[mode].setdefault(var, []).append(rep)

    def compile_gem(self, ctx):
        """Compile gem representation of integrals to impero_c.

        :arg ctx: the context containing the gem representation of integrals.
        :returns: a tuple of impero_c, oriented, needs_cell_sizes, tabulations
            required to finally construct a kernel in :meth:`construct_kernel`.

        See :meth:`create_context` for typical calling sequence.
        """
        # Finalise mode representations into a set of assignments
        mode_irs = ctx['mode_irs']

        assignments = []
        for mode, var_reps in mode_irs.items():
            assignments.extend(mode.flatten(var_reps.items(), ctx['index_cache']))

        scatter_slots = []
        if assignments:
            # Rewrite flat FlattenedTensor scatters as jagged lattice loops
            assignments = impero_utils.unflatten_returns(assignments)
            for i, (variable, expression) in enumerate(assignments):
                if variable in ctx['lattice_outputs']:
                    target, weight, slots = ctx['lattice_outputs'][variable]
                    assignments[i] = target, gem.Product(weight, expression)
                    scatter_slots.extend(slots)
            return_variables, expressions = zip(*assignments)
        else:
            return_variables = []
            expressions = []
        expressions = constant_fold_zero(expressions)

        # Need optimised roots
        options = dict(reduce(operator.and_,
                              [mode.finalise_options.items()
                               for mode in mode_irs.keys()]))
        options.update(ctx['finalise_options'])
        expressions = impero_utils.preprocess_gem(expressions, **options)

        # Let the kernel interface inspect the optimised IR to register
        # what kind of external data is required (e.g., cell orientations,
        # cell sizes, etc.).
        oriented, needs_cell_sizes, tabulations = self.register_requirements(expressions)

        # Extract Variables that are actually used
        active_variables = gem.extract_type(expressions, gem.Variable)
        # Construct ImperoC
        assignments = list(zip(return_variables, expressions))
        candidates = []
        for index_ordering in index_orderings(
                ctx['quadrature_indices'], return_variables, assignments, scatter_slots):
            try:
                candidates.append(impero_utils.compile_gem(
                    assignments, index_ordering, remove_zeros=True))
            except impero_utils.NoopError:
                candidates.append(None)
        if any(candidate is None for candidate in candidates):
            impero_c = None
        else:
            impero_c = min(candidates, key=_storage_cost)
        return impero_c, oriented, needs_cell_sizes, tabulations, active_variables

    def fem_config(self):
        """Return a dictionary used with fem.compile_ufl.

        One needs to update this dictionary with "argument_multiindices",
        "quadrature_rule", and "index_cache" before using this with
        fem.compile_ufl.
        """
        info = self.integral_data_info
        integral_type = info.integral_type
        cell = info.domain.ufl_cell()
        fiat_cell = as_fiat_cell(cell)
        integration_dim, _ = lower_integral_type(fiat_cell, integral_type)
        return dict(interface=self,
                    ufl_cell=cell,
                    integration_dim=integration_dim,
                    scalar_type=self.fem_scalar_type)

    def create_context(self, return_increments=True):
        """Create builder context.

        *index_cache*

        Map from UFL FiniteElement objects to multiindices.
        This is so we reuse Index instances when evaluating the same
        coefficient multiple times with the same table.

        We also use the same dict for the unconcatenate index cache,
        which maps index objects to tuples of multiindices. These two
        caches shall never conflict as their keys have different types
        (UFL finite elements vs. GEM index objects).

        *quadrature_indices*

        List of quadrature indices used.

        *mode_irs*

        Dict for mode representations.

        *finalise_options*

        Options overriding the modes' own :func:`impero_utils.preprocess_gem`
        options.

        For each set of integrals to make a kernel for (i,e.,
        `integral_data.integrals`), one must first create a ctx object by
        calling :meth:`create_context` method.
        This ctx object collects objects associated with the integrals that
        are eventually used to construct the kernel.
        The following is a typical calling sequence:

        .. code-block:: python

            builder = KernelBuilder(...)
            params = {"mode": "spectral"}
            ctx = builder.create_context()
            for integral in integral_data.integrals:
                integrand = integral.integrand()
                builder.compile_integrand(integrand, params, ctx)
            kernel = builder.construct_kernel(kernel_name, ctx)

        """
        return {'index_cache': {},
                'quadrature_indices': [],
                'finalise_options': {},
                'lattice_outputs': {},
                'return_increments': return_increments,
                'mode_irs': collections.OrderedDict()}


def set_quad_rule(params, cell, integral_type, functions):
    # Check if the integral has a quad degree or quad element attached,
    # otherwise use the estimated polynomial degree attached by compute_form_data

    quad_rule = params.get("quadrature_rule", "default")
    elements = []
    for f in functions:
        e = f.ufl_element()
        if type(e) is MixedElement:
            elements.extend(e.sub_elements)
        else:
            elements.append(e)
    try:
        quadrature_degree = params["quadrature_degree"]
    except KeyError:
        quad_data = set((e.degree(), e.quadrature_scheme() or "default") for e in elements
                        if e.family() in {"Quadrature", "Boundary Quadrature"})
        if len(quad_data) == 0:
            quadrature_degree = params["estimated_polynomial_degree"]
            if "max_quadrature_degree" in params:
                max_allowed_degree = params["max_quadrature_degree"]
                if quadrature_degree > max_allowed_degree:
                    logger.info("Estimated quadrature degree %s greater "
                                "than maximum allowed degree %s. "
                                "Using maximum degree %s instead.",
                                quadrature_degree, max_allowed_degree, max_allowed_degree)
                    quadrature_degree = max_allowed_degree
            else:
                if all((asarray(quadrature_degree) > 10 * asarray(e.degree())).all() for e in elements):
                    logger.warning("Estimated quadrature degree %s more "
                                   "than tenfold greater than any "
                                   "argument/coefficient degree (max %s)",
                                   quadrature_degree, max_degree([e.degree() for e in elements]))
        else:
            try:
                (quadrature_degree, quad_rule), = quad_data
            except ValueError:
                raise ValueError("The quadrature rule cannot be inferred from multiple Quadrature elements")

    if isinstance(quad_rule, str):
        scheme = quad_rule
        fiat_cell = as_fiat_cell(cell)
        finat_elements = set(create_element(e) for e in elements if e.family() != "Real")
        fiat_cells = [fiat_cell] + [finat_el.complex for finat_el in finat_elements]
        if any(c.is_macrocell() for c in fiat_cells):
            if len(set(c.get_spatial_dimension() for c in fiat_cells)) > 1:
                dimension = fiat_cell.get_dimension()
                fiat_cells = [c if c.get_dimension() == dimension else
                              c.construct_subcomplex(dimension) for c in fiat_cells]
            fiat_cell = max_complex(fiat_cells)
        if (scheme == "default" and integral_type == "cell"
                and not fiat_cell.is_macrocell()
                and any(isinstance(finat_el, DuffyElement)
                        for finat_el in finat_elements)):
            # Duffy tabulation requires a collapsed-coordinate point set,
            # which only exists on an unsplit simplex.
            scheme = "collapsed"
        integration_dim, _ = lower_integral_type(fiat_cell, integral_type)
        quad_rule = fem.get_quadrature_rule(fiat_cell, integration_dim, quadrature_degree, scheme)
        params["quadrature_rule"] = quad_rule

    if not isinstance(quad_rule, AbstractQuadratureRule):
        raise ValueError(f"Expected to find a QuadratureRule object, not a {type(quad_rule)}")


def _spans_output(node, output_indices):
    """Check whether a node reduces a summand that spans the whole output."""
    return (isinstance(node, gem.IndexSum)
            and set(node.free_indices) == output_indices)


def _terminal_reductions(assignments, scatter_slots):
    """Quadrature indices whose reduction cannot shrink what it accumulates.

    Such a reduction has no tensor smaller than the output to accumulate
    into, so running its loop outside the argument loops costs an
    output-shaped temporary.  Placing it innermost instead makes the
    accumulator a scalar, at the cost of giving every stage that feeds it
    a quadrature axis, so neither placement dominates and both are costed.
    """
    terminal = set()
    for variable, expression in assignments:
        output_indices = set(variable.free_indices).difference(scatter_slots)
        if _spans_output(expression, output_indices):
            # A root reduction accumulates straight into the output, so
            # the outer placement costs nothing extra.
            continue
        for node in traversal((expression,)):
            if _spans_output(node, output_indices):
                terminal.update(node.multiindex)
    return terminal


def get_index_ordering(quadrature_indices, return_variables, assignments=()):
    """Return the single best-guess outermost loop ordering.

    For callers that compile one ordering rather than costing several.
    """
    return index_orderings(quadrature_indices, return_variables,
                           assignments)[0]


def index_orderings(quadrature_indices, return_variables, assignments=(), scatter_slots=()):
    """Return the candidate outermost loop orderings, best guess first.

    Quadrature loops run outside the argument loops, which keeps every
    intermediate contraction stage free of a quadrature axis.  When an
    output-shaped reduction cannot accumulate into the output itself,
    that placement also forces an output-shaped temporary, so the
    ordering that runs it innermost is offered as an alternative.
    """
    split_argument_indices = tuple(index for var in return_variables
                                   for index in var.index_ordering() if index not in scatter_slots)
    scatter_slots = tuple(scatter_slots)
    quadrature_indices = tuple(quadrature_indices)
    default = quadrature_indices + split_argument_indices + scatter_slots
    terminal = _terminal_reductions(assignments, scatter_slots)
    if not terminal:
        return (default,)
    head = tuple(i for i in quadrature_indices if i not in terminal)
    tail = tuple(i for i in quadrature_indices if i in terminal)
    return (default, head + split_argument_indices + tail + scatter_slots)


def _storage_cost(impero_c):
    """Total declared size of an Impero program's temporaries."""
    total = 0
    for temporary in impero_c.temporaries:
        if isinstance(temporary, Constant):
            continue
        shape, _ = gem.compact_index_layout(tuple(impero_c.indices[temporary]))
        total += numpy.prod(shape + temporary.shape, dtype=int)
    return total


def get_index_names(quadrature_indices, argument_multiindices, index_cache):
    index_names = []

    def name_index(index, name):
        index_names.append((index, name))
        if index in index_cache:
            for multiindex, suffix in zip(index_cache[index],
                                          string.ascii_lowercase):
                name_multiindex(multiindex, name + suffix)

    def name_multiindex(multiindex, name):
        if len(multiindex) == 1:
            name_index(multiindex[0], name)
        else:
            for i, index in enumerate(multiindex):
                name_index(index, name + str(i))

    name_multiindex(quadrature_indices, 'ip')
    for multiindex, name in zip(argument_multiindices, ['j', 'k']):
        name_multiindex(multiindex, name)
    return index_names


def lower_integral_type(fiat_cell, integral_type):
    """Lower integral type into the dimension of the integration
    subentity and a list of entity numbers for that dimension.

    :arg fiat_cell: FIAT reference cell
    :arg integral_type: integral type (string)
    """
    vert_facet_types = ['exterior_facet_vert', 'interior_facet_vert']
    horiz_facet_types = ['exterior_facet_bottom', 'exterior_facet_top', 'interior_facet_horiz']

    dim = fiat_cell.get_dimension()
    if integral_type == 'cell':
        integration_dim = dim
    elif integral_type in ['exterior_facet', 'interior_facet']:
        if isinstance(fiat_cell, TensorProductCell):
            raise ValueError(f"{integral_type} integral cannot be used with a TensorProductCell; need to distinguish between vertical and horizontal contributions.")
        integration_dim = dim - 1
    elif integral_type == 'vertex':
        integration_dim = 0
    elif integral_type in vert_facet_types + horiz_facet_types:
        # Extrusion case
        if not isinstance(fiat_cell, TensorProductCell):
            raise ValueError(f"{integral_type} integral requires a TensorProductCell.")
        basedim, extrdim = dim
        assert extrdim == 1

        if integral_type in vert_facet_types:
            integration_dim = (basedim - 1, 1)
        elif integral_type in horiz_facet_types:
            integration_dim = (basedim, 0)
    else:
        raise NotImplementedError(f"integral type {integral_type} not supported")

    if integral_type == 'exterior_facet_bottom':
        entity_ids = [0]
    elif integral_type == 'exterior_facet_top':
        entity_ids = [1]
    else:
        entity_ids = list(fiat_cell.get_topology()[integration_dim])

    return integration_dim, entity_ids


def pick_mode(mode):
    "Return one of the specialized optimisation modules from a mode string."
    try:
        cites = {"vanilla": ("Homolya2017", ),
                 "coffee": ("Luporini2016", "Homolya2017", ),
                 "spectral": ("Luporini2016", "Homolya2017", "Homolya2017a"),
                 "tensor": ("Kirby2006", "Homolya2017", )}
        for c in cites[mode]:
            petsctools.cite(c)
    except KeyError:
        pass
    if mode == "vanilla":
        import tsfc.vanilla as m
    elif mode == "coffee":
        import tsfc.coffee_mode as m
    elif mode == "spectral":
        import tsfc.spectral as m
    elif mode == "tensor":
        import tsfc.tensor as m
    else:
        raise ValueError(f"Unknown mode: {mode}")
    return m


def check_requirements(ir):
    """Look for cell orientations, cell sizes, and collect tabulations
    in one pass."""
    cell_orientations = False
    cell_sizes = False
    rt_tabs = {}
    for node in traversal(ir):
        if isinstance(node, gem.Variable):
            if node.name == "cell_orientations_0":
                cell_orientations = True
            elif node.name == "cell_sizes_0":
                cell_sizes = True
            elif node.name.startswith("rt_"):
                rt_tabs[node.name] = node.shape
    return cell_orientations, cell_sizes, tuple(sorted(rt_tabs.items()))


def prepare_constant(constant, number):
    """Bridges the kernel interface and the GEM abstraction for
    Constants.

    :arg constant: Firedrake Constant
    :arg number: Value to uniquely identify the constant
    :returns: (funarg, expression)
         expression - GEM expression referring to the Constant value(s)
    """
    value_size = numpy.prod(constant.ufl_shape, dtype=int)
    return gem.reshape(gem.Variable(f"c_{number}", (value_size,)),
                       constant.ufl_shape)


def prepare_coefficient(coefficient, name, domain_integral_type_map):
    """Bridges the kernel interface and the GEM abstraction for
    Coefficients.

    Parameters
    ----------
    coefficient : ufl.Coefficient
        UFL Coefficient.
    name : str
        Unique name to refer to the Coefficient in the kernel.
    domain_integral_type_map : dict
        Map from domain to integral_type.

    Returns
    -------
    gem.Node
        GEM expression referring to the Coefficient values.

    """
    finat_element = create_element(coefficient.ufl_element())
    shape = finat_element.index_shape
    size = numpy.prod(shape, dtype=int)
    domain = extract_unique_domain(coefficient)
    integral_type = domain_integral_type_map[domain]
    if integral_type is None:
        # This means that this coefficient does not exist in the DAG,
        # so corresponding gem expression will never be needed.
        expression = None
    elif integral_type.startswith("interior_facet"):
        varexp = gem.Variable(name, (2 * size,))
        plus = gem.view(varexp, slice(size))
        minus = gem.view(varexp, slice(size, 2 * size))
        expression = (gem.reshape(plus, shape), gem.reshape(minus, shape))
    else:
        expression = gem.reshape(gem.Variable(name, (size,)), shape)
    return expression


def prepare_arguments(arguments, multiindices, domain_integral_type_map, diagonal=False):
    """Bridges the kernel interface and the GEM abstraction for
    Arguments.  Vector Arguments are rearranged here for interior
    facet integrals.

    Parameters
    ----------
    arguments : tuple
        UFL Arguments.
    multiindices : tuple
        Argument multiindices.
    domain_integral_type_map : dict
        Map from domain to integral_type.
    diagonal : bool
        Are we assembling the diagonal of a rank-2 element tensor?

    Returns
    -------
    tuple
        Tuple of function arg and GEM expressions referring to the argument tensor.

    """
    if len(multiindices) != len(arguments):
        raise ValueError(f"Got inconsistent lengths of arguments ({len(arguments)}) and multiindices ({len(multiindices)})")
    if len(arguments) == 0:
        # No arguments
        expression = gem.Indexed(gem.Variable("A", (1,)), (0,))
        return (expression, )

    elements = tuple(create_element(arg.ufl_element()) for arg in arguments)
    shapes = tuple(element.index_shape for element in elements)

    if diagonal:
        if len(arguments) != 2:
            raise ValueError("Diagonal only for 2-forms")
        try:
            element, = set(elements)
        except ValueError:
            raise ValueError("Diagonal only for diagonal blocks (test and trial spaces the same)")
        elements = (element, )
        shapes = tuple(element.index_shape for element in elements)
        multiindices = multiindices[:1]
        arguments = arguments[:1]

    def expression(restricted):
        return gem.Indexed(gem.reshape(restricted, *shapes),
                           tuple(chain(*multiindices)))

    u_shape = numpy.array([numpy.prod(shape, dtype=int) for shape in shapes])
    c_shape = copy.deepcopy(u_shape)
    rs_tuples = []
    for arg_num, arg in enumerate(arguments):
        domain = arg.ufl_function_space().ufl_domain()
        try:
            integral_type = domain_integral_type_map[domain]
        except KeyError:
            # An unsplit argument (e.g. a mixed-space patch argument) reports
            # its domain as a MeshSequence rather than a single mesh: every
            # mesh it sequences is the same iteration, so they must agree.
            if not isinstance(domain, MeshSequence):
                raise
            integral_type, = {domain_integral_type_map[m] for m in domain.meshes}
        if integral_type is None:
            raise RuntimeError(f"Can not determine integral_type on {arg}")
        if integral_type.startswith("interior_facet"):
            rs_tuples.append((0, 1))
            c_shape[arg_num] *= 2
        else:
            rs_tuples.append((0, ))
    slicez = [[slice(r * s, (r + 1) * s)
               for r, s in zip(restrictions, u_shape)]
              for restrictions in product(*rs_tuples)]
    varexp = gem.Variable("A", tuple(c_shape))
    expressions = [expression(gem.view(varexp, *slices)) for slices in slicez]
    return tuple(prune(expressions))
