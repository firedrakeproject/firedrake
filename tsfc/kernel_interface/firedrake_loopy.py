import numpy
from collections import namedtuple, OrderedDict
from typing import Any

from ufl import Coefficient, FunctionSpace
from ufl.domain import AbstractDomain, MeshSequence

from finat.ufl import FiniteElement

import gem

import loopy as lp

from tsfc import kernel_args
from tsfc.flop_count import count_flops
from finat.element_factory import as_fiat_cell, create_element
from tsfc.kernel_interface.common import KernelBuilderBase as _KernelBuilderBase, KernelBuilderMixin, get_index_names, check_requirements, prepare_coefficient, prepare_arguments, prepare_constant, lower_integral_type
from tsfc.loopy import generate as generate_loopy


ActiveDomainNumbers = namedtuple('ActiveDomainNumbers', ['coordinates',
                                                         'cell_orientations',
                                                         'cell_sizes',
                                                         'exterior_facets',
                                                         'interior_facets',
                                                         'orientations_cell',
                                                         'orientations_exterior_facet',
                                                         'orientations_interior_facet'])
ActiveDomainNumbers.__doc__ = """
    Active domain numbers collected for each key.

    """


class Kernel:
    __slots__ = ("ast", "arguments", "integral_type", "subdomain_id",
                 "domain_number", "active_domain_numbers", "tabulations",
                 "coefficient_numbers", "name", "flop_count", "event",
                 "__weakref__")
    """A compiled Kernel object.

    :kwarg ast: The loopy kernel object.
    :kwarg integral_type: The type of integral.
    :kwarg subdomain_id: What is the subdomain id for this kernel.
    :kwarg domain_number: Which domain number in the original form
        does this kernel correspond to (can be used to index into
        original_form.ufl_domains() to get the correct domain).
    :kwarg coefficient_numbers: A list of which coefficients from the
        form the kernel needs.
    :kwarg tabulations: The runtime tabulations this kernel requires
    :kwarg name: The name of this kernel.
    :kwarg flop_count: Estimated total flops for this kernel.
    :kwarg event: name for logging event
    """
    def __init__(self, ast=None, arguments=None, integral_type=None,
                 subdomain_id=None, domain_number=None, active_domain_numbers=None,
                 coefficient_numbers=(),
                 tabulations=None,
                 flop_count=0,
                 name=None,
                 event=None):
        # Defaults
        self.ast = ast
        self.arguments = arguments
        self.integral_type = integral_type
        self.domain_number = domain_number
        self.active_domain_numbers = active_domain_numbers
        self.subdomain_id = subdomain_id
        self.coefficient_numbers = coefficient_numbers
        self.tabulations = tabulations
        self.flop_count = flop_count
        self.name = name
        self.event = event

    def _has_argument(self, argument_type) -> bool:
        return any(isinstance(arg, argument_type) for arg in self.arguments or ())

    @property
    def needs_external_coords(self) -> bool:
        """Whether the kernel expects coordinates from the caller."""
        return self._has_argument(kernel_args.CoordinatesKernelArg)

    @property
    def oriented(self) -> bool:
        """Whether the kernel expects cell orientations from the caller."""
        return self._has_argument(kernel_args.CellOrientationsKernelArg)

    @property
    def needs_cell_sizes(self) -> bool:
        """Whether the kernel expects cell sizes from the caller."""
        return self._has_argument(kernel_args.CellSizesKernelArg)

    @property
    def needs_petsc(self) -> bool:
        """Whether the kernel requires PETSc to record a log event."""
        return self.event is not None


class KernelBuilderBase(_KernelBuilderBase):
    r"""
    An instance of KernelBuilderBase.
    """

    def __init__(self, scalar_type):
        super().__init__(scalar_type=scalar_type)

    def _coefficient(self, coefficient, name):
        r"""
        Prepare a coefficient. Adds glue code for the coefficient
        and adds the coefficient to the coefficient map.

        Parameters
        ----------
        coefficient : ufl.coefficient.Coefficient
            :class:`ufl.Coefficient`.
        name : str
            Coefficient name.

        Returns
        -------
        gem.node.Node
            GEM expression representing the coefficient.
        """
        expr = prepare_coefficient(coefficient, name, self._domain_integral_type_map)
        self.coefficient_map[coefficient] = expr
        return expr

    def set_coordinates(self, domains):
        """Set coordinates for each domain.

        Parameters
        ----------
        domains : list or tuple
            All domains in the form.

        """
        # Create a fake coordinate coefficient for a domain.
        for i, domain in enumerate(domains):
            if isinstance(domain, MeshSequence):
                raise RuntimeError("Found a MeshSequence")
            f = Coefficient(FunctionSpace(domain, domain.ufl_coordinate_element()))
            self.domain_coordinate[domain] = f
            self._coefficient(f, f"coords_{i}")

    def set_cell_orientations(self, domains):
        """Set cell orientations for each domain.

        Parameters
        ----------
        domains : list or tuple
            All domains in the form.

        """
        self._cell_orientations = {}
        kernel_arg_type = kernel_args.CellOrientationsKernelArg
        for i, domain in enumerate(domains):
            integral_type = self._domain_integral_type_map[domain]
            if integral_type is None:
                # See comment in prepare_coefficient.
                self._cell_orientations[domain] = (None, None)
            elif integral_type.startswith("interior_facet"):
                cell_orientations = gem.Variable(f"cell_orientations_{i}", (2,), dtype=gem.uint_type)
                self._cell_orientations[domain] = ((gem.Indexed(cell_orientations, (0,)),
                                                   gem.Indexed(cell_orientations, (1,))), kernel_arg_type)
            else:
                cell_orientations = gem.Variable(f"cell_orientations_{i}", (1,), dtype=gem.uint_type)
                self._cell_orientations[domain] = ((gem.Indexed(cell_orientations, (0,)),), kernel_arg_type)

    def set_cell_sizes(self, domains):
        """Setup a fake coefficient for "cell sizes" for each domain.

        This is required for scaling of derivative basis functions on
        physically mapped elements (Argyris, Bell, etc...).  We need a
        measure of the mesh size around each vertex (hence this lives
        in P1).

        A domain of topological dimension 0 gets a ``(None, None)`` entry:
        every domain must keep its slot, since the active domain numbers
        index this dict positionally.

        Parameters
        ----------
        domains : list or tuple
            All domains in the form.

        """
        self._cell_sizes = {}
        for i, domain in enumerate(domains):
            if domain.ufl_cell().topological_dimension > 0:
                # Can't create P1 since only P0 is a valid finite element if
                # topological_dimension is 0 and the concept of "cell size"
                # is not useful for a vertex.
                f = Coefficient(FunctionSpace(domain, FiniteElement("P", domain.ufl_cell(), 1)))
                expr = prepare_coefficient(f, f"cell_sizes_{i}", self._domain_integral_type_map)
                self._cell_sizes[domain] = (expr, kernel_args.CellSizesKernelArg)
            else:
                self._cell_sizes[domain] = (None, None)

    def create_element(self, element, **kwargs):
        """Create a FInAT element (suitable for tabulating with) given
        a UFL element."""
        return create_element(element, **kwargs)

    def generate_arg_from_variable(self, var, dtype=None):
        r"""
        Generate kernel arg from a :class:`gem.gem.Variable`.

        Parameters
        ----------
        var : gem.gem.Variable
            A :class:`gem.gem.Variable`.
        dtype : :data:`numpy.typing.DTypeLike`
            Dtype of the kernel arg.

        Returns
        -------
        loopy.ArrayArg
            Kernel arg.
        """
        return lp.GlobalArg(var.name, dtype=dtype or self.scalar_type, shape=var.shape)

    def generate_arg_from_expression(self, expr, dtype=None):
        r"""
        Generate kernel arg from gem expression(s).

        Parameters
        ----------
        expr : gem.node.Node
            Gem expression(s) representing a coefficient or the output tensor.
        dtype : :data:`numpy.typing.DTypeLike`
            Dtype of the kernel arg.

        Returns
        -------
        loopy.ArrayArg
            Kernel arg.
        """
        var, = gem.extract_type(expr if isinstance(expr, tuple) else (expr, ), gem.Variable)
        return self.generate_arg_from_variable(var, dtype=dtype or self.scalar_type)


class KernelBuilder(KernelBuilderBase, KernelBuilderMixin):
    r"""
    Helper class for building a :class:`Kernel` object.
    """

    def __init__(self, integral_data_info, scalar_type,
                 diagonal=False):
        super(KernelBuilder, self).__init__(scalar_type)
        self.fem_scalar_type = scalar_type
        self.diagonal = diagonal
        self.local_tensor = None
        self.coefficient_number_index_map = OrderedDict()
        self.integral_data_info = integral_data_info
        self.coefficient_split = integral_data_info.coefficient_split
        self._domain_integral_type_map = integral_data_info.domain_integral_type_map
        self.set_arguments()
        domains = tuple(integral_data_info.domain_integral_type_map)
        self.set_entity_numbers(domains)
        self.set_entity_orientations(domains)

    def set_arguments(self):
        """Process arguments."""
        arguments = self.integral_data_info.arguments
        argument_multiindices = tuple(create_element(arg.ufl_element()).get_indices()
                                      for arg in arguments)
        if self.diagonal:
            # Error checking occurs in the builder constructor.
            # Diagonal assembly is obtained by using the test indices for
            # the trial space as well.
            a, _ = argument_multiindices
            argument_multiindices = (a, a)
        return_variables = prepare_arguments(arguments,
                                             argument_multiindices,
                                             self.integral_data_info.domain_integral_type_map,
                                             diagonal=self.diagonal)
        self.return_variables = return_variables
        self.argument_multiindices = argument_multiindices

    def set_entity_numbers(self, domains):
        """Set entity numbers for each domain.

        Parameters
        ----------
        domains : list or tuple
            All domains in the form.

        """
        self._entity_numbers: \
            dict[AbstractDomain, dict[str | None, gem.Node | None]] = {}
        self._entity_ids = {}
        for i, domain in enumerate(domains):
            fiat_cell = as_fiat_cell(domain.ufl_cell())
            integral_type = self.integral_data_info.domain_integral_type_map[domain]
            if integral_type is None:
                # Set placeholder for unused domain.
                entity_ids = None
            else:
                _, entity_ids = lower_integral_type(fiat_cell, integral_type)
            self._entity_ids[domain] = entity_ids
            if integral_type in ['exterior_facet', 'exterior_facet_vert']:
                facet = gem.Variable(f'facet_{i}', (1,), dtype=gem.uint_type)
                self._entity_numbers[domain] = {None: gem.VariableIndex(gem.Indexed(facet, (0,))), }
            elif integral_type in ['interior_facet', 'interior_facet_vert']:
                facet = gem.Variable(f'facet_{i}', (2,), dtype=gem.uint_type)
                self._entity_numbers[domain] = {
                    '+': gem.VariableIndex(gem.Indexed(facet, (0,))),
                    '-': gem.VariableIndex(gem.Indexed(facet, (1,)))
                }
            elif integral_type == 'interior_facet_horiz':
                self._entity_numbers[domain] = {'+': 1, '-': 0}
            else:
                self._entity_numbers[domain] = {None: None}

    def set_entity_orientations(self, domains):
        """Set entity orientations for each domain.

        Parameters
        ----------
        domains : list or tuple
            All domains in the form.

        """
        self._entity_orientations: dict[Any, dict[str | None, Any]] = {}
        for i, domain in enumerate(domains):
            integral_type = self.integral_data_info.domain_integral_type_map[domain]
            variable_name = f"entity_orientations_{i}"
            if integral_type in ['exterior_facet', 'exterior_facet_vert']:
                o = gem.Variable(variable_name, (1,), dtype=gem.uint_type)
                self._entity_orientations[domain] = {None: gem.OrientationVariableIndex(gem.Indexed(o, (0,))), }
            elif integral_type in ['interior_facet', 'interior_facet_vert']:
                o = gem.Variable(variable_name, (2,), dtype=gem.uint_type)
                self._entity_orientations[domain] = {
                    '+': gem.OrientationVariableIndex(gem.Indexed(o, (0,))),
                    '-': gem.OrientationVariableIndex(gem.Indexed(o, (1,)))
                }
            elif integral_type == 'interior_facet_horiz':
                o = gem.Variable(variable_name, (1,), dtype=gem.uint_type)  # base mesh entity orientation
                self._entity_orientations[domain] = {
                    '+': gem.OrientationVariableIndex(gem.Indexed(o, (0,))),
                    '-': gem.OrientationVariableIndex(gem.Indexed(o, (0,)))
                }
            else:
                o = gem.Variable(variable_name, (1,), dtype=gem.uint_type)
                self._entity_orientations[domain] = {None: gem.OrientationVariableIndex(gem.Indexed(o, (0,))), }

    def set_coefficients(self):
        """Prepare the coefficients of the form."""
        info = self.integral_data_info
        k = 0
        for n, coeff in enumerate(info.coefficients):
            if coeff in info.coefficient_split:
                for i, c in enumerate(info.coefficient_split[coeff]):
                    self.coefficient_number_index_map[c] = (n, i)
                    self._coefficient(c, f"w_{k}")
                    k += 1
            else:
                self.coefficient_number_index_map[coeff] = (n, 0)
                self._coefficient(coeff, f"w_{k}")
                k += 1

    def set_constants(self, constants):
        for i, const in enumerate(constants):
            gemexpr = prepare_constant(const, i)
            self.constant_map[const] = gemexpr

    def register_requirements(self, ir):
        """Inspect what is referenced by the IR that needs to be
        provided by the kernel interface."""
        return check_requirements(ir)

    def construct_kernel(self, name, ctx, backend="loopy", log=False, return_increments=True):
        r"""
        Construct a fully built :class:`Kernel`.

        This function contains the logic for building the argument
        list for assembly kernels.

        Parameters
        ----------
        name : str
            Kernel name.
        ctx : object
            Kernel builder context to get impero_c from.
        backend : str
            The code generation backend, ``"loopy"`` or ``"gem"``. The GEM backend
            takes the GEM assignments instead of a Loopy kernel.
        log : bool
            Bool if the Kernel should be profiled with Log events.
        return_increments : bool
            Does codegen for Return nodes increment the output argument, or assign to it?

        Returns
        -------
        tsfc.kernel_interface.firedrake_loopy.Kernel
            :class:`Kernel` object.
        """
        assert backend in {"loopy", "gem"}
        to_impero = backend == "loopy"

        impero_c, _, _, tabulations, active_variables = self.compile_gem(
            ctx, return_increments=return_increments, to_impero=to_impero
        )
        if impero_c is None:
            return self.construct_empty_kernel(name)
        info = self.integral_data_info
        # In the following funargs are only generated
        # for gem expressions that are actually used;
        # see `generate_arg_from_expression()` method.
        # Specifically, funargs are not generated for
        # unused components of mixed coefficients.
        # Problem solving environment, such as Firedrake,
        # will know which components have been included
        # in the list of kernel arguments by investigating
        # `Kernel.coefficient_numbers`.
        # Add return arg
        funarg = self.generate_arg_from_expression(self.return_variables)
        args = [kernel_args.OutputKernelArg(funarg)]
        active_domain_numbers_coordinates, args_ = self.make_active_domain_numbers(
            {
                d: (self.coefficient_map[c], kernel_args.CoordinatesKernelArg)
                for d, c in self.domain_coordinate.items()
            },
            active_variables,
        )
        args.extend(args_)
        active_domain_numbers_cell_orientations, args_ = self.make_active_domain_numbers(self._cell_orientations,
                                                                                         active_variables,
                                                                                         dtype=numpy.int32)
        args.extend(args_)
        active_domain_numbers_cell_sizes, args_ = self.make_active_domain_numbers(self._cell_sizes,
                                                                                  active_variables)
        args.extend(args_)
        coefficient_indices = OrderedDict()
        for coeff, (number, index) in self.coefficient_number_index_map.items():
            a = coefficient_indices.setdefault(number, [])
            expr = self.coefficient_map[coeff]
            if expr is None:
                # See comment in prepare_coefficient.
                continue
            var, = gem.extract_type(expr if isinstance(expr, tuple) else (expr, ), gem.Variable)
            if var in active_variables:
                funarg = self.generate_arg_from_expression(expr)
                args.append(kernel_args.CoefficientKernelArg(funarg))
                a.append(index)
        for gemexpr in self.constant_map.values():
            funarg = self.generate_arg_from_expression(gemexpr)
            args.append(kernel_args.ConstantKernelArg(funarg))
        coefficient_indices = tuple(tuple(v) for v in coefficient_indices.values())
        assert len(coefficient_indices) == len(info.coefficient_numbers)

        ext_dict: dict[AbstractDomain, tuple] = {}
        for domain, expr in self._entity_numbers.items():
            integral_type = info.domain_integral_type_map[domain]
            if integral_type == "exterior_facet":
                ext_dict[domain] = (expr[None].expression, kernel_args.ExteriorFacetKernelArg)
            elif integral_type == "exterior_facet_vert":
                ext_dict[domain] = (expr[None].expression, kernel_args.ExteriorFacetVertKernelArg)
            else:
                ext_dict[domain] = (None, None)
        active_domain_numbers_exterior_facets, args_ = self.make_active_domain_numbers(
            ext_dict,
            active_variables,
            dtype=numpy.uint32,
        )
        args.extend(args_)

        int_dict: dict[AbstractDomain, tuple] = {}
        for domain, expr in self._entity_numbers.items():
            integral_type = info.domain_integral_type_map[domain]
            if integral_type == "interior_facet":
                int_dict[domain] = (expr['+'].expression, kernel_args.InteriorFacetKernelArg)
            elif integral_type == "interior_facet_vert":
                int_dict[domain] = (expr['+'].expression, kernel_args.InteriorFacetVertKernelArg)
            else:
                int_dict[domain] = (None, None)
        active_domain_numbers_interior_facets, args_ = self.make_active_domain_numbers(
            int_dict,
            active_variables,
            dtype=numpy.uint32,
        )
        args.extend(args_)
        cell_dict = {}
        for domain, expr in self._entity_orientations.items():
            integral_type = info.domain_integral_type_map[domain]
            cell_dict[domain] = (expr[None].expression, kernel_args.OrientationsCellKernelArg) if integral_type == "cell" else (None, None)
        active_domain_numbers_orientations_cell, args_ = self.make_active_domain_numbers(
            cell_dict,
            active_variables,
            dtype=gem.uint_type,
        )
        args.extend(args_)
        ext_dict = {}
        for domain, expr in self._entity_orientations.items():
            integral_type = info.domain_integral_type_map[domain]
            ext_dict[domain] = (expr[None].expression, kernel_args.OrientationsExteriorFacetKernelArg) if integral_type in ["exterior_facet", "exterior_facet_vert"] else (None, None)
        active_domain_numbers_orientations_exterior_facet, args_ = self.make_active_domain_numbers(
            ext_dict,
            active_variables,
            dtype=gem.uint_type,
        )
        args.extend(args_)
        int_dict = {}
        for domain, expr in self._entity_orientations.items():
            integral_type = info.domain_integral_type_map[domain]
            int_dict[domain] = (expr['+'].expression, kernel_args.OrientationsInteriorFacetKernelArg) if integral_type in ["interior_facet", "interior_facet_vert", "interior_facet_horiz"] else (None, None)
        active_domain_numbers_orientations_interior_facet, args_ = self.make_active_domain_numbers(
            int_dict,
            active_variables,
            dtype=gem.uint_type,
        )
        args.extend(args_)
        for name_, shape in tabulations:
            tab_loopy_arg = lp.GlobalArg(name_, dtype=self.scalar_type, shape=shape)
            args.append(kernel_args.TabulationKernelArg(tab_loopy_arg))
        index_names = get_index_names(ctx['quadrature_indices'], self.argument_multiindices, ctx['index_cache'])
        if to_impero:
            ast, event_name = generate_loopy(impero_c, [arg.loopy_arg for arg in args],
                                             self.scalar_type, name, index_names, log=log,
                                             return_increments=return_increments)
            flop_count = count_flops(impero_c)  # Estimated total flops for this kernel.
        else:
            ast = impero_c
            event_name = "ANYTHING"
            flop_count = 666
        return Kernel(ast=ast,
                      arguments=tuple(args),
                      integral_type=info.integral_type,
                      subdomain_id=info.subdomain_id,
                      domain_number=info.domain_number,
                      active_domain_numbers=ActiveDomainNumbers(
                          coordinates=tuple(active_domain_numbers_coordinates),
                          cell_orientations=tuple(active_domain_numbers_cell_orientations),
                          cell_sizes=tuple(active_domain_numbers_cell_sizes),
                          exterior_facets=tuple(active_domain_numbers_exterior_facets),
                          interior_facets=tuple(active_domain_numbers_interior_facets),
                          orientations_cell=tuple(active_domain_numbers_orientations_cell),
                          orientations_exterior_facet=tuple(active_domain_numbers_orientations_exterior_facet),
                          orientations_interior_facet=tuple(active_domain_numbers_orientations_interior_facet),
                      ),
                      coefficient_numbers=tuple(zip(info.coefficient_numbers, coefficient_indices)),
                      tabulations=tabulations,
                      flop_count=flop_count,
                      name=name,
                      event=event_name)

    def construct_empty_kernel(self, name):
        r"""
        Return None, since Firedrake needs no empty kernels.

        Parameters
        ----------
        name : str
            Function name.

        Returns
        -------
        None
            None.
        """
        return None

    def make_active_domain_numbers(self, domain_expr_dict, active_variables, dtype=None):
        """Make active domain numbers.

        Parameters
        ----------
        domain_expr_dict : dict
            Map from domains to expressions; must be ordered as extract_domains(form).
        active_variables : tuple
            Active variables in the DAG.
        kernel_arg_type : KernelArg
            Type of `KernelArg`.
        dtype : numpy.dtype
            dtype.

        Returns
        -------
        tuple
            Tuple of active domain numbers and corresponding kernel args.

        """
        active_dns = []
        args = []
        for i, (expr, kernel_arg_type) in enumerate(domain_expr_dict.values()):
            if expr is None:
                continue

            var, = gem.extract_type(expr if isinstance(expr, tuple) else (expr,), gem.Variable)
            if var in active_variables:
                funarg = self.generate_arg_from_expression(expr, dtype=dtype)
                args.append(kernel_arg_type(funarg))
                active_dns.append(i)
        return tuple(active_dns), tuple(args)
