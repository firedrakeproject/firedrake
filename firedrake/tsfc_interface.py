"""
Provides the interface to TSFC for compiling a form, and
transforms the TSFC-generated code to make it suitable for
passing to the backends.

"""
from os import path, environ, getuid, makedirs
import tempfile
import collections

import ufl
import finat.ufl
from ufl import Form, ZeroBaseForm
from ufl.measure import facet_integral_types, ridge_integral_types, point_integral_types
from .ufl_expr import extract_domains

from tsfc import compile_form as original_tsfc_compile_form
from tsfc.parameters import PARAMETERS as tsfc_default_parameters
from tsfc.ufl_utils import extract_firedrake_constants
from tsfc.kernel_interface.firedrake_loopy import ActiveDomainNumbers

import pyop3 as op3
from pyop3.cache import memory_and_disk_cache, default_parallel_hashkey
from pyop3.constants import Intent
from pyop3.mpi import COMM_SELF, COMM_WORLD

from firedrake.formmanipulation import split_form
from firedrake.mesh import MeshGeometry
from firedrake.parameters import parameters as default_parameters
from firedrake.petsc import PETSc
from firedrake import utils

# Set TSFC default scalar type at load time
tsfc_default_parameters["scalar_type"] = utils.ScalarType
tsfc_default_parameters["scalar_type_c"] = utils.ScalarType_c


KernelInfo = collections.namedtuple("KernelInfo",
                                    ["kernel",
                                     "integral_type",
                                     "subdomain_id",
                                     "domain_number",
                                     "active_domain_numbers",
                                     "coefficient_numbers",
                                     "constant_numbers",
                                     "needs_cell_facets",
                                     "arguments",
                                     "events"])


_cachedir = environ.get(
    'FIREDRAKE_TSFC_KERNEL_CACHE_DIR',
    path.join(tempfile.gettempdir(), f'firedrake-tsfc-kernel-cache-uid{getuid()}')
)


def tsfc_compile_form_hashkey(form, prefix, parameters, dont_split_numbers, diagonal, return_increments):
    return default_parallel_hashkey(
        form.signature(),
        prefix,
        utils.tuplify(parameters),
        dont_split_numbers,
        diagonal,
        return_increments,
    )


def _compile_form_comm(form, *args, **kwargs):
    domains = form.ufl_domains()
    if not domains:
        if form.empty():
            return COMM_SELF
        raise ValueError("Cannot determine a communicator for a non-empty form without a domain.")
    return domains[0].comm


# Decorate the original tsfc.compile_form with a cache
tsfc_compile_form = memory_and_disk_cache(
    hashkey=tsfc_compile_form_hashkey,
    get_comm=_compile_form_comm,
    cachedir=_cachedir
)(original_tsfc_compile_form)


class TSFCKernel:
    def __init__(
        self,
        form,
        name,
        parameters,
        domain_number_map,
        coefficient_numbers,
        constant_numbers,
        dont_split_numbers,
        access=op3.INC,
        diagonal=False
    ):
        """A wrapper object for one or more TSFC kernels compiled from a given :class:`~ufl.classes.Form`.

        Parameters
        ----------
        form : ufl.classes.Form
            The :class:`~ufl.classes.Form` from which to compile the kernels.
        name : str
            A prefix to be applied to the compiled kernel names. This is primarily useful for debugging.
        parameters : dict
            A dict of parameters to pass to the form compiler.
        domain_number_map : dict
            Map from domain numbers in the provided (split) form to domain numbers in the original form.
        coefficient_numbers : dict
            Map from coefficient numbers in the provided (split) form to coefficient numbers in the original form.
        constant_numbers : dict
            Map from local constant numbers in the provided (split) form to constant numbers in the original form.
        dont_split_numbers : tuple
            Block-local coefficient numbers of coefficients that are not to be split into components by form compiler.
        access : pyop3.constants.Intent
            The access descriptor of the output tensor.
        diagonal : bool
            If assembling a matrix is it diagonal?

        """
        tree = tsfc_compile_form(form, prefix=name, parameters=parameters,
                                 dont_split_numbers=dont_split_numbers,
                                 diagonal=diagonal,
                                 return_increments=(access == op3.INC))
        kernels = []
        for kernel in tree:
            domain_number = domain_number_map[kernel.domain_number]
            active_domain_numbers = ActiveDomainNumbers(*(tuple(domain_number_map[dn] for dn in dn_tuple) for dn_tuple in kernel.active_domain_numbers))
            # Individual kernels do not have to use all of the coefficients
            # provided by the (split) form. Here we combine the numberings
            # of (kernel coefficients -> split form coefficients) and
            # (split form coefficients -> original form coefficients) to give
            # the map (kernel coefficients -> original form coefficients).
            coefficient_numbers_per_kernel = tuple(
                (coefficient_numbers[index], subindices)
                for index, subindices in kernel.coefficient_numbers
            )
            # Constants from the split form are currently passed to all of
            # the kernels so the numbering is trivial.
            constant_numbers_per_kernel = constant_numbers

            events = (kernel.event,)

            ast = kernel.ast
            if parameters.get("add_likwid_markers", False):
                from pyop3.compile.transform import add_likwid_markers

                ep = add_likwid_markers(ast.default_entrypoint)
                ast = ast.with_kernel(ep)
            ast = ast.with_entrypoints(kernel.name)

            libraries = (op3.cc.LIBPETSC,) if kernel.needs_petsc else ()
            pyop3_kernel = as_pyop3_local_kernel(ast, len(kernel.arguments), access=access, libraries=libraries)
            kernels.append(KernelInfo(kernel=pyop3_kernel,
                                      integral_type=kernel.integral_type,
                                      subdomain_id=kernel.subdomain_id,
                                      domain_number=domain_number,
                                      active_domain_numbers=active_domain_numbers,
                                      coefficient_numbers=coefficient_numbers_per_kernel,
                                      constant_numbers=constant_numbers_per_kernel,
                                      needs_cell_facets=False,
                                      arguments=kernel.arguments,
                                      events=events))
        self.kernels = tuple(kernels)


SplitKernel = collections.namedtuple("SplitKernel", ["indices", "kinfo"])


def _entity_dimension(domain, integral_type):
    """Return the dimension of the mesh entities an integral is over."""
    tdim = domain.topological_dimension
    if integral_type.startswith(facet_integral_types):
        return tdim - 1
    if integral_type in ridge_integral_types:
        return tdim - 2
    if integral_type in point_integral_types:
        return 0
    return tdim


def _resolve_subdomain_names(form):
    if not isinstance(form, Form):
        return form

    integrals = []
    changed = False
    for integral in form.integrals():
        domain = integral.ufl_domain()
        if isinstance(domain, MeshGeometry):
            dim = _entity_dimension(domain, integral.integral_type())
            subdomain_id = integral.subdomain_id()
            new_subdomain_id = domain.parse_subdomain_id(dim, subdomain_id)
            if new_subdomain_id != subdomain_id:
                integral = integral.reconstruct(subdomain_id=new_subdomain_id)
                changed = True
        integrals.append(integral)
    return Form(integrals) if changed else form


def _compile_form_hashkey(form, name, parameters=None, split=True, dont_split=(), diagonal=False, access=op3.INC):
    return (
        form.signature(),
        name,
        utils.tuplify(parameters),
        split,
        _make_dont_split_numbers(dont_split, form),
        diagonal,
        access,
    )


def compile_form(form, name, parameters=None, split=True, dont_split=(), diagonal=False, access=op3.INC):
    """Compile a form using TSFC.

    Parameters
    ----------
    form : ufl.classes.Form
        The :class:`~ufl.classes.Form` to compile.
    name : str
        A prefix for the generated kernel functions.
    parameters : dict
        Optional dict of parameters to pass to the form
        compiler. If not provided, parameters are read from the
        ``form_compiler`` slot of the Firedrake
        :data:`~.parameters` dictionary (which see).
    split : bool
        If ``False``, then don't split mixed forms.
    dont_split : tuple
        Coefficients that are not to be split into components by form compiler.
    diagonal : bool
        If assembling a matrix is it diagonal?
    access : pyop3.constants.Intent
        The access descriptor of the output tensor.

    Returns
    -------
    tuple of SplitKernel
        A tuple of split kernels, each of which contains the local indices and
        the TSFC kernel information for one form component.

    Notes
    ----
    ``needs_orientations`` indicates whether the form requires cell
    orientation information (for correctly pulling back to reference
    elements on embedded manifolds).

    The coordinates are extracted from the domain of the integral (a
    :func:`.Mesh`)

    """

    # Check that we get a Form
    if not isinstance(form, (Form, ZeroBaseForm, ufl.Interpolate)):
        raise RuntimeError(f"Unable to convert object to a UFL form: {form!r}")
    # Resolve subdomain names before the cache lookup, so that the cache key
    # reflects the integer subdomain ids the names currently map to
    form = _resolve_subdomain_names(form)
    return _compile_form(form, name, parameters=parameters, split=split,
                         dont_split=dont_split, diagonal=diagonal, access=access)


@PETSc.Log.EventDecorator()
@memory_and_disk_cache(
    hashkey=_compile_form_hashkey,
    get_comm=_compile_form_comm,
    cachedir=_cachedir
)
@PETSc.Log.EventDecorator()
def _compile_form(form, name, parameters=None, split=True, dont_split=(), diagonal=False, access=op3.INC):
    if parameters is None:
        parameters = default_parameters["form_compiler"].copy()
    else:
        # Override defaults with user-specified values
        _ = parameters
        parameters = default_parameters["form_compiler"].copy()
        parameters.update(_)

    kernels = []
    numbering = form.terminal_numbering()
    all_meshes = extract_domains(form)
    if split:
        iterable = split_form(form, diagonal=diagonal)
    else:
        nargs = len(form.arguments())
        if diagonal:
            assert nargs == 2
            nargs = 1
        iterable = ([(None, )*nargs, form], )
    for idx, f in iterable:
        if isinstance(f, ZeroBaseForm) or f.empty():
            # If we're assembling the R space component of a mixed argument,
            # and that component doesn't actually appear in the form then we
            # have an empty form, which we should not attempt to assemble.
            continue
        # Map local domain/coefficient/constant numbers (as seen inside the
        # compiler) to the global coefficient/constant numbers
        meshes = extract_domains(f)
        domain_number_map = tuple(all_meshes.index(m) for m in meshes)
        coefficient_numbers = tuple(
            numbering[c] for c in f.coefficients()
        )
        constant_numbers = tuple(
            numbering[c] for c in extract_firedrake_constants(f)
        )
        dont_split_numbers = _make_dont_split_numbers(dont_split, f)
        prefix = name + "".join(map(str, (i for i in idx if i is not None)))
        tsfc_kernel = TSFCKernel(
            f,
            prefix,
            parameters,
            domain_number_map,
            coefficient_numbers,
            constant_numbers,
            dont_split_numbers,
            access,
            diagonal,
        )
        for kinfo in tsfc_kernel.kernels:
            kernels.append(SplitKernel(idx, kinfo))

    kernels = tuple(kernels)
    return kernels


def clear_cache(comm=None):
    """Clear the Firedrake TSFC kernel cache."""
    comm = comm or COMM_WORLD
    if comm.rank == 0:
        import shutil
        shutil.rmtree(_cachedir, ignore_errors=True)
        _ensure_cachedir(comm=comm)


def _ensure_cachedir(comm=None):
    """Ensure that the TSFC kernel cache directory exists."""
    comm = comm or COMM_WORLD
    if comm.rank == 0:
        makedirs(_cachedir, exist_ok=True)


def gather_integer_subdomain_ids(knls):
    """Gather a dict of all integer subdomain IDs per integral type per domain.

    This is needed to correctly interpret the ``"otherwise"`` subdomain ID.

    :arg knls: Iterable of :class:`SplitKernel` objects.
    """
    all_integer_subdomain_ids = collections.defaultdict(lambda: collections.defaultdict(set))
    for _, kinfo in knls:
        for subdomain_id in kinfo.subdomain_id:
            if subdomain_id != "otherwise":
                all_integer_subdomain_ids[kinfo.domain_number][kinfo.integral_type].add(subdomain_id)

    for domain_number, integral_type_subdomain_ids_dict in all_integer_subdomain_ids.items():
        for integral_type, subdomain_ids in integral_type_subdomain_ids_dict.items():
            all_integer_subdomain_ids[domain_number][integral_type] = tuple(sorted(subdomain_ids))
    return all_integer_subdomain_ids


def as_pyop3_local_kernel(
    ast,
    nargs: int,
    access: Intent = op3.INC,
    *,
    libraries: tuple[op3.cc.Library, ...] = (),
) -> op3.Function:
    """Convert a TSFC kernel to a pyop3 function.

    Parameters
    ----------
    ast
        The kernel code, for example a loopy kernel.
    nargs
        The number of arguments that the kernel expects.
    access : pyop3.constants.Intent
        The access descriptor of the first kernel argument. The other
        arguments are read-only.
    libraries
        The libraries that the kernel is compiled and linked against.

    Returns
    -------
    pyop3.insn.base.Function
        The pyop3 function that calls the kernel.

    """
    accesses = tuple([access] + [op3.READ]*(nargs-1))
    return op3.Function(ast, accesses, libraries=libraries)


def extract_numbered_coefficients(expr, numbers):
    """Return expression coefficients specified by a numbering.

    :arg expr: A UFL expression.
    :arg numbers: Iterable of indices used for selecting the correct coefficients
        from ``expr``.
    :returns: A list of UFL coefficients.
    """
    orig_coefficients = ufl.algorithms.extract_coefficients(expr)
    coefficients = []
    for coeff in (orig_coefficients[i] for i in numbers):
        if type(coeff.ufl_element()) == finat.ufl.MixedElement:
            coefficients.extend(coeff.subfunctions)
        else:
            coefficients.append(coeff)
    return coefficients


def _make_dont_split_numbers(dont_split, form):
    return tuple(
        sorted(
            form.coefficients().index(c)
            for c in dont_split
            if c in form.coefficients()
        )
    )
