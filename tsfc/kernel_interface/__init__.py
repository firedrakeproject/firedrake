from abc import ABCMeta, abstractmethod, abstractproperty


def make_proxy_class(name, cls):
    r"""
    Construct a proxy class for a given class.

    Parameters
    ----------
    name : str
        Name of the new proxy class.
    cls : type
        The wrapee class to create a proxy for.
    """
    def __init__(self, wrapee):
        self._wrapee = wrapee

    def make_proxy_property(name):
        def getter(self):
            return getattr(self._wrapee, name)
        return property(getter)

    dct = {'__init__': __init__}
    for attr in dir(cls):
        if not attr.startswith('_'):
            dct[attr] = make_proxy_property(attr)
    return type(name, (), dct)


class KernelInterface(metaclass=ABCMeta):
    """Abstract interface for accessing the GEM expressions corresponding
    to kernel arguments."""

    @abstractmethod
    def coordinate(self, domain):
        """A function that maps :class:`ufl.Domain` to coordinate
        :class:`ufl.Coefficient`."""

    @abstractmethod
    def coefficient(self, ufl_coefficient, restriction):
        """A function that maps :class:`ufl.Coefficient` to GEM
        expressions."""

    @abstractmethod
    def coefficient_components(self, ufl_coefficient, restriction):
        """Return GEM expressions for a coefficient's stored components."""

    @abstractmethod
    def constant(self, const):
        """Return the GEM expression corresponding to the constant."""

    @abstractmethod
    def cell_orientation(self, domain, restriction):
        """Cell orientation as a GEM expression."""

    @abstractmethod
    def cell_size(self, domain, restriction):
        """Mesh cell size as a GEM expression.  Shape (nvertex, ) in FIAT vertex ordering."""

    @abstractmethod
    def entity_ids(self, domain):
        """Target indices of entity_number."""

    @abstractmethod
    def entity_number(self, domain, restriction):
        """Facet or vertex number as a GEM index."""

    @abstractmethod
    def entity_orientation(self, domain, restriction):
        """Entity orientation as a GEM index."""

    @abstractmethod
    def create_element(self, element, **kwargs):
        """Create a FInAT element (suitable for tabulating with) given
        a UFL element."""

    @abstractproperty
    def unsummed_coefficient_indices(self):
        """A set of indices that coefficient evaluation should not sum over.
        Used for macro-cell integration."""

    @abstractproperty
    def domain_integral_type_map(self):
        r"""
        Domain integral_type map.
        """


ProxyKernelInterface = make_proxy_class('ProxyKernelInterface', KernelInterface)
