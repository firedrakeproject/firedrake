from abc import ABCMeta, abstractmethod

__all__ = ("Limiter",)


class Limiter(object, metaclass=ABCMeta):

    r"""An abstract limiter.

    Parameters
    ----------
    space : firedrake.functionspaceimpl.WithGeometry
        FunctionSpace instance.
    """

    @abstractmethod
    def __init__(self, space):
        pass

    @abstractmethod
    def apply(self, field):
        """Recompute centroids and apply the limiter to the given field."""
        pass

    @abstractmethod
    def apply_limiter(self, field):
        """Only apply the limiting loop on the given field."""
        pass

    @abstractmethod
    def compute_bounds(self, field):
        """Only compute min and max bounds of neighbouring cells."""
        pass
