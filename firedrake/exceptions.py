from tsfc.exceptions import MismatchingDomainError  # noqa: F401


class FiredrakeException(Exception):
    """Base class for all Firedrake exceptions."""


class ConvergenceError(FiredrakeException):
    """Error raised when a solver fails to converge."""


class DofNotDefinedError(FiredrakeException):
    r"""Raised when attempting to interpolate across function spaces where the
    target function space contains degrees of freedom (i.e. nodes) which cannot
    be defined in the source function space. This typically occurs when the
    target mesh covers a larger domain than the source mesh.
    """


class DofTypeError(FiredrakeException):
    """Raised when an operation is attempted on a degree of freedom (DoF)
    type which is not supported.
    """


class VertexOnlyMeshMissingPointsError(FiredrakeException):
    """Exception raised when 1 or more points are not found by a
    :func:`~.VertexOnlyMesh` in its parent mesh.

    Attributes
    ----------
    n_missing_points
        The number of points which were not found in the parent mesh.
    """

    def __init__(self, n_missing_points: int):
        self.n_missing_points = n_missing_points

    def __str__(self):
        return (
            f"{self.n_missing_points} vertices are outside the mesh and have "
            "been removed from the VertexOnlyMesh."
        )


class MismatchingFunctionSpaceError(FiredrakeException):
    """Raised when a function space does not match the one expected, such as a
    boundary condition applied to a form whose arguments live elsewhere.
    """


class NonUniqueMeshSequenceError(FiredrakeException):
    """Raised when calling `.unique()` on a MeshSequence which contains
    non-unique meshes.
    """


class UnrecognisedDeviceError(FiredrakeException):
    """Raised when a GPU device has been initialised in PETSc that Firedrake
    does not support.
    """


class CommMismatchError(FiredrakeException):
    """Raised when MPI communicators do not include identical sets of ranks.
    """


class SerialExecutionOnlyError(FiredrakeException):
    """Raised when calling any Firedrake method that only runs in serial.
    """


class PointNotInDomainError(FiredrakeException):
    r"""Raised when attempting to evaluate a function outside its domain,
    and no fill value was given.

    Attributes: domain, point
    """

    def __init__(self, domain, point):
        self.domain = domain
        self.point = point

    def __str__(self):
        return f"Domain {self.domain} does not contain point {self.point}"


class FunctionMigrationError(FiredrakeException):
    """Raised when automatic migration of Function data between mesh topology versions fails."""


class InvalidMeshOverlapError(FiredrakeException):
    """Raised when the partition overlap of a mesh is too small for an
    operation, such as an interior facet integral in parallel.
    """
