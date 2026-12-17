import abc
from enum import Enum
from functools import cached_property
from collections.abc import Sequence
from typing import Iterable
from textwrap import dedent
import math
from scipy.special import factorial
import petsctools
from loopy import generate_code_v2
import pyop3 as op3
import firedrake
from firedrake.mesh import extract_mesh_topologies
from firedrake.pack import pack
from firedrake.tsfc_interface import compile_form
from firedrake.adjoint.transformed_functional import L2Cholesky
from firedrake.functionspaceimpl import WithGeometry
from firedrake.bcs import BCBase
from firedrake import (
    grad, inner, avg, action, outer,
    assemble, CellSize, FacetNormal,
    dx, dS, sqrt, Constant,
    Function, Cofunction, RieszMap,
    TrialFunction, TestFunction,
    RandomGenerator, PCG64,
    LinearVariationalProblem,
    LinearVariationalSolver,
    VertexOnlyMeshTopology,
    PETSc
)


_with_mesh_heavy_cache = op3.cache.with_heavy_caches(
    lambda self, *a, **kw: extract_mesh_topologies(self.function_space.mesh())
)


class NoiseBackendBase:
    r"""
    A base class for implementations of a mass matrix square root action
    for generating white noise samples.

    Inheriting classes implement the method from [Croci et al 2018](https://epubs.siam.org/doi/10.1137/18M1175239)

    Generating the samples on the function space :math:`V` requires the following steps:

    1. On each element generate a white noise sample :math:`z_{e}\sim\mathcal{N}(0, I)`
       over all DoFs in the element. Equivalently, generate the sample on the
       discontinuous superspace :math:`V_{d}^{*}` containing :math:`V^{*}`.
       (i.e. ``Vd.ufl_element() = BrokenElement(V.ufl_element``).

    2. Apply the Cholesky factor :math:`C_{e}` of the element-wise mass matrix :math:`M_{e}`
       to the element-wise sample (:math:`M_{e}=C_{e}C_{e}^{T}`).

    3. Assemble the element-wise samples :math:`z_{e}\in V_{d}^{*}` into the global
       sample vector :math:`z\in V^{*}`. If :math:`L` is the interpolation operator
       then :math:`z=Lz_{e}=LC_{e}z_{e}`.

    4. Optionally apply a Riesz map to :math:`z` to return a sample in :math:`V`.

    Parameters
    ----------
    V : firedrake.functionspaceimpl.WithGeometryBase
        The :func:`~.firedrake.functionspace.FunctionSpace` to generate the samples in.
    rng : ``firedrake.randomfunctiongen.Generator`` | None
        The :mod:`RandomGenerator <firedrake.randomfunctiongen>` to generate the samples
        on the discontinuous superspace.
    seed : int | None
        Seed for the :mod:`RandomGenerator <firedrake.randomfunctiongen>`.
        Ignored if ``rng`` is given.

    See Also
    --------
    Pyop3NoiseBackend
    PetscNoiseBackend
    VOMNoiseBackend
    WhiteNoiseGenerator
    """

    def __init__(self, V: WithGeometry, rng=None,
                 seed: int | None = None):
        self._V = V
        self._Vb = V.broken_space()
        self._rng = rng or RandomGenerator(PCG64(seed=seed, comm=V.comm))

    @abc.abstractmethod
    def sample(self, *, rng=None,
               tensor: Function | Cofunction | None = None,
               apply_riesz: bool = False):
        r"""
        Generate a white noise sample.

        Parameters
        ----------
        rng : firedrake.adjoint.covariance_operator.WhiteNoiseGenerator | None
            A :mod:`RandomGenerator <firedrake.randomfunctiongen>` to use for
            sampling IID vectors.  If ``None`` then ``self.rng`` is used.

        tensor : firedrake.function.Function | firedrake.cofunction.Cofunction | None
            Optional location to place the result into.

        apply_riesz : bool
            Whether to apply the L2 Riesz map to return a sample in :math:`V`.

        Returns
        -------
        firedrake.function.Function | firedrake.cofunction.Cofunction
            The white noise sample in :math:`V`.
        """
        raise NotImplementedError

    @property
    def broken_space(self):
        r"""
        Return the discontinuous superspace containing :math:`V`, ``self.function_space``.
        """
        return self._Vb

    @property
    def function_space(self):
        r"""
        Return the function space that the noise will be generated on.
        """
        return self._V

    @property
    def rng(self):
        r"""
        Return the :mod:`RandomGenerator <firedrake.randomfunctiongen>` to generate the
        IID sample on the broken function space.
        """
        return self._rng

    @cached_property
    def riesz_map(self):
        r"""
        Return a :class:`firedrake.cofunction.RieszMap` to cache the solver
        for :meth:`firedrake.cofunction.Cofunction.riesz_representation`.
        """
        return RieszMap(self.function_space, "L2", constant_jacobian=True)


class Pyop3NoiseBackend(NoiseBackendBase):
    r"""
    A pyop3 based implementation of a mass matrix square root
    for generating white noise.

    See Also
    --------
    NoiseBackendBase
    WhiteNoiseGenerator
    """
    def __init__(self, V: WithGeometry, rng=None,
                 seed: int | None = None):
        super().__init__(V, rng=rng, seed=seed)
        self._z = Function(self.broken_space)
        self._b = Cofunction(self.function_space.dual())

    @cached_property
    def cholesky_kernel(self) -> op3.Function:
        u = TrialFunction(self._V)
        v = TestFunction(self._V)
        mass = inner(u, v)*dx

        # Create mass expression, assemble and extract kernel
        mass_ker, *stuff = compile_form(mass, "mass")
        mass_code = generate_code_v2(mass_ker.kinfo.kernel.code).device_code()
        mass_code = mass_code.replace(
            "void " + mass_ker.kinfo.kernel.name,
            "static void " + mass_ker.kinfo.kernel.name)

        # Add custom code for doing Cholesky
        # decomposition and applying to broken vector
        name = mass_ker.kinfo.kernel.name
        blocksize = mass_ker.kinfo.kernel.code[name].args[0].shape[0]

        cholesky_code = dedent(
            f"""\
            char uplo[1];
            PetscBLASInt N = {blocksize}, LDA = {blocksize}, INFO = 0;
            int32_t i=0, j=0;
            uplo[0] = 'u';
            double H[{blocksize}*{blocksize}] = {{{{ 0.0 }}}};

            char trans[1];
            PetscBLASInt stride = 1;
            double scale = 1.0;
            double zero = 0.0;

            {mass_ker.kinfo.kernel.name}(H, coords);

            uplo[0] = 'u';
            LAPACKpotrf_(uplo, &N, H, &LDA, &INFO);
            for (int i = 0; i < N; i++)
                for (int j = 0; j < N; j++)
                    if (j>i)
                        H[i*N + j] = 0.0;

            trans[0] = 'T';
            BLASgemv_(trans, &N, &N, &scale, H, &LDA, z, &stride, &zero, b, &stride);
            """
        )

        return op3.Function.from_c_string(
            "apply_cholesky",
            cholesky_code,
            [
                ("z", "double", op3.READ),
                ("b", "double", op3.INC),
                ("coords", "double", op3.READ),
            ],
            preambles=[("20_mass", mass_code)],
            libraries=(*mass_ker.kinfo.kernel.compiler_options.libraries, op3.cc.LIBBLASLAPACK),
        )

    def sample(self, *, rng=None,
               tensor: Function | Cofunction | None = None,
               apply_riesz: bool = False):
        rng = rng or self.rng

        self._z.assign(rng.standard_normal(self.broken_space))
        self._b.zero()
        self._loop()
        b = self._b

        if apply_riesz:
            b = b.riesz_representation(self.riesz_map)

        if tensor:
            tensor.assign(b)
        else:
            tensor = b

        return tensor

    @cached_property
    def _loop(self) -> op3.Loop:
        mesh = self.function_space.mesh()
        return op3.loop(
            c := mesh.iter("cell"),
            self.cholesky_kernel(
                pack(self._z, c),
                pack(self._b, c),
                pack(mesh.coordinates, c),
            ),
        )


class PetscNoiseBackend(NoiseBackendBase):
    r"""
    A PETSc based implementation of a mass matrix square root action
    for generating white noise.

    See Also
    --------
    NoiseBackendBase
    WhiteNoiseGenerator
    """
    def __init__(self, V: WithGeometry, rng=None,
                 seed: int | None = None):
        super().__init__(V, rng=rng, seed=seed)
        self.cholesky = L2Cholesky(self.broken_space)
        self._zb = Function(self.broken_space)
        self.M = inner(self._zb, TestFunction(self.broken_space))*dx
        self.Cz = Cofunction(self.broken_space.dual())
        self.b = Cofunction(self.function_space.dual())

    @cached_property
    def interpolator(self):
        return firedrake.get_interpolator(firedrake.interpolate(TestFunction(self.function_space), self.Cz))

    @_with_mesh_heavy_cache
    def sample(self, *, rng=None,
               tensor: Function | Cofunction | None = None,
               apply_riesz: bool = False):
        rng = rng or self.rng

        # z
        z = rng.standard_normal(self.broken_space)
        # C z
        self._zb.assign(self.cholesky.C_T_inv_action(z))
        assemble(self.M, tensor=self.Cz)
        # L C z
        # not sure about self.b
        self.interpolator.assemble(tensor=self.b)

        if apply_riesz:
            b = self.b.riesz_representation(self.riesz_map)
        else:
            b = self.b

        if tensor:
            tensor.assign(b)
        else:
            tensor = b

        return tensor


class VOMNoiseBackend(NoiseBackendBase):
    r"""
    A mass matrix square root for generating white noise
    on a vertex only mesh.

    See Also
    --------
    NoiseBackendBase
    WhiteNoiseGenerator

    Notes
    -----
    Computationally this is a no-op because the mass matrix
    on a vertex only mesh is the identity, but we need a
    consistent interface with other white noise backends.
    """
    def sample(self, *, rng=None,
               tensor: Function | Cofunction | None = None,
               apply_riesz: bool = False):
        rng = rng or self.rng

        b = rng.standard_normal(self.function_space)

        if not apply_riesz:
            b = b.riesz_representation(self.riesz_map)

        if tensor:
            tensor.assign(b)
        else:
            tensor = b

        return tensor


class WhiteNoiseGenerator:
    r"""
    A generator of white noise samples.

    Generates samples :math:`w\in V^{*}` with
    :math:`w\sim\mathcal{N}(0, M)`, where :math:`M` is
    the mass matrix, or its Riesz representer in :math:`V`.

    Parameters
    ----------
    V : firedrake.functionspaceimpl.WithGeometryBase
        The :class:`~firedrake.functionspaceimpl.WithGeometryBase` to construct a
        white noise sample on.
    backend : type[firedrake.adjoint.covariance_operator.NoiseBackendBase]
        The backend to calculate and apply the mass matrix square root.
    rng : ``firedrake.randomfunctiongen.Generator`` | None
        Initialised random number generator to use for sampling IID vectors.
    seed : int | None
        Seed for the :mod:`RandomGenerator <firedrake.randomfunctiongen>`.
        Ignored if ``rng`` is given.

    See Also
    --------
    NoiseBackendBase
    Pyop3NoiseBackend
    PetscNoiseBackend
    VOMNoiseBackend
    CovarianceOperatorBase

    References
    ----------
    Croci, M. and Giles, M. B and Rognes, M. E. and Farrell, P. E., 2018:
    "Efficient White Noise Sampling and Coupling for Multilevel Monte Carlo
    with Nonnested Meshes". SIAM/ASA J. Uncertainty Quantification, Vol. 6,
    No. 4, pp. 1630--1655.
    https://doi.org/10.1137/18M1175239
    """

    def __init__(self, V: WithGeometry,
                 backend: NoiseBackendBase | None = None,
                 rng=None, seed: int | None = None):

        # Not all backends are valid for VOM.
        if isinstance(V.mesh().topology, VertexOnlyMeshTopology):
            backend = backend or VOMNoiseBackend(V, rng=rng, seed=seed)
            if not isinstance(backend, VOMNoiseBackend):
                raise ValueError(
                    f"Cannot use white noise backend {type(backend).__name__}"
                    " with a VertexOnlyMesh. Please use a VOMNoiseBackend.")
        else:
            backend = backend or Pyop3NoiseBackend(V, rng=rng, seed=seed)

        self.backend = backend
        self.function_space = backend.function_space
        self.rng = backend.rng

        petsctools.cite("Croci2018")

    def sample(self, *, rng=None,
               tensor: Function | Cofunction | None = None,
               apply_riesz: bool = False):
        r"""
        Generate a white noise sample.

        Parameters
        ----------
        rng : firedrake.adjoint.covariance_operator.WhiteNoiseGenerator | None
            A :mod:`RandomGenerator <firedrake.randomfunctiongen>` to use for
            sampling IID vectors.  If ``None`` then ``self.rng`` is used.

        tensor : firedrake.function.Function | firedrake.cofunction.Cofunction | None
            Optional location to place the result into.

        apply_riesz : bool
            Whether to apply the L2 Riesz map to return a sample in :math:`V`.

        Returns
        -------
        firedrake.function.Function | firedrake.cofunction.Cofunction
            The white noise sample.
        """
        return self.backend.sample(
            rng=rng, tensor=tensor, apply_riesz=apply_riesz)


# Auto-regressive function parameters

def _validate_ar_order(m: int, dim: int):
    r"""
    Validate that the requested order of autoregressive covariance
    approximation is well defined for the spatial dimension.

    Parameters
    ----------
    m : int
        Order of autoregressive function.
    dim : int
        Topological dimension of the mesh.

    Raises
    ------
    ValueError
        If the combination of (m, dim) will lead to divisions
        by zero or square roots of negative numbers.
    """
    # order restriction is different for even or odd dimensions
    min_m = int((dim+2)/2 if ((dim % 2) == 0) else (dim+1)/2)
    if m <= min_m:
        raise ValueError(
            f"Autoregressive covariance approximations in {dim}"
            f" dimensions requires m>{min_m} ({m=} was received)."
        )


def lengthscale_m(Lar: float, m: int, dim: int):
    r"""
    Return the Daley-equivalent lengthscale of an m-th order autoregressive function.

    Parameters
    ----------
    Lar : float
        Target Daley correlation lengthscale.
    m : int
        Order of autoregressive function.
    dim : int
        Topological dimension of the mesh.

    Returns
    -------
    float
        Lengthscale parameter for autoregressive function.

    Raises
    ------
    ValueError
        If the combination of (m, dim) will lead to divisions
        by zero or square roots of negative numbers.
    """
    _validate_ar_order(m, dim)
    return Lar/sqrt(2*m - dim - 2)


def lambda_m(Lar: float, m: int, dim: int):
    r"""
    Return the normalisation factor for an autoregressive function.

    Parameters
    ----------
    Lar : float
        Target Daley correlation lengthscale.
    m : int
        Order of autoregressive function.
    dim : int
        Topological dimension of the mesh.

    Returns
    -------
    float
        Normalisation coefficient for autoregressive correlation operator.

    Raises
    ------
    ValueError
        If the combination of (m, dim) will lead to divisions
        by zero or square roots of negative numbers.
    """
    _validate_ar_order(m, dim)
    L = lengthscale_m(Lar, m, dim)
    if dim == 1:
        num = (2**(2*m - 1))*factorial(m - 1)**2
        den = factorial(2*m - 2)
        return (num/den)*L
    elif dim == 2:
        return 4*math.pi*(m - 1)*(L**2)
    elif dim == 3:
        num = (2**(2*m - 1))*math.pi*(factorial(m - 2)**2)*(m - 1)
        den = factorial(2*m - 4)
        return (num/den)*(L**3)
    else:
        raise NotImplementedError(f"Not implemented for {dim=} yet")


def kappa_m(Lar: float, m: int, dim: int):
    r"""
    Return the diffusion coefficient for an autoregressive function.

    Parameters
    ----------
    Lar : float
        Target Daley correlation lengthscale.
    m : int
        Order of autoregressive function.
    dim : int
        Topological dimension of the mesh.

    Returns
    -------
    float
        Diffusion coefficient for autoregressive covariance operator.

    Raises
    ------
    ValueError
        If the combination of (m, dim) will lead to divisions
        by zero or square roots of negative numbers.
    """
    return lengthscale_m(Lar, m, dim)**2


class CovarianceOperatorBase:
    r"""
    Abstract base class for a covariance operator B.

    .. math::

        B: V^{*} \to V \quad \text{and} \quad B^{-1}: V \to V^{*}

    The covariance operators can be used to:

    - calculate weighted norms :math:`\|x\|_{B^{-1}} = x^{T}B^{-1}x`
      to account for uncertainty in optimisation methods.

    - generate samples from the normal distribution :math:`\mathcal{N}(0, B)`
      using :math:`w = B^{1/2}z` where :math:`z\sim\mathcal{N}(0, I)`.

    Inheriting classes must implement the following methods:

    - ``rng``

    - ``function_space``

    Inheriting classes may implement the following methods (at least one
    of this list must be implemented for this class to be useful):

    - ``sample``

    - ``apply_inverse``

    - ``apply_action``

    They may optionally override ``norm`` to provide a more
    efficient implementation.

    See Also
    --------
    WhiteNoiseGenerator
    AutoregressiveCovariance
    CovarianceMatCtx
    CovarianceMat
    firedrake.preconditioners.covariance.CovariancePC
    """

    @abc.abstractmethod
    def rng(self):
        r"""
        Return :class:`~.WhiteNoiseGenerator` for generating samples.
        """
        raise NotImplementedError

    @abc.abstractmethod
    def function_space(self):
        r"""
        Return the function space V that the covariance operator maps to.
        """
        raise NotImplementedError

    def sample(self, *, rng: WhiteNoiseGenerator | None = None,
               tensor: Function | None = None):
        r"""
        Sample from :math:`\mathcal{N}(0, B)` by correlating a
        white noise sample: :math:`w = B^{1/2}z`.

        Parameters
        ----------
        rng : firedrake.adjoint.covariance_operator.WhiteNoiseGenerator | None
            Generator for the white noise sample.
            If not provided then ``self.rng`` will be used.
        tensor : firedrake.function.Function | firedrake.cofunction.Cofunction | None
            Optional location to place the result into.

        Returns
        -------
        firedrake.function.Function :
            The sample.
        """
        raise NotImplementedError(
            "Need to implementation for sampling w~N(0, B), for"
            " example by calculating w=B^{1/2}z with z~N(0, I)")

    def norm(self, x: Function):
        r"""
        Return the weighted norm :math:`\|x\|_{B^{-1}} = x^{T}B^{-1}x`.

        Default implementation uses ``apply_inverse`` to first calculate
        the :class:`firedrake.cofunction.Cofunction` :math:`y = B^{-1}x`,
        then returns :math:`y(x)`.

        Inheriting classes may provide more efficient specialisations.

        Parameters
        ----------
        x : firedrake.function.Function
            The :class:`firedrake.function.Function` to take the norm of.

        Returns
        -------
        pyadjoint.adjfloat.AdjFloat
            The norm of ``x``.
        """
        return self.apply_inverse(x)(x)

    def apply_inverse(self, x: Function, *,
                      tensor: Cofunction | None = None):
        r"""
        Return :math:`y = B^{-1}x` where B is the covariance operator.
        :math:`B^{-1}: V \to V^{*}`.

        Parameters
        ----------
        x : firedrake.function.Function
            The :class:`firedrake.function.Function` to apply the inverse to.
        tensor : firedrake.function.Function | firedrake.cofunction.Cofunction | None
            Optional location to place the result into.

        Returns
        -------
        firedrake.cofunction.Cofunction :
            The result of :math:`B^{-1}x`.
        """
        raise NotImplementedError(
            "Inverse of B not implemented. You probably"
            " also want to implement apply_action.")

    def apply_action(self, x: Cofunction, *,
                     tensor: Function | None = None):
        r"""
        Return :math:`y = Bx` where B is the covariance operator.
        :math:`B: V^{*} \to V`.

        Parameters
        ----------
        x : firedrake.cofunction.Cofunction
            The :class:`firedrake.cofunction.Cofunction` to apply
            the action to.
        tensor : firedrake.function.Function | firedrake.cofunction.Cofunction | None
            Optional location to place the result into.

        Returns
        -------
        firedrake.function.Function :
            The result of :math:`B^{-1}x`.
        """
        raise NotImplementedError(
            "Action of B not implemented. You probably"
            " also want to implement apply_inverse.")


class MixedCovarianceOperator(CovarianceOperatorBase):
    r"""
    A block-diagonal covariance operator that acts component-wise on a mixed function space.

    The norm, sample, action, and inverse methods of this covariance operator will
    apply the corresponding methods of each subcovariance operator to each component of the mixed space.

    Parameters
    ----------
    W : firedrake.functionspaceimpl.WithGeometryBase
        The MixedFunctionSpace that this covariance operator acts on.
    subcovariances : collections.abc.Iterable[firedrake.adjoint.covariance_operator.CovarianceOperatorBase]
        The covariance operators for each component of W.

    See Also
    --------
    CovarianceOperatorBase
    CovarianceMat
    firedrake.preconditioners.covariance.CovariancePC
    """
    def __init__(self, W: WithGeometry, subcovariances: Sequence[CovarianceOperatorBase]):
        if len(subcovariances) != len(W.subspaces):
            raise ValueError(
                "Need one covariance operator per component of mixed space")
        if not all(isinstance(cov, CovarianceOperatorBase)
                   for cov in subcovariances):
            raise TypeError(
                "All covariance operators must be a CovarianceOperatorBase")
        if not all(cov.function_space() == Wsub
                   for cov, Wsub in zip(subcovariances, W.subspaces)):
            raise ValueError(
                "Covariance function spaces must match W subspaces")

        self._W = W
        self._subcovariances = subcovariances
        self._rngs = [cov.rng() for cov in self.subcovariances]

    def function_space(self):
        return self._W

    @property
    def subcovariances(self):
        r"""
        Return the covariance operators for each component of the mixed space.
        """
        return self._subcovariances

    def rng(self):
        return self._rngs

    def sample(self, rng=None, tensor=None):
        tensor = tensor or Function(self.function_space())
        for cov, tsub, rsub in zip(self.subcovariances,
                                   tensor.subfunctions,
                                   rng or self.rng()):
            cov.sample(rng=rsub, tensor=tsub)
        return tensor

    def norm(self, x):
        return sum(cov.norm(xsub)
                   for cov, xsub in zip(self.subcovariances,
                                        x.subfunctions))

    def apply_inverse(self, x, tensor=None):
        tensor = tensor or Cofunction(self.function_space().dual())
        for cov, xsub, tsub in zip(self.subcovariances,
                                   x.subfunctions,
                                   tensor.subfunctions):
            cov.apply_inverse(xsub, tensor=tsub)
        return tensor

    def apply_action(self, x, tensor=None):
        tensor = tensor or Function(self.function_space())
        for cov, xsub, tsub in zip(self.subcovariances,
                                   x.subfunctions,
                                   tensor.subfunctions):
            cov.apply_action(xsub, tensor=tsub)
        return tensor


class AutoregressiveCovariance(CovarianceOperatorBase):
    r"""
    An m-th order autoregressive covariance operator using an implicit diffusion operator.

    Covariance operator B with a kernel that is the ``m``-th autoregressive
    function can be calculated using ``m`` Backward Euler steps of a
    diffusion operator, where the diffusion coefficient is specified by
    the desired correlation lengthscale.

    If :math:`M` is the mass matrix, :math:`K` is the matrix for a single
    Backward Euler step, and :math:`\lambda` is a normalisation factor, then the
    m-th order correlation operator (unit variance) is:

    .. math::

        B: V^{*} \to V = \lambda((K^{-1}M)^{m}M^{-1})\lambda

        B^{-1}: V \to V^{*} = (1/\lambda)M(M^{-1}K)^{m}(1/\lambda)

    This formulation leads to an efficient implementation for :math:`B^{1/2}`
    by taking only m/2 steps of the diffusion operator. This can be used
    to calculate weighted norms and sample from :math:`\mathcal{N}(0,B)`.

    .. math::

        \|x\|_{B^{-1}} = \|(M^{-1}K)^{m/2}(1/\lambda)x\|_{M}

        w = B^{1/2}z = \lambda M^{-1}(MK^{-1})^{m/2}(M^{1/2}z)

    The white noise sample :math:`M^{1/2}z` is generated by a
    :class:`.WhiteNoiseGenerator`.

    Parameters
    ----------
    V : firedrake.functionspaceimpl.WithGeometryBase
        The function space that the covariance operator maps into.
    L : float | firedrake.constant.Constant
        The correlation lengthscale.
    sigma : float | firedrake.constant.Constant
        The standard deviation.
    m : int
        The number of diffusion operator steps.
        Equal to the order of the autoregressive function kernel.
    rng : firedrake.adjoint.covariance_operator.WhiteNoiseGenerator | None
        White noise generator to seed generating correlated samples.
    seed : int | None
        Seed for the :mod:`RandomGenerator <firedrake.randomfunctiongen>`.
        Ignored if ``rng`` is given.
    form : AutoregressiveCovariance.DiffusionForm | ufl.Form | None
        The diffusion formulation or form. If a ``DiffusionForm`` then
        :func:`.diffusion_form` will be used to generate the diffusion
        form. Otherwise assumed to be a ufl.Form on ``V``.
        Defaults to ``AutoregressiveCovariance.DiffusionForm.CG``.
    weight : float | firedrake.constant.Constant
        Weighting to normalise the diffusion operator into a correlation operator.
        Defaults to 1. Only used if ``form`` is a ``ufl.Form``.
    bcs : collections.abc.Iterable[firedrake.bcs.DirichletBC] | None
        Boundary conditions for the diffusion operator.
    solver_parameters : dict | None
        The PETSc options for the diffusion operator solver.
    options_prefix : str | None
        The options prefix for the diffusion operator solver.
    mass_parameters : dict | None
        The PETSc options for the mass matrix solver.
    mass_prefix : str | None
        The options prefix for the mass matrix solver.

    See Also
    --------
    WhiteNoiseGenerator
    CovarianceOperatorBase
    CovarianceMat
    firedrake.preconditioners.covariance.CovariancePC
    diffusion_form

    References
    ----------
    Weaver, A. T. and Mirouze, I., 2013: "On the diffusion equation and its
    application to isotropic and anisotropic correlation modelling in variational
    assimilation". Q. J. R. Meteorol. Soc. 139: 242–260, January 2013 Part A.
    https://doi.org/10.1002/qj.1955
    """
    petsctools.cite("Weaver2013")

    class DiffusionForm(Enum):
        r"""
        The diffusion operator formulation.

        See Also
        --------
        diffusion_form
        """
        CG = 'CG'
        IP = 'IP'

    def __init__(self, V: WithGeometry, L: float | Constant,
                 sigma: float | Constant = 1., m: int = 2,
                 rng: WhiteNoiseGenerator | None = None,
                 seed: int | None = None,
                 form=None, weight: Constant | None = None,
                 bcs: BCBase | Iterable[BCBase] | None = None,
                 solver_parameters: dict | None = None,
                 options_prefix: str | None = None,
                 mass_parameters: dict | None = None,
                 mass_prefix: str | None = None):

        form = form or self.DiffusionForm.CG
        if isinstance(form, str):
            form = self.DiffusionForm(form)

        self._rng = rng or WhiteNoiseGenerator(V, seed=seed)
        self._function_space = self.rng().function_space

        if L < 0:
            raise ValueError("Correlation lengthscale must be positive.")
        if m < 0:
            raise ValueError("Number of iterations must be positive.")
        if (m % 2) != 0:
            raise ValueError("Number of iterations must be even.")

        self.stddev = sigma
        self.lengthscale = L
        self.iterations = m

        if self.iterations > 0:
            # Calculate diffusion operator parameters

            # setup diffusion solver
            u, v = TrialFunction(V), TestFunction(V)
            if isinstance(form, self.DiffusionForm):
                dim = V.mesh().ufl_cell().topological_dimension
                self.kappa = Constant(kappa_m(L, m, dim))
                self.lambda_m = Constant(lambda_m(L, m, dim))
                self._weight = Constant(sigma*sqrt(self.lambda_m))
                K = diffusion_form(u, v, self.kappa, formulation=form)
            else:
                K = form
                self._weight = weight or Constant(1.0)

            M = inner(u, v)*dx

            self._u = Function(V)
            self._urhs = Function(V)

            self._Mrhs = action(M, self._urhs)
            self._Krhs = action(K, self._urhs)

            self.solver = LinearVariationalSolver(
                LinearVariationalProblem(K, self._Mrhs, self._u, bcs=bcs,
                                         constant_jacobian=True),
                solver_parameters=solver_parameters,
                options_prefix=options_prefix)

            self.mass_solver = LinearVariationalSolver(
                LinearVariationalProblem(M, self._Krhs, self._u, bcs=bcs,
                                         constant_jacobian=True),
                solver_parameters=mass_parameters,
                options_prefix=mass_prefix)

    def function_space(self):
        return self._function_space

    def rng(self):
        return self._rng

    def sample(self, *, rng: WhiteNoiseGenerator | None = None,
               tensor: Function | None = None):
        tensor = tensor or Function(self.function_space())
        rng = rng or self.rng()

        if self.iterations == 0:
            w = rng.sample(apply_riesz=True)
            return tensor.assign(self.stddev*w)

        w = rng.sample(apply_riesz=True)
        self._u.assign(w)

        for i in range(self.iterations//2):
            self._urhs.assign(self._u)
            self.solver.solve()

        return tensor.assign(self._weight*self._u)

    def norm(self, x: Function):
        if self.iterations == 0:
            sigma_x = (1/self.stddev)*x
            return assemble(inner(sigma_x, sigma_x)*dx)

        lamda1 = 1/self._weight
        self._u.assign(lamda1*x)

        for i in range(self.iterations//2):
            self._urhs.assign(self._u)
            self.mass_solver.solve()

        return assemble(inner(self._u, self._u)*dx)

    def apply_inverse(self, x: Function, *,
                      tensor: Cofunction | None = None):
        tensor = tensor or Cofunction(self.function_space().dual())

        if self.iterations == 0:
            riesz_map = self.rng().backend.riesz_map
            Cx = x.riesz_representation(riesz_map)
            variance1 = 1/(self.stddev*self.stddev)
            return tensor.assign(variance1*Cx)

        lamda1 = Constant(1/self._weight)
        self._u.assign(lamda1*x)

        for i in range(self.iterations):
            self._urhs.assign(self._u)
            if i != self.iterations - 1:
                self.mass_solver.solve()
        b = assemble(self._Krhs)

        return tensor.assign(lamda1*b)

    def apply_action(self, x: Cofunction, *,
                     tensor: Function | None = None):
        tensor = tensor or Function(self.function_space())

        riesz_map = self.rng().backend.riesz_map
        Cx = x.riesz_representation(riesz_map)

        if self.iterations == 0:
            variance = self.stddev*self.stddev
            return tensor.assign(variance*Cx)

        self._u.assign(self._weight*Cx)

        for i in range(self.iterations):
            self._urhs.assign(self._u)
            self.solver.solve()

        return tensor.assign(self._weight*self._u)


def diffusion_form(u, v, kappa: Constant | Function,
                   formulation: AutoregressiveCovariance.DiffusionForm,
                   cell_size=None):
    r"""
    Construct common diffusion forms.

    Currently provides:

    - Standard continuous Galerkin form.

    - Interior penalty method for discontinuous spaces.

    Parameters
    ----------
    u : ufl.argument.Argument
        :func:`~firedrake.ufl_expr.TrialFunction` to construct diffusion form with.
    v : ufl.argument.Argument
        :func:`~firedrake.ufl_expr.TestFunction` to construct diffusion form with.
    kappa : firedrake.constant.Constant | firedrake.function.Function
        The diffusion coefficient.
    formulation : firedrake.adjoint.covariance_operator.AutoregressiveCovariance.DiffusionForm
        The type of diffusion form.
    cell_size : ufl.core.expr.Expr | None
        The cell size used to calculate the interior penalty stabilisation.
        Defaults to ``CellSize(mesh)``. Ignored if formulation is ``CG``.

    Returns
    -------
    ufl.Form
        The diffusion form over u and v.

    Raises
    ------
    ValueError
        Unrecognised formulation.

    See Also
    --------
    AutoregressiveCovariance
    AutoregressiveCovariance.DiffusionForm
    """
    if formulation == AutoregressiveCovariance.DiffusionForm.CG:
        return inner(u, v)*dx + inner(kappa*grad(u), grad(v))*dx

    elif formulation == AutoregressiveCovariance.DiffusionForm.IP:
        mesh = v.function_space().mesh()
        n = FacetNormal(mesh)
        h = cell_size or CellSize(mesh)
        h_avg = 0.5*(h('+') + h('-'))
        k = v.function_space().ufl_element().degree()
        alpha_h = Constant(10 * (k+1)**2)/h_avg
        return (
            inner(u, v)*dx + kappa*(
                inner(grad(u), grad(v))*dx
                - inner(avg(2*outer(u, n)), avg(grad(v)))*dS
                - inner(avg(grad(u)), avg(2*outer(v, n)))*dS
                + alpha_h*inner(avg(2*outer(u, n)), avg(2*outer(v, n)))*dS
            )
        )

    else:
        raise ValueError("Unknown AutoregressiveCovariance.DiffusionForm {formulation}")


class CovarianceMatCtx:
    r"""
    A Python Mat context for a covariance operator.
    Can apply either the action or inverse of the covariance.

    .. math::

        B: V^{*} \to V

        B^{-1}: V \to V^{*}

    Parameters
    ----------
    covariance : firedrake.adjoint.covariance_operator.CovarianceOperatorBase
        The covariance operator.
    operation : CovarianceMatCtx.Operation
        Whether the matrix applies the action or inverse of the covariance operator.
        Defaults to ``Operation.ACTION``.

    See Also
    --------
    CovarianceOperatorBase
    AutoregressiveCovariance
    CovarianceMat
    firedrake.preconditioners.covariance.CovariancePC
    """
    class Operation(Enum):
        r"""
        The covariance operation to apply with this Mat.

        See Also
        --------
        CovarianceOperatorBase
        AutoregressiveCovariance
        CovarianceMat
        firedrake.preconditioners.covariance.CovariancePC
        """
        ACTION = 'action'
        INVERSE = 'inverse'

    def __init__(self, covariance: CovarianceOperatorBase, operation=None):
        operation = self.Operation(operation or self.Operation.ACTION)

        V = covariance.function_space()
        self.function_space = V
        self.comm = V.mesh().comm
        self.covariance = covariance
        self.operation = operation
        self._shift = 0

        primal = Function(V)
        dual = Function(V.dual())

        if operation == self.Operation.ACTION:
            self.x = dual
            self.y = primal
            self._mult_op = covariance.apply_action
        elif operation == self.Operation.INVERSE:
            self.x = primal
            self.y = dual
            self._mult_op = covariance.apply_inverse
        else:
            raise ValueError(
                f"Unrecognised CovarianceMat operation {operation}")

    def mult(self, mat, x, y):
        r"""
        Apply the action or inverse of the covariance operator
        to x, putting the result in y.

        y is not guaranteed to be zero on entry.

        Parameters
        ----------
        mat : petsc4py.PETSc.Mat
            The PETSc matrix that self is the python context of.
        x : petsc4py.PETSc.Vec
            The vector acted on by the matrix.
        y : petsc4py.PETSc.Vec
            The result of the matrix action.
        """
        with self.x.dat.vec_wo as v:
            x.copy(result=v)

        self._mult_op(self.x, tensor=self.y)

        with self.y.dat.vec_ro as v:
            v.copy(result=y)

        if self._shift != 0:
            y.axpy(self._shift, x)

    def shift(self, A, alpha):
        self._shift += alpha

    def update(self, *args, **kwargs):
        self._shift = 0

    def view(self, mat, viewer=None):
        r"""
        View object. Method usually called by PETSc with e.g. ``-ksp_view``.
        """
        if viewer is None:
            return
        if viewer.getType() != PETSc.Viewer.Type.ASCII:
            return

        viewer.printfASCII(f"  firedrake covariance operator matrix: {type(self).__name__}\n")
        viewer.printfASCII(f"  Applying the {str(self.operation)} of the covariance operator {type(self.covariance).__name__}\n")

        if (type(self.covariance) is AutoregressiveCovariance) and (self.covariance.iterations > 0):
            viewer.printfASCII("  Autoregressive covariance operator with:\n")
            viewer.printfASCII(f"    order: {self.covariance.iterations}\n")
            viewer.printfASCII(f"    correlation lengthscale: {self.covariance.lengthscale}\n")
            viewer.printfASCII(f"    standard deviation: {self.covariance.stddev}\n")

            if viewer.getFormat() == PETSc.Viewer.Format.ASCII_INFO_DETAIL:
                if self.operation == self.Operation.ACTION:
                    viewer.printfASCII("  Information for the diffusion solver for applying the action:\n")
                    ksp = self.covariance.solver.snes.ksp
                elif self.operation == self.Operation.INVERSE:
                    viewer.printfASCII("  Information for the mass solver for applying the inverse:\n")
                    ksp = self.covariance.mass_solver.snes.ksp
                viewer.pushASCIITab()
                ksp.view(viewer)
                viewer.popASCIITab()
            else:
                prefix = mat.getOptionsPrefix() or ""
                viewer.printfASCII(f"  Use -{prefix}ksp_view ::ascii_info_detail to display information for diffusion or mass solver.\n")


def CovarianceMat(covariance: CovarianceOperatorBase,
                  operation: CovarianceMatCtx.Operation | None = None):
    r"""
    Create a Mat for a covariance operator.
    Can apply either the action or inverse of the covariance.
    This is a convenience function to create a PETSc.Mat with a :class:`.CovarianceMatCtx` Python context.

    .. math::

        B: V^{*} \to V

        B^{-1}: V \to V^{*}

    Parameters
    ----------
    covariance : firedrake.adjoint.covariance_operator.CovarianceOperatorBase
        The covariance operator.
    operation : CovarianceMatCtx.Operation
        Whether the matrix applies the action or inverse of the covariance operator.

    Returns
    -------
    petsc4py.PETSc.Mat
        The Python type Mat with a :class:`CovarianceMatCtx` context.

    See Also
    --------
    CovarianceOperatorBase
    AutoregressiveCovariance
    CovarianceMatCtx
    CovarianceMatCtx.Operation
    firedrake.preconditioners.covariance.CovariancePC
    """
    ctx = CovarianceMatCtx(covariance, operation=operation)

    sizes = covariance.function_space().template_vec.getSizes()

    mat = PETSc.Mat().createPython(
        (sizes, sizes), ctx, comm=ctx.comm)
    mat.setUp()
    mat.assemble()
    return mat


CovarianceMat.Operation = CovarianceMatCtx.Operation
