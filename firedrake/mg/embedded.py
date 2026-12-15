import firedrake
import ufl
import finat.ufl
import warnings
import weakref
from enum import IntEnum
from firedrake.petsc import PETSc
from firedrake.embedding import get_embedding_dg_element
from .interface import assemble_prolongation_aij
from finat.element_factory import create_element
from .utils import get_level


class Op(IntEnum):
    PROLONG = 0
    RESTRICT = 1
    INJECT = 2


class TransferManager(object):
    class Cache(object):
        """A caching object for work vectors and matrices.

        Parameters
        ----------
        ufl_element : finat.ufl.finiteelementbase.FiniteElementBase
            The element to use for the caching.
        value_shape : tuple[int, ...]
            The value shape of the element.
        """
        def __init__(self, ufl_element, value_shape):
            self.embedding_element = get_embedding_dg_element(ufl_element, value_shape)
            self._dat_versions = {}
            self._V_DG_mass = {}
            self._DG_inv_mass = {}
            self._V_approx_inv_mass = {}
            self._V_inv_mass_ksp = {}
            self._DG_work = {}
            self._work_vec = {}
            self._V_dof_weights = {}

    def __init__(self, *, native_transfers=None, use_averaging=True, mat_type="matfree"):
        """Manage transfers between levels in a multigrid hierarchy.

        Parameters
        ----------
        native_transfers : dict | None
            A mapping from UFL elements to natively supported transfer
            operators. Each value must be a three-tuple containing the
            prolong, restrict, and inject operators.
        use_averaging : bool
            Whether to use averaging to approximate the projection out of an
            embedded DG space. If false, perform a global L2 projection.
        mat_type : str
            The matrix assembly type for prolongation and restriction.
        """
        self.native_transfers = native_transfers or {}
        self.use_averaging = use_averaging
        self.caches = {}
        self.mat_type = mat_type
        self._mat_cache = {}

    def is_native(self, element, gdim, op):
        if element in self.native_transfers:
            return self.native_transfers[element][op] is not None
        if isinstance(element.cell, ufl.TensorProductCell):
            if isinstance(element, finat.ufl.TensorProductElement):
                return all(self.is_native(e, gdim, op) for e in element.factor_elements)
            elif isinstance(element, finat.ufl.MixedElement):
                return all(self.is_native(e, gdim, op) for e in element.sub_elements)

        # Can we interpolate into this element?
        # Piola-mapped elements on manifolds
        # have degrees of freedom evaluating to
        # different values on either side of a facet
        tdim = element.cell.topological_dimension
        if tdim != gdim and element.mapping() != "identity":
            return False

        finat_element = create_element(element)
        try:
            finat_element.dual_basis
        except NotImplementedError:
            return False
        else:
            return True

    def _native_transfer(self, element, gdim, op):
        try:
            return self.native_transfers[element][op]
        except KeyError:
            if self.is_native(element, gdim, op):
                if self.mat_type == "aij":
                    ops = self._prolong_aij, self._restrict_aij, firedrake.inject
                elif self.mat_type == "matfree":
                    ops = firedrake.prolong, firedrake.restrict, firedrake.inject
                else:
                    raise ValueError(f"Unsupported mat_type {self.mat_type}")
                return self.native_transfers.setdefault(element, ops)[op]
        return None

    def cache(self, V):
        key = (V.ufl_element(), V.value_shape, V.boundary_set)
        try:
            return self.caches[key]
        except KeyError:
            return self.caches.setdefault(key, TransferManager.Cache(*key[:2]))

    def cache_key(self, V):
        return (V.dim(),)

    def V_dof_weights(self, V):
        """Return DoF weights for averaging projection.

        Parameters
        ----------
        V : firedrake.functionspaceimpl.WithGeometry
            Function space to compute weights for.

        Returns
        -------
        petsc4py.PETSc.Vec
            A PETSc Vec.
        """
        cache = self.cache(V)
        key = self.cache_key(V)
        try:
            return cache._V_dof_weights[key]
        except KeyError:
            # Compute dof multiplicity for V
            # Spin over all (owned) cells incrementing visible dofs by 1.
            # After halo exchange, the Vec representation is the
            # global Vector counting the number of cells that see each
            # dof.
            f = firedrake.Function(V)
            firedrake.par_loop((f"{{[i, j]: 0 <= i < A.dofs and 0 <= j < {V.block_size}}}",
                               "A[i, j] = A[i, j] + 1"),
                               firedrake.dx,
                               {"A": (f, firedrake.INC)})
            with f.dat.vec_ro as fv:
                return cache._V_dof_weights.setdefault(key, fv.copy())

    def V_DG_mass(self, V, DG):
        """Return the mass matrix between V and DG spaces.

        Parameters
        ----------
        V : firedrake.functionspaceimpl.WithGeometry
            A function space.
        DG : firedrake.functionspaceimpl.WithGeometry
            The DG space.

        Returns
        -------
        petsc4py.PETSc.Mat
            A PETSc Mat mapping from V to DG.
        """
        cache = self.cache(V)
        key = self.cache_key(V)
        try:
            return cache._V_DG_mass[key]
        except KeyError:
            M = firedrake.assemble(firedrake.inner(firedrake.TrialFunction(V),
                                                   firedrake.TestFunction(DG))*firedrake.dx)
            return cache._V_DG_mass.setdefault(key, M.petscmat)

    def DG_inv_mass(self, DG):
        """Return the inverse DG mass matrix.

        Parameters
        ----------
        DG : firedrake.functionspaceimpl.WithGeometry
            The DG space.

        Returns
        -------
        petsc4py.PETSc.Mat
            A PETSc Mat.
        """
        cache = self.cache(DG)
        key = DG.dim()
        try:
            return cache._DG_inv_mass[key]
        except KeyError:
            M = firedrake.assemble(firedrake.Tensor(firedrake.inner(firedrake.TrialFunction(DG),
                                                                    firedrake.TestFunction(DG))*firedrake.dx).inv)
            return cache._DG_inv_mass.setdefault(key, M.petscmat)

    def V_approx_inv_mass(self, V, DG):
        """Return the approximate inverse mass.  Computes (cellwise) (V, V)^{-1} (V, DG).

        Parameters
        ----------
        V : firedrake.functionspaceimpl.WithGeometry
            A function space.
        DG : firedrake.functionspaceimpl.WithGeometry
            The DG space.

        Returns
        -------
        petsc4py.PETSc.Mat
            A PETSc Mat mapping from DG to V.
        """
        cache = self.cache(V)
        key = self.cache_key(V)
        try:
            return cache._V_approx_inv_mass[key]
        except KeyError:
            a = firedrake.Tensor(firedrake.inner(firedrake.TrialFunction(V),
                                                 firedrake.TestFunction(V))*firedrake.dx)
            b = firedrake.Tensor(firedrake.inner(firedrake.TrialFunction(DG),
                                                 firedrake.TestFunction(V))*firedrake.dx)
            M = firedrake.assemble(a.inv * b)
            return cache._V_approx_inv_mass.setdefault(key, M.petscmat)

    def V_inv_mass_ksp(self, V):
        """Return a KSP inverting a mass matrix.

        Parameters
        ----------
        V : firedrake.functionspaceimpl.WithGeometry
            A function space.

        Returns
        -------
        petsc4py.PETSc.KSP
            A PETSc KSP for inverting (V, V).
        """
        cache = self.cache(V)
        key = self.cache_key(V)
        try:
            return cache._V_inv_mass_ksp[key]
        except KeyError:
            M = firedrake.assemble(firedrake.inner(firedrake.TrialFunction(V),
                                                   firedrake.TestFunction(V))*firedrake.dx)
            ksp = PETSc.KSP().create(comm=V.comm)
            ksp.setOperators(M.petscmat)
            ksp.setOptionsPrefix(f"{V.ufl_element()._short_name}_prolongation_mass_")
            ksp.setType("preonly")
            ksp.pc.setType("cholesky")
            ksp.setFromOptions()
            ksp.setUp()
            return cache._V_inv_mass_ksp.setdefault(key, ksp)

    def DG_work(self, V):
        """Return a DG work Function matching V.

        Parameters
        ----------
        V : firedrake.functionspaceimpl.WithGeometryBase
            A function space.

        Returns
        -------
        firedrake.function.Function | firedrake.cofunction.Cofunction
            A Function or Cofunction in the embedding DG space.
        """
        needs_dual = ufl.duals.is_dual(V)
        cache = self.cache(V)
        key = self.cache_key(V) + (needs_dual,)
        try:
            return cache._DG_work[key]
        except KeyError:
            if needs_dual:
                primal = self.DG_work(V.dual())
                dual = primal.riesz_representation(riesz_map="l2")
                return cache._DG_work.setdefault(key, dual)
            DG = firedrake.FunctionSpace(V.mesh(), cache.embedding_element)
            return cache._DG_work.setdefault(key, firedrake.Function(DG))

    def work_vec(self, V):
        """Return a work Vec for V.

        Parameters
        ----------
        V : firedrake.functionspaceimpl.WithGeometryBase
            A function space.

        Returns
        -------
        petsc4py.PETSc.Vec
            A PETSc Vec for V.
        """
        cache = self.cache(V)
        key = self.cache_key(V)
        try:
            return cache._work_vec[key]
        except KeyError:
            return cache._work_vec.setdefault(key, V.template_vec.duplicate())

    def requires_transfer(self, V, transfer_op, source, target):
        """Determine whether either the source or target have been modified since
        the last time a grid transfer was executed with them."""
        key = (transfer_op, weakref.ref(source.dat), weakref.ref(target.dat))
        dat_versions = (source.dat.buffer.state, target.dat.buffer.state)
        try:
            return self.cache(V)._dat_versions[key] != dat_versions
        except KeyError:
            return True

    def cache_dat_versions(self, V, transfer_op, source, target):
        """Record the returned dat_versions of the source and target."""
        key = (transfer_op, weakref.ref(source.dat), weakref.ref(target.dat))
        dat_versions = (source.dat.buffer.state, target.dat.buffer.state)
        self.cache(V)._dat_versions[key] = dat_versions

    @PETSc.Log.EventDecorator()
    def op(self, source, target, transfer_op):
        """Perform a primal transfer (either prolongation or injection).

        Parameters
        ----------
        source : firedrake.function.Function
            The source :class:`firedrake.function.Function`.
        target : firedrake.function.Function
            The target :class:`firedrake.function.Function`.
        transfer_op : collections.abc.Callable
            The transfer operation for the DG space.
        """
        Vs = source.function_space()
        Vt = target.function_space()
        source_element = Vs.ufl_element()
        target_element = Vt.ufl_element()

        # Recurse on sub-elements before any cache lookup: the mixed element may
        # span multiple cell types (e.g. volume + surface submesh), which would
        # cause cache() to call get_embedding_dg_element on a multi-cell element.
        if type(source_element) is finat.ufl.MixedElement:
            assert type(target_element) is finat.ufl.MixedElement
            for source_, target_ in zip(source.subfunctions, target.subfunctions):
                self.op(source_, target_, transfer_op=transfer_op)
            return

        if not self.requires_transfer(Vs, transfer_op, source, target):
            return

        gdim = Vt.mesh().geometric_dimension
        if self.is_native(target_element, gdim, transfer_op):
            self._native_transfer(target_element, gdim, transfer_op)(source, target)
        else:
            # Get some work vectors
            dgsource = self.DG_work(Vs)
            dgtarget = self.DG_work(Vt)
            VDGs = dgsource.function_space()
            VDGt = dgtarget.function_space()
            dgwork = self.work_vec(VDGs)

            # Project into DG space
            # u \in Vs -> u \in VDGs
            with source.dat.vec_ro as sv, dgsource.dat.vec_wo as dgv:
                self.V_DG_mass(Vs, VDGs).mult(sv, dgwork)
                self.DG_inv_mass(VDGs).mult(dgwork, dgv)

            # Transfer
            # u \in VDGs -> u \in VDGt
            self.op(dgsource, dgtarget, transfer_op)

            # Project back
            # u \in VDGt -> u \in Vt
            with dgtarget.dat.vec_ro as dgv, target.dat.vec_wo as t:
                if self.use_averaging:
                    self.V_approx_inv_mass(Vt, VDGt).mult(dgv, t)
                    t.pointwiseDivide(t, self.V_dof_weights(Vt))
                else:
                    work = self.work_vec(Vt)
                    self.V_DG_mass(Vt, VDGt).multTranspose(dgv, work)
                    self.V_inv_mass_ksp(Vt).solve(work, t)
        self.cache_dat_versions(Vs, transfer_op, source, target)

    def transfer(self, x, y):
        """Transfer a function/cofunction.

        Parameters
        ----------
        x : firedrake.function.Function | firedrake.cofunction.Cofunction
            The source (co)function.
        y : firedrake.function.Function | firedrake.cofunction.Cofunction
            The target (co)function.
        """
        _, xlevel = get_level(x.function_space().mesh())
        _, ylevel = get_level(y.function_space().mesh())
        if ufl.duals.is_dual(x):
            if xlevel > ylevel:
                self.restrict(x, y)
            else:
                y.interpolate(x)
        elif xlevel < ylevel:
            self.prolong(x, y)
        else:
            self.inject(x, y)

    def prolong(self, uc, uf):
        """Prolong a function.

        Parameters
        ----------
        uc : firedrake.function.Function
            The source (coarse grid) function.
        uf : firedrake.function.Function
            The target (fine grid) function.
        """
        self.op(uc, uf, transfer_op=Op.PROLONG)

    def inject(self, uf, uc):
        """Inject a function (primal restriction).

        Parameters
        ----------
        uf : firedrake.function.Function
            The source (fine grid) function.
        uc : firedrake.function.Function
            The target (coarse grid) function.
        """
        self.op(uf, uc, transfer_op=Op.INJECT)

    def restrict(self, source, target):
        """Restrict a cofunction.

        Parameters
        ----------
        source : firedrake.cofunction.Cofunction
            The source (fine grid) :class:`.Cofunction`.
        target : firedrake.cofunction.Cofunction
            The target (coarse grid) :class:`.Cofunction`.
        """
        Vs_star = source.function_space()
        Vt_star = target.function_space()
        source_element = Vs_star.ufl_element()
        target_element = Vt_star.ufl_element()

        # Recurse on sub-elements before any cache lookup: the mixed element may
        # span multiple cell types (e.g. volume + surface submesh), which would
        # cause cache() to call get_embedding_dg_element on a multi-cell element.
        if type(source_element) is finat.ufl.MixedElement:
            assert type(target_element) is finat.ufl.MixedElement
            for source_, target_ in zip(source.subfunctions, target.subfunctions):
                self.restrict(source_, target_)
            return

        if not self.requires_transfer(Vs_star, Op.RESTRICT, source, target):
            return

        gdim = Vs_star.mesh().geometric_dimension
        if self.is_native(source_element, gdim, Op.RESTRICT):
            self._native_transfer(source_element, gdim, Op.RESTRICT)(source, target)
        else:
            Vs = Vs_star.dual()
            Vt = Vt_star.dual()
            # Get some work vectors
            dgsource = self.DG_work(Vs_star)
            dgtarget = self.DG_work(Vt_star)
            VDGs = dgsource.function_space().dual()
            VDGt = dgtarget.function_space().dual()
            work = self.work_vec(Vs)
            dgwork = self.work_vec(VDGt)

            # g \in Vs^* -> g \in VDGs^*
            with source.dat.vec_ro as sv, dgsource.dat.vec_wo as dgv:
                if self.use_averaging:
                    work.pointwiseDivide(sv, self.V_dof_weights(Vs))
                    self.V_approx_inv_mass(Vs, VDGs).multTranspose(work, dgv)
                else:
                    self.V_inv_mass_ksp(Vs).solve(sv, work)
                    self.V_DG_mass(Vs, VDGs).mult(work, dgv)

            # g \in VDGs^* -> g \in VDGt^*
            self.restrict(dgsource, dgtarget)

            # g \in VDGt^* -> g \in Vt^*
            with dgtarget.dat.vec_ro as dgv, target.dat.vec_wo as t:
                self.DG_inv_mass(VDGt).mult(dgv, dgwork)
                self.V_DG_mass(Vt, VDGt).multTranspose(dgwork, t)
        self.cache_dat_versions(Vs_star, Op.RESTRICT, source, target)

    def _prolongation_matrix(self, Vc, Vf):
        """Assemble and cache the prolongation matrix mapping Vc to Vf.

        Parameters
        ----------
        Vc : firedrake.functionspaceimpl.WithGeometry
            The source (coarse grid) function space.
        Vf : firedrake.functionspaceimpl.WithGeometry
            The target (fine grid) function space.

        Returns
        -------
        firedrake.matrix.AssembledMatrix
            The cached prolongation matrix mapping Vc to Vf.
        """
        key = (Vc, Vf)
        try:
            return self._mat_cache[key]
        except KeyError:
            P = assemble_prolongation_aij(Vc, Vf)
            return self._mat_cache.setdefault(key, P)

    def _prolong_aij(self, uc, uf):
        """Prolong a function by explicit matrix-vector product.

        Parameters
        ----------
        uc : firedrake.function.Function
            The source (coarse grid) function.
        uf : firedrake.function.Function
            The target (fine grid) function.

        """
        Vc = uc.function_space()
        Vf = uf.function_space()
        P = self._prolongation_matrix(Vc, Vf)
        with uc.dat.vec_ro as x, uf.dat.vec_wo as y:
            P.petscmat.mult(x, y)

    def _restrict_aij(self, rf, rc):
        """Restrict a cofunction by explicit matrix-vector product.

        Parameters
        ----------
        rf : firedrake.cofunction.Cofunction
            The source (fine grid) cofunction.
        rc : firedrake.cofunction.Cofunction
            The target (coarse grid) cofunction.
        """
        Vc = rc.function_space().dual()
        Vf = rf.function_space().dual()
        P = self._prolongation_matrix(Vc, Vf)
        with rf.dat.vec_ro as x, rc.dat.vec_wo as y:
            P.petscmat.multTranspose(x, y)


def AdaptiveTransferManager(*args, **kwargs):
    """Deprecated alias for `TransferManager`."""
    warnings.warn(
        "The ``AdaptiveTransferManager`` class is deprecated and will be removed in a future release. "
        "Please use the ``TransferManager`` class instead.", FutureWarning
    )
    return TransferManager(*args, **kwargs)
