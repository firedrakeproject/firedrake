# A module implementing strong (Dirichlet) boundary conditions.
from __future__ import annotations

from collections.abc import Callable
from functools import partial, reduce, cached_property
import itertools
import numbers

import numpy as np
from mpi4py import MPI

import ufl
from ufl import as_ufl, as_tensor
from ufl.algorithms import extract_coefficients
from finat.ufl import VectorElement
import finat
from immutabledict import immutabledict as idict

import pyop3 as op3
from pyop3.pyop2_utils import as_tuple
from pyop3.mpi import temp_internal_comm

import firedrake
import firedrake.utils as utils
from firedrake import ufl_expr, slate, solving
from firedrake.formmanipulation import ExtractSubBlock
from firedrake.logging import logger
from firedrake.adjoint_utils.dirichletbc import DirichletBCMixin
from firedrake.assign import Assigner, AssignmentMode
from firedrake.petsc import PETSc
from firedrake.function import Function
from firedrake.cofunction import Cofunction

__all__ = ['DirichletBC', 'homogenize', 'EquationBC']


class BCBase:
    r'''Implementation of a base class of Dirichlet-like boundary conditions.

    Parameters
    ----------
    V : firedrake.functionspaceimpl.WithGeometry
        The :class:`.FunctionSpace` on which the boundary condition
        should be applied.
    sub_domain : int | str | collections.abc.Iterable[int | str | tuple[int, ...]]
        The integer id(s) of the boundary region over which the
        boundary condition should be applied. The string "on_boundary" may be used
        to indicate all of the boundaries of the domain. In the case of extrusion
        the ``top`` and ``bottom`` strings are used to flag the bcs application on
        the top and bottom boundaries of the extruded mesh respectively.
    '''
    @PETSc.Log.EventDecorator()
    def __init__(self, V, sub_domain):
        self._function_space = V
        self.sub_domain = (sub_domain,) if isinstance(sub_domain, str) else as_tuple(sub_domain)
        # If this BC is defined on a subspace (IndexedFunctionSpace or
        # ComponentFunctionSpace, possibly recursively), pull out the appropriate
        # indices.
        components = []
        indexing = []
        indices = []
        fs = self._function_space
        while True:
            # Add index to indices if found
            if fs.index is not None:
                indexing.append(fs.index)
                indices.append(fs.index)
            if fs.component is not None:
                components.append(fs.component)
                indices.append(fs.component)
            # Now try the parent
            if fs.parent is not None:
                fs = fs.parent
            else:
                # All done
                break
        # Used for indexing functions passed in.
        self._indices = tuple(reversed(indices))
        # init bcs
        self.bcs = []
        # Remember the depth of the bc
        self._bc_depth = 0

    def __iter__(self):
        yield self
        yield from itertools.chain(*self.bcs)

    def function_space(self):
        '''Return the :class:`.FunctionSpace` on which this boundary condition should
        be applied.
        '''

        return self._function_space

    def function_space_index(self):
        fs = self._function_space
        if fs.component is not None:
            fs = fs.parent
        return fs.index

    @property
    def parent_function_space(self):
        """Return the top-level function space, walking up through indexed or component subspaces."""
        V = self._function_space
        while V.parent is not None:
            V = V.parent
        return V

    @cached_property
    def _indices(self):
        # If this BC is defined on a subspace (IndexedFunctionSpace or
        # ComponentFunctionSpace, possibly recursively), pull out the appropriate
        # indices.
        indices = []
        fs = self._function_space
        while True:
            # Add index to indices if found
            if fs.index is not None:
                indices.append(fs.index)
            if fs.component is not None:
                indices.append(fs.component)
            # Now try the parent
            if fs.parent is not None:
                fs = fs.parent
            else:
                # All done
                break
        return tuple(reversed(indices))

    @cached_property
    def nodes(self) -> np.ndarray:
        """Return the unique nodes at which this boundary condition applies.

        Notes
        -----
        For mixed spaces in parallel (and potentially other more funky layouts)
        we interleave the DoFs for performance reasons. This means that one
        cannot compute offsets as ``node*block_size``.
        """
        V = self._function_space

        # First, we bail out on zany elements.  We don't know how to do BC's for them.
        if isinstance(V.finat_element, (finat.Argyris, finat.Bell)) or \
           (isinstance(V.finat_element, finat.Hermite) and V.mesh().topological_dimension > 1):
            raise NotImplementedError(f"Strong BCs not implemented for element {V.finat_element!r}, use Nitsche-type methods until we figure this out")

        def hermite_stride(bcnodes):
            fe = self._function_space.finat_element
            tdim = self._function_space.mesh().topological_dimension
            if isinstance(fe, finat.Hermite) and tdim == 1:
                bcnodes = bcnodes[::2]  # every second dof is the vertex value
            elif fe.complex.is_macrocell() and self._function_space.ufl_element().sobolev_space == ufl.H1:
                # Skip derivative nodes for supersmooth H1 functions
                nodes = fe.fiat_equivalent.dual_basis()
                deriv_nodes = [i for i, node in enumerate(nodes)
                               if len(node.deriv_dict) != 0]
                if len(deriv_nodes) > 0:
                    deriv_ids = self._function_space.cell_node_list[:, deriv_nodes]
                    bcnodes = np.setdiff1d(bcnodes, deriv_ids)
            return bcnodes

        # 'subdomain_id' has the form
        #
        #     (A, B, C)
        #
        # where each entry is either itself a tuple or a string. For instance
        # 'A' may be
        #
        #     (1, 2, 3)
        #
        # or a special string like "on_boundary".
        #
        # The points constrained by the boundary condition is the *intersection
        # of the inner entries* (e.g. 1 ∩ 2 ∩ 3), but the *union of the outer
        # entries* (e.g. A ∪ B ∪ C).
        sub_d = (self.sub_domain,) if isinstance(self.sub_domain, str) else as_tuple(self.sub_domain)
        sub_d = [s if isinstance(s, str) else as_tuple(s) for s in sub_d]
        bcnodes = []
        for s in sub_d:
            if isinstance(s, str):
                bcnodes.append(hermite_stride(self._function_space.boundary_nodes(s)))
            else:
                # s is of one of the following formats:
                # facet: (i, )
                # edge: (i, j)
                # vertex: (i, j, k)
                # take intersection of facet nodes, and add it to bcnodes
                # i, j, k can also be strings.
                bcnodes1 = []
                for ss in s:
                    # intersection of facets
                    # Edge conditions have only been tested with Lagrange elements.
                    # Need to expand the list.
                    bcnodes1.append(hermite_stride(self._function_space.boundary_nodes(ss)))
                bcnodes1 = reduce(np.intersect1d, bcnodes1)
                bcnodes.append(bcnodes1)
        bcnodes = np.unique(np.concatenate(bcnodes))

        with temp_internal_comm(self._function_space.mesh().comm) as icomm:
            num_global_nodes = icomm.reduce(len(bcnodes), MPI.SUM, root=0)
            if num_global_nodes == 0 and icomm.rank == 0:
                logger.warning(f"Subdomain {self.sub_domain} is empty. This is likely an error. "
                               "Did you choose the right label?")

        return bcnodes

    @cached_property
    def node_offsets(self) -> np.ndarray:
        """Return the offset of each node addressed by this boundary condition."""
        return self.node_offsets_dat.data_ro

    @cached_property
    def node_offsets_dat(self) -> np.ndarray:
        node_axes = self._function_space._nodes_axis[self.node_set]
        node_offsets = op3.Dat.empty(node_axes.materialize(), dtype=op3.dtypes.IntType)

        # now build the loop
        n = node_axes.iter()
        offset_expr = self._function_space.nodal_axes[n].layouts[idict({"nodes": None})]
        raise NotImplementedError("TODO, not using at the moment AIUI")
        op3.loop(n, node_offsets[n].assign(offset_expr), eager=True)
        return node_offsets

    @cached_property
    def node_set(self) -> op3.Slice:
        """Return the subset corresponding to the nodes at which this
        boundary condition applies.
        """
        subset_dat = op3.Dat.from_sequence(self.nodes, dtype=op3.dtypes.IntType)
        subset = op3.SubsetSliceComponent(None, subset_dat)
        return op3.Slice("nodes", [subset])

    @PETSc.Log.EventDecorator()
    def zero(self, r):
        r"""Zero the boundary condition nodes on ``r``.

        Parameters
        ----------
        r : firedrake.function.Function | firedrake.cofunction.Cofunction
            A :class:`firedrake.function.Function` to which the
            boundary condition should be applied.
        """
        if not isinstance(r, Function | Cofunction):
            raise NotImplementedError(f"Zeroing bcs not supported for {type(r).__name__}")

        for idx in self._indices:
            r = r.sub(idx)

        # TODO: Only using plex_axes here because nodal_axes isn't matching (for no good reason)
        if r.function_space().plex_axes != self._function_space.plex_axes:
            raise RuntimeError(f"{r} defined on an incompatible FunctionSpace")

        r.zero(subset=self.node_set)

    @PETSc.Log.EventDecorator()
    def set(self, r: Function | Cofunction, val: Function | Cofunction | numbers.Number) -> None:
        r"""Set the boundary nodes to a prescribed (external) value.

        Parameters
        ----------
        r : firedrake.function.Function | firedrake.cofunction.Cofunction
            The function or cofunction to which the value is applied.
        val : firedrake.function.Function | firedrake.cofunction.Cofunction | numbers.Number
            The prescribed value. This is either a scalar, or a function or cofunction
            that holds the values to copy onto the boundary nodes.
        """

        for idx in self._indices:
            r = r.sub(idx)
        if isinstance(val, Function | Cofunction):
            for idx in self._indices:
                val = val.sub(idx)
        else:
            assert np.isscalar(val)
        r.assign(val, subset=self.node_set)

    def integrals(self):
        raise NotImplementedError("integrals() method has to be overwritten")

    def coefficients(self):
        raise NotImplementedError("coefficients() method has to be overwritten")

    @PETSc.Log.EventDecorator()
    def as_subspace(self, field, V, use_split):
        fs = self._function_space
        if fs.parent is not None and isinstance(fs.parent.ufl_element(), VectorElement):
            index = fs.parent.index
        else:
            index = fs.index
        if index is None:
            index = 0
        cmpt = fs.component
        # TODO: need to test this logic
        field_renumbering = dict([f, i] for i, f in enumerate(field))
        if index in field:
            if len(field) == 1:
                W = V
            else:
                W = V.subspaces[field_renumbering[index]] if use_split else V.sub(field_renumbering[index])
            if cmpt is not None:
                W = W.sub(cmpt)
            return W

    def sorted_equation_bcs(self):
        return []

    def increment_bc_depth(self):
        # Increment _bc_depth by 1
        self._bc_depth += 1
        for bc in itertools.chain(*self.bcs):
            bc._bc_depth += 1

    def extract_form(self, form_type):
        # Return boundary condition objects actually used in assembly.
        raise NotImplementedError("Method to extract form objects not implemented.")

    def rediscretise(self,
                     V: firedrake.functionspaceimpl.WithGeometry,
                     coefficient_mapping: dict,
                     form_transform: Callable | None = None,
                     homogenize_bcs: bool = False) -> BCBase:
        """Reconstruct this boundary condition on a new function space.

        Parameters
        ----------
        V
            The function space of the new solution. If this boundary
            condition is on a subspace, the new boundary condition is on
            the same subspace of `V`.
        coefficient_mapping
            A dict mapping coefficients of the original boundary condition
            into those of the reconstructed one. It must map the solution
            of each :class:`.EquationBC`.
        form_transform
            An optional callable ``form_transform(form, coefficient_mapping)``
            used instead of :func:`firedrake.replace` to reconstruct the form
            of each :class:`.EquationBC`.
        homogenize_bcs
            Whether to homogenize the :class:`.DirichletBC` values.

        Returns
        -------
        BCBase
            The reconstructed boundary condition.
        """
        raise NotImplementedError(f"{type(self).__name__} does not implement rediscretise.")


class DirichletBC(BCBase, DirichletBCMixin):
    r"""Implementation of a strong Dirichlet boundary condition.

    Parameters
    ----------
    V : firedrake.functionspaceimpl.WithGeometry
        The :class:`.FunctionSpace` on which the boundary condition
        should be applied.
    g : ufl.core.expr.Expr | numbers.Number | collections.abc.Sequence | numpy.ndarray
        The boundary condition values. This can be a :class:`firedrake.function.Function` on
        ``V`` or a UFL expression that can be interpolated or projected into
        ``V``. Numeric literals and sequences are converted to UFL expressions.
    sub_domain : int | str | collections.abc.Iterable[int | str | tuple[int, ...]]
        The integer id(s) of the boundary region over which the
        boundary condition should be applied. The string "on_boundary" may be used
        to indicate all of the boundaries of the domain. In the case of extrusion
        the ``top`` and ``bottom`` strings are used to flag the bcs application on
        the top and bottom boundaries of the extruded mesh respectively.

    Notes
    -----
    .. note::

       This uses facet markers in the domain, so may be used to
       apply strong boundary conditions to interior facets (if they
       have an appropriate mesh marker). The "on_boundary" string only
       applies to the exterior boundaries of the domain.
    """

    @DirichletBCMixin._ad_annotate_init
    def __init__(self, V, g, sub_domain):
        super().__init__(V, sub_domain)
        if len(V.boundary_set) and not set(self.sub_domain).issubset(V.boundary_set):
            raise ValueError(f"Sub-domain {self.sub_domain} not in the boundary set of the restricted space {V.boundary_set}.")
        if len(V) > 1:
            raise ValueError("Cannot apply boundary conditions on mixed spaces directly.\n"
                             "Apply to the components by indexing the space with .sub(...)")
        self.function_arg = g
        self._original_arg = g
        self.is_linear = True
        self.Jp_eq_J = True

    def dirichlet_bcs(self):
        yield self

    @property
    def function_arg(self):
        '''Return the value of this boundary condition.'''
        if hasattr(self, "_function_arg_update"):
            self._function_arg_update()
        return self._function_arg

    @PETSc.Log.EventDecorator()
    def reconstruct(self, field=None, V=None, g=None, sub_domain=None, use_split=False, indices=()):
        fs = self.function_space()
        if V is None:
            V = fs
        for index in indices:
            V = V.sub(index)
        if g is None:
            g = self._original_arg
        if sub_domain is None:
            sub_domain = self.sub_domain
        if field is not None:
            assert V is not None, "`V` can not be `None` when `field` is not `None`"
            V = self.as_subspace(field, V, use_split)
            if V is None:
                return
        if V == fs and \
           V.parent == fs.parent and \
           V.index == fs.index and \
           (V.parent is None or V.parent.parent == fs.parent.parent) and \
           (V.parent is None or V.parent.index == fs.parent.index) and \
           g == self._original_arg and \
           sub_domain == self.sub_domain:
            return self
        return type(self)(V, g, sub_domain)

    def rediscretise(self, V, coefficient_mapping, form_transform=None, homogenize_bcs=False):
        if homogenize_bcs:
            g = 0
        else:
            g = self._original_arg
            # Replace the coefficients only in a UFL expression, because other
            # values, for example a tuple of numbers, have no coefficients.
            if isinstance(g, ufl.core.expr.Expr):
                g = ufl.replace(g, coefficient_mapping)
        return self.reconstruct(V=V, indices=self._indices, g=g)

    @function_arg.setter
    @DirichletBCMixin._ad_annotate_function_arg
    def function_arg(self, g):
        """Set the value of this boundary condition."""
        try:
            g = as_ufl(g)
        except ValueError:
            try:
                g = as_tensor(g)
            except ValueError as exc:
                raise ValueError(f"{g} is not a valid DirichletBC expression") from exc

        try:
            # Clear any previously set update function
            del self._function_arg_update
        except AttributeError:
            pass
        self._coefficients = ()
        V = self.function_space()
        if isinstance(g, firedrake.Function) and g.function_space() == V:
            self._function_arg = g
            self._coefficients = (g,)
        elif isinstance(g, ufl.classes.Zero):
            if g.ufl_shape and g.ufl_shape != V.value_shape:
                raise ValueError(f"Provided boundary value {g} does not match shape of space")
            # Special case. Scalar zero for direct Function.assign.
            self._function_arg = g
        elif isinstance(g, ufl.classes.ScalarValue) and V.finat_element.has_pointwise_dual_basis:
            # Each point evaluation of the constant gives the same value.
            self._function_arg = g
        else:
            if g.ufl_shape != V.value_shape:
                raise RuntimeError(f"Provided boundary value {g} does not match shape of space")
            try:
                # Probe the dual basis before choosing interpolation over projection.
                _ = V.finat_element.dual_basis
                can_interpolate = True
            except NotImplementedError:
                can_interpolate = False

            self._function_arg = firedrake.Function(V)
            if can_interpolate:
                interp = firedrake.interpolate(g, V)
                self._function_arg_update = partial(firedrake.assemble, interp, tensor=self._function_arg)
            else:
                # Element doesn't implement interpolation
                self._function_arg_update = firedrake.Projector(g, self._function_arg).project
            self._function_arg_update()
            self._coefficients = tuple(extract_coefficients(g))

    def homogenize(self):
        '''Convert this boundary condition into a homogeneous one.

        Set the value to zero.

        '''
        self.function_arg = ufl.zero(self.function_arg.ufl_shape)

    def restore(self):
        '''Restore the original value of this boundary condition.

        This uses the value passed on instantiation of the object.'''
        self.function_arg = self._original_arg

    def set_value(self, val):
        '''Set the value of this boundary condition.

        Parameters
        ----------
        val : ufl.core.expr.Expr | numbers.Number | collections.abc.Sequence | numpy.ndarray
            The boundary condition values.  See
            :class:`.DirichletBC` for valid values.
        '''
        self.function_arg = val
        self._original_arg = val

    @PETSc.Log.EventDecorator('ApplyBC')
    @DirichletBCMixin._ad_annotate_apply
    def apply(self, r, u=None):
        r"""Apply this boundary condition to ``r``.

        Parameters
        ----------
        r : firedrake.function.Function | firedrake.matrix.MatrixBase
            A :class:`firedrake.function.Function` or :class:`.Matrix` to which the
            boundary condition should be applied.
        u : firedrake.function.Function | None
            An optional current state.  If ``u`` is supplied then
            ``r`` is taken to be a residual and the boundary condition
            nodes are set to the value ``u-bc``.  Supplying ``u`` has
            no effect if ``r`` is a :class:`.Matrix` rather than a
            :class:`firedrake.function.Function`. If ``u`` is absent, then the boundary
            condition nodes of ``r`` are set to the boundary condition
            values.

        Notes
        -----
        If ``r`` is a :class:`.Matrix`, it will be assembled with a 1
        on diagonals where the boundary condition applies and 0 in the
        corresponding rows and columns.
        """
        if isinstance(r, ufl.Matrix):
            raise NotImplementedError("Capability to delay bc application has been dropped. Use assemble(a, bcs=bcs, ...) to obtain a fully assembled matrix")

        fs = self._function_space

        # Check that u matches r if supplied
        if u and u.function_space() != r.function_space():
            raise RuntimeError(f"Mismatching spaces for {r} and {u}")

        # Check that r's function space matches the BC's function
        # space. Run up through parents (IndexedFunctionSpace or
        # ComponentFunctionSpace) until we either match the function space, or
        # else we have a mismatch and raise an error.
        while True:
            if fs == r.function_space():
                break
            elif fs.parent is not None:
                fs = fs.parent
            else:
                raise RuntimeError(f"{r!r} defined on incompatible FunctionSpace!")

        # Apply the indexing to r (and u if supplied)
        for idx in self._indices:
            r = r.sub(idx)
            if u:
                u = u.sub(idx)
        if u:
            g = self.function_arg
            if g.ufl_shape == u.ufl_shape:
                r.assign(u - g, subset=self.node_set)
            else:
                # Subtract the scalar value g from every component of u with the
                # Assigner, because UFL cannot subtract a scalar from a vector.
                r.assign(u, subset=self.node_set)
                if g != 0:
                    Assigner(r, g, subset=self.node_set, mode=AssignmentMode.ISUB).assign()
        else:
            r.assign(self.function_arg, subset=self.node_set)

    def integrals(self):
        return []

    def coefficients(self):
        return self._coefficients

    def extract_form(self, form_type):
        # DirichletBC is directly used in assembly.
        return self

    def _as_nonlinear_variational_problem_arg(self, is_linear=False):
        return self


class EquationBC:
    r"""A container for EquationBCSplit objects (for `F`, `J`, and `Jp`).

    Parameters
    ----------
    eq : ufl.equation.Equation
        The linear/nonlinear form equation.
    u : firedrake.function.Function
        The :class:`firedrake.function.Function` to solve for.
    sub_domain : int | str | collections.abc.Iterable[int | str | tuple[int, ...]]
        See :class:`.DirichletBC`.
    bcs : collections.abc.Iterable[firedrake.bcs.DirichletBC | firedrake.bcs.EquationBC] | None
        A list of :class:`.DirichletBC` s and/or :class:`.EquationBC` s
        to be applied to this boundary condition equation (optional).
    J : ufl.BaseForm | None
        The Jacobian for this boundary equation (optional).
    Jp : ufl.BaseForm | None
        A form used for preconditioning the linear system,
        optional, if not supplied then the Jacobian itself
        will be used.
    V : firedrake.functionspaceimpl.WithGeometry | None
        The :class:`.FunctionSpace` on which
        the equation boundary condition is applied (optional).
    is_linear : bool
        This flag is used only with the `reconstruct` method.
    Jp_eq_J : bool
        This flag is used only with the `reconstruct` method.
    """

    @PETSc.Log.EventDecorator()
    def __init__(self, *args, bcs=None, J=None, Jp=None, V=None, is_linear=False, Jp_eq_J=False):
        from firedrake.variational_solver import check_pde_args, is_form_consistent
        if isinstance(args[0], ufl.classes.Equation):
            # initial construction from equation
            eq = args[0]
            u = args[1]
            sub_domain = args[2]
            if V is None:
                V = eq.lhs.arguments()[0].function_space()
            bcs = solving._extract_bcs(bcs)
            # Jp_eq_J is progressively evaluated as the tree is constructed
            self.Jp_eq_J = Jp is None and all([bc.Jp_eq_J for bc in bcs])

            # linear
            if isinstance(eq.lhs, ufl.Form) and isinstance(eq.rhs, ufl.Form):
                J = eq.lhs
                L = eq.rhs
                Jp = Jp or J
                if L == 0 or L.empty():
                    F = ufl_expr.action(J, u)
                else:
                    if not isinstance(L, (ufl.BaseForm, slate.slate.TensorBase)):
                        raise TypeError(f"Provided BC RHS is a '{type(L).__name__}', not a BaseForm or Slate Tensor")
                    if len(L.arguments()) != 1:
                        raise ValueError("Provided BC RHS is not a linear form")
                    F = ufl_expr.action(J, u) - L
                self.is_linear = True
            # nonlinear
            else:
                if eq.rhs != 0:
                    raise TypeError("RHS of a nonlinear form equation has to be 0")
                F = eq.lhs
                J = J or ufl_expr.derivative(F, u)
                Jp = Jp or J
                self.is_linear = False
            self.eq = eq
            # Check form style consistency
            is_form_consistent(self.is_linear, bcs)
            # Argument checking
            check_pde_args(F, J, Jp)
            # EquationBCSplit objects for `F`, `J`, and `Jp`
            self._F = EquationBCSplit(F, u, sub_domain, bcs=[bc if isinstance(bc, DirichletBC) else bc._F for bc in bcs], V=V)
            self._J = EquationBCSplit(J, u, sub_domain, bcs=[bc if isinstance(bc, DirichletBC) else bc._J for bc in bcs], V=V)
            self._Jp = EquationBCSplit(Jp, u, sub_domain, bcs=[bc if isinstance(bc, DirichletBC) else bc._Jp for bc in bcs], V=V)
        elif all(isinstance(args[i], EquationBCSplit) for i in range(3)):
            # reconstruction for splitting `solving_utils.split`
            self.Jp_eq_J = Jp_eq_J
            self.is_linear = is_linear
            self._F, self._J, self._Jp = args[:3]
        else:
            raise TypeError("Wrong EquationBC arguments")

    def __iter__(self):
        yield from itertools.chain(self._F)

    def dirichlet_bcs(self):
        # _F, _J, and _Jp all have the same DirichletBCs
        yield from self._F.dirichlet_bcs()

    def extract_form(self, form_type):
        r"""Return ``EquationBCSplit`` associated with the given 'form_type'.

        Parameters
        ----------
        form_type : str
            Form to extract; 'F', 'J', or 'Jp'.
        """
        if form_type not in {"F", "J", "Jp"}:
            raise ValueError("Unknown form_type: 'form_type' must be 'F', 'J', or 'Jp'.")
        else:
            return getattr(self, f"_{form_type}")

    @PETSc.Log.EventDecorator()
    def reconstruct(self, V, subu, u, field, is_linear):
        _F = self._F.reconstruct(field=field, V=V, subu=subu, u=u)
        _J = self._J.reconstruct(field=field, V=V, subu=subu, u=u)
        _Jp = self._Jp.reconstruct(field=field, V=V, subu=subu, u=u)
        if all([_F is not None, _J is not None, _Jp is not None]):
            return EquationBC(_F, _J, _Jp, Jp_eq_J=self.Jp_eq_J, is_linear=is_linear)

    def rediscretise(self, V, coefficient_mapping, form_transform=None, homogenize_bcs=False):
        splits = (self.extract_form(form_type).rediscretise(V, coefficient_mapping,
                                                            form_transform=form_transform,
                                                            homogenize_bcs=homogenize_bcs)
                  for form_type in ("F", "J", "Jp"))
        return type(self)(*splits, is_linear=self.is_linear, Jp_eq_J=self.Jp_eq_J)

    def _as_nonlinear_variational_problem_arg(self, is_linear=False):
        return self

    def coefficients(self):
        splits = (self._F, self._J, self._Jp)
        return utils.unique(itertools.chain.from_iterable(f.coefficients() for f in splits))


class EquationBCSplit(BCBase):
    r'''Class for a BC tree that stores/manipulates either `F`, `J`, or `Jp`.

    Parameters
    ----------
    form : ufl.BaseForm
        The linear/nonlinear form: `F`, `J`, or `Jp`.
    u : firedrake.function.Function
        The :class:`firedrake.function.Function` to solve for.
    sub_domain : int | str | collections.abc.Iterable[int | str | tuple[int, ...]]
        See :class:`.DirichletBC`.
    bcs : collections.abc.Iterable[firedrake.bcs.DirichletBC | firedrake.bcs.EquationBCSplit] | None
        A list of :class:`.DirichletBC` s and/or :class:`.EquationBC` s
        to be applied to this boundary condition equation (optional).
    V : firedrake.functionspaceimpl.WithGeometry | None
        The :class:`.FunctionSpace` on which
        the equation boundary condition is applied (optional).
    '''

    def __init__(self, form, u, sub_domain, bcs=None, V=None):
        # This nested structure will enable recursive application of boundary conditions.
        #
        # def _assemble(..., bcs, ...)
        #     ...
        #     for bc in bcs:
        #         # boundary conditions for boundary conditions for boun...
        #         ... _assemble(bc.f, bc.bcs, ...)
        #     ...
        self.f = form
        self.u = u
        if V is None:
            V = self.f.arguments()[0].function_space()
        super(EquationBCSplit, self).__init__(V, sub_domain)
        # overwrite bcs
        self.bcs = bcs or []
        for bc in self.bcs:
            bc.increment_bc_depth()

    def dirichlet_bcs(self):
        for bc in self.bcs:
            yield from bc.dirichlet_bcs()

    def sorted_equation_bcs(self):
        # Create a list of EquationBCSplit objects
        sorted_ebcs = list(bc for bc in itertools.chain(*self.bcs) if isinstance(bc, EquationBCSplit))
        # Sort this list to avoid `self._y` copys in matrix_free/operators.py
        sorted_ebcs.sort(key=lambda bc: bc._bc_depth, reverse=True)
        return sorted_ebcs

    def integrals(self):
        return self.f.integrals()

    def coefficients(self):
        objs = (self.f, *self.bcs)
        return utils.unique(itertools.chain.from_iterable(f.coefficients() for f in objs))

    def add(self, bc):
        if not isinstance(bc, (DirichletBC, EquationBCSplit)):
            raise TypeError("EquationBCSplit.add expects an instance of DirichletBC or EquationBCSplit.")
        bc.increment_bc_depth()
        self.bcs.append(bc)

    @PETSc.Log.EventDecorator()
    def reconstruct(self, field=None, V=None, subu=None, u=None, row_field=None, col_field=None, action_x=None, use_split=False,
                    form=None, bcs=None):
        """Return a new boundary condition built from this one, optionally on some fields of a mixed space.

        Parameters
        ----------
        field : tuple[int, ...] | None
            The indices of the fields of the original mixed space that ``V`` contains.
            If ``None``, keep the function space of this boundary condition.
        V : firedrake.functionspaceimpl.WithGeometry | None
            The function space of these fields.
        subu : firedrake.function.Function | None
            The Function to solve for in the new boundary condition. If ``None``, use ``self.u``.
        u : ufl.core.expr.Expr | None
            The expression that replaces ``self.u`` in the split form. It is used only
            when ``field`` is given.
        row_field : tuple[int, ...] | None
            The fields of the test function in the split form. If ``None``, use ``field``.
        col_field : tuple[int, ...] | None
            The fields of the trial function in the split form. If ``None``, use ``field``.
        action_x : firedrake.function.Function | None
            If given, replace a bilinear form with its action on ``action_x``.
        use_split : bool
            Whether to index ``V`` with ``V.subspaces`` instead of ``V.sub``.
        form : ufl.BaseForm | None
            The form to use instead of ``self.f``.
        bcs : collections.abc.Iterable | None
            The boundary conditions of the new boundary condition. They are used without
            change. If ``None``, the boundary conditions of this boundary condition are
            rebuilt.

        Returns
        -------
        firedrake.bcs.EquationBCSplit | None
            The new boundary condition, or ``None`` if this boundary condition is not on
            one of the fields in ``field``.
        """
        if form is None:
            form = self.f
        subu = subu or self.u
        row_field = row_field or field
        col_field = col_field or field
        # define W and form
        if field is None:
            W = self._function_space
        else:
            assert V is not None, "`V` can not be `None` when `field` is not `None`"
            W = self.as_subspace(field, V, use_split)
            if W is None:
                return
            rank = len(form.arguments())
            splitter = ExtractSubBlock()
            form = splitter.split(form, argument_indices=(row_field, col_field)[:rank])
            if u is not None:
                form = firedrake.replace(form, {self.u: u})
        if action_x is not None:
            assert len(form.arguments()) == 2, "rank of self.f must be 2 when using action_x parameter"
            form = ufl_expr.action(form, action_x)
        ebc = EquationBCSplit(form, subu, self.sub_domain, bcs=bcs, V=W)
        if bcs is None:
            for bc in self.bcs:
                if isinstance(bc, DirichletBC):
                    # Reconstruct the nested DirichletBC on its own field and component,
                    # which can differ from those of this boundary condition.
                    bc_temp = bc.reconstruct(field=field, V=V, g=bc.function_arg, sub_domain=bc.sub_domain, use_split=use_split)
                elif isinstance(bc, EquationBCSplit):
                    bc_temp = bc.reconstruct(field=field, V=V, subu=subu, u=u, row_field=row_field, col_field=col_field, action_x=action_x, use_split=use_split)
                # Due to the "if index", bc_temp can be None
                if bc_temp is not None:
                    ebc.add(bc_temp)
        return ebc

    def rediscretise(self, V, coefficient_mapping, form_transform=None, homogenize_bcs=False):
        if form_transform is None:
            form_transform = firedrake.replace
        W = V
        for index in self._indices:
            W = W.sub(index)
        bcs = [bc.rediscretise(V, coefficient_mapping, form_transform=form_transform, homogenize_bcs=homogenize_bcs)
               for bc in self.bcs]
        form = form_transform(self.f, coefficient_mapping)
        return type(self)(form, coefficient_mapping[self.u], self.sub_domain, bcs=bcs, V=W)

    def _as_nonlinear_variational_problem_arg(self, is_linear=False):
        # NonlinearVariationalProblem expects EquationBC, not EquationBCSplit.
        # -- This method is required when NonlinearVariationalProblem is constructed inside PC.
        if len(self.f.arguments()) != 2:
            raise NotImplementedError(f"Not expecting a form of rank {len(self.f.arguments())} (!= 2)")
        J = self.f
        Vcol = J.arguments()[-1].function_space()
        u = firedrake.Function(Vcol)
        Vrow = self._function_space
        sub_domain = self.sub_domain
        bcs = tuple(bc._as_nonlinear_variational_problem_arg(is_linear=is_linear) for bc in self.bcs)
        lhs = J if is_linear else ufl_expr.action(J, u)
        rhs = ufl.Form([]) if is_linear else 0
        return EquationBC(lhs == rhs, u, sub_domain, bcs=bcs, J=J, V=Vrow)


@PETSc.Log.EventDecorator()
def homogenize(bc):
    r"""Create a homogeneous version of a :class:`.DirichletBC` object and return it. If
    ``bc`` is an iterable containing one or more :class:`.DirichletBC` objects,
    then return a list of the homogeneous versions of those :class:`.DirichletBC` s.

    Parameters
    ----------
    bc : firedrake.bcs.DirichletBC | list[firedrake.bcs.DirichletBC] | tuple[firedrake.bcs.DirichletBC, ...]
        A :class:`.DirichletBC`, or iterable object comprising :class:`.DirichletBC` (s).
    """
    if isinstance(bc, (tuple, list)):
        lst = []
        for i in bc:
            if not isinstance(i, DirichletBC):
                raise TypeError("homogenize only makes sense for DirichletBCs")
            lst.append(DirichletBC(i.function_space(), 0, i.sub_domain))
        return lst
    elif isinstance(bc, DirichletBC):
        return DirichletBC(bc.function_space(), 0, bc.sub_domain)
    else:
        raise TypeError("homogenize only takes a DirichletBC or a list/tuple of DirichletBCs")


def extract_subdomain_ids(bcs):
    """Return a tuple of subdomain ids for each component of a MixedFunctionSpace.

    Parameters
    ----------
    bcs : firedrake.bcs.DirichletBC | collections.abc.Sequence[firedrake.bcs.DirichletBC]
        A list of boundary conditions.

    Returns
    -------
    tuple[tuple[int | str, ...], ...] | None
        A tuple of subdomain ids for each component of a MixedFunctionSpace.
    """
    if isinstance(bcs, DirichletBC):
        bcs = (bcs,)
    if len(bcs) == 0:
        return None

    V = bcs[0].function_space()
    while V.parent:
        V = V.parent

    _chain = itertools.chain.from_iterable
    _to_tuple = lambda s: (s,) if isinstance(s, (int, str)) else s
    subdomain_ids = tuple(tuple(_chain(_to_tuple(bc.sub_domain)
                                for bc in bcs if bc.function_space() == Vsub
                                and bc.function_space().index == Vsub.index))
                          for Vsub in V)
    return subdomain_ids


def restricted_function_space(V, ids):
    """Create a :class:`.RestrictedFunctionSpace` from a tuple of subdomain ids.

    Parameters
    ----------
    V : firedrake.functionspaceimpl.WithGeometryBase
        FunctionSpace object to restrict.
    ids : tuple[tuple[int | str, ...], ...] | None
        A tuple of subdomain ids.

    Returns
    -------
    firedrake.functionspaceimpl.WithGeometryBase
        The restricted function space.
    """
    if not ids:
        return V

    assert len(ids) == len(V)
    spaces = [V_ if len(boundary_set) == 0 else
              firedrake.RestrictedFunctionSpace(V_, boundary_set=boundary_set, name=V_.name)
              for V_, boundary_set in zip(V, ids)]

    if len(spaces) == 1:
        return spaces[0]
    else:
        return firedrake.MixedFunctionSpace(spaces, name=V.name, _labels=V._labels)
