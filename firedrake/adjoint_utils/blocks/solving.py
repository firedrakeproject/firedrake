import numpy
import ufl
from ufl.domain import extract_domains, extract_unique_domain
from ufl import replace
from ufl.formatting.ufl2unicode import ufl2unicode
from enum import Enum

from pyadjoint import Block, stop_annotating, get_working_tape
from pyadjoint.enlisting import Enlist
import firedrake
from firedrake.adjoint_utils.checkpointing import maybe_disk_checkpoint


def extract_subfunction(u, V):
    r"""Return the component of u in V if V is a subspace of the function space of u."""
    if V.index is not None:
        # V is an indexed subspace of a MixedFunctionSpace
        return u.sub(V.index)
    elif V.component is not None:
        # V is a vector component subspace.
        # The vector functionspace V.parent may itself be a subspace
        # so call this function recursively
        return extract_subfunction(u, V.parent).sub(V.component)
    else:
        return u


class SolverType(Enum):
    """Enum for solver types."""
    FORWARD = 0
    ADJOINT = 1
    TLM = 2
    HESSIAN = 3


FORWARD = SolverType.FORWARD
ADJOINT = SolverType.ADJOINT
TLM = SolverType.TLM
HESSIAN = SolverType.HESSIAN


class CachedSolverBlock(Block):
    def __init__(
        self, forward_cache, tangent_cache, adjoint_cache, hessian_cache, ad_block_tag=None
    ):
        super().__init__(ad_block_tag=ad_block_tag)

        self.forward_cache = forward_cache
        self.tangent_cache = tangent_cache
        self.adjoint_cache = adjoint_cache
        self.hessian_cache = hessian_cache
        self.adj_state = None

    def _coefficient_dependencies(self, dependencies=None):
        dependencies = dependencies or self.get_dependencies()
        return dependencies[:len(self.forward_cache.replaced_deps)]

    def _mesh_dependencies(self, dependencies=None):
        dependencies = dependencies or self.get_dependencies()
        len_replaced = len(self.forward_cache.replaced_deps)
        len_meshes = len(self.forward_cache.meshes)
        return dependencies[len_replaced:len_replaced + len_meshes]

    def _bc_dependencies(self, dependencies=None):
        dependencies = dependencies or self.get_dependencies()
        if len(self.forward_cache.bcs) > 0:
            return dependencies[-len(self.forward_cache.bcs):]
        else:
            return []

    def update_dependencies(self, use_output=False):
        """Update all dependencies of the forward solve.
        """
        # Update the coefficients in the form.
        # Use the fact that zip will use the shorter length.
        for replaced_dep, dep in zip(self.forward_cache.replaced_deps,
                                     self._coefficient_dependencies()):
            replaced_dep.assign(dep.saved_output)

        # 1. For forward recomputation the unknown Function should use
        # the incoming value of the dependency as the initial guess.
        # 2. For the adjoint, TLM, and Hessian, the unknown Function
        # should use the computed value so that the linearised
        # Jacobian is correct.
        # If a or L contains u, that u is in replaced_deps and keeps the incoming value.
        u = self.forward_cache.solver._problem.u
        if use_output:
            u.assign(self.get_outputs()[0].saved_output)
        else:
            u.assign(self.forward_cache.initial_guess)

        # Update the boundary conditions
        for replaced_dep, dep in zip(self.forward_cache.bcs, self._bc_dependencies()):
            replaced_dep.set_value(dep.saved_output.function_arg)

    def update_tlm_dependencies(self):
        """Update all dependencies of the tlm solve.
        """
        for replaced_dep, dep in zip(self.tangent_cache.replaced_tlms,
                                     self._coefficient_dependencies()):
            if dep.output == self.forward_cache.func:
                continue
            if dep.tlm_value is None:  # This dependency doesn't depend on the controls
                continue
            replaced_dep.assign(dep.tlm_value)

        for replaced_dep, dep in zip(self.tangent_cache.mesh_tlms,
                                     self._mesh_dependencies()):
            if dep.tlm_value is None:
                continue
            replaced_dep.assign(dep.tlm_value)

        for replaced_dep, dep in zip(self.forward_cache.bcs, self._bc_dependencies()):
            if dep.tlm_value is None:  # This dependency doesn't depend on the controls
                bc_val = 0
            else:
                bc_val = dep.tlm_value.function_arg
            replaced_dep.set_value(bc_val)

    def update_adj_dependencies(self):
        # TODO: Anything to do here?
        pass

    def update_hessian_dependencies(self):
        # TODO: Anything else to do here?
        self.update_tlm_dependencies()
        # update the adj_sol in the cached forms with
        # the adj_sol value owned by this block.
        if self.adj_state is None:
            raise RuntimeError("adj_state is None. Was the hessian computation run before the derivative (adjoint) computation?")
        self.hessian_cache.adj_sol.assign(self.adj_state)

    def _compute_boundary(self, relevant_dependencies):
        return any(isinstance(dep.output, firedrake.DirichletBC)
                   for _, dep in relevant_dependencies)

    def prepare_recompute_component(self, inputs, relevant_outputs):
        # LVP "constant_jacobian" is only true over a single tape evaluation
        # because the Control might be a coefficient in the Jacobian.
        # This means that we need to invalidate the Jacobian each time we
        # start a new evaluation of the tape.

        tape = get_working_tape()
        # Has the tape started a new evaluation from last time we rebuilt?
        if self.forward_cache.recompute_count[0] == tape.recompute_count - 1:
            # reset our own count
            self.forward_cache.recompute_count[0] = tape.recompute_count
            # flag all the Jacobians to be rebuilt
            if self.forward_cache.solver._problem._constant_jacobian:
                self.forward_cache.solver.invalidate_jacobian()
                self.tangent_cache.solver.invalidate_jacobian()
                self.adjoint_cache.solver.invalidate_jacobian()

    def recompute_component(self, inputs, block_variable, idx, prepared):
        self.update_dependencies(use_output=False)

        solver = self.forward_cache.solver
        solver.solve()
        result = solver._problem.u.copy(deepcopy=True)

        # Possibly checkpoint the result for the adjoint solve later.
        if isinstance(block_variable.checkpoint, firedrake.Function):
            result = block_variable.checkpoint.assign(result)

        return maybe_disk_checkpoint(result)

    def prepare_evaluate_tlm(self, inputs, tlm_inputs, relevant_outputs):
        return

    def evaluate_tlm_component(self, inputs, tlm_inputs, block_variable, idx, prepared=None):
        self.update_dependencies(use_output=True)
        self.update_tlm_dependencies()

        # Assemble the rhs of (dF/du)(du/dm) = -dF/dm
        tlm_rhs = self.tangent_cache.rhs
        tlm_rhs.zero()
        for dFdm, dep in zip(self.tangent_cache.dFdm_forms, self.get_dependencies()):
            if dep.tlm_value is None:  # This dependency doesn't depend on the controls
                continue
            if dep.output is self.forward_cache.func:  # Can't compute dependence on initial guess
                continue
            tlm_rhs += firedrake.assemble(dFdm, **self.forward_cache.assemble_params)

        # Solve for dudm
        solver = self.tangent_cache.solver
        solver._problem.u.zero()
        solver.solve()
        result = solver._problem.u.copy(deepcopy=True)
        return result

    def solve_adj_equation(self, rhs, compute_boundary):
        for bc in self.forward_cache.bcs:
            bc.homogenize()

        adj_rhs = self.adjoint_cache.rhs
        adj_sol = self.adjoint_cache.adj_sol

        adj_rhs.assign(rhs)
        adj_sol.zero()
        self.adjoint_cache.solver.solve()

        if compute_boundary:
            adj_sol_bc = firedrake.assemble(
                self.adjoint_cache.residual,
                **self.forward_cache.assemble_params,
            )
            adj_sol_bc = adj_sol_bc.riesz_representation("l2")
        else:
            adj_sol_bc = None

        return adj_sol.copy(deepcopy=True), adj_sol_bc

    def prepare_evaluate_adj(self, inputs, adj_inputs, relevant_dependencies):
        self.update_dependencies(use_output=True)
        self.update_adj_dependencies()

        dJdu = adj_inputs[0]

        compute_boundary = self._compute_boundary(relevant_dependencies)

        adj_sol, adj_sol_bc = self.solve_adj_equation(dJdu, compute_boundary)

        # Keep this block's own copy of the adjoint solution for the Hessian.
        # pyadjoint frees it with reset_adjoint_state.
        self.adj_state = adj_sol

        prepared = {
            "adj_sol": adj_sol,
            "adj_sol_bc": adj_sol_bc
        }
        return prepared

    def evaluate_adj_component(self, inputs, adj_inputs, block_variable, idx, prepared=None):
        if block_variable.output == self.forward_cache.func:
            return None

        if isinstance(block_variable.output, firedrake.DirichletBC):
            bc = block_variable.output
            adj_sol_bc = prepared["adj_sol_bc"]
            return bc.reconstruct(
                g=extract_subfunction(adj_sol_bc, bc.function_space())
            )

        # assemble sensititivy comment
        dFdm = firedrake.assemble(
            self.adjoint_cache.dFdm_forms[idx],
            **self.forward_cache.assemble_params,
        )

        return dFdm

    def prepare_evaluate_hessian(self, inputs, hessian_inputs, adj_inputs, relevant_dependencies):
        self.update_dependencies(use_output=True)
        self.update_hessian_dependencies()

        hessian_input = hessian_inputs[0]
        tlm_output = self.get_outputs()[0].tlm_value

        if hessian_input is None:
            return
        if tlm_output is None:
            return

        # 1. Assemble rhs

        # hessian input contribution
        hessian_rhs = hessian_input.copy(deepcopy=True)

        # tlm_output contribution
        self.hessian_cache.tlm_output.assign(tlm_output)
        if not self.hessian_cache.d2Fdu2_form.empty():
            hessian_rhs -= firedrake.assemble(
                self.hessian_cache.d2Fdu2_form,
                **self.forward_cache.assemble_params,
            )

        # tlm_input contribution
        for d2Fdmdu, dep in zip(self.hessian_cache.d2Fdmdu_forms,
                                self._coefficient_dependencies() + self._mesh_dependencies()):
            if dep.tlm_value is None:  # This dependency doesn't depend on the controls
                continue
            if dep.output is self.forward_cache.func:  # Can't compute dependence on initial guess
                continue
            if not d2Fdmdu.empty():
                hessian_rhs -= firedrake.assemble(
                    d2Fdmdu,
                    **self.forward_cache.assemble_params,
                )

        # 2. Solve adjoint system
        compute_boundary = self._compute_boundary(relevant_dependencies)
        adj2_sol, adj2_sol_bc = self.solve_adj_equation(hessian_rhs, compute_boundary)

        self.hessian_cache.adj2_sol.assign(adj2_sol)

        prepared = {
            "adj2_sol": adj2_sol,
            "adj2_sol_bc": adj2_sol_bc,
        }

        return prepared

    def evaluate_hessian_component(self, inputs, hessian_inputs, adj_inputs, block_variable, idx, relevant_dependencies, prepared=None):
        m = block_variable.output

        if m is self.forward_cache.func:
            return None

        if self.get_outputs()[0].tlm_value is None:
            raise NotImplementedError(
                "The Hessian through a solve whose output has no tangent linear value is not "
                "implemented. Use ReducedFunctional.hessian, which evaluates only the blocks "
                "that depend on the controls."
            )

        if isinstance(m, firedrake.DirichletBC):
            bc = block_variable.output
            adj2_sol_bc = prepared["adj2_sol_bc"]
            return bc.reconstruct(
                g=extract_subfunction(adj2_sol_bc, bc.function_space())
            )

        relevant_d2Fdm2_forms = []
        for i, dep in relevant_dependencies:
            if i >= len(self._coefficient_dependencies() + self._mesh_dependencies()):
                continue
            if dep.tlm_value is None:
                continue
            if dep.output is self.forward_cache.func:
                continue
            relevant_d2Fdm2_forms.append(self.hessian_cache.d2Fdm2_adj_forms[idx][i])

        hessian_output = 0

        for form in (self.hessian_cache.d2Fdudm_forms[idx],
                     self.hessian_cache.dFdm_adj2_forms[idx],
                     *relevant_d2Fdm2_forms):
            hessian_output += firedrake.assemble(
                form,
                **self.forward_cache.assemble_params,
            )

        return hessian_output


class GenericSolveBlock(Block):
    pop_kwargs_keys = ["adj_cb", "adj_bdy_cb", "adj2_cb", "adj2_bdy_cb",
                       "forward_args", "forward_kwargs", "adj_args",
                       "adj_kwargs"]

    def __init__(self, lhs, rhs, func, bcs, *args, **kwargs):
        super().__init__(ad_block_tag=kwargs.pop('ad_block_tag', None))
        self.adj_cb = kwargs.pop("adj_cb", None)
        self.adj_bdy_cb = kwargs.pop("adj_bdy_cb", None)
        self.adj2_cb = kwargs.pop("adj2_cb", None)
        self.adj2_bdy_cb = kwargs.pop("adj2_bdy_cb", None)

        self.forward_args = []
        self.forward_kwargs = {}
        self.adj_args = []
        self.adj_kwargs = {}
        self.assemble_kwargs = {}

        # Equation LHS
        self.lhs = lhs
        # Equation RHS
        self.rhs = rhs
        # Solution function
        self.func = func
        self.function_space = self.func.function_space()
        # Boundary conditions
        self.bcs = []
        if bcs is not None:
            self.bcs = Enlist(bcs)

        self.linear = isinstance(self.lhs, ufl.BaseForm) and len(self.lhs.arguments()) == 2
        if isinstance(self.rhs, ufl.BaseForm):
            for c in self.rhs.coefficients():
                self.add_dependency(c, no_duplicates=True)

        for c in self.lhs.coefficients():
            self.add_dependency(c, no_duplicates=True)

        for bc in self.bcs:
            self.add_dependency(bc, no_duplicates=True)

        try:  # add all meshes as dependency
            for mesh in extract_domains(self.lhs):
                self.add_dependency(mesh, no_duplicates=True)
        except AttributeError:
            pass

        if isinstance(self.rhs, ufl.BaseForm):
            # add all meshes as dependency
            for mesh in extract_domains(self.rhs):
                self.add_dependency(mesh, no_duplicates=True)

        self._init_solver_parameters(args, kwargs)

    def _init_solver_parameters(self, args, kwargs):
        self.forward_args = kwargs.pop("forward_args", [])
        self.forward_kwargs = kwargs.pop("forward_kwargs", {})
        self.adj_args = kwargs.pop("adj_args", [])
        self.adj_kwargs = kwargs.pop("adj_kwargs", {})
        self.assemble_kwargs = {}

    def __str__(self):
        try:
            lhs_string = ufl2unicode(self.lhs)
        except AttributeError:
            lhs_string = str(self.lhs)
        try:
            rhs_string = ufl2unicode(self.rhs)
        except AttributeError:
            rhs_string = str(self.rhs)
        return f"solve({lhs_string} = {rhs_string})"

    def _create_F_form(self):
        # Process the equation forms, replacing values with checkpoints,
        # and gathering lhs and rhs in one single form.
        if self.linear:
            tmp_u = firedrake.Function(self.function_space)
            F_form = firedrake.action(self.lhs, tmp_u) - self.rhs
        else:
            tmp_u = self.func
            F_form = self.lhs

        replace_map = self._replace_map(F_form)
        replace_map[tmp_u] = self.get_outputs()[0].saved_output
        return ufl.replace(F_form, replace_map)

    def _homogenize_bcs(self):
        bcs = []
        for bc in self.bcs:
            if isinstance(bc, firedrake.DirichletBC):
                bc = bc.reconstruct(g=0)
            bcs.append(bc)
        return bcs

    def _create_initial_guess(self):
        return firedrake.Function(self.function_space)

    def _recover_bcs(self):
        bcs = []
        for block_variable in self.get_dependencies():
            c = block_variable.output
            c_rep = block_variable.saved_output

            if isinstance(c, firedrake.DirichletBC):
                bcs.append(c_rep)
        return bcs

    def _replace_map(self, form):
        replace_coeffs = {}
        for block_variable in self.get_dependencies():
            coeff = block_variable.output
            if coeff in form.coefficients():
                replace_coeffs[coeff] = block_variable.saved_output
        return replace_coeffs

    def _replace_form(self, form, func=None):
        """Replace the form coefficients with checkpointed values.

        func represents the initial guess if relevant.
        """
        replace_map = self._replace_map(form)
        if func is not None and self.func in replace_map:
            firedrake.Function.assign(func, replace_map[self.func])
            replace_map[self.func] = func
        return ufl.replace(form, replace_map)

    def _should_compute_boundary_adjoint(self, relevant_dependencies):
        # Check if DirichletBC derivative is relevant
        bdy = False
        for _, dep in relevant_dependencies:
            if isinstance(dep.output, firedrake.DirichletBC):
                bdy = True
                break
        return bdy

    @property
    def adj_sol(self):
        return self.adj_state

    @adj_sol.setter
    def adj_sol(self, value):
        if self.adj_state is None:
            self.adj_state = value.copy(deepcopy=True)
        else:
            self.adj_state.assign(value)

    def prepare_evaluate_adj(self, inputs, adj_inputs, relevant_dependencies):
        fwd_block_variable = self.get_outputs()[0]
        u = fwd_block_variable.output

        dJdu = adj_inputs[0]

        F_form = self._create_F_form()

        dFdu = firedrake.derivative(
            F_form,
            fwd_block_variable.saved_output,
            firedrake.TrialFunction(
                u.function_space()
            )
        )
        dFdu_form = firedrake.adjoint(dFdu)
        dJdu = dJdu.copy()

        compute_bdy = self._should_compute_boundary_adjoint(
            relevant_dependencies
        )
        adj_sol, adj_sol_bdy = self._assemble_and_solve_adj_eq(
            dFdu_form, dJdu, compute_bdy
        )
        self.adj_sol = adj_sol
        if self.adj_cb is not None:
            self.adj_cb(adj_sol)
        if self.adj_bdy_cb is not None and compute_bdy:
            self.adj_bdy_cb(adj_sol_bdy)

        r = {}
        r["form"] = F_form
        r["adj_sol"] = adj_sol
        r["adj_sol_bdy"] = adj_sol_bdy
        return r

    def evaluate_adj_component(self, inputs, adj_inputs, block_variable, idx,
                               prepared=None):
        if not self.linear and self.func == block_variable.output:
            # We are not able to calculate derivatives wrt initial guess.
            return None
        F_form = prepared["form"]
        adj_sol = prepared["adj_sol"]
        adj_sol_bdy = prepared["adj_sol_bdy"]
        c = block_variable.output
        c_rep = block_variable.saved_output

        if isinstance(c, (firedrake.Function, firedrake.Cofunction)):
            trial_function = firedrake.TrialFunction(c.function_space())
        elif isinstance(c, firedrake.DirichletBC):
            tmp_bc = c.reconstruct(
                g=extract_subfunction(adj_sol_bdy, c.function_space())
            )
            return [tmp_bc]
        elif isinstance(c, firedrake.MeshGeometry):
            # Using CoordinateDerivative requires us to do action before
            # differentiating, might change in the future.
            F_form_tmp = firedrake.action(F_form, adj_sol)
            X = firedrake.SpatialCoordinate(c_rep)
            dFdm = firedrake.derivative(
                -F_form_tmp, X,
                firedrake.TestFunction(c._ad_function_space())
            )

            if dFdm == 0:
                return firedrake.Function(c._ad_function_space().dual())

            dFdm = firedrake.assemble(dFdm, **self.assemble_kwargs)
            return dFdm

        dFdm = -firedrake.derivative(F_form, c_rep, trial_function)
        dFdm = firedrake.adjoint(dFdm)
        dFdm = firedrake.action(dFdm, adj_sol)
        dFdm = firedrake.assemble(dFdm, **self.assemble_kwargs)
        return dFdm

    def _assemble_dFdu_adj(self, dFdu_adj_form, **kwargs):
        return firedrake.assemble(dFdu_adj_form, **kwargs)

    def _assemble_and_solve_adj_eq(self, dFdu_adj_form, dJdu, compute_bdy):
        dJdu_copy = dJdu.copy()
        # Homogenize and apply boundary conditions on adj_dFdu.
        bcs = self._homogenize_bcs()
        dFdu = firedrake.assemble(dFdu_adj_form, bcs=bcs, **self.assemble_kwargs)

        adj_sol = firedrake.Function(self.function_space)
        firedrake.solve(
            dFdu, adj_sol, dJdu, *self.adj_args, **self.adj_kwargs
        )

        adj_sol_bdy = None
        if compute_bdy:
            adj_sol_bdy = self._compute_adj_bdy(
                adj_sol, adj_sol_bdy, dFdu_adj_form, dJdu_copy)

        return adj_sol, adj_sol_bdy

    def _compute_adj_bdy(self, adj_sol, adj_sol_bdy, dFdu_adj_form, dJdu):
        adj_sol_bdy = firedrake.assemble(dJdu - firedrake.action(dFdu_adj_form, adj_sol))
        return adj_sol_bdy.riesz_representation("l2")

    def prepare_evaluate_tlm(self, inputs, tlm_inputs, relevant_outputs):
        pass

    def evaluate_tlm_component(self, inputs, tlm_inputs, block_variable, idx,
                               prepared=None):
        fwd_block_variable = self.get_outputs()[0]
        u = fwd_block_variable.output

        F_form = self._create_F_form()

        # Obtain dFdu.
        dFdu = firedrake.derivative(
            F_form,
            fwd_block_variable.saved_output,
            firedrake.TrialFunction(u.function_space())
        )
        V = self.get_outputs()[idx].output.function_space()

        bcs = []
        dFdm = 0.
        for block_variable in self.get_dependencies():
            tlm_value = block_variable.tlm_value
            c = block_variable.output
            c_rep = block_variable.saved_output

            if isinstance(c, firedrake.DirichletBC):
                if tlm_value is None:
                    bcs.append(c.reconstruct(g=0))
                else:
                    bcs.append(tlm_value)
                continue
            elif isinstance(c, firedrake.MeshGeometry):
                X = firedrake.SpatialCoordinate(c)
                c_rep = X

            if tlm_value is None:
                continue

            if c == self.func and not self.linear:
                continue

            dFdm += firedrake.derivative(-F_form, c_rep, tlm_value)

        if isinstance(dFdm, float):
            v = dFdu.arguments()[0]
            dFdm = firedrake.inner(
                firedrake.Constant(numpy.zeros(v.ufl_shape)), v
            ) * firedrake.dx

        dFdm = ufl.algorithms.expand_derivatives(dFdm)
        dFdm = firedrake.assemble(dFdm)
        dudm = firedrake.Function(V)
        result = self._assemble_and_solve_tlm_eq(
            firedrake.assemble(dFdu, bcs=bcs, **self.assemble_kwargs),
            dFdm, dudm, bcs
        )
        return result

    def _assemble_and_solve_tlm_eq(self, dFdu, dFdm, dudm, bcs):
        return self._assembled_solve(dFdu, dFdm, dudm, bcs)

    def _assemble_soa_eq_rhs(self, dFdu_form, adj_sol, hessian_input, d2Fdu2):
        # Start piecing together the rhs of the soa equation
        b = hessian_input.copy()
        if not d2Fdu2.empty():
            b_form = firedrake.action(firedrake.adjoint(d2Fdu2), adj_sol)
        else:
            b_form = d2Fdu2

        for bo in self.get_dependencies():
            c = bo.output
            c_rep = bo.saved_output
            tlm_input = bo.tlm_value

            if (c == self.func and not self.linear) or tlm_input is None:
                continue

            if isinstance(c, firedrake.MeshGeometry):
                X = firedrake.SpatialCoordinate(c)
                dFdu_adj = firedrake.action(firedrake.adjoint(dFdu_form),
                                            adj_sol)
                d2Fdudm = ufl.algorithms.expand_derivatives(
                    firedrake.derivative(dFdu_adj, X, tlm_input))
                if not d2Fdudm.empty():
                    b_form += d2Fdudm
            elif not isinstance(c, firedrake.DirichletBC):
                dFdu_adj = firedrake.action(firedrake.adjoint(dFdu_form),
                                            adj_sol)
                # b_form += firedrake.derivative(dFdu_adj, c_rep, tlm_input)
                bo_form = ufl.algorithms.expand_derivatives(
                    firedrake.derivative(dFdu_adj, c_rep, tlm_input))
                b_form += bo_form

        b_form = ufl.algorithms.expand_derivatives(b_form)
        if not b_form.empty():
            b -= firedrake.assemble(b_form)

        return b

    def _assemble_and_solve_soa_eq(self, dFdu_form, adj_sol, hessian_input,
                                   d2Fdu2, compute_bdy):
        b = self._assemble_soa_eq_rhs(dFdu_form, adj_sol, hessian_input,
                                      d2Fdu2)
        dFdu_form = firedrake.adjoint(dFdu_form)
        adj_sol2, adj_sol2_bdy = self._assemble_and_solve_adj_eq(dFdu_form, b,
                                                                 compute_bdy)
        if self.adj2_cb is not None:
            self.adj2_cb(adj_sol2)
        if self.adj2_bdy_cb is not None and compute_bdy:
            self.adj2_bdy_cb(adj_sol2_bdy)
        return adj_sol2, adj_sol2_bdy

    def prepare_evaluate_hessian(self, inputs, hessian_inputs, adj_inputs,
                                 relevant_dependencies):
        # First fetch all relevant values
        fwd_block_variable = self.get_outputs()[0]
        hessian_input = hessian_inputs[0]
        tlm_output = fwd_block_variable.tlm_value

        if hessian_input is None:
            return

        if tlm_output is None:
            return

        F_form = self._create_F_form()

        # Using the equation Form derive dF/du, d^2F/du^2 * du/dm * direction.
        dFdu_form = firedrake.derivative(F_form,
                                         fwd_block_variable.saved_output)
        d2Fdu2 = ufl.algorithms.expand_derivatives(
            firedrake.derivative(dFdu_form, fwd_block_variable.saved_output,
                                 tlm_output))

        adj_sol = self.adj_sol
        if adj_sol is None:
            raise RuntimeError("Hessian computation was run before adjoint.")
        bdy = self._should_compute_boundary_adjoint(relevant_dependencies)
        adj_sol2, adj_sol2_bdy = self._assemble_and_solve_soa_eq(
            dFdu_form, adj_sol, hessian_input, d2Fdu2, bdy
        )

        r = {}
        r["adj_sol2"] = adj_sol2
        r["adj_sol2_bdy"] = adj_sol2_bdy
        r["form"] = F_form
        r["adj_sol"] = adj_sol

        return r

    def evaluate_hessian_component(self, inputs, hessian_inputs, adj_inputs,
                                   block_variable, idx, relevant_dependencies,
                                   prepared=None):
        c = block_variable.output
        if c == self.func and not self.linear:
            return None

        adj_sol2 = prepared["adj_sol2"]
        adj_sol2_bdy = prepared["adj_sol2_bdy"]
        F_form = prepared["form"]
        adj_sol = prepared["adj_sol"]
        fwd_block_variable = self.get_outputs()[0]
        tlm_output = fwd_block_variable.tlm_value

        c_rep = block_variable.saved_output

        # If m = DirichletBC then d^2F(u,m)/dm^2 = 0 and d^2F(u,m)/dudm = 0,
        # so we only have the term dF(u,m)/dm * adj_sol2
        if isinstance(c, firedrake.DirichletBC):
            tmp_bc = c.reconstruct(
                g=extract_subfunction(adj_sol2_bdy, c.function_space())
            )
            return [tmp_bc]

        if isinstance(c, firedrake.MeshGeometry):
            X = firedrake.SpatialCoordinate(c)
            W = c._ad_function_space()
        else:
            W = c.function_space()

        dc = firedrake.TestFunction(W)
        form_adj = firedrake.action(F_form, adj_sol)
        form_adj2 = firedrake.action(F_form, adj_sol2)
        if isinstance(c, firedrake.MeshGeometry):
            dFdm_adj = firedrake.derivative(form_adj, X, dc)
            dFdm_adj2 = firedrake.derivative(form_adj2, X, dc)
        else:
            dFdm_adj = firedrake.derivative(form_adj, c_rep, dc)
            dFdm_adj2 = firedrake.derivative(form_adj2, c_rep, dc)

        # TODO: Old comment claims this might break on split. Confirm if true
        # or not.
        d2Fdudm = ufl.algorithms.expand_derivatives(
            firedrake.derivative(dFdm_adj, fwd_block_variable.saved_output,
                                 tlm_output))

        d2Fdm2 = 0
        # We need to add terms from every other dependency
        # i.e. the terms d^2F/dm_1dm_2
        for _, bv in relevant_dependencies:
            c2 = bv.output
            c2_rep = bv.saved_output

            if isinstance(c2, firedrake.DirichletBC):
                continue

            tlm_input = bv.tlm_value
            if tlm_input is None:
                continue

            if c2 == self.func and not self.linear:
                continue

            # TODO: If tlm_input is a Sum, this crashes in some instances?
            if isinstance(c2_rep, firedrake.MeshGeometry):
                X = firedrake.SpatialCoordinate(c2_rep)
                d2Fdm2 += ufl.algorithms.expand_derivatives(
                    firedrake.derivative(dFdm_adj, X, tlm_input)
                )
            else:
                d2Fdm2 += ufl.algorithms.expand_derivatives(
                    firedrake.derivative(dFdm_adj, c2_rep, tlm_input)
                )

        hessian_form = ufl.algorithms.expand_derivatives(
            d2Fdm2 + dFdm_adj2 + d2Fdudm
        )
        hessian_output = 0
        if not hessian_form.empty():
            hessian_output = firedrake.assemble(hessian_form)
            hessian_output *= -1.

        return hessian_output

    def prepare_recompute_component(self, inputs, relevant_outputs):
        return self._replace_recompute_form()

    def _replace_recompute_form(self):
        func = self._create_initial_guess()

        bcs = self._recover_bcs()
        lhs = self._replace_form(self.lhs, func=func)
        rhs = 0
        if self.linear:
            rhs = self._replace_form(self.rhs)

        return lhs, rhs, func, bcs

    def _forward_solve(self, lhs, rhs, func, bcs):
        firedrake.solve(lhs == rhs, func, bcs, *self.forward_args,
                        **self.forward_kwargs)
        return func

    def _assembled_solve(self, lhs, rhs, func, bcs, **kwargs):
        firedrake.solve(lhs, func, rhs, **kwargs)
        return func

    def recompute_component(self, inputs, block_variable, idx, prepared):
        lhs, rhs, func, bcs = prepared
        result = self._forward_solve(lhs, rhs, func, bcs)
        if isinstance(block_variable.checkpoint, firedrake.Function):
            result = block_variable.checkpoint.assign(result)
        return maybe_disk_checkpoint(result)


def solve_init_params(self, args, kwargs, varform):
    if len(self.forward_args) <= 0:
        self.forward_args = args
    if len(self.forward_kwargs) <= 0:
        self.forward_kwargs = kwargs.copy()

    if len(self.adj_args) <= 0:
        self.adj_args = self.forward_args

    if len(self.adj_kwargs) <= 0:
        self.adj_kwargs = self.forward_kwargs.copy()

        # The adjoint operator is the transpose, so nullspace and transpose_nullspace
        # swap. Without a transpose_nullspace, the operator is taken as symmetric.
        if "nullspace" in self.adj_kwargs or "transpose_nullspace" in self.adj_kwargs:
            nullspace = self.adj_kwargs.get("nullspace")
            transpose_nullspace = self.adj_kwargs.get("transpose_nullspace")
            if transpose_nullspace is None:
                transpose_nullspace = nullspace
            self.adj_kwargs["nullspace"] = transpose_nullspace
            self.adj_kwargs["transpose_nullspace"] = nullspace

        if varform:
            if "J" in self.forward_kwargs:
                self.adj_kwargs["J"] = firedrake.adjoint(
                    self.forward_kwargs["J"]
                )
            if "Jp" in self.forward_kwargs:
                self.adj_kwargs["Jp"] = firedrake.adjoint(
                    self.forward_kwargs["Jp"]
                )

            if "M" in self.forward_kwargs:
                raise NotImplementedError(
                    "Annotation of adaptive solves not implemented."
                )
            # The adjoint solves do not use the application context or the
            # callbacks of the forward solver.
            for key in ("appctx", "pre_jacobian_callback", "post_jacobian_callback",
                        "pre_function_callback", "post_function_callback",
                        "marking_callback"):
                self.adj_kwargs.pop(key, None)

    if hasattr(self, "tlm_args") and len(self.tlm_args) <= 0:
        self.tlm_args = self.adj_args

    if hasattr(self, "tlm_kwargs") and len(self.tlm_kwargs) <= 0:
        self.tlm_kwargs = self.adj_kwargs.copy()
        # The tangent linear operator is the forward Jacobian, so it gets the forward appctx.
        if "appctx" in self.forward_kwargs:
            self.tlm_kwargs["appctx"] = self.forward_kwargs["appctx"]

    solver_params = kwargs.get("solver_parameters", None)
    if solver_params is not None and "mat_type" in solver_params:
        self.assemble_kwargs["mat_type"] = solver_params["mat_type"]

    if varform:
        if "appctx" in kwargs:
            self.assemble_kwargs["appctx"] = kwargs["appctx"]


class SolveVarFormBlock(GenericSolveBlock):
    def __init__(self, equation, func, bcs=[], *args, **kwargs):
        lhs = equation.lhs
        rhs = equation.rhs
        super().__init__(lhs, rhs, func, bcs, *args, **kwargs)

    def _init_solver_parameters(self, args, kwargs):
        super()._init_solver_parameters(args, kwargs)
        solve_init_params(self, args, kwargs, varform=True)


class NonlinearVariationalSolveBlock(GenericSolveBlock):
    def __init__(self, equation, func, bcs, adj_cache, problem_forms,
                 solver_kwargs, **kwargs):
        lhs = equation.lhs
        rhs = equation.rhs

        self._adj_cache = adj_cache
        self._dFdm_cache = adj_cache.setdefault("dFdm_cache", {})
        self.solver_kwargs = solver_kwargs

        super().__init__(lhs, rhs, func, bcs, **{**solver_kwargs, **kwargs})

        # The forward solve also assembles the Jacobian, preconditioner and objective.
        for form in problem_forms:
            if form is not None:
                for coeff in form.coefficients():
                    self.add_dependency(coeff, no_duplicates=True)

    def _init_solver_parameters(self, args, kwargs):
        super()._init_solver_parameters(args, kwargs)
        solve_init_params(self, args, kwargs, varform=True)

    def recompute_component(self, inputs, block_variable, idx, prepared):
        tape = get_working_tape()
        if self._ad_solvers["recompute_count"] == tape.recompute_count - 1:
            # Update how many times the block has been recomputed.
            self._ad_solvers["recompute_count"] = tape.recompute_count
            if self._ad_solvers["forward_nlvs"]._problem._constant_jacobian:
                self._ad_solvers["forward_nlvs"].invalidate_jacobian()
                self._ad_solvers["update_adjoint"] = True
        return super().recompute_component(inputs, block_variable, idx, prepared)

    def _forward_solve(self, lhs, rhs, func, bcs, **kwargs):
        self._ad_solver_replace_forms()
        self._ad_solvers["forward_nlvs"].solve()
        func.assign(self._ad_solvers["forward_nlvs"]._problem.u)
        return func

    def _adjoint_solve(self, dJdu, compute_bdy):
        dJdu_copy = dJdu.copy()
        # Homogenize and apply boundary conditions on adj_dFdu and dJdu.
        for bc in self.bcs:
            bc.zero(dJdu)

        if (
            self._ad_solvers["forward_nlvs"]._problem._constant_jacobian
            and self._ad_solvers["update_adjoint"]
        ):
            # Update left hand side of the adjoint equation.
            self._ad_solver_replace_forms(SolverType.ADJOINT)
            self._ad_solvers["adjoint_lvs"].invalidate_jacobian()
            self._ad_solvers["update_adjoint"] = False
        elif not self._ad_solvers["forward_nlvs"]._problem._constant_jacobian:
            # Update left hand side of the adjoint equation.
            self._ad_solver_replace_forms(SolverType.ADJOINT)

        # Update the right hand side of the adjoint equation.
        # problem.F._component[1] is the right hand side of the adjoint.
        self._ad_solvers["adjoint_lvs"]._problem.F._components[1].assign(dJdu)

        # Solve the adjoint linear variational solver.
        self._ad_solvers["adjoint_lvs"].solve()
        u_sol = self._ad_solvers["adjoint_lvs"]._problem.u

        adj_sol_bdy = None
        if compute_bdy:
            jac_adj = self._ad_solvers["adjoint_lvs"]._problem.J
            adj_sol_bdy = self._compute_adj_bdy(
                u_sol, adj_sol_bdy, jac_adj, dJdu_copy)
        return u_sol, adj_sol_bdy

    def _ad_assign_map(self, form, solver):
        if solver == SolverType.FORWARD:
            count_map = self._ad_solvers["forward_nlvs"]._problem._ad_count_map
        else:
            count_map = self._ad_solvers["adjoint_lvs"]._problem._ad_count_map
        assign_map = {}
        form_ad_count_map = dict((count_map[coeff], coeff)
                                 for coeff in form.coefficients())
        for block_variable in self.get_dependencies():
            coeff = block_variable.output
            if isinstance(coeff,
                          (firedrake.Coefficient, firedrake.Constant,
                           firedrake.Cofunction)):
                coeff_count = coeff.count()
                if coeff_count in form_ad_count_map:
                    assign_map[form_ad_count_map[coeff_count]] = \
                        block_variable.saved_output

        if (
            solver == SolverType.ADJOINT
            and not self._ad_solvers["forward_nlvs"]._problem._constant_jacobian
        ):
            block_variable = self.get_outputs()[0]
            coeff_count = block_variable.output.count()
            if coeff_count in form_ad_count_map:
                assign_map[form_ad_count_map[coeff_count]] = \
                    block_variable.saved_output
        return assign_map

    def _ad_assign_coefficients(self, form, solver):
        assign_map = self._ad_assign_map(form, solver)
        for coeff, value in assign_map.items():
            coeff.assign(value)

    def _ad_assign_bcs(self, problem):
        for block_variable in self.get_dependencies():
            bc = block_variable.output
            if bc in problem._ad_bc_map:
                problem._ad_bc_map[bc].function_arg.assign(
                    block_variable.saved_output.function_arg)

    def _ad_solver_replace_forms(self, solver=SolverType.FORWARD):
        if solver == SolverType.FORWARD:
            problem = self._ad_solvers["forward_nlvs"]._problem
            for form in (problem.F, problem.J, problem.Jp, problem.E):
                if form is not None:
                    self._ad_assign_coefficients(form, solver)
            self._ad_assign_bcs(problem)
        else:
            self._ad_assign_coefficients(
                self._ad_solvers["adjoint_lvs"]._problem.J, solver)

    def prepare_evaluate_adj(self, inputs, adj_inputs, relevant_dependencies):
        compute_bdy = self._should_compute_boundary_adjoint(
            relevant_dependencies
        )
        adj_sol, adj_sol_bdy = self._adjoint_solve(adj_inputs[0], compute_bdy)
        self.adj_sol = adj_sol
        if self.adj_cb is not None:
            self.adj_cb(adj_sol)
        if self.adj_bdy_cb is not None and compute_bdy:
            self.adj_bdy_cb(adj_sol_bdy)

        r = {}
        r["form"] = self._create_F_form()
        r["adj_sol"] = self.adj_state
        r["adj_sol_bdy"] = adj_sol_bdy
        return r

    def evaluate_adj_component(self, inputs, adj_inputs, block_variable, idx,
                               prepared=None):
        if not self.linear and self.func == block_variable.output:
            # We are not able to calculate derivatives wrt initial guess.
            return None
        F_form = prepared["form"]
        adj_sol = prepared["adj_sol"]
        adj_sol_bdy = prepared["adj_sol_bdy"]
        c = block_variable.output
        c_rep = block_variable.saved_output

        if isinstance(c, (firedrake.Function, firedrake.Cofunction)):
            trial_function = firedrake.TrialFunction(c.function_space())
        elif isinstance(c, firedrake.Constant):
            try:
                mesh = extract_unique_domain(F_form)
            except ValueError:
                raise ValueError("Expecting a single mesh")
            trial_function = firedrake.TrialFunction(
                c._ad_function_space(mesh)
            )
        elif isinstance(c, firedrake.DirichletBC):
            tmp_bc = c.reconstruct(
                g=extract_subfunction(adj_sol_bdy, c.function_space())
            )
            return [tmp_bc]
        elif isinstance(c, firedrake.MeshGeometry):
            # Using CoordianteDerivative requires us to do action before
            # differentiating, might change in the future.
            F_form_tmp = firedrake.action(F_form, adj_sol)
            X = firedrake.SpatialCoordinate(c_rep)
            dFdm = firedrake.derivative(-F_form_tmp, X, firedrake.TestFunction(
                c._ad_function_space())
            )

            dFdm = firedrake.assemble(dFdm, **self.assemble_kwargs)
            return dFdm

        # dFdm_cache works with original variables, not block saved outputs.
        if c in self._dFdm_cache:
            dFdm = self._dFdm_cache[c]
        else:
            dFdm = -firedrake.derivative(self.lhs, c, trial_function)
            dFdm = firedrake.adjoint(dFdm)
            self._dFdm_cache[c] = dFdm

        # Replace the form coefficients with checkpointed values.
        replace_map = self._replace_map(dFdm)
        replace_map[self.func] = self.get_outputs()[0].saved_output
        dFdm = replace(dFdm, replace_map)

        if isinstance(dFdm, firedrake.Argument):
            #  Corner case. Should be fixed more permanently upstream in UFL.
            #  See: https://github.com/FEniCS/ufl/issues/395
            dFdm = ufl.Action(dFdm, adj_sol)
        else:
            dFdm = dFdm * adj_sol
        dFdm = firedrake.assemble(dFdm, **self.assemble_kwargs)

        return dFdm


class ProjectBlock(CachedSolverBlock):
    pass


class SupermeshProjectBlock(Block):
    r"""A block for annotating supermesh projection.

    Suppose we have a source space, :math:`V_A`, and a target space,
    :math:`V_B`. Projecting a source from :math:`V_A` to :math:`V_B` amounts to
    solving the linear system

    .. math::
        M_B * v_B = M_{AB} * v_A,

    where
      * :math:`M_B` is the mass matrix on :math:`V_B`,
      * :math:`M_{AB}` is the mixed mass matrix for :math:`V_A` and
        :math:`V_B`,
      * :math:`v_A` and :math:`v_B` are vector representations of the source
        and target :class:`firedrake.function.Function`\s.

    This can be broken into two steps:
      Step 1. form RHS, multiplying the source with the mixed mass matrix;

      Step 2. solve linear system.
    """
    def __init__(self, source, target_space, target, bcs=[], **kwargs):
        super(SupermeshProjectBlock, self).__init__(
            ad_block_tag=kwargs.pop("ad_block_tag", None)
        )
        import firedrake.supermeshing as supermesh

        # Process args and kwargs
        if not isinstance(source, firedrake.Function):
            raise NotImplementedError(
                f"Source function must be a Function, not {type(source)}."
            )
        if bcs != []:
            raise NotImplementedError(
                "Boundary conditions not yet considered."
            )

        # Store spaces
        mesh = kwargs.pop("mesh", None)
        if mesh is None:
            mesh = target_space.mesh()
        self.source_space = source.function_space()
        self.target_space = target_space
        self.projector = firedrake.Projector(source, target_space, **kwargs)

        # Assemble mixed mass matrix
        with stop_annotating():
            self.mixed_mass = supermesh.assemble_mixed_mass_matrix(
                source.function_space(), target_space
            )

        # Add dependencies
        self.add_dependency(source, no_duplicates=True)
        for bc in bcs:
            self.add_dependency(bc, no_duplicates=True)

    def apply_mixedmass(self, a):
        b = firedrake.Function(self.target_space.dual())
        with a.dat.vec_ro as vsrc, b.dat.vec_wo as vrhs:
            self.mixed_mass.mult(vsrc, vrhs)
        return b

    def recompute_component(self, inputs, block_variable, idx, prepared):
        if not isinstance(inputs[0], firedrake.Function):
            raise NotImplementedError(
                f"Source function must be a Function, not {type(inputs[0])}."
            )
        target = firedrake.Function(self.target_space)
        rhs = self.apply_mixedmass(inputs[0])      # Step 1
        self.projector.apply_massinv(target, rhs)  # Step 2
        return maybe_disk_checkpoint(target)

    def _recompute_component_transpose(self, inputs):
        if not isinstance(inputs[0], firedrake.Cofunction):
            raise NotImplementedError(
                f"Source function must be a Cofunction, not {type(inputs[0])}."
            )
        out = firedrake.Cofunction(self.source_space.dual())
        tmp = firedrake.Function(self.target_space)
        # Adjoint of step 2 (mass is self-adjoint)
        self.projector.apply_massinv(tmp, inputs[0])
        with tmp.dat.vec_ro as vtmp, out.dat.vec_wo as vout:
            self.mixed_mass.multTranspose(vtmp, vout)  # Adjoint of step 1
        return out

    def evaluate_adj_component(self, inputs, adj_inputs, block_variable, idx,
                               prepared=None):
        """Evaluate the adjoint to one output of the block.

        Recall that the forward propagation can be broken down as:
          Step 1. multiply :math:`w := M_{AB} * v_A`;

          Step 2. solve :math:`M_B * v_B = w`.

        For a seed vector :math:`v_B^{seed}` from the target space, the adjoint
        is given by:

          Adjoint of step 2. solve :math:`M_B^T * w = v_B^{seed}` for `w`;

          Adjoint of step 1. multiply :math:`v_A^{adj} := M_{AB}^T * w`.
        """
        if len(adj_inputs) != 1:
            raise NotImplementedError(
                "SupermeshProjectBlock must have a single output"
            )
        return self._recompute_component_transpose(adj_inputs)

    def evaluate_tlm_component(self, inputs, tlm_inputs, block_variable, idx,
                               prepared=None):
        """Evaluate the tangent linear model (TLM) component of the block.

        Given that the input is a `Function`, we just have a linear operation.

        As such, the tlm is just the sum of each tlm input projected into the
        target space.
        """
        dJdm = firedrake.Function(self.target_space)
        for tlm_input in tlm_inputs:
            if tlm_input is None:
                continue
            dJdm += self.recompute_component([tlm_input], block_variable, idx,
                                             prepared)
        return dJdm

    def evaluate_hessian_component(self, inputs, hessian_inputs, adj_inputs,
                                   block_variable, idx,
                                   relevant_dependencies, prepared=None):
        if len(hessian_inputs) != 1:
            raise NotImplementedError(
                "SupermeshProjectBlock must have a single output"
            )
        return self.evaluate_adj_component(inputs, hessian_inputs,
                                           block_variable, idx)

    def __str__(self):
        target_string = f"〈{str(self.target_space.ufl_element().shortstr())}〉"
        return f"project({self.get_dependencies()[0]}, {target_string}))"
