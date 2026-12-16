import abc
import ufl
import warnings
import finat.ufl
from ufl.domain import extract_unique_domain
from typing import Optional, Union

import firedrake
from firedrake.bcs import BCBase
from firedrake.petsc import PETSc
from functools import cached_property

from firedrake import functionspaceimpl
from firedrake import function
from firedrake.adjoint_utils import annotate_project, annotate_super_project, ProjectorMixin


__all__ = ['project', 'Projector']


def sanitise_input(v, V):
    if isinstance(v, function.Function):
        return v
    elif isinstance(v, ufl.classes.Expr):
        return v
    else:
        raise ValueError(f"Can't project from source object {v!r}")


def create_output(V, name=None):
    if isinstance(V, functionspaceimpl.WithGeometry):
        return function.Function(V, name=name)
    elif isinstance(V, function.Function):
        return V
    else:
        raise ValueError(f"Can't project into target object {V!r}")


def check_meshes(source, target):
    source_mesh = extract_unique_domain(source)
    target_mesh = extract_unique_domain(target)
    if source_mesh is None:
        source_mesh = target_mesh
    if target_mesh is None:
        raise ValueError("Target space must have a mesh")
    if source_mesh.ufl_cell() != target_mesh.ufl_cell():
        raise ValueError(f"Mismatching cells in source ({source_mesh.ufl_cell()!r}) and target ({target_mesh.ufl_cell()!r}) meshes")
    return source_mesh, target_mesh


@PETSc.Log.EventDecorator()
@annotate_project
def project(
    v: ufl.core.expr.Expr,
    V: Union[firedrake.functionspaceimpl.WithGeometry, firedrake.Function],
    bcs: Optional[BCBase] = None,
    solver_parameters: Optional[dict] = None,
    form_compiler_parameters: Optional[dict] = None,
    use_slate_for_inverse: Optional[bool] = True,
    quadrature_degree: Optional[Union[int, tuple[int]]] = None,
    name: Optional[str] = None,
    ad_block_tag: Optional[str] = None
) -> firedrake.Function:
    """Project a UFL expression into a :class:`.FunctionSpace`.

    Parameters
    ----------
    v : ufl.core.expr.Expr
        The :class:`ufl.core.expr.Expr` to project.
    V : firedrake.functionspaceimpl.WithGeometry | firedrake.function.Function
        The :class:`.FunctionSpace` or :class:`firedrake.function.Function` to project into.
    bcs : firedrake.bcs.BCBase | collections.abc.Sequence[firedrake.bcs.BCBase] | None
        Boundary conditions to apply in the projection.
    solver_parameters : dict | None
        Parameters to pass to the solver used when projecting.
    form_compiler_parameters : dict | None
        Parameters to the form compiler.
    use_slate_for_inverse : bool | None
        Compute mass inverse cell-wise using SLATE (ignored for non-DG
        function spaces).
    quadrature_degree : int | tuple[int, ...] | None
        Quadrature degree to use when approximating integrands.
    name : str | None
        The name of the resulting :class:`firedrake.function.Function`.
    ad_block_tag : str | None
        String for tagging the resulting block on the Pyadjoint tape.

    Returns
    -------
    firedrake.function.Function
        The :class:`firedrake.function.Function` on the new :class:`.FunctionSpace`.

    Notes
    -----
    It is possible to project onto the trace space 'DGT', but not onto
    other trace spaces e.g. into the restriction of CG onto the facets.

    If ``V`` is a :class:`firedrake.function.Function` then ``v`` is projected into ``V``
    and ``V`` is returned. If ``V`` is a :class:`.FunctionSpace` then
    ``v`` is projected into a new :class:`firedrake.function.Function` and that
    :class:`firedrake.function.Function` is returned.
    """
    val = Projector(
        v,
        V,
        bcs=bcs,
        solver_parameters=solver_parameters,
        form_compiler_parameters=form_compiler_parameters,
        use_slate_for_inverse=use_slate_for_inverse,
        quadrature_degree=quadrature_degree,
        ad_block_tag=ad_block_tag,
    ).project()
    val.rename(name)
    return val


class Assigner:
    def __init__(self, source, target, **kwargs):
        self.source = source
        self.target = target
        self._kwargs = kwargs

    def project(self):
        self.target.assign(self.source, **self._kwargs)
        return self.target


class ProjectorBase(metaclass=abc.ABCMeta):
    def __init__(
        self, source, target, bcs=None, solver_parameters=None,
        form_compiler_parameters=None, constant_jacobian=True,
        use_slate_for_inverse=True, quadrature_degree=None
    ):
        if quadrature_degree is not None:
            warnings.warn(f"Passing 'quadrature_degree' to {type(self).__name__} is deprecated, "
                          "please instead set inside the form compiler parameters", FutureWarning)
            if form_compiler_parameters is not None:
                if "quadrature_degree" in form_compiler_parameters:
                    raise ValueError("Cannot pass quadrature degree twice")
                form_compiler_parameters = form_compiler_parameters.copy()
            else:
                form_compiler_parameters = {}
            form_compiler_parameters["quadrature_degree"] = quadrature_degree
        if solver_parameters is None:
            solver_parameters = {}
        else:
            solver_parameters = solver_parameters.copy()
        solver_parameters.setdefault("ksp_type", "cg")
        solver_parameters.setdefault("ksp_rtol", 1e-8)
        mat_type = solver_parameters.get("mat_type", firedrake.parameters["default_matrix_type"])
        if mat_type == "nest":
            solver_parameters.setdefault("pc_type", "fieldsplit")
            solver_parameters.setdefault("fieldsplit_pc_type", "bjacobi")
            solver_parameters.setdefault("fieldsplit_sub_pc_type", "icc")
        elif mat_type == "matfree":
            solver_parameters.setdefault("pc_type", "jacobi")
        else:
            solver_parameters.setdefault("pc_type", "bjacobi")
            solver_parameters.setdefault("sub_pc_type", "icc")
        self.source = source
        self.target = target
        self.solver_parameters = solver_parameters
        self.form_compiler_parameters = form_compiler_parameters
        self.bcs = bcs
        self.constant_jacobian = constant_jacobian

        F = self.target.function_space()
        if type(F.ufl_element()) is finat.ufl.MixedElement:
            slate_supported = False
            needs_trace = False
        else:
            slate_supported = F.finat_element.is_dg() and not F.mesh().variable_layers
            needs_trace = F.ufl_element().family() in {"HDiv Trace", "Boundary Quadrature"}

        self.use_slate_for_inverse = use_slate_for_inverse and slate_supported
        self.needs_trace = needs_trace

    @cached_property
    def A(self):
        F = self.target.function_space()
        u = firedrake.TrialFunction(F)
        v = firedrake.TestFunction(F)
        if self.needs_trace:
            if F.extruded:
                a = (
                    firedrake.inner(u, v)*firedrake.ds_t
                    + firedrake.inner(u, v)*firedrake.ds_v
                    + firedrake.inner(u, v)*firedrake.ds_b
                    + firedrake.inner(u('+'), v('+'))*firedrake.dS_h
                    + firedrake.inner(u('+'), v('+'))*firedrake.dS_v
                )
            else:
                a = (
                    firedrake.inner(u, v)*firedrake.ds
                    + firedrake.inner(u('+'), v('+'))*firedrake.dS
                )
        else:
            a = firedrake.inner(u, v)*firedrake.dx
        if self.use_slate_for_inverse:
            a = firedrake.Tensor(a).inv
        A = firedrake.assemble(a, bcs=self.bcs,
                               mat_type=self.solver_parameters.get("mat_type"),
                               form_compiler_parameters=self.form_compiler_parameters)
        return A

    @cached_property
    def solver(self):
        return firedrake.LinearSolver(self.A, solver_parameters=self.solver_parameters)

    def apply_massinv(self, target, rhs):
        if not self.constant_jacobian:
            firedrake.assemble(self.A.a, tensor=self.A, bcs=self.bcs,
                               form_compiler_parameters=self.form_compiler_parameters)
        if self.use_slate_for_inverse:
            def solve(x, b):
                with x.dat.vec_wo as x_, b.dat.vec_ro as b_:
                    self.A.petscmat.mult(b_, x_)
            return solve(target, rhs)
        else:
            return self.solver.solve(target, rhs)

    @cached_property
    def residual(self):
        return firedrake.Cofunction(self.target.function_space().dual())

    @abc.abstractproperty
    def rhs(self):
        pass

    def project(self):
        self.apply_massinv(self.target, self.rhs)
        return self.target


class BasicProjector(ProjectorBase, ProjectorMixin):
    """A basic projector projects a UFL expression into a function space
    and places the result in a function from that function space,
    allowing the solver to be reused. The difference to the
    :class:`.SupermeshProjector` is that both function spaces are
    defined on the same mesh.
    """

    def __init__(self, *args, ad_block_tag=None, **kwargs):
        ProjectorBase.__init__(self, *args, **kwargs)
        ProjectorMixin.__init__(self, ad_block_tag=ad_block_tag)

    @cached_property
    def rhs_form(self):
        v = firedrake.TestFunction(self.target.function_space())
        F = self.target.function_space()
        if self.needs_trace:
            # Project onto a trace space by supplying the respective form on the facets.
            # The measures on the facets differ between extruded and non-extruded mesh.
            # FIXME The restrictions of cg onto the facets is also a trace space,
            # but we only cover DGT and BQ.
            if F.extruded:
                form = (
                    firedrake.inner(self.source, v)*firedrake.ds_t
                    + firedrake.inner(self.source, v)*firedrake.ds_v
                    + firedrake.inner(self.source, v)*firedrake.ds_b
                    + firedrake.inner(firedrake.avg(self.source), firedrake.avg(v))*firedrake.dS_h
                    + firedrake.inner(firedrake.avg(self.source), firedrake.avg(v))*firedrake.dS_v
                )
            else:
                form = (
                    firedrake.inner(self.source, v)*firedrake.ds
                    + firedrake.inner(firedrake.avg(self.source), firedrake.avg(v))*firedrake.dS
                )

        else:
            form = firedrake.inner(self.source, v)*firedrake.dx
        return form

    @ProjectorMixin._ad_annotate_project
    def project(self):
        return super().project()

    @cached_property
    def assembler(self):
        from firedrake.assemble import get_assembler
        return get_assembler(self.rhs_form,
                             form_compiler_parameters=self.form_compiler_parameters).assemble

    @property
    def rhs(self):
        self.assembler(tensor=self.residual)
        return self.residual


class SupermeshProjector(ProjectorBase):
    def __init__(self, *args, **kwargs):
        self._target_is_function = kwargs.pop("target_is_function", True)
        self.ad_block_tag = kwargs.pop("ad_block_tag", None)
        super().__init__(*args, **kwargs)

    @cached_property
    def mixed_mass(self):
        from firedrake.supermeshing import assemble_mixed_mass_matrix
        return assemble_mixed_mass_matrix(self.source.function_space(),
                                          self.target.function_space())

    @property
    def rhs(self):
        with self.source.dat.vec_ro as u, self.residual.dat.vec_wo as v:
            self.mixed_mass.mult(u, v)
        return self.residual

    @annotate_super_project
    def project(self):
        return super().project()


@PETSc.Log.EventDecorator()
def Projector(
    v: ufl.core.expr.Expr,
    v_out: Union[firedrake.functionspaceimpl.WithGeometry, firedrake.Function],
    bcs: Optional[BCBase] = None,
    solver_parameters: Optional[dict] = None,
    form_compiler_parameters: Optional[dict] = None,
    constant_jacobian: Optional[bool] = True,
    use_slate_for_inverse: Optional[bool] = False,
    quadrature_degree: Optional[Union[int, tuple[int]]] = None,
    ad_block_tag: Optional[str] = None,
):
    """Create a projector.

    A projector projects a UFL expression into a function space
    and places the result in a function from that function space,
    allowing the solver to be reused. Projection reverts to an assign
    operation if ``v`` is a :class:`firedrake.function.Function` and belongs to the same
    function space as ``v_out``.
    It is possible to project onto the trace space 'DGT', but not onto
    other trace spaces e.g. into the restriction of CG onto the facets.

    Parameters
    ----------
    v : ufl.core.expr.Expr
        The :class:`ufl.core.expr.Expr` to project.
    v_out : firedrake.functionspaceimpl.WithGeometry | firedrake.function.Function
        The :class:`.FunctionSpace` or :class:`firedrake.function.Function` to project into.
    bcs : firedrake.bcs.BCBase | collections.abc.Sequence[firedrake.bcs.BCBase] | None
        Boundary conditions to apply in the projection.
    solver_parameters : dict | None
        Parameters to pass to the solver used when projecting.
    form_compiler_parameters : dict | None
        Parameters to the form compiler.
    constant_jacobian : bool | None
        Whether the projection matrix constant between calls. Set to ``False``
        if using moving meshes.
    use_slate_for_inverse : bool | None
        Compute mass inverse cell-wise using SLATE (ignored for non-DG
        function spaces) (only valid for DG function spaces).
    quadrature_degree : int | tuple[int, ...] | None
        Quadrature degree to use when approximating integrands.
    ad_block_tag
        String for tagging the resulting block on the Pyadjoint tape.
    """
    target = create_output(v_out)
    source = sanitise_input(v, target.function_space())
    source_mesh, target_mesh = check_meshes(source, target)
    if source.ufl_shape != target.ufl_shape:
        raise ValueError(f"Shape mismatch between source {source.ufl_shape} and target {target.ufl_shape} in project")
    if isinstance(v, function.Function) and not bcs and v.function_space() == target.function_space():
        return Assigner(source, target, ad_block_tag=ad_block_tag)
    elif source_mesh == target_mesh:
        return BasicProjector(
            source, target, bcs=bcs, solver_parameters=solver_parameters,
            form_compiler_parameters=form_compiler_parameters,
            constant_jacobian=constant_jacobian,
            use_slate_for_inverse=use_slate_for_inverse,
            quadrature_degree=quadrature_degree,
            ad_block_tag=ad_block_tag,
        )
    else:
        if bcs is not None:
            raise ValueError("Haven't implemented supermesh projection with boundary conditions yet, sorry!")
        if not isinstance(source, function.Function) or source.ufl_element().family() == "Real":
            raise NotImplementedError(f"Only for source Functions, not {type(source)}")
        return SupermeshProjector(
            source, target, bcs=bcs, solver_parameters=solver_parameters,
            form_compiler_parameters=form_compiler_parameters,
            constant_jacobian=constant_jacobian,
            use_slate_for_inverse=use_slate_for_inverse,
            quadrature_degree=quadrature_degree,
            target_is_function=isinstance(v_out, firedrake.Function),
            ad_block_tag=ad_block_tag,
        )
