from collections.abc import Callable
from fractions import Fraction

import pyop3 as op3

from firedrake import ufl_expr, dmhooks
from firedrake.assemble import assemble, modified_lgmaps
from firedrake.interpolation import interpolate
from firedrake.function import Function
from firedrake.cofunction import Cofunction
from firedrake.mesh import extract_mesh_topologies
from firedrake.matrix import AssembledMatrix
from firedrake.petsc import PETSc
from ufl.duals import is_dual
from . import utils
from . import kernels


__all__ = ["prolong", "restrict", "inject", "assemble_prolongation_aij"]


def check_arguments(coarse, fine, needs_dual=False):
    if is_dual(coarse) != needs_dual:
        expected_type = Cofunction if needs_dual else Function
        raise TypeError(f"Coarse argument is a {type(coarse).__name__}, not a {expected_type.__name__}")
    if is_dual(fine) != needs_dual:
        expected_type = Cofunction if needs_dual else Function
        raise TypeError(f"Fine argument is a {type(fine).__name__}, not a {expected_type.__name__}")
    cfs = coarse.function_space()
    ffs = fine.function_space()
    hierarchy, lvl = utils.get_level(cfs.mesh())
    if hierarchy is None:
        raise ValueError("Coarse argument not from hierarchy")
    fhierarchy, flvl = utils.get_level(ffs.mesh())
    if lvl >= flvl:
        raise ValueError("Coarse argument must be from coarser space")
    if hierarchy is not fhierarchy:
        raise ValueError("Can't transfer between functions from different hierarchies")
    if coarse.ufl_shape != fine.ufl_shape:
        raise ValueError("Mismatching function space shapes")


@PETSc.Log.EventDecorator()
@op3.cache.with_heavy_caches(lambda c, f: extract_mesh_topologies(c.function_space().mesh()))
def prolong(coarse, fine):
    check_arguments(coarse, fine)
    Vc = coarse.function_space()
    Vf = fine.function_space()
    if len(Vc) > 1:
        if len(Vc) != len(Vf):
            raise ValueError("Mixed spaces have different lengths")
        for in_, out in zip(coarse.subfunctions, fine.subfunctions):
            manager = dmhooks.get_transfer_manager(in_.function_space().dm)
            manager.prolong(in_, out)
        return fine

    if Vc.ufl_element().family() == "Real" or Vf.ufl_element().family() == "Real":
        assert Vc.ufl_element().family() == "Real"
        assert Vf.ufl_element().family() == "Real"
        with fine.dat.vec_wo as dest, coarse.dat.vec_ro as src:
            src.copy(dest)
        return fine

    hierarchy, coarse_level = utils.get_level(ufl_expr.extract_unique_domain(coarse))
    _, fine_level = utils.get_level(ufl_expr.extract_unique_domain(fine))
    refinements_per_level = hierarchy.refinements_per_level
    repeat = (fine_level - coarse_level)*refinements_per_level
    next_level = coarse_level * refinements_per_level

    if needs_quadrature := not Vf.finat_element.has_pointwise_dual_basis:
        # Introduce an intermediate quadrature target space
        Vf = Vf.quadrature_space

    finest = fine
    Vfinest = finest.function_space()
    meshes = hierarchy._meshes
    for j in range(repeat):
        next_level += 1
        if j == repeat - 1 and not needs_quadrature:
            fine = finest
        else:
            fine = Function(Vf.reconstruct(mesh=meshes[next_level]))
        Vf = fine.function_space()
        _transfer(_prolong_loops, coarse, fine)

        if needs_quadrature:
            # Transfer to the actual target space
            new_fine = finest if j == repeat-1 else Function(Vfinest.reconstruct(mesh=meshes[next_level]))
            fine = new_fine.interpolate(fine)
        coarse = fine
    return fine


@PETSc.Log.EventDecorator()
@op3.cache.with_heavy_caches(lambda f, c: extract_mesh_topologies(c.function_space().mesh()))
def restrict(fine_dual, coarse_dual):
    check_arguments(coarse_dual, fine_dual, needs_dual=True)
    Vf = fine_dual.function_space()
    Vc = coarse_dual.function_space()
    if len(Vc) > 1:
        if len(Vc) != len(Vf):
            raise ValueError("Mixed spaces have different lengths")
        for in_, out in zip(fine_dual.subfunctions, coarse_dual.subfunctions):
            manager = dmhooks.get_transfer_manager(in_.function_space().dm)
            manager.restrict(in_, out)
        return coarse_dual

    if Vc.ufl_element().family() == "Real" or Vf.ufl_element().family() == "Real":
        assert Vc.ufl_element().family() == "Real"
        assert Vf.ufl_element().family() == "Real"
        with coarse_dual.dat.vec_wo as dest, fine_dual.dat.vec_ro as src:
            src.copy(dest)
        return coarse_dual

    hierarchy, coarse_level = utils.get_level(ufl_expr.extract_unique_domain(coarse_dual))
    _, fine_level = utils.get_level(ufl_expr.extract_unique_domain(fine_dual))
    refinements_per_level = hierarchy.refinements_per_level
    repeat = (fine_level - coarse_level)*refinements_per_level
    next_level = fine_level * refinements_per_level

    if needs_quadrature := not Vf.finat_element.has_pointwise_dual_basis:
        # Introduce an intermediate quadrature source space
        Vq = Vf.quadrature_space

    coarsest = coarse_dual.zero()
    meshes = hierarchy._meshes
    for j in range(repeat):
        if needs_quadrature:
            # Transfer to the quadrature source space
            fine_dual = Function(Vq.reconstruct(mesh=meshes[next_level])).interpolate(fine_dual)

        next_level -= 1
        if j == repeat - 1:
            coarse_dual = coarsest
        else:
            coarse_dual = Function(Vc.reconstruct(mesh=meshes[next_level]))
        _transfer(_restrict_loops, fine_dual, coarse_dual)
        fine_dual = coarse_dual

    return coarse_dual


@PETSc.Log.EventDecorator()
@op3.cache.with_heavy_caches(lambda f, c: extract_mesh_topologies(c.function_space().mesh()))
def inject(fine, coarse):
    check_arguments(coarse, fine)
    Vf = fine.function_space()
    Vc = coarse.function_space()

    if len(Vc) > 1:
        if len(Vc) != len(Vf):
            raise ValueError("Mixed spaces have different lengths")
        for in_, out in zip(fine.subfunctions, coarse.subfunctions):
            manager = dmhooks.get_transfer_manager(in_.function_space().dm)
            manager.inject(in_, out)
        return

    if Vc.ufl_element().family() == "Real" or Vf.ufl_element().family() == "Real":
        assert Vc.ufl_element().family() == "Real"
        assert Vf.ufl_element().family() == "Real"
        with coarse.dat.vec_wo as dest, fine.dat.vec_ro as src:
            src.copy(dest)
        return

    # Algorithm:
    # Loop over coarse nodes
    # Have list of candidate fine cells for each coarse node
    # For each fine cell, pull back to reference space, determine if
    # coarse node location is inside.
    # With candidate cell found, evaluate fine dofs from relevant
    # function at coarse node location.
    #
    # For DG, for each coarse cell, instead:
    # solve inner(u_c, v_c)*dx_c == inner(f, v_c)*dx_c

    hierarchy, coarse_level = utils.get_level(ufl_expr.extract_unique_domain(coarse))
    _, fine_level = utils.get_level(ufl_expr.extract_unique_domain(fine))
    refinements_per_level = hierarchy.refinements_per_level
    repeat = (fine_level - coarse_level)*refinements_per_level
    next_level = fine_level * refinements_per_level

    if needs_quadrature := not Vc.finat_element.has_pointwise_dual_basis:
        # Introduce an intermediate quadrature target space
        Vc = Vc.quadrature_space

    coarsest = coarse.zero()
    Vcoarsest = coarsest.function_space()
    meshes = hierarchy._meshes
    for j in range(repeat):
        next_level -= 1
        if j == repeat - 1 and not needs_quadrature:
            coarse = coarsest
        else:
            coarse = Function(Vc.reconstruct(mesh=meshes[next_level]))
        _transfer(_inject_loops, fine, coarse)

        if needs_quadrature:
            # Transfer to the actual target space
            new_coarse = coarsest if j == repeat - 1 else Function(Vcoarsest.reconstruct(mesh=meshes[next_level]))
            coarse = new_coarse.interpolate(coarse)
        fine = coarse

    return coarse


@PETSc.Log.EventDecorator()
def assemble_prolongation_aij(Vc, Vf, bcs=None):
    """Assemble the explicit AIJ matrix prolonging Vc to Vf.

    Parameters
    ----------
    Vc : firedrake.functionspaceimpl.WithGeometry
        The source (coarse grid) function space.
    Vf : firedrake.functionspaceimpl.WithGeometry
        The target (fine grid) function space.
    bcs : list[firedrake.bcs.DirichletBC] | None
        Boundary conditions to apply to the rows and columns of the matrix.
        Defaults to None, in which case no boundary conditions are applied.

    Returns
    -------
    firedrake.matrix.AssembledMatrix
        The prolongation matrix mapping Vc to Vf.
    """
    if len(Vc) > 1 or len(Vf) > 1:
        raise NotImplementedError(
            'Explicit aij prolongation matrix assembly is not implemented for mixed function spaces. '
            'Use TransferManager(mat_type="aij").prolong to compute field-wise matrix-vector products.'
        )
    hierarchy, level = utils.get_level(Vf.mesh())
    if hierarchy is not None and level in hierarchy._original_meshes:
        raise NotImplementedError("Explicit prolongation requires local cell maps. Use matrix-free transfers or redistribute=False.")
    arguments = (ufl_expr.TestFunction(Vf.dual()), ufl_expr.TrialFunction(Vc))
    Vtarget = Vf
    if needs_quadrature := not Vf.finat_element.has_pointwise_dual_basis:
        # Introduce an intermediate quadrature target space
        Vf = Vf.quadrature_space
    Vrow, Vcol = Vf, Vc

    hierarchy, levelc = utils.get_level(Vcol.mesh())
    hierarchyf, levelf = utils.get_level(Vrow.mesh())
    if hierarchy is None or hierarchy is not hierarchyf:
        raise ValueError("Mismatching hierarchies")
    if levelc + Fraction(1, hierarchy.refinements_per_level) != levelf:
        raise ValueError("Only implemented on consecutive levels")

    mat = op3.Mat.empty(Vrow.axes, Vcol.axes)

    lgmaps = None
    if bcs:
        row_bcs = [bc for bc in bcs if bc.parent_function_space.topological == Vrow.topological]
        col_bcs = [bc for bc in bcs if bc.parent_function_space.topological == Vcol.topological]
        if row_bcs or col_bcs:
            lgmaps = (Vrow.lgmap(row_bcs), Vcol.lgmap(col_bcs))

    kernel, oriented, needs_cell_sizes = kernels.prolong_matrix_kernel(Vcol, Vrow)
    node_locations = utils.physical_node_locations(Vrow)
    source_mesh = Vcol.mesh()
    source_coords = source_mesh.coordinates

    n = Vf.nodal_axes.blocked(Vf.shape).free.iter()
    compose_map = lambda u: utils.fine_node_to_coarse_node_map(Vrow, u.function_space())(n)

    kernel_args = [
        mat[n, utils.fine_node_to_coarse_node_map(Vrow, Vcol)(n)],
        node_locations.dat[n],
        source_coords.dat[compose_map(source_coords)],
    ]
    if oriented:
        co = source_mesh.cell_orientations()
        kernel_args.append(co.dat[compose_map(co)])
    if needs_cell_sizes:
        cs = source_mesh.cell_sizes
        kernel_args.append(cs.dat[compose_map(cs)])

    with modified_lgmaps(mat, lgmaps):
        op3.loop(n, kernel(*kernel_args), eager=True)
    mat.assemble()
    result = mat.handle

    if needs_quadrature:
        interp = interpolate(ufl_expr.TrialFunction(Vf), Vtarget)
        target_bcs = [bc for bc in bcs or () if bc.parent_function_space.topological == Vtarget.topological]
        Q = assemble(interp, bcs=target_bcs, mat_type="aij").petscmat
        result = Q.matMult(result)

    return AssembledMatrix(arguments, result, bcs=bcs)


def _transfer(build_loops: Callable, source: Function | Cofunction, target: Function | Cofunction) -> None:
    """Transfer between adjacent refinements, including any change of partition.

    Parameters
    ----------
    build_loops : collections.abc.Callable
        The function that builds the loops for the local refinement maps.
    source, target : firedrake.function.Function | firedrake.cofunction.Cofunction
        The source and target of the transfer.
    """
    hierarchy, target_level = utils.get_level(target.function_space().mesh())
    _, source_level = utils.get_level(source.function_space().mesh())
    # The fine side of a refinement map uses the original partition.
    # Move the input there before restriction or injection, and move the
    # result to the new partition after prolongation.
    original = hierarchy._original_meshes.get(max(source_level, target_level))
    result = target
    if original is not None:
        if source_level < target_level:
            target = Function(target.function_space().reconstruct(mesh=original))
        else:
            source = Function(source.function_space().reconstruct(mesh=original)).assign(source)

    # Build the loops once for each pair of function spaces and data layouts.
    # Loops cost much more to build than to execute. Later calls will execute
    # the cached loops on the Dats of their own arguments.
    key = (build_loops,
           source.function_space(), source.dat.axes,
           target.function_space(), target.dat.axes)
    cache = hierarchy._shared_data_cache["transfer_loops"]
    try:
        loops, source_name, target_name = cache[key]
    except KeyError:
        loops = build_loops(source, target)
        loops, source_name, target_name = cache.setdefault(key, (loops, source.dat.name, target.dat.name))
    for loop in loops:
        loop(**{source_name: source.dat, target_name: target.dat})
    if target is not result:
        result.assign(target)


def _prolong_loops(coarse, fine):
    """Return the loops that prolong coarse into fine."""
    Vf = fine.function_space()
    Vc = coarse.function_space()

    # XXX: Should be able to figure out locations by pushing forward
    # reference cell node locations to physical space.
    # x = \sum_i c_i \phi_i(x_hat)
    node_locations = utils.physical_node_locations(Vf)

    kernel, oriented, needs_cell_sizes = kernels.prolong_kernel(coarse, Vf)
    refined, unrefined, coarse_node = utils.split_unrefined_nodes(Vc, Vf)
    n = Vf.nodal_axes[refined].blocked(Vf.shape).free.iter()
    compose_map = lambda u: utils.fine_node_to_coarse_node_map(Vf, u.function_space())(n)
    kernel_args = [
        fine.dat[n],
        coarse.dat[compose_map(coarse)],
        node_locations.dat[n],
    ]
    # source mesh quantities
    source_mesh = Vc.mesh()
    coarse_coords = source_mesh.coordinates
    kernel_args.append(coarse_coords.dat[compose_map(coarse_coords)])
    if oriented:
        co = source_mesh.cell_orientations()
        kernel_args.append(co.dat[compose_map(co)])
    if needs_cell_sizes:
        cs = source_mesh.cell_sizes
        kernel_args.append(cs.dat[compose_map(cs)])
    loops = (op3.loop(n, kernel(*kernel_args)),)
    if unrefined is not None:
        # Copy the unrefined coarse nodes to the fine nodes
        n = Vf.nodal_axes[unrefined].blocked(Vf.shape).free.iter()
        loops += (op3.loop(n, fine.dat[n].assign(coarse.dat[coarse_node(n)])),)
    return loops


def _restrict_loops(fine_dual, coarse_dual):
    """Return the loops that restrict fine_dual into coarse_dual."""
    Vf = fine_dual.function_space()
    Vc = coarse_dual.function_space()

    # XXX: Should be able to figure out locations by pushing forward
    # reference cell node locations to physical space.
    # x = \sum_i c_i \phi_i(x_hat)
    node_locations = utils.physical_node_locations(Vf.dual())

    kernel, oriented, needs_cell_sizes = kernels.restrict_kernel(Vf, Vc)
    refined, unrefined, coarse_node = utils.split_unrefined_nodes(Vc, Vf)
    n = Vf.nodal_axes[refined].blocked(Vf.shape).free.iter()
    compose_map = lambda u: utils.fine_node_to_coarse_node_map(Vf, u.function_space())(n)
    kernel_args = [
        coarse_dual.dat[compose_map(coarse_dual)],
        fine_dual.dat[n],
        node_locations.dat[n],
    ]
    # source mesh quantities
    source_mesh = Vc.mesh()
    coarse_coords = source_mesh.coordinates
    kernel_args.append(coarse_coords.dat[compose_map(coarse_coords)])
    if oriented:
        co = source_mesh.cell_orientations()
        kernel_args.append(co.dat[compose_map(co)])
    if needs_cell_sizes:
        cs = source_mesh.cell_sizes
        kernel_args.append(cs.dat[compose_map(cs)])
    loops = (op3.loop(n, kernel(*kernel_args)),)
    if unrefined is not None:
        # Add the values at the fine nodes to the unrefined coarse nodes.
        n = Vf.nodal_axes[unrefined].blocked(Vf.shape).free.iter()
        loops += (op3.loop(n, coarse_dual.dat[coarse_node(n)].iassign(fine_dual.dat[n])),)
    return loops


def _inject_loops(fine, coarse):
    """Return the loops that inject fine into coarse."""
    Vc = coarse.function_space()
    Vf = fine.function_space()
    (kernel, oriented, needs_cell_sizes), dg = kernels.inject_kernel(Vf, Vc)
    if dg:
        hierarchy, _ = utils.get_level(Vc.mesh())
        if not hierarchy.nested:
            raise NotImplementedError("Multigrid DG injection not implemented on non-nested hierarchies.")
        c = Vc.mesh().cells.owned.iter()
        compose_map = lambda u: utils.coarse_cell_to_fine_node_map(Vc, u.function_space())(c)
        coarse_coords = Vc.mesh().coordinates
        fine_coords = Vf.mesh().coordinates
        return (op3.loop(
            c,
            kernel(
                coarse.dat[Vc.cell_node_map(c)],
                fine.dat[compose_map(fine)],
                fine_coords.dat[compose_map(fine_coords)],
                coarse_coords.dat[coarse_coords.function_space().cell_node_map(c)],
                utils.coarse_cell_child_count(Vc, Vf)[c],
            ),
        ),)

    node_locations = utils.physical_node_locations(Vc)
    n = Vc.nodal_axes.blocked(Vc.shape).free.iter()
    compose_map = lambda u: utils.coarse_node_to_fine_node_map(Vc, u.function_space())(n)
    kernel_args = [
        coarse.dat[n],
        fine.dat[compose_map(fine)],
        node_locations.dat[n],
    ]
    # source mesh quantities
    source_mesh = Vf.mesh()
    fine_coords = source_mesh.coordinates
    kernel_args.append(fine_coords.dat[compose_map(fine_coords)])
    if oriented:
        co = source_mesh.cell_orientations()
        kernel_args.append(co.dat[compose_map(co)])
    if needs_cell_sizes:
        cs = source_mesh.cell_sizes
        kernel_args.append(cs.dat[compose_map(cs)])
    return (op3.loop(n, kernel(*kernel_args)),)
