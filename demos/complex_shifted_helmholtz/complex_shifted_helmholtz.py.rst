Complex-shifted Laplacian preconditioning for the Helmholtz equation
=========================================================================

.. rst-class:: emphasis

    This demo solves a Helmholtz waveguide problem using complex-shifted Laplacian preconditioning and multigrid methods.

    The demo was contributed by `Kars Knook
    <mailto:knook@maths.ox.ac.uk>`__.

A `complex-valued Firedrake installation <https://www.firedrakeproject.org/install.html#prepared-configurations>`_
with MUMPS and Matplotlib is required for this demo.

We consider the waveguide problem described in :cite:`cocquet2017large`.
On the unit square :math:`\Omega = [0,1]^2`, we seek a complex-valued field :math:`u`
that satisfies

.. math::

    -\Delta u - (k^2 + \mathrm{i}\epsilon) u = f \quad &\text{in } \Omega,

    u = 0 \quad &\text{on } \partial \Omega_{\text{top,bottom}}, 

    \partial u/\partial n - \mathrm{i}ku=0 \quad &\text{on } \partial \Omega_{\text{left,right}}, 

where :math:`k>0` is the wavenumber and :math:`\epsilon \geq 0` is a damping parameter.
The case where :math:`\epsilon = 0` is of particular interest because it models undamped stationary wave phenomena
which have applications in medical and seismic imaging.
The source :math:`f` is one on the square
:math:`[0.4,0.6]^2` and zero elsewhere. For the purpose of this demo we use small :math:`k=20`, but generally the high-frequency regime is most interesting. 
We derive the weak form by multiplying the Helmholtz equation with a test
function :math:`v` and integrating by parts

.. math::

    (\nabla u, \nabla v)_\Omega - (\partial u/\partial n, v)_{\partial \Omega} - (k^2+\mathrm{i}\epsilon) (u, v)_\Omega = (f,v)_\Omega.

Including the boundary conditions we obtain

.. math::

    (\nabla u, \nabla v)_\Omega - (\mathrm{i}ku, v)_{\partial \Omega_{\text{left,right}}} - (k^2+\mathrm{i}\epsilon) (u, v)_\Omega = (f,v)_\Omega,

where we have restricted :math:`u,v \in \{z \in H^1: z=0 \text{ on } \partial \Omega_{\text{top,bottom}} \}`.
First, we construct a mesh hierarchy, a continuous piecewise linear space, and
the trial and test functions:

.. code-block:: python

    from firedrake import *
    from functools import reduce

    mesh = UnitSquareMesh(10, 10)
    mesh_hierarchy = MeshHierarchy(mesh, 3)
    mesh = mesh_hierarchy[-1]
    x, y = SpatialCoordinate(mesh)

    V = FunctionSpace(mesh, "CG", 1)
    u = TrialFunction(V)
    v = TestFunction(V)

    k = Constant(20)
    eps = Constant(0)

The weak form includes the impedance boundary condition and the Dirichlet boundary condition is enforced strongly.
:func:`ufl.inner` conjugates its second argument, which gives the complex weak form.

.. code-block:: python

    a = inner(grad(u), grad(v))*dx - (k**2 + 1j*eps) * inner(u, v)*dx - inner(1j*k*u, v)*ds((1,2))

    inside = reduce(And, [ge(x, 0.4), le(x, 0.6), ge(y, 0.4), le(y, 0.6)])
    f = conditional(inside, 1, 0)
    L = inner(f, v)*dx
    
    bcs = DirichletBC(V, 0, (3,4))

Preconditioning the :math:`\epsilon=0` case with multigrid is notoriously difficult because the coarse mesh needs to be sufficiently fine relative to the wavelength
in order for the coarse-grid operator to provide an accurate representation of the fine-grid operator. One approach is the complex-shifted
Laplacian preconditioner which uses the same bilinear form and boundary conditions, but shifts
:math:`k^2` to :math:`k^2 + \mathrm{i}\epsilon_s` where :math:`\epsilon_s > 0`.
The complex-shifted Laplacian preconditioner is robust when :math:`\epsilon_s=\mathcal{O}(k)`,
but standard multigrid methods are only robust for an :math:`\mathcal{O}(k^2)` shifted operator. 
We initialise :math:`\epsilon_s=0` and use :func:`ufl.replace` to obtain
``aP`` from ``a`` by replacing the damping coefficient ``eps`` with the shift
``eps_s``. We pass both forms to :class:`~firedrake.LinearVariationalProblem`.

.. code-block:: python

    eps_s = Constant(0)
    aP = replace(a, {eps: eps_s})

    uh = Function(V)
    problem = LinearVariationalProblem(a, L, uh, bcs=bcs, aP=aP)

Firedrake rediscretises both ``a`` and ``aP`` on each level of the mesh hierarchy.
By default, PETSc uses the matrix from ``a`` to compute residuals in each
multigrid KSP. Set ``pc_use_amat`` to ``False`` to build the entire multigrid
cycle with the shifted matrices from ``aP``. The outer FGMRES iteration solves
the system defined by ``a`` and uses the matrix from ``a`` to compute the residual.

.. code-block:: python

    def solver_parameters(direct=False):
        sp = {
            "ksp_type": "fgmres",
            "ksp_rtol": 1e-8,
        }
        if direct:
            sp["pc_type"] = "lu"
        else:
            sp.update({
                "pc_use_amat": False,
                "pc_type": "mg",
                "mg_coarse_ksp_type": "preonly",
                "mg_coarse_pc_type": "lu",
                "mg_coarse_pc_factor_mat_solver_type": "mumps",
                "mg_levels_ksp_type": "gmres",
                "mg_levels_pc_type": "jacobi",
                "mg_levels_ksp_max_it": 5,
            })
        return sp

    for direct in (True, False):
        for shift in (False, True):
            sp = solver_parameters(direct=direct)
            solver = LinearVariationalSolver(problem, solver_parameters=sp)
            for power in (0.5, 1.0, 1.5, 2.0):
                uh.assign(0)
                eps_s.assign(k**power)
                eps.assign(eps_s if shift else 0)
                solver.solve()
                print(f"direct = {direct}, eps = {eps.values()[0]}, eps_s = {eps_s.values()[0]}")
                print(f"FGMRES its = {solver.snes.getLinearSolveIterations()}")
            if not direct and not shift:
                uh_undamped = uh.copy(deepcopy=True)

Plot the real and imaginary parts of the undamped solution computed with
multigrid and a preconditioner shift of :math:`\epsilon_s=k^2`.

.. code-block:: python

    import matplotlib.pyplot as plt
    from firedrake.pyplot import tripcolor

    fig, (ax_real, ax_imag) = plt.subplots(1, 2, figsize=(11, 5), layout="constrained")
    real_colors = tripcolor(uh_undamped, axes=ax_real, complex_component="real", cmap="coolwarm")
    imag_colors = tripcolor(uh_undamped, axes=ax_imag, complex_component="imag", cmap="coolwarm")
    fig.colorbar(real_colors, ax=ax_real, shrink=0.75, label=r"$\mathrm{Re}(u)$")
    fig.colorbar(imag_colors, ax=ax_imag, shrink=0.75, label=r"$\mathrm{Im}(u)$")
    for ax in (ax_real, ax_imag):
        ax.set_aspect("equal")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
    fig.savefig("complex_shifted_helmholtz.png", dpi=150)
    plt.close(fig)

.. image:: complex_shifted_helmholtz.png
   :width: 100%

The table compares LU and multigrid for both the undamped and shifted systems.
When :math:`\epsilon = \epsilon_s`, the preconditioner equals the system operator.
LU then applies its inverse exactly, so FGMRES converges in one iteration.

.. table:: FGMRES iteration counts

   +----------------------------+------------------------------+---------------------------------------+---------------------------------+------------------------------------------+
   | Shift (:math:`\epsilon_s`) | :math:`\epsilon = 0`, direct | :math:`\epsilon = \epsilon_s`, direct | :math:`\epsilon = 0`, multigrid | :math:`\epsilon = \epsilon_s`, multigrid |
   +============================+==============================+=======================================+=================================+==========================================+
   | :math:`\sqrt{k}`           | 7                            | 1                                     | 21                              | 20                                       |
   +----------------------------+------------------------------+---------------------------------------+---------------------------------+------------------------------------------+
   | :math:`k`                  | 11                           | 1                                     | 20                              | 18                                       |
   +----------------------------+------------------------------+---------------------------------------+---------------------------------+------------------------------------------+
   | :math:`k\sqrt{k}`          | 22                           | 1                                     | 25                              | 11                                       |
   +----------------------------+------------------------------+---------------------------------------+---------------------------------+------------------------------------------+
   | :math:`k^2`                | 96                           | 1                                     | 91                              | 6                                        |
   +----------------------------+------------------------------+---------------------------------------+---------------------------------+------------------------------------------+

For the undamped system, the complex-shifted Laplacian becomes less effective
as a preconditioner as :math:`\epsilon_s` increases, even when LU applies its
inverse. For the shifted system with :math:`\epsilon = \epsilon_s`, the
multigrid iteration count decreases as the shift increases. These trends
illustrate the difficulty of combining the two methods to obtain a
:math:`k`-robust preconditioner. More advanced techniques, such as Hermitian Skew-Hermitian Splitting (HSS) iteration :cite:`cotter2025shifted`, can help bridge this gap.

A Python script version of this demo can be found :demo:`here
<complex_shifted_helmholtz.py>`.

.. rubric:: References

.. bibliography:: demo_references.bib
   :filter: docname in docnames
