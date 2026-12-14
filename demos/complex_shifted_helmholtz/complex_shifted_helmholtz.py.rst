Complex-shifted Laplacian preconditioning for the Helmholtz equation
=========================================================================

.. rst-class:: emphasis

    This demo solves a Helmholtz waveguide problem using complex-shifted Laplacian preconditioning and multigrid methods.

    The demo was contributed by `Kars Knook
    <mailto:knook@maths.ox.ac.uk>`__.

The demo requires a complex-valued Firedrake installation, see `complex install <https://www.firedrakeproject.org/install.html#prepared-configurations>`_.

We consider the waveguide problem described in :cite:`cocquet2017large`.
On the unit square :math:`\Omega = [0,1]^2`, we seek a complex-valued field :math:`u`
that satisfies

.. math::

    -\Delta u - (k^2 + \mathrm{i}\epsilon_s) u = f \quad &\text{in } \Omega,

    u = 0 \quad &\text{on } \partial \Omega_{\text{top,bottom}}, 

    \partial u/\partial n - \mathrm{i}ku=0 \quad &\text{on } \partial \Omega_{\text{left,right}}, 

where :math:`k>0` is the wavenumber and :math:`\epsilon_s \geq 0` is a damping parameter. 
The case where :math:`\epsilon_s = 0` is of particular interest because it models undamped stationary wave phenomena
which have applications in medical and seismic imaging.
The source :math:`f` is one on the square
:math:`[0.4,0.6]^2` and zero elsewhere. For the purpose of this demo we use small :math:`k=20`, but generally the high-frequency regime is most interesting. 
We derive the weak form by multiplying the Helmholtz equation with a test
function :math:`v` and integrating by parts

.. math::

    (\nabla u, \nabla v)_\Omega - (\partial u/\partial n, v)_{\partial \Omega} - (k^2+\mathrm{i}\epsilon_s) (u, v)_\Omega = (f,v)_\Omega.

Including the boundary conditions we obtain

.. math::

    (\nabla u, \nabla v)_\Omega - (\mathrm{i}ku, v)_{\partial \Omega_{\text{left,right}}} - (k^2+\mathrm{i}\epsilon_s) (u, v)_\Omega = (f,v)_\Omega.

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
    eps_s = Constant(0)

The weak form includes the impedance boundary condition and the Dirichlet boundary condition is enforced strongly.
Firedrake's ``inner`` conjugates its second argument, which gives the complex weak form.

.. code-block:: python

    a = inner(grad(u), grad(v))*dx - (k**2 + 1j*eps_s) * inner(u, v)*dx - inner(1j*k*u, v)*ds((1,2))

    inside = reduce(And, [ge(x, 0.4), le(x, 0.6), ge(y, 0.4), le(y, 0.6)])
    f = conditional(inside, 1, 0)
    L = inner(f, v)*dx
    
    bcs = DirichletBC(V, 0, (3,4))

Preconditioning the :math:`\epsilon_s=0` case with multigrid is notoriously difficult because the coarse mesh needs to be sufficiently fine relative to the wavelength
in order for the coarse-grid operator to provide an accurate representation of the fine-grid operator. One approach is the complex-shifted
Laplacian preconditioner which uses the same bilinear form and boundary conditions, but shifts
:math:`k^2` to :math:`k^2 + \mathrm{i}\epsilon` where :math:`\epsilon > 0`.
The complex-shifted Laplacian preconditioner is robust when :math:`\epsilon=\mathcal{O}(k)`,
but standard multigrid methods are only robust for an :math:`\mathcal{O}(k^2)` shifted operator. 
We initialise :math:`\epsilon=0` and supply the operator corresponding to the preconditioner to ``LinearVariatonalProblem``:

.. code-block:: python

    eps = Constant(0)
    aP = inner(grad(u), grad(v))*dx - (k**2 + 1j*eps) * inner(u, v)*dx - inner(1j*k*u, v)*ds((1,2))
    
    uh = Function(V)
    problem = LinearVariationalProblem(a, L, uh, bcs=bcs, aP=aP)

Finally, we solve the waveguide problem using the complex-shifted Laplacian preconditioner with geometric multigrid.
We solve directly on the coarse mesh and use GMRES-Jacobi smoothers because Richardson iteration requires a complex damping parameter which is not supported 
in PETSc :cite:`cocquet2017large`.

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
        for shift in (True, False):
            eps_s.assign(0)
            if not shift or not direct:
                sp = solver_parameters(direct=direct)
                solver = LinearVariationalSolver(problem, solver_parameters=sp)
                for power in (0.5, 1.0, 1.5, 2.0):
                    uh.assign(0)
                    eps.assign(float(k) ** power)
                    if shift:
                        eps_s.assign(float(eps))
                    solver.solve()
                    print(f"direct = {direct}, eps_s = {float(eps_s)}, eps = {float(eps)}")
                    print(f"FGMRES its = {solver.snes.getLinearSolveIterations()}")

The real part of the solution for :math:`\epsilon_s=0` is displayed below:
   
.. image:: complex_shifted_helmholtz.png  
   :width: 50%           

By varying :math:`\epsilon` and :math:`\epsilon_s`, and solving directly and iteratively, we demonstrate the expected behaviour
of the complex-shifted Laplacian preconditioner in combination with multigrid methods, see the table below. 

+---------------------+----------------------------------+------------------------------------------+-----------------------------------+
| :math:`\epsilon`    | :math:`\epsilon_s = 0`, direct   | :math:`\epsilon_s = \epsilon`, multigrid | :math:`\epsilon_s = 0`, multigrid |
+=====================+==================================+==========================================+===================================+
| :math:`\sqrt{k}`    | 7                                | 20                                       | 22                                |
+---------------------+----------------------------------+------------------------------------------+-----------------------------------+
| :math:`k`           | 11                               | 18                                       | 21                                |
+---------------------+----------------------------------+------------------------------------------+-----------------------------------+
| :math:`k\sqrt{k}`   | 22                               | 11                                       | 23                                |
+---------------------+----------------------------------+------------------------------------------+-----------------------------------+
| :math:`k^2`         | 96                               | 6                                        | 26                                |
+---------------------+----------------------------------+------------------------------------------+-----------------------------------+

Whilst we have demonstrated that complex-shifted Laplacian preconditioning works best with a small shift and multigrid methods
work best with a large shift, as :math:`k` increases (and the mesh refined)
these methods cannot straightforwardly be combined to get a :math:`k`-robust
preconditioner. More advanced techniques, e.g. :cite:`cotter2025shifted`, are needed to bridge this gap. 

A Python script version of this demo can be found :demo:`here
<complex_shifted_helmholtz.py>`.

.. rubric:: References

.. bibliography:: demo_references.bib
   :filter: docname in docnames
