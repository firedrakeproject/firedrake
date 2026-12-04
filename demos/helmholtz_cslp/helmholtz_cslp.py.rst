Complex-shifted Laplacian preconditioning for the Helmholtz equation
================================================================

.. rst-class:: emphasis

    This demo solves a Helmholtz waveguide problem using complex-shifted Laplacian preconditioning.

    The demo was contributed by `Kars Knook
    <mailto:knook@maths.ox.ac.uk>`__.

We consider the waveguide problem described in :cite:`cocquet2017large`.
On the unit square :math:`\Omega`, we seek a complex-valued field :math:`u`
that satisfies

.. math::

    -\Delta u - k^2 u = f \quad \text{in } \Omega.

We impose :math:`u=0` on the top and bottom boundaries and the impedance
condition :math:`\partial u/\partial n - \mathrm{i}ku=0` on the left and
right boundaries. The source :math:`f` is one on the square
:math:`[0.4,0.6]^2` and zero elsewhere. We use :math:`k=20`. 
We derive the weak form by multiplying the Helmholtz equation with a test
function :math:`v` and integrating by parts

.. math::

    (\nabla u, \nabla v)_\Omega - (\partial u/\partial n, v)_{\partial \Omega} - k^2 (u, v)_\Omega = (f,v)_\Omega.

Including the boundary conditions we obtain

.. math::

    (\nabla u, \nabla v)_\Omega - (\mathrm{i}ku, v)_{\partial \Omega_{\text{left, right}}} - k^2 (u, v)_\Omega = (f,v)_\Omega.

The demo requires a complex-valued Firedrake installation, see `complex install <https://www.firedrakeproject.org/install.html#prepared-configurations>`_.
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

The weak form includes the impedance boundary condition and the Dirichlet boundary condition is enforced strongly.
Firedrake's ``inner`` conjugates its second argument, which gives the complex weak form.

.. code-block:: python

    a = inner(grad(u), grad(v))*dx - k**2 * inner(u, v)*dx - inner(1j*k*u, v)*ds((1,2))

    inside = reduce(And, [ge(x, 0.4), le(x, 0.6), ge(y, 0.4), le(y, 0.6)])
    f = conditional(inside, 1, 0)
    L = inner(f, v)*dx
    
    bcs = DirichletBC(V, 0, (3,4))

    sln = Function(V)
    LVP = LinearVariationalProblem(a, L, sln, bcs=bcs)

The preconditioner uses the same bilinear form and boundary conditions, but shifts
:math:`k^2` to :math:`k^2 + \mathrm{i}\epsilon` which corresponds to artifical damping.
The complex-shifted Laplacian preconditioner is robust when :math:`\epsilon=\mathcal{O}(k)`,
so we set :math:`\epsilon=k` and define the auxiliary operator:

.. code-block:: python

    eps = k

    class CSLP(AuxiliaryOperatorPC):
       def form(self, pc, v, u):
           a, bcs = super().form(pc, v, u)
           a -= (1j*eps) * inner(u, v)*dx
           return (a, bcs)

Finally, we solve the waveguide problem using the complex-shifted Laplacian preconditioner with geometric multigrid.
We employ GMRES smoothers because Richardson iteration requires a complex damping parameter which is not supported 
in PETSc :cite:`cocquet2017large`.

.. code-block:: python

    sp_smoother = {"ksp_type": "gmres",
                   "pc_type": "jacobi",
                   "ksp_max_it": 5,
                   }

    sp = {"ksp_type": "fgmres",
          "ksp_rtol": 1e-8,
          "pc_type": "python",
          "pc_python_type": f"{__name__}.CSLP",
          "aux_pc_type": "mg",
          "aux_mg_coarse": sp_smoother,
          "aux_mg_levels": sp_smoother,
          }

    LVS = LinearVariationalSolver(LVP, solver_parameters=sp)
    LVS.solve()

The real part of the solution is displayed below:
   
.. image:: helmholtz_cslp.png  
   :width: 50%           

The solver converges in 26 preconditioned FGMRES iterations. The benefit of the complex-shifted Laplacian preconditioner
is that the shifted operator is more amenable to multigrid methods. However, multigrid methods with standard components
only become robust when :math:`\epsilon = \mathcal{O}(k^2)`,
and more advanced techniques are normally needed to bridge this gap, e.g. see :cite:`cotter2025shifted`.

A Python script version of this demo can be found :demo:`here
<helmholtz_cslp.py>`.

.. rubric:: References

.. bibliography:: demo_references.bib
   :filter: docname in docnames
