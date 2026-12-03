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

The demo requires a complex-valued Firedrake installation, see `complex install <https://www.firedrakeproject.org/install.html#prepared-configurations>`_.
First, we construct a mesh, a continuous piecewise linear space, and
the trial and test functions:

.. code-block:: python

    from firedrake import *

    mesh = UnitSquareMesh(100, 100)
    x, y = SpatialCoordinate(mesh)

    V = FunctionSpace(mesh, "CG", 1)
    u = TrialFunction(V)
    v = TestFunction(V)

    k = 20

The weak form includes the impedance boundary condition and the Dirichlet boundary condition is enforced strongly.
Firedrake's ``inner`` conjugates its second argument, which gives the complex weak form.

.. code-block:: python

    a = inner(grad(u), grad(v))*dx - k**2 * inner(u, v)*dx - inner(1j*k*u, v)*ds((1,2))

    f = (conditional(ge(x, 0.4), 1, 0)
         *conditional(le(x, 0.6), 1, 0)
         *conditional(ge(y, 0.4), 1, 0)
         *conditional(le(y, 0.6), 1, 0))
    L = inner(f, v)*dx

    bcs = DirichletBC(V, 0, (3,4))

    sln = Function(V)
    LVP = LinearVariationalProblem(a, L, sln, bcs=bcs)

The preconditioner uses the same bilinear form and boundary conditions, but shifts
:math:`k^2` to :math:`k^2 + \mathrm{i}\epsilon` which corresponds to artifical damping.
The complex-shifted Laplacian preconditioner is robust when :math:`\epsilon=\mathcal{O}(1)`
as :math:`k` increases, so we set :math:`\epsilon=1` and define the auxiliary operator:

.. code-block:: python

    eps = 1

    class CSLP(AuxiliaryOperatorPC):
        def form(self, pc, v, u):
            V = u.function_space()
            a = inner(grad(u), grad(v))*dx - (k**2 + 1j*eps) * inner(u, v)*dx - inner(1j*k*u, v)*ds((1,2))
            bcs = DirichletBC(V, 0, (3,4))
            return (a, bcs)

Finally, we solve the waveguide problem with an LU factorization of the complex-shifted Laplacian preconditioner:

.. code-block:: python

    sp = {"ksp_type": "gmres",
          "pc_type": "python",
          "pc_python_type": f"{__name__}.CSLP",
          "aux_pc_type": "lu",
          "aux_pc_factor_mat_solver_type": "mumps"
          }

    LVS = LinearVariationalSolver(LVP, solver_parameters=sp)
    LVS.solve()

The solver converges in 4 preconditioned GMRES iterations. The benefit of the complex-shifted Laplacian preconditioner
is that the shifted operator is more amenable to multigrid methods, e.g. see :cite:`cotter2025shifted`.

A Python script version of this demo can be found :demo:`here
<helmholtz_cslp.py>`.

.. rubric:: References

.. bibliography:: demo_references.bib
   :filter: docname in docnames
