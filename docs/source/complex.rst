.. _complex_mode:

Complex mode
============

Firedrake supports solving variational problems with complex-valued
coefficients and solutions. Most of the Firedrake interface is unchanged
when working in complex mode, but there are some important differences
in how variational forms are written.

Installation
------------

To use complex numbers in Firedrake, you need a complex installation,
with PETSc configured to use complex scalars. See :ref:`firedrake_archs`
for instructions on configuring a complex installation using
``--scalar-type complex``. Complex mode is determined by the
installation, rather than by a parameter in your Firedrake script.

You can check whether your installation uses complex scalars with::

    from firedrake.utils import complex_mode

    print(complex_mode)

Complex numbers
---------------

Python uses ``j`` rather than ``i`` to denote the imaginary unit.
Use ``1j`` to represent :math:`\sqrt{-1}` in Firedrake expressions.
For example::

    from firedrake import *

    z = Constant(2 + 3j)
    mesh = UnitSquareMesh(10, 10)
    V = FunctionSpace(mesh, "CG", 1)
    x = SpatialCoordinate(mesh)
    f = Function(V).interpolate(exp(1j * x[0]))

The UFL operators ``conj``, ``real`` and ``imag`` can be used to
obtain the complex conjugate, real part and imaginary part of an
expression, respectively.

The scalar type applies to all function spaces and coefficients, even
when their values happen to be real. The mesh still represents a real
physical domain. When constructing NumPy arrays for scalar-valued data,
use ``firedrake.utils.ScalarType`` to match the installation.

Writing variational forms
-------------------------

In complex mode, Firedrake expects variational forms to be
conjugate-linear in the test function and, for bilinear forms, linear
in the trial function. Such forms are called sesquilinear forms.
For example, the :math:`L^2` inner product is written as

.. math::

    a(u, v) = \int_\Omega u\,\overline{v}\,\mathrm{d}x.

In UFL, ``inner`` takes the complex conjugate of its second argument.
Consequently, the test function must be supplied as the second argument
when using ``inner`` to construct this form::

    u = TrialFunction(V)
    v = TestFunction(V)
    a = inner(u, v) * dx

For scalar-valued functions, this is equivalent to::

    a = u * conj(v) * dx

Unlike ``inner``, neither ordinary multiplication nor ``dot``
automatically conjugates its operands. The expression ``u * v * dx``
is therefore not a valid bilinear form in complex mode. Similarly,
``inner(v, u)`` conjugates the wrong argument, and raises an ``ArityMismatch`` error.
UFL checks the conjugation of form arguments when compiling variational forms.

The same convention applies to linear forms: the test function must
be conjugated. For example, ``inner(f, v) * dx`` represents the
integral of :math:`f\overline{v}`.

Complex coefficients and boundary terms
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Since ``inner`` conjugates its second operand, the placement of a
complex coefficient matters. For example, for a scalar coefficient
``c``, ``inner(c*u, v)`` is equivalent to ``c*inner(u, v)``, whereas
``inner(u, c*v)`` introduces the conjugate of ``c``.

The same rules apply to integrals over facets. For example, an impedance
boundary term in the Helmholtz equation can be written as::

    k = Constant(20)
    a_boundary = -inner(1j*k*u, v) * ds

Dirichlet boundary conditions can be imposed as usual, including with
complex-valued boundary data.

Complex expressions and postprocessing
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Complex numbers do not have a natural ordering. When using comparisons
in a ``conditional``, compare real-valued quantities, such as spatial
coordinates, the real part of a field or its magnitude. For example::

    source = conditional(lt(x[0], 0.5), 1 + 1j, 0)
    positive = conditional(gt(real(f), 0), 1, 0)

To inspect a complex-valued solution, it is often useful to interpolate
its real part, imaginary part or magnitude into a function space::

    f_real = Function(V).interpolate(real(f))
    f_imag = Function(V).interpolate(imag(f))
    f_abs = Function(V).interpolate(abs(f))

Note that these functions are still complex, but have a zero imaginary part. 
The output files created using :class:`~.vtk_output.VTKFile` automaticallysplit the real and imaginary parts.

For a complex-valued field, the squared :math:`L^2` norm is the
integral of :math:`f\overline{f}`, not :math:`f^2`.
Use ``norm(f)`` or, explicitly::

    l2 = sqrt(real(assemble(inner(f, f) * dx)))

Likewise, use ``errornorm`` to measure the error against a reference
solution.

Example
~~~~~~~

Consider the complex-valued reaction-diffusion problem

.. math::

    -\nabla^2 u + (1 + \mathrm{i})u = f \quad \text{in } \Omega,
    \qquad u = 0 \quad \text{on } \partial\Omega.

Multiplying by the conjugate of the test function and integrating by
parts gives the weak formulation

.. math::

    \int_\Omega \left(\nabla u \cdot \nabla\overline{v}
    + (1 + \mathrm{i})u\overline{v}\right)\,\mathrm{d}x
    = \int_\Omega f\overline{v}\,\mathrm{d}x.

This can be solved in Firedrake as follows:

.. code-block:: python

    from firedrake import *

    mesh = UnitSquareMesh(10, 10)
    V = FunctionSpace(mesh, "CG", 1)
    u = TrialFunction(V)
    v = TestFunction(V)
    f = Constant(1 + 2j)

    a = (inner(grad(u), grad(v)) + (1 + 1j) * inner(u, v)) * dx
    L = inner(f, v) * dx

    uh = Function(V)
    bc = DirichletBC(V, 0, "on_boundary")
    solve(a == L, uh, bcs=bc,
          solver_parameters={"ksp_type": "preonly", "pc_type": "lu"})

Using ``inner`` in this way also works in real mode, where complex
conjugation has no effect on real-valued expressions. However, the
complex coefficients in this example require a complex installation.

Nonlinear problems
~~~~~~~~~~~~~~~~~~

The usual complex Jacobian represents a complex-linear derivative.
Residuals that depend on the conjugate, real part, imaginary part or
magnitude of the unknown need not have such a derivative. For genuinely
non-holomorphic problems, a formulation in terms of separate real and
imaginary unknowns in a real-valued installation may be necessary.
