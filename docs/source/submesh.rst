.. only:: html

   .. contents::

Submeshes
=========

:func:`~.Submesh` builds a mesh on selected cells or facets of a
*parent mesh*. Each selected cell or facet becomes a cell of the
*submesh*.

A marker alone suffices to restrict an integral. For example, ``dS(10)``
integrates over the interior facets with marker 10. Build a submesh on
those facets to discretise an independent unknown on the interface.

Submesh construction
--------------------

For a parent mesh of topological dimension :math:`d`, ``subdim`` selects
cells (:math:`d`, the default) or facets (:math:`d-1`). The submesh
inherits the geometric dimension of the parent. For example, edges of a
triangulation of the plane become intervals embedded in two dimensions.

Subdomain markers
~~~~~~~~~~~~~~~~~

* Pass a marker as ``subdomain_id`` to select one subdomain, or a sequence
  of markers to select their union.
* Omit ``subdomain_id`` to select all entities of dimension ``subdim``.
  For facets this gives the *skeleton*, which includes both interior and
  exterior facets.
* Pass ``subdomain_id="on_boundary"`` to select all exterior facets.
  Firedrake infers ``subdim`` in this case.

Firedrake looks up cell markers in ``"Cell Sets"`` and facet markers in
``"Face Sets"``. Use ``label_name`` to specify another label.

Markers can come from a mesh file or from :func:`~.RelabeledMesh`.
For example, let :math:`\Gamma` divide the unit square :math:`\Omega`
along :math:`x=1/2`. The mesh must resolve :math:`\Gamma` because
:func:`~.Submesh` selects whole facets. On triangles, a degree-zero
``DG`` function stores one value per cell and a degree-zero ``DGT``
function stores one per facet. A value of one marks the entity.

.. literalinclude:: ../../tests/firedrake/submesh/test_submesh_manual.py
   :language: python3
   :dedent:
   :start-after: [mesh 1]
   :end-before: [mesh 2]

Cell markers 1 and 2 identify the left and right halves of the square.

.. literalinclude:: ../../tests/firedrake/submesh/test_submesh_manual.py
   :language: python3
   :dedent:
   :start-after: [mesh_left 1]
   :end-before: [mesh_left 2]

Facet marker 10 identifies :math:`\Gamma`.

.. literalinclude:: ../../tests/firedrake/submesh/test_submesh_manual.py
   :language: python3
   :dedent:
   :start-after: [mesh_interface 1]
   :end-before: [mesh_interface 2]

Boundary markers and integration measures
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

An interior facet becomes an exterior facet of a cell submesh when only
one adjacent cell belongs to the submesh. The facet keeps its marker.

.. list-table::
   :header-rows: 1
   :widths: 20 35 45

   * - Mesh
     - Entities on :math:`\Gamma`
     - Measure on :math:`\Gamma`
   * - ``mesh``
     - Interior facets
     - ``dS(10, domain=mesh)``
   * - ``mesh_left``
     - Exterior facets
     - ``ds(10, domain=mesh_left)``
   * - ``mesh_interface``
     - Cells of dimension :math:`d-1`
     - ``dx(mesh_interface)``

Each of these integrals measures the length of :math:`\Gamma`.

.. literalinclude:: ../../tests/firedrake/submesh/test_submesh_manual.py
   :language: python3
   :dedent:
   :start-after: [test_interface_length 1]
   :end-before: [test_interface_length 2]

On ``mesh_left``, a :class:`~.DirichletBC` with marker 10 selects :math:`\Gamma`
and ``"on_boundary"`` selects the entire boundary, including :math:`\Gamma`.

Firedrake also marks all newly exposed facets with a single marker
(11 here). It adds one to the largest facet marker on the parent, or
uses zero if the parent has no facet markers. To distinguish parts of
the new boundary, mark them separately on the parent.

Cell selection by communicator
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The ranks in ``comm`` determine which parent cells can belong to the
submesh. By default, all ranks in the parent communicator contribute
cells. With ``comm=COMM_SELF``, each rank builds a separate submesh from
its local cells, including those in its halo. Set ``ignore_halo=True``
to select only cells that the rank owns. A ``subdomain_id`` further
restricts the selection to cells with the given marker.

Transferring functions across related meshes
--------------------------------------------

Two meshes are related if one is a submesh of the other or they share
a common ancestor. Firedrake follows the ``submesh_parent`` links to
match entities across these meshes. Coincident coordinates alone do
not establish this relation.

Assignment
~~~~~~~~~~

:meth:`.Function.assign` copies values or weighted sums of values at
matching degrees of freedom. The source functions must share a mesh and
use the same finite element as the target. For continuous piecewise
linear functions, assignment to ``mesh_left`` copies the values at its
vertices.

.. literalinclude:: ../../tests/firedrake/submesh/test_submesh_manual.py
   :language: python3
   :dedent:
   :start-after: [fields 1]
   :end-before: [fields 2]

Assignment raises an error if any target degree of freedom lacks a
source value. Set ``allow_missing_dofs=True`` to keep the existing
values at those degrees of freedom.

.. literalinclude:: ../../tests/firedrake/submesh/test_submesh_manual.py
   :language: python3
   :dedent:
   :start-after: [test_assign_missing_dofs 1]
   :end-before: [test_assign_missing_dofs 2]

The vertices on :math:`\Gamma` receive the values of ``f_left``.
Only vertices with :math:`x>1/2` retain the value :math:`-1`.

Interpolation
~~~~~~~~~~~~~

Interpolation can transfer an expression between different finite
elements. For example, a quadratic space on ``mesh_left`` represents
:math:`f^2` exactly.

:func:`~.interpolate` returns a symbolic expression. Use :func:`~.assemble`
to evaluate it, or :meth:`.Function.interpolate` to interpolate directly
into an existing function.

.. literalinclude:: ../../tests/firedrake/submesh/test_submesh_manual.py
   :language: python3
   :dedent:
   :start-after: [test_interpolate_quadratic 1]
   :end-before: [test_interpolate_quadratic 2]

When interpolating back to the parent, ``allow_missing_dofs=True``
preserves unmatched values in an existing function. In a new function
they default to zero. See :ref:`firedrake_interpolation`.

Integration across meshes
-------------------------

The *primary measure* selects the entities over which to integrate.
The same entity can be a cell on one mesh and a facet on another.
The measures in ``intersect_measures`` tell Firedrake how to evaluate
the integrand on each of the other meshes.

Cell integrals
~~~~~~~~~~~~~~

The product ``f * f_left`` is defined on the left half of the square.
On ``mesh_left``, the integral covers every cell. On the parent mesh,
marker 1 selects the same cells.

.. literalinclude:: ../../tests/firedrake/submesh/test_submesh_manual.py
   :language: python3
   :dedent:
   :start-after: [test_cell_integral 1]
   :end-before: [test_cell_integral 2]

.. warning::

   Restrict only the primary measure. ``intersect_measures`` does not
   restrict the integral to the overlap. Omitting ``(1)`` from
   ``dx_parent(1)`` includes cells where ``f_left`` is undefined and
   can give an incorrect result.

Exterior facets
~~~~~~~~~~~~~~~

The edges of the square are exterior facets of ``mesh`` and cells of
``mesh_boundary``. Thus ``ds(mesh)`` and ``dx(mesh_boundary)`` integrate
over the same edges. The outward unit normal to the square is
``FacetNormal(mesh)``. The facets of ``mesh_boundary`` are points.

.. literalinclude:: ../../tests/firedrake/submesh/test_submesh_manual.py
   :language: python3
   :dedent:
   :start-after: [test_boundary_flux 1]
   :end-before: [test_boundary_flux 2]

Interior facets and traces
~~~~~~~~~~~~~~~~~~~~~~~~~~

Each edge of :math:`\Gamma` separates two cells of the parent mesh.
The measure ``dS(10, domain=mesh)`` integrates over these interior
facets. A discontinuous function ``k`` on the parent can have a different
trace from each adjacent cell. The restrictions ``k('+')`` and ``k('-')``
select the two traces, and ``avg(k)`` takes their arithmetic mean.
The signs do not specify left and right.

On ``mesh_interface``, each edge is a cell. The measure on this mesh
is therefore ``dx(mesh_interface)``, and a function on it needs no
restriction. For example, ``f_interface`` interpolates the unique trace
of the continuous parent function ``f``.

.. literalinclude:: ../../tests/firedrake/submesh/test_submesh_manual.py
   :language: python3
   :dedent:
   :start-after: [test_average_trace 1]
   :end-before: [test_average_trace 2]

Interfaces between submeshes
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The interface :math:`\Gamma` lies on the boundary of both ``mesh_left``
and ``mesh_right``. Each mesh therefore uses ``ds`` on :math:`\Gamma`
and defines its own outward normal there. The two normals point in
opposite directions.

.. literalinclude:: ../../tests/firedrake/submesh/test_submesh_manual.py
   :language: python3
   :dedent:
   :start-after: [test_opposite_normals 1]
   :end-before: [test_opposite_normals 2]

Mixed variational problems
--------------------------

:func:`~.MixedFunctionSpace` combines spaces on different meshes.
Let :math:`V` and :math:`Q` denote continuous piecewise linear spaces
on :math:`\Omega` and :math:`\Gamma`, respectively.

.. literalinclude:: ../../tests/firedrake/submesh/test_submesh_manual.py
   :language: python3
   :dedent:
   :start-after: [test_mixed_solution 1]
   :end-before: [test_mixed_solution 2]

In :math:`V \times Q`, the interface unknown :math:`p` can differ from
the trace of :math:`u`. For example, find :math:`(u,p)` such that

.. math::

   \int_\Omega \nabla u \cdot \nabla v \,\mathrm{d}x
   + \int_\Gamma p q \,\mathrm{d}s
   + \int_\Gamma (u-p)(v-q) \,\mathrm{d}s
   = \int_\Gamma q \,\mathrm{d}s

for all test functions :math:`v \in V` and :math:`q \in Q`, where
:math:`u` and :math:`v` vanish on the left and right edges of the square.

Only the third integral couples the meshes. Since :math:`u` and
:math:`v` are continuous, ``avg(u)`` and ``avg(v)`` give their traces
on :math:`\Gamma`.

.. literalinclude:: ../../tests/firedrake/submesh/test_submesh_manual.py
   :language: python3
   :dedent:
   :start-after: [test_mixed_solution 2]
   :end-before: [test_mixed_solution 3]

:class:`~.DirichletBC` on ``W.sub(0)`` uses the facet markers of the
square. Markers 1 and 2 select the left and right edges. The cell
markers with the same numbers belong to a separate label.

.. literalinclude:: ../../tests/firedrake/submesh/test_submesh_manual.py
   :language: python3
   :dedent:
   :start-after: [test_mixed_solution 3]
   :end-before: [test_mixed_solution 4]

For geometric multigrid, :func:`~.SubmeshHierarchy` builds a submesh at
each level of a parent mesh hierarchy. See the
:doc:`coupled volume-surface reaction-diffusion demo
<demos/submesh_reaction_diffusion.py>`.

Limitations
-----------

:func:`~.Submesh` does not support extruded or vertex-only parent meshes.

In parallel, a facet submesh requires vertex overlap, ridge overlap or
no overlap on the parent. Integration over interior facets of the submesh
requires vertex or ridge overlap. A ridge has codimension two in the
parent.

At most two selected facets may meet at a ridge if you integrate over
interior facets of the submesh or build a quadrilateral submesh on a
hexahedral mesh.
