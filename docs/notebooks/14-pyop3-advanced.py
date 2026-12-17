# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.8
#   kernelspec:
#     display_name: venv-main (3.14.5)
#     language: python
#     name: python3
# ---

# %%
from firedrake import *
import numpy as np
import pyop3 as op3

# %% [markdown]
# This notebook builds on the first by showing how the core `pyop3` data structures and operations
# relate to the high-level Firedrake objects that users typically work with. In particular, we use `pyop3` to inspect and modify the data of a finite-element function in Firedrake, and to write loops over the mesh.

# %% [markdown]
# # Part I: Interacting with finite element data

# %% [markdown]
# Given `pyop3`'s flexibility in storing data with complex structure, a mixed finite-element function space makes a natural example to demonstrate its use. We use the standard Taylor-Hood space on a simple mesh made of two triangles.

# %%
mesh = UnitSquareMesh(1, 1)
V = VectorFunctionSpace(mesh, "CG", 2)
Q = FunctionSpace(mesh, "CG", 1)
W = V*Q

# %% [markdown]
# ### Exercises

# %% [markdown]
# Recall that a continuous degree-2 Lagrange space (CG2/P2) stores one DoF per vertex and one DoF per edge, and since `V` is vector-valued, each of these DoFs holds two values.
#
# How many values does the buffer of a Function in `W` contain? Check your answer with `W.dim()` or `W.axes.local_size`. Does the answer add up to the individual sizes of `V` and `Q`?

# %% [markdown]
# ## Inspecting the data layout of a mixed space

# %% [markdown]
# When creating a `Function`, Firedrake automatically creates a `Dat` to store its values. The shape of this `Dat` is determined by the function space and describe how its DoFs are arranged over the messh.

# %%
w = Function(W)
print(w.dat.buffer.size)
print(w.dat.axes)

# %% [markdown]
# Let's take a moment to understand the structure of this seemingly complicated tree. Reading it level by level shows how the data of `W` is stored. Note that the separating line in the output implies that `w`'s `Dat` is contains **two** axis tree. Each tree gives alternative view of the same data arrangement in this `Dat`. We will refer to the first tree as the plex view and to the second tree as the nodal view.
#
# Each tree is nothing more than a nested dictionary. Each level corresponds to the description of one axis (or dimension) of the data layout.

# %% [markdown]
# ### The plex view
#
# The first level of the tree under the plex view `{field: [{functionspace0: 1}, {functionspace1: 1}]}` refers to the first axis labelled `field`. It has two components, one per subspace, each of
# size 1. This tells us that a mixed function `w` stores all entries related to the subspace `V` (`functionspace0`) first, followed by all entries of subspace `Q` (`functionspace1`).
#
# One level down, each subspace component has a single sub-axis, labelled `mesh_10`. As its name suggests, this axis runs over the points of the mesh on which this function space is defined, which makes sense given that finite-element data lives on mesh entities. Its components group the points by topological dimension: `2` refers to the group of cells, `0` to the group of vertices and `1` to the group of edges. Each component is further split into two regions: the points owned by this process and the ghost points that are copies of points owned by other processes. 
#
# Note that the sizes of the owned and ghost regions are not fixed numbers but symbolic expressions. For example, `array_481` evaluates to the number of owned cells in the mesh axis defined for the susbpace `V`.

# %% [markdown]
# ### Exercises
#
# The mesh axis under subspace `Q` has its own size expression, `array_487`. Do you think it evaluates to the same number as the size of the owned-cells region under the sibling space V?

# %% [markdown]
# The third level shows that each component of the mesh axis contains one DoF axis. For example, `{dof2: 0}` is one such axis with label `dof2` and a single component of size 0. In this view, each DoF axis corresponds to one mesh component (also known as *stratum* in the PETSc language): `dof2` refers to the DoF axis for cells, `dof0` for vertices and `dof1` for edges. The fact that the `dof2` axis has component size 0 means that there no DoFs attached to cells for this function space.
#
# Each DoF axis has a further dimension sub-axis listed below it. As expected, all dimension sub-axes have size 2 under subspace `V` given that it is vector-valued space with dimension 2.

# %% [markdown]
# ### The nodal view

# %% [markdown]
# The nodal view starts from the same `field` root, but replaces the mesh and the DoF axes below it with a single flat `nodes` axis. As with the mesh points, the `nodes` axis is split into `owned` and `ghost` regions. Unlike the plex view, however, the nodal view looses important topological information: we cannot establish which entity a function space node is attached to. This makes it less convenient to work with.

# %% [markdown]
# ### Exercises
#
# In the nodal view, `array_494` and `array_503` give the number of owned nodes in V and Q
# respectively. Can you predict their values?
#
# Hint: 
# 1. The ghost regions are irrelevant when running in serial and their size is 0.
# 2. The number of the nodes under V and Q should add up to `W.dim()`.

# %% [markdown]
# ## Reading a mixed Function's data

# %% [markdown]
# In this part, we are going to demonstrate how to read and write into `w`'s `Dat` using the information provided by its axis tree.
#
# To index data, `pyop3` provides `op3.ScalarIndex(axis, component, value)` which selects a single value from one component of a named axis. It's effectively the same as an integer index in `numpy` except that it also states with axis and component it applies to.

# %%
# To make our example more illustrative, we first set some values to w

u, p = w.subfunctions
x, y = SpatialCoordinate(mesh)
u.interpolate(as_vector([x, 10*y]))
p.interpolate(x + y)

# %% [markdown]
# ###  Reading through the plex (mesh entity) view

# %%
# We can access the values of w in each of the subspaces individually
# using the component labels of the first axis
V0 = w.dat["functionspace0"] # access u
Q0 = w.dat["functionspace1"] # access p

# Say we would like to select the value stored at the third vertex (index position 2)
# For this, we need to index inside the mesh point axis
vert_2 = op3.ScalarIndex("mesh_0", 0, 2)
print(V0[vert_2].data_ro)

# %%
# If we want the values stored at all vertices, then we need to use
# a slice instead of a single index
all_verts = op3.Slice("mesh_0", [op3.AffineSliceComponent(0)])
print(V0[all_verts].data_ro)

# %% [markdown]
# ### Exercises
#
# 1. Print the value of `V0` stored at the third edge (index position 2)
# 2. Convince yourself that there are no values stored on cells in either `V0` or `Q0`

# %% [markdown]
# ### Reading through the nodal (flat) view

# %% [markdown]
# The nodal view has no concept of ordering data based on mesh entities. In other words, there's virtually no way of getting the DoF value stored at a particular mesh entity, unless we know which node it corresponds to.

# %%
# Access the DoF value stored at the third vertex which happens to be node 5
node_5 = op3.ScalarIndex("nodes", None, 5)
print(V0[node_5].data_ro)

# %% [markdown]
# ### Exercises
#
# In the P1 space `Q0`, every node sits on a vertex, and on this mesh the node numbering happens to
# match the vertex numbering. Check this by fetching the values of `p` at each vertex through the plex view and at each node through the nodal view. Do the two views give the same values?
# Can you think of a reason for why this comparison fail for the P2 space `V0`?

# %% [markdown]
# ## Writing into a mixed Function's data

# %% [markdown]
# Writing to specific entries of a `Dat` involves two steps: first selecting which entries we would like to write into just as we did for reading, then applying one of the write operations covered in the basics notebook.

# %%
# Suppose we wish to write into the second component of the third vertex
# We first need to create an index that refers to that position in the dimension axis
j = op3.ScalarIndex("dim0", None, 1)

# We can then increment the value stored at its entry
v = V0[vert_2, j]
v += 100
print(v.data_ro)

# %%
# Or we can overwrite the values
v.data_wo = 2026
print(v.data_ro)

# %%
# We can then read the same value back using the nodal view
# if we know which node sits at that vertex
print(V0[node_5, j].data_ro)

# %% [markdown]
# ### Exercises
#
# Write into the vertex slice of `V0`. Before doing so, determine what the shape of that view should be. Check your results by priting `u.dat.data_ro`. In which rows of this array did your values land? This essentially tells you which nodes of `V0` correspond to vertices.

# %% [markdown]
# We can also assign values from one subspace to another. Here we copy the second component of `u`
# into `p` at the mesh vertices. This works because both P1 DoFs and the vertex DoFs of P2 are
# point values at the mesh vertices. Can you think of a reason for why this wouldn't work for edges?

# %%
# cross-field: p = u_y at vertices
Q0[all_verts].assign(V0[all_verts, j], eager=True)

# Check by comparing the values explicitly
num_vertices = mesh.ufl_cell().num_vertices
for i in range(num_vertices):
    # Create an index
    # We can reuse the same mesh label since both of our subspaces
    # are defined on the same mesh
    vert_i = op3.ScalarIndex("mesh_0", 0, i)
    print(f"vertex {i}, u val {V0[vert_i, j].data_ro}, p val: {Q0[vert_i].data_ro}")


# %% [markdown]
# So far, we have seen how Firedrake objects, in particular `Function`s, can be manipulated using the structures and operations that `pyop3` provides. In the next section, we will leverage that same infrastructure to perform some core Firedrake operations. Before doing so, we demonstrate with the example below that in fact many Firedrake operations already work this way internally. For instance, `Function.assign` is implemented by calling `assign` on the function's `Dat`.

# %%
w2 = Function(W); w3 = Function(W)

# Copy the values of w into w2
w2.assign(w)

# Do the same at the level of Dats instead
w3.dat.assign(w.dat, eager=True)

# Check the result of both operations
np.allclose(w2.dat.data_ro, w3.dat.data_ro)

# %% [markdown]
# # Part II: Looping over finite element data

# %% [markdown]
# One of the core operations when doing finite element computations is looping over the cells of the mesh. Below we work through two examples of loops incrementing the values of a function in CG1 and DG0 spaces.

# %%
mesh = UnitIntervalMesh(3)
V = FunctionSpace(mesh, "CG", 1)
f = Function(V)

# %% [markdown]
# The CG1 space we defined above has the following structure
#
# ```
# x:        0          1/3         2/3          1
#           ●───────────●───────────●───────────●
#           v0          v1          v2          v3
#                c0          c1          c2
#
# DoF:      0           1           2           3
# ```
# In particular, this function space stores one DoF at each vertex, so each cell accesses two DoFs, one at each of its vertices. Neighbouring cells share the DoF at their common vertex.

# %% [markdown]
# We now write a `pyop3` loop over the cells of this mesh that increments the entries of `f`. For CG1, however, the data is not stored on the cells but on their vertices. Therefore, to access the DoFs that are stored on a particular cell, we need to use the cell's **closure**. This again a `pyop3` structure that maps each cell to the entities that touch it. For the unit interval mesh, the closure of a cell is the cell itself and its vertices.

# %%
op3.loop(
    c := mesh.cells.iter(),
    f.dat[mesh.closure(c)].iassign(1),
    eager=True
)
f.dat.data_ro

# %% [markdown]
# Let's take a step back and understand what each piece of this loop means and how it ties back to the `pyop3` concepts we've seen so far.
#
# 1. `mesh.cells` is an `AxisTree` composed of a single `Axis` that lists the cells of the mesh. 
# 2. Calling `iter()` on this axis tree creates a `LoopIndex` that runs over the dimension of mesh cells out of which a loop operation can be created.
# 3. `mesh.closure` produces a `pyop3.Map` mapping each cell to its closure. This map is built on  an `Axis` that encodes the following structure:
#    `{closure: [{0: 2}, {1: 1}]}`.
#    Concretely this says that each cell's closure is 2 vertices (stratum 0) and the cell itself (stratum 1).
# 4. `iassign` means increment assign as opposed to standard `assign` which would overwrite entries instead.
#
# Let's now try to understand the result we get from running this loop. Looping over the cells of the interval mesh, each cell adds 1 to the entry stored at both of its vertices. Given that the two interior vertices belong to two cells, they are incremented twice, so they store 2.

# %% [markdown]
# We can express the same loop in `pyop3` using a slightly different API. The difference lies in how the `Dat` is specified in the loop. Instead of indexing it explicitly with a map, `pyop3` exposes the `pack` operation which builds the right indexing for us. It encodes rules for access patterns based on the loop's structure e.g., the iteration space and the function space of the arguments.

# %%
op3.loop(
    c := mesh.iter("cell"),
    pack(f, c).iassign(1),
    eager=True
)
f.dat.data_ro

# %% [markdown]
# ### Exercises
#
# Print `g.dat[mesh.closure[c]].axes` and `pack(g, c).axes` for a function in CG2, and explain the difference you see.

# %% [markdown]
# To better appreciate the convenience of `pyop3`'s `pack` operation, we write a loop in which accessing the DoF values requires composing two maps.

# %%
# Using the same mesh as before, we create a DG0 space
# where DoFs are stored on the cells
W = FunctionSpace(mesh, "DG", 0)
w = Function(W)
print(w.dat.axes.trees[0])

# %% [markdown]
# The DG0 space we defined above has the following structure
#
# ```
#          x=0         1/3         2/3         1
#           |─────■─────|─────■─────|─────■─────|
#                      f0          f1
#                c0          c1          c2
#
#   DoF:          0           1           2
#   ```
#
# In particular, this function space stores one DoF on each cell. Its value is constant over the cell, and its node lies at the cell's midpoint.

# %% [markdown]
# Printing the axes of `w` shows that only cells contain DoFs, and each cell contains only one DoF value. There's no dimension axis since `W` is a scalar space.
#
# Suppose we now choose to loop over the interior facets of the mesh. Since facets don't store any values, we cannot write the values of `w` directly as we did in the previous loop.

# %%
op3.loop(
    facet := mesh.interior_facets.iter(),
    w.dat[facet].iassign(1),
    eager=True
)
w.dat.data_ro # nothing is written

# %% [markdown]
# The solution is to reach the cells using each facet's support which is the set of cells that share it. Each interior facet has 2 adjacent cells.

# %%
op3.loop(
    facet := mesh.iter("interior_facet"),
    w.dat[mesh.closure(mesh.support(facet))].iassign(1),
  eager=True
)
w.dat.data_wo

# %% [markdown]
# To see which part of `w`'s data a single iteration of the loop touches, we can print the axes of its indexed `Dat`.

# %%
print(w.dat[mesh.closure(mesh.support(facet))].axes)

# %% [markdown]
# This essentially shows 2 cells in the support of an interior facet, each with a closure of: 2 vertices (storing 0 DoFs) and 1 cell (storing 1 DoF).

# %% [markdown]
# Re-expressing this loop using `pyop3`'s pack operation avoids the need to compose the closure and support maps by hand.

# %%
w.dat.zero(eager=True)

op3.loop(
    facet := mesh.iter("interior_facet"),
    pack(w, facet).iassign(1),
    eager=True
)

w.dat.data_ro

# %% [markdown]
# Using the loop's context, `pack` knows which maps to apply to reach the data of `w`. Starting from an interior facet, it first applies the `support` map to obtain the two neighbouring cells, then it applies `closure` on each of these cells to access the two DoFs that we increment.

# %% [markdown]
# We can inspect the data being accessed in one iteration of the loop by printing the axes of the result of `pack`. The tree is the same as the one we obtained earlier with `mesh.closure(mesh.support(facet))`, with each level of the tree corresponding to one of the two maps. The outer support axis holds the two cells that share the interior facet in the current iteration. Beneath it, the closure axis lists the entities that touch each of those two cells. For DG0, only the cell entity carries a DoF value. Thus, each iteration accesses exactly two values: one for each cell adjacent to the current facet.

# %%
print(pack(w, facet).axes)

# %% [markdown]
# ### Exercises
#
# Write a similar loop that increments `w`, this time iterating over the exterior facets of the mesh. As before, reset the values with `w.dat.zero(eager=True)` before running the loop. What do you expect the values of `w` to be? Run the loop and explain how the results differ from those obtained with the facet-interior loop.
