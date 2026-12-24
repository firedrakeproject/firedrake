# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: tags,-all
#     formats: ipynb,py:percent
#     notebook_metadata_filter: -jupytext.text_representation.jupytext_version
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#   kernelspec:
#     display_name: Python 3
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
# Given `pyop3`'s flexibility in storing data with complex structure, a mixed finite-element function space with vector and scalar components makes a natural example to demonstrate its use. We use the standard Taylor-Hood space on a simple mesh made of two triangles.

# %%
mesh = UnitSquareMesh(1, 1)
V = VectorFunctionSpace(mesh, "CG", 2)
Q = FunctionSpace(mesh, "CG", 1)
W = V*Q

# %% [markdown]
# The two component subspaces of `W` are visualised below.
#
# <div style="display: flex; justify-content: center; gap: 2em;">
#     <figure style="text-align: center;">
#       <img src="image/vector-P2-triangle.png" alt="Vector P2 element" style="width: 300px;"/>
#       <figcaption>Vector CG2 space (V)</figcaption>
#     </figure>
#     <figure style="text-align: center;">
#       <img src="image/scalar-P1-triangle.png" alt="P1 element" style="width: 300px;"/>
#       <figcaption>Scalar CG1 space (Q)</figcaption>
#     </figure>
#   </div>
#
# *Images from [DefElement](https://defelement.org)*
#
# These images show which topological entities the DoFs of each subspace are associated with. The CG2 space, for example, stores two DoFs per edge and per vertex, and none inside the cell. Note, however, that the numbering of these DoFs is arbitrary and does not correspond to Firedrake's own internal ordering.

# %% [markdown]
# ### Exercises

# %% [markdown]
# How many values does the buffer of a `Function` in `W` contain? Check your answer with `W.dim()`. Does the answer add up to the individual sizes of `V` and `Q`?

# %%

# %% [markdown]
# ## Inspecting the data layout of a mixed space

# %% [markdown]
# When creating a `Function`, Firedrake automatically creates a `Dat` to store its values. The shape of this `Dat` is determined by the function space and describe how its DoFs are arranged over the mesh.

# %%
w = Function(W)
print(w.dat.axes)

# The size of an axis tree corresponds to the total number of entries
# that can be stored under its layout.
# `local_size` includes ghost entries when running in parallel
print(w.dat.axes.local_size)

# %% [markdown]
# Let's take a moment to understand the structure of this seemingly complicated tree. Reading it level by level shows how the data of `W` is stored. Note that the separating line in the output implies that `w`'s `Dat` is contains **two** axis trees. Each tree gives an alternative view of the same data arrangement in this `Dat`. We will refer to the first tree as the *plex axis tree* and to the second tree as the *nodal axis tree*. You can view these individually by looking at `W.plex_axes` or `W.nodal_axes` respectively.
#
# Each tree is nothing more than a nested dictionary. Each level corresponds to the description of one axis (or dimension) of the data layout.

# %% [markdown]
# ### The plex axis tree
#
# The first level of plex axis tree refers to its first axis labelled `field`. It has two components, one per subspace, each of size 1. This tells us that a mixed function `w` stores all entries related to the subspace `V` (`functionspace0`) first, followed by all entries of subspace `Q` (`functionspace1`).

# %%
print(W.axes.root)
print(type(W.axes.root))

# %% [markdown]
# One level down, each subspace component has a single sub-axis, referring to the mesh dimension. This axis runs over the points of the mesh on which this function space is defined, which makes sense given that finite-element data fundamentally lives on mesh entities. Its components group the points by topological dimension: `2` refers to the group of cells, `0` to the group of vertices and `1` to the group of edges. Each component is further split into two regions: the points owned by this process and the ghost points that are copies of points owned by other processes. Note that the sizes of the owned and ghost regions are not fixed numbers but symbolic expressions. This is important in parallel where the number of entities is not constant between ranks.

# %%
# For example, let us print the mesh axis under subspace V
mesh_axis = W.axes["functionspace0"].root
for component in mesh_axis.components:
    print(f"component: {component.label}")
    for region in component.regions:
        print(f"    region: {region.label}\n"
              f"        size ({region.size}): {region.size.value}"
        )

# %% [markdown]
# ### Exercises
#
# The mesh axis under subspace `Q` has its own size expressions for each of the owned and ghost regions. Do you think these evaluates to the same numbers as the size expressions under the sibling space `V`? Check your answer below.

# %%

# %% [markdown]
# The third level shows that each component of the mesh axis contains one DoF axis. For example, `{dof2: 0}` is one such axis with label `dof2` and a single component of size 0. In this view, each DoF axis corresponds to one type of mesh entity: `dof2` refers to the DoF axis for cells, `dof0` for vertices and `dof1` for edges. The fact that the `dof2` axis has component size 0 means that there no DoFs attached to cells for this function space.
#
# Each DoF axis has a further `dim0` sub-axis listed below it. As expected, all `dim0` sub-axes have size 2 under subspace `V` given that it is a vector-valued space with dimension 2.

# %% [markdown]
# ### The nodal axis tree

# %% [markdown]
# The nodal axis tree starts from the same `field` root, but replaces the mesh and the DoF axes below it with a single flat `nodes` axis. As with the mesh points, the `nodes` axis is split into `owned` and `ghost` regions. Unlike the plex axis tree, however, the nodal axis tree lacks important topological information: we cannot establish which entity a function space node is attached to. This makes it less convenient to work with. The nodal layout only exists because certain Firedrake functions (e.g., boundary conditions) interact with the data in a nodal sense; however, it should generally be avoided.

# %% [markdown]
# ### Exercises
#
# What do you think the sizes of the owned and ghost regions are under the node axis in `V` and `Q`?
#
# Hint: 
# 1. The ghost regions are irrelevant when running in serial.
# 2. The total number of nodes should add up to `W.dim()`.

# %%

# %% [markdown]
# ## Reading a mixed `Function`'s data

# %% [markdown]
# In this part, we are going to demonstrate how to read and write into `w`'s `Dat` using the information provided by its axis tree. To make our example more illustrative, we first set some values to `w`.

# %%
u, p = w.subfunctions
x, y = SpatialCoordinate(mesh)
u.interpolate(as_vector([x, 10*y]))
p.interpolate(x + y)

# %% [markdown]
# ###  Reading data with the plex axis tree

# %% [markdown]
# Since `w` is a `Function` in a mixed function space, it often happens that we want to access its values in each of the component subspaces separately. This can be done by indexing the `Dat` of `w` using the component labels of the `field` axis that refer to these subspaces.

# %%
subdat_V = w.dat["functionspace0"] # access u
subdat_Q = w.dat["functionspace1"] # access p

# %% [markdown]
# To address single entries in an axis, `pyop3` uses a `ScalarIndex` which selects a single value from one component of a named axis. It's effectively the same as an integer index in `numpy` except that it also states with axis and component it applies to. Adding labels to the scalar index is important to resolve ambiguity within multi-component axes.

# %% [markdown]
# Say we would like to fetch the value of a function in our mixed space stored at the third vertex i.e., at index position 2 in the vertex component of the mesh sub-axis.

# %%
# First, create an index into the corresponding entry
vert_2 = op3.ScalarIndex("mesh_0", 0, 2)

# Then index the Dat with it
print(subdat_V[vert_2].data_ro)

# %% [markdown]
# If we instead want to fetch the values stored at all vertices, then we need to use a slice instead of a single index to refer to the vertex range. 
#
# `pyop3` selects entries along a named axis with a `Slice`. For each component within that axis that we wish to keep, we use one of two component slices:
# - `AffineSliceComponent` keeps a regular range of entries, given by `start`, `stop` and `step` just as in a Python slice. By default, it keeps the whole component.
# - `SubsetSliceComponent` keeps the entries at an explicit array of positions, like fancy indexing in `numpy`.
#
# We demonstrate all these with examples below.

# %%
# Create a full slice over the range of vertices
all_verts = op3.Slice("mesh_0", [op3.AffineSliceComponent(0)])
print(subdat_V[all_verts].data_ro)

# %%
# Create a full slice over the range of vertices and edges
all_verts_and_edges = op3.Slice("mesh_0", [op3.AffineSliceComponent(0), op3.AffineSliceComponent(1)])
print(subdat_V[all_verts_and_edges].data_ro)

# %%
# Create a partial slice over a subset of vertices
some_verts = op3.Slice("mesh_0", [op3.SubsetSliceComponent(0, np.array([0, 2]))])
print(subdat_V[some_verts].data_ro)

# %% [markdown]
# When nesting indices, these are specified axis-by-axis. For this particular axis tree of `V`, this means first specifying the index over the mesh axis, then over the DoFs axis and finally over the dimension axis within each DoF.

# %%
# This gives the y component of every DoF value
# stored at every vertex
print(subdat_V[all_verts, :, 1::2].data_ro)

# %%
# We can express the same selection of the y-component
# using `AffineSliceComponent` on the DoF sub-axis
y_only = op3.Slice("dim0", [op3.AffineSliceComponent(None, 1, None,2)])
print(subdat_V[all_verts, :, y_only].data_ro)

# %%

# %% [markdown]
# ### Exercises
#
# 1. Print the value of `subdat_V` stored at the third edge, with index position 2.
# 2. Convince yourself that there are no values stored on cells in either `subdat_V` or `subdat_Q`

# %%

# %% [markdown]
# ### Reading data with the nodal axis tree

# %% [markdown]
# The nodal view has no concept of ordering data based on mesh entities. In other words, there's virtually no way of getting the DoF value stored at a particular mesh entity, unless we know which node it corresponds to.

# %%
# Access the DoF value stored at the third vertex which happens to be node 5
node_5 = op3.ScalarIndex("nodes", None, 5)
print(subdat_V[node_5].data_ro)

# %% [markdown]
# ### Exercises
#
# In the P1 space, every node sits on a vertex and on this mesh, the node numbering happens to match the vertex numbering. Check this by fetching the values of `p` at each vertex through the plex axis tree and at each node through the nodal axis tree. Do you get the same results? Can you think of a reason for why this wouldn't hold for the P2 space?

# %%

# %% [markdown]
# ## Writing into a mixed `Function`'s data

# %% [markdown]
# Writing to specific entries in a `Dat` involves two steps: first selecting which entries we would like to write into, just as we did for reading, then applying one of the write operations covered in the first notebook.

# %% [markdown]
# Suppose we wish to write into the value of `w` stored at the second component of the third vertex. Since we have already defined an index for that vertex, all that's left to do is to define an index for its component.

# %%
# First, create an index that refers to the second component
# along the dimension sub-axis.
j = op3.ScalarIndex("dim0", None, 1)

# Then increment the dat's value stored at this position
v = subdat_V[vert_2, j]
v += 100

print(v.data_ro)
print(subdat_V.data_ro)

# %% [markdown]
# Instead of incrementing the value, we can choose to overwrite it.

# %%
v.data_wo = 2026
print(v.data_ro)
print(subdat_V.data_ro)

# %% [markdown]
# We can then read the same value back using the nodal view given that we know which node sits at that vertex. Note that only the first index changes (since the axis we're indexing into is now the axis of nodes and not mesh components). The second component index may be reused.

# %%
print(subdat_V[node_5, j].data_ro)

# %% [markdown]
# ### Exercises
#
# Write into the vertex slice of `subdat_V`. Before doing so, determine what the shape of that view should be. Check your results by printing `u.dat.data_ro`. In which rows of this array did your values land? This essentially tells you which nodes of `subdat_V` correspond to vertices.

# %%

# %% [markdown]
# We can also assign values from one subspace to another. Here we copy the second component of `u`
# into `p` at the mesh vertices. This works because both P1 DoFs and the vertex DoFs of P2 are
# point values at the mesh vertices. Can you think of a reason for why this wouldn't work for edges?

# %%
# cross-field: p = u_y at vertices
subdat_Q[all_verts].assign(subdat_V[all_verts, j], eager=True)

# Check by comparing the values explicitly
num_vertices = mesh.ufl_cell().num_vertices
for i in range(num_vertices):
    # Create an index
    # We can reuse the same mesh label since both of our subspaces
    # are defined on the same mesh
    vert_i = op3.ScalarIndex("mesh_0", 0, i)
    print(f"vertex {i}, u val {subdat_V[vert_i, j].data_ro}, p val: {subdat_Q[vert_i].data_ro}")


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
# One of the core operations when doing finite element computations is looping over mesh entities and performing a local computation at each one. Below we work through two examples of loops incrementing the values of a function in CG1 and DG0 spaces.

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
# We now write a `pyop3` loop over the cells of this mesh that increments the entries of `f`. For CG1, however, the data is not stored on the cells but on their vertices. Therefore, to access the DoFs that are nonzero on a particular cell, we need to use a *map* between cells and incident mesh entities called the **closure**. For a 1D interval mesh, the closure of a cell is the cell itself and its vertices.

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
# 2. Calling `iter()` on this axis tree creates a `LoopIndex`, a symbolic object representing an iteration over the entities in `mesh.cells`.
# 3. `mesh.closure` is a `pyop3.Map` mapping each cell to its closure.
# 4. `iassign` means increment assign as opposed to standard `assign` which would overwrite entries instead.
#
# Let's now try to understand the result we get from running this loop. Looping over the cells of the interval mesh, each cell adds 1 to the entry stored at both of its vertices. Given that the two interior vertices belong to two cells, they are incremented twice, so they store 2. The exterior vertices are only touched by one cell and so store 1.

# %% [markdown]
# In the loop above, we index `f`'s `Dat` explicitly which is essentially `pyop3`-level operation. At this level, `pyop3` knows nothing about meshes or finite elements, so it cannot work out which DoFs a cell needs. We have to supply this information ourselves by indexing with the closure map. On the other hand, Firedrake has this context and can build the indexing automatically for us. First, it calls `mesh.iter("cell")` to create a loop index that knows it iterates over the cells of `mesh`. Then it calls `pack(f, c)` which combines that information with the function space of `f` to build the right map. More generally, Firedrake relies on the same `pack` operation internally to prepare the arguments of every kernel it generates.
#
# Before running the same loop again using Firedrake's notation, we zero out the values of the `Function` `f` as it holds the output of the previous loop at this point. This can be done by calling `zero()` on the `Function` directly or on its underlying `Dat`.

# %%
# Set the values of f back to zero
f.zero()

# Or equivalently
f.dat.zero(eager=True)

op3.loop(
    c := mesh.iter("cell"),
    pack(f, c).iassign(1),
    eager=True
)
# We get the same results as before
f.dat.data_ro

# %% [markdown]
# We can visualize the data that each iteration of the above two loops accesses by printing the axes of the `Dat` they index.

# %%
print(f.dat[mesh.closure(c)].axes)

# %%
print(pack(f, c).axes)

# %% [markdown]
# It turns out that both axis trees are identical. At the top of the tree, "closure" refers to the axis created by applying the cell closure map. For each cell, it lists the entities in the closure of that cell, grouped by topological dimension. Below each component lies the DoF axis for the entity type referenced by that component.
#
# In general, the axis trees produced by indexing `f`'s `Dat` and by packing `f` are not identical as the exercise below demonstrates.

# %% [markdown]
# ### Exercises
#
# Print `g.dat[mesh.closure(c)].axes` or `pack(g, c).axes` for a function in CG2, and explain the difference you see.

# %%

# %% [markdown]
# To better appreciate the convenience of the `pack` operation, we write a loop in which accessing the DoF values requires composing two maps.
#
# Using the same mesh as before, we create a DG0 space where DoFs are stored on the cells. It has the following structure:

# %% [markdown]
# ```
# x:              1/3         2/3         1
#           |─────■─────|─────■─────|─────■─────|
#                      if0          if1
#                c0          c1          c2
#
# DoF:            0           1           2
# ```
#
# In particular, each DoF value is constant over the cell to which it is attached and its node lies at the cell's midpoint.

# %%
W = FunctionSpace(mesh, "DG", 0)
w = Function(W)
print(w.dat.axes.trees[0])

# %% [markdown]
# Printing the axes of `w` shows that only cells contain DoFs, and each cell contains only one DoF value. There's no dimension axis since `W` is a scalar space.
#
# Suppose we now choose to loop over the interior vertices of this mesh. Since vertices don't store any values, we cannot write the values of `w` directly as we did in the previous loop.

# %%
op3.loop(
    facet := mesh.interior_facets.iter(),
    w.dat[facet].iassign(1),
    eager=True
)
w.dat.data_ro # nothing is written

# %% [markdown]
# Note that, for this particular case involving a 1D interval mesh, the interior vertices are somewhat confusingly referred to as the interior facets.

# %% [markdown]
# The solution is to reach the cells using each vertex's *support* which is the set of cells that share it. Each interior vertex has 2 adjacent cells.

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
# This essentially shows 2 cells in the support of an interior facet, each with a closure of: 2 vertices (storing 0 DoFs) and 1 cell (storing 1 DoF). The fact that the result is an axis forest with two identical axis trees is a parallel artefact and can be disregarded.

# %% [markdown]
# Re-expressing this loop using `mesh.iter` and `pack` avoids the need to compose the closure and support maps by hand.

# %%
w.zero()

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
# Write a similar loop that increments `w`, this time iterating over the exterior facets of the mesh. As before, reset the values with `w.zero()` before running the loop. What do you expect the values of `w` to be? Run the loop and explain how the results differ from those obtained with the facet-interior loop.

# %%
