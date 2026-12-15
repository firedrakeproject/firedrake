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
import numpy as np
import pyop3 as op3

# %% [markdown]
# # Basic data structures

# %% [markdown]
# ## Warm-up: Creating a simple Dat

# %% [markdown]
# `pyop3` stores data in an object called a `Dat`. A `Dat` is essentially a flat 1D `numpy` array equipped with an `AxisTree` that describes how to address it.
#
# Let us start by creating a simple `Dat`. First, we define its size and structure using an `AxisTree` which plays the same role as the `shape` argument used when creating a `numpy` array.
#
# In the example below, we describe a 2D 5x3 array where each dimension is specified as an `Axis` objet. Each `Axis` is built by specifying the number of entries in it and a label which will be used to uniquely refer to the dimension described by that axis.
#
# Once we've defined the axes, the tree is built by calling `from_iterable` which nests the axes one after the other. The first axis in the iterable becomes the root, the second its child and so on. The order in which the axes are listed therefore matters, just as it does when we specify a `numpy` array's `shape`: `shape=(5,3)` isn't the same as `shape=(3,5)`. Printing the axis tree shows the nesting of its axes.

# %%
row = op3.Axis(5, "row")
col = op3.Axis(3, "col")
axes = op3.AxisTree.from_iterable([row, col])
print(axes)

# %% [markdown]
# We are now ready to create our first `Dat`. This is done by passing the `AxisTree` we just built along with the 1D `numpy` array holding the values to store. The array needs one value per entry in the tree, which for our case is 5x3 = 15 values.

# %%
vals = np.arange(15, dtype=float)
my_dat = op3.Dat(axes, data=vals, name="my-dat")

# %% [markdown]
# ### Exercise

# %% [markdown]
# Build a `Dat` with three nested axes of sizes 4, 2 and 3, labelled "x", "y" and "z".

# %% [markdown]
# ## From axes to trees

# %% [markdown]
# ### Axis components

# %% [markdown]
# Unlike a numpy dimension, which is just a range of indices, an `Axis` can be split into several components each of which is a labelled group of indices. This lets `pyop3` express structure in the data that shape alone cannot express. For example, the points of a 2D mesh can be grouped by topological dimension into three components: vertices, edges and cells.
#
# Each component is specified as an `AxisComponent` and the collection of these is used to form an `Axis` . Below, we show two equivalent ways of defining an axis over all the points of a mesh made of two triangles.

# %%
c = op3.AxisComponent(2, "cells")
e = op3.AxisComponent(5, "edges")
v = op3.AxisComponent(4, "vertices")
mesh_points = op3.Axis([c, e, v], "points")

# Same axis as above.
# pyop3 defines an `AxisComponent` for each (key, value) pair in the dictionary
mesh_points_ = op3.Axis({"cells": 2, "edges": 5, "vertices": 4}, "points")

print(mesh_points)
print(mesh_points_)
print(mesh_points == mesh_points_)

# %% [markdown]
# Importantly, each component's label must be unique within its axis. This label is used to select the part of the Dat that belongs to that component (e.g., `a["cells"]`), so it has to be unambiguous.

# %%
print(mesh_points["cells"])

# %% [markdown]
# We can convert our axis describing all mesh points into a tree using the `Axis.as_tree` method. Note that `AxisTree.from_iterable` would not work here since it only accepts axes with a single component.

# %%
mesh_axes = mesh_points.as_tree()
print(mesh_axes)

# %% [markdown]
# ### Sub-axes

# %% [markdown]
# Each axis component can also have its own sub-axes allowing different groups to store different amounts of data. For example, we may wish to store two values per vertex but only one per cell and per edge. Without sub-axes, each entry of a component holds a single value, so one index is enough to identify it within its component. For the example above, the axis of mesh points can be seen as the flat array:
#
# `[c0, c1 | e0, e1, e2, e3, e4 | v0, v1, v2, v3]`
#
# Adding a sub-axis of size 2 to the vertex component means that each vertex now holds two values. A second index is therefore needed to say which of the two we want:
#
# `[c0, c1 | e0, e1, e2, e3, e4 | v00, v01, v10, v11, v20, v21, v30, v31]`
#
# For instance, `v21` is the second value stored at vertex 2. The array of values is still flat, but it now has 2 + 5 + 4 x 2 = 15 entries instead of 11.
#

# %% [markdown]
# In code, sub-axes are specified as a regular `Axis` and are attached to each component of the main `Axis` as needed. When building the `AxisTree`, the list sub-axes must have one item per component, listed in the same order as the components of the `Axis` to which they are being attached. For the above examples, since edges and cells have no sub-axes, we simply pass `None`.

# %%
v_sub_axis = op3.Axis(2, "vertex-sub-axis")
mesh_axes_with_subaxes = op3.AxisTree.from_nest({mesh_points: [None, None, v_sub_axis]})
print(mesh_axes_with_subaxes)

# %% [markdown]
# ### Trees

# %% [markdown]
# We have defined trees to be a collection of axes, which are themselves a collection of components. In the previous section, we have seen that components can also have axes of their own (sub-axes). The `AxisTree` conveniently summarises the hierarchy of axes in a `node_map`: a mapping from path to `Axis`. A path says how to reach a point in the tree by listing which component was chosen on each axis along the way starting from the tree's root.
#
# Let us look at the `node_map` of the tree without sub-axes.

# %%
for path, axis in mesh_axes.node_map.items():
    print(dict(path), "->", axis)

# %% [markdown]
# The empty path `{}` refers to the root of the tree where the points axis is defined. Each of the other paths selects one of its components. They map to `None` because these components have no sub-axes: they are the leaves of the tree.
#
# If we take the tree with a sub-axis attached to the vertices, the corresponding path maps to that sub-axis instead:

# %%
for path, axis in mesh_axes_with_subaxes.node_map.items():
    print(dict(path), "->", axis)

# %% [markdown]
# ### Layouts

# %% [markdown]
# Besides `node_map` which essentially lists the different ways data can be accessed in a tree, the `layouts` property is what concretely says how to do fetch that data the flat array that the tree encompasses. `layouts` has the same structure as `node_map` but maps each path to an offset expression.
#
#

# %%
for path, layout in mesh_axes_with_subaxes.layouts.items():
    print(dict(path), "->", layout)

# %% [markdown]
# The layout concretises the way data is accessed using its hierarchical description that's encoded in the tree. For example, accessing the second value stored at vertex 2, `v21`, is done by first skipping the two cells and the five edges that are listed before it (having 1 entry each) then skipping the two vertices 0 and 1 listed before it in the same component (having 2 values each) and finally skipping the first value at that vertex. This gives an offset of `((2 * 2) + 7) + 1 = 12`, which is what the layout expression evaluates to for `i_{points} = 2` and `i_{vertex-sub-axis}` = 1 where `i_{points}` counts entries within the selected component.
#
# It is worth pointing the advantage of representing a layout as a symbolic expression rather than a table of precomputed offsets. A single expression describes every entry on a given path, with the indices left as symbols whose values are to be supplied at run time. This allows `pyop3` to insert the layout expression directly into the code it generates for loops over the mesh.

# %% [markdown]
# ### Exercises

# %% [markdown]
# 1. A polynomial degree 3 function space (P3) stores one value per cell, two per edge and one per vertex. Build the `AxisTree` for that function space on our two-triangle mesh example. Check its size with `AxisTree.size` and make sure it agrees with the expected total number of degrees of freedom (DoFs).
# 2. Build the `AxisTree` with sub-axes for the same P3 space as above, assuming it is now vector-valued with dimension 2.
# 3. Using the P3 tree, at which offset in the flat array is the second value of edge 3 stored? Work it out by hand, then check it with the layouts.
#    1. Create a new `AxisTree` where components are listed in the order of vertices, edges then cells. Where is the same value stored in this new layout?

# %% [markdown]
# ## Dats

# %% [markdown]
# A `Dat` is the object that stores the data behind a Firedrake object which users can access by calling `obj.dat`. The main attributes of a `Dat` are:
# - `Dat.axes` used to access the `Dat`'s `AxisTree`;
# - `Dat.buffer` used to access the buffer that wraps the underlying 1D `numpy` array and 
# - `Dat.name` used to access the name of the `Dat`.
#
# The values of a Dat are accessed as a numpy array through one of three properties. Each one declares how the values will be used, which allows `pyop3` to track changes and to know when halo data has gone stale:
# - `Dat.data_ro` (read-only): returns an array storing the `Dat`'s values which cannot be changed.
# - `Dat.data_wo` (write-only): allows to overwrite the `Dat`'s array without reading the existing values
# - `Dat.data_rw` (read-write): allows to modify the `Dat`'s array while also reading its existing values.
#
# Although the values of a `Dat` are always stored in a flat array, accessing them returns them in the shape described by the `Dat`'s `AxisTree` unless the underlying axis components have different sub-axes. In that case, the values are returned as a flat array.

# %%
my_dat.data_ro # (5, 3)

# %%
# Accessing data through `Dat.buffer` always outputs a flat array
my_dat.buffer.data_ro

# %%
# The axis of mesh_dat has components of different size
# so its values are returned as a flat array
mesh_dat = op3.Dat(
    mesh_axes_with_subaxes,
    data=np.arange(mesh_axes_with_subaxes.size, dtype=int),
    name="mesh-points-dat")

mesh_dat.data_ro # (15, )

# %%
print(mesh_dat["cells"].data_ro)
print(mesh_dat["edges"].data_ro)
print(mesh_dat["vertices"].data_ro)
print(mesh_dat["vertices"].data_ro[2, 1])

# %% [markdown]
# # Basic operations

# %% [markdown]
# ## Indexing

# %% [markdown]
# One of the most common operations done on a Dat is indexing it. If a Dat's axis has several components, indexing involves first select one component by its label as previously done with `mesh_dat["vertices"]`, then indexing that component using a slice or an integer index. If an axis has a single component, we can index it directly much like an ordinary `numpy` array.

# %%
print(my_dat[1].data_ro)  # selects the second row
print(my_dat[:, 1].data_ro)  # selects the second column
print(my_dat[1] is my_dat)  # False -> indexing produces a new Dat

# %% [markdown]
# The result of indexing a Dat is **another** Dat that points to the same data, so modifying it also modifies the original Dat.
# Modifying a Dat can be done at the level of its underlying `numpy` array returned by the `Dat.data_wo` accessor.

# %%
# Overwrite the first entry by indexing the Dat's array
my_dat.data_wo[0, 0] = 300
print(my_dat.data_ro[0, 0])

# %%
# Equivalently, the same can be achieved by
# writing into the indexed Dat directly
my_dat[0, 0].data_wo = 300
print(my_dat.data_ro[0, 0])

# %% [markdown]
# ## Assignment

# %% [markdown]
# As previously seen, the values of a Dat can be set or updated using the `data_wo` accessor. Since this modifies the underlying array, it requires the new data to be supplied as an array too. In the more general case, `Dat.assign` allows us to modify Dats using something else an array; for example: a number, another Dat or an expression involving Dats.
#
# `Dat.assign` returns a `pyop3` instruction, allowing it to be called several times as needed. Passing `eager=True` as an argument to `assign` tells `pyop3` to execute the assignment straight away.

# %%
# We can reuse the same axis tree to create a new, empty Dat
other = op3.Dat.zeros(axes, name="other")
print(other.data_ro)
other.assign(1, eager=True) # overwites all entries with 1
print(other.data_ro)
other.assign(my_dat, eager=True) # overwrites all entries with the entries of `my_dat`
print(other.data_ro)
other.assign(2*my_dat + 1, eager=True) # overwrites all entries with the entries of the expression
print(other.data_ro)

# %% [markdown]
# Since indexing a Dat returns a Dat that refers to the same data, we can use `assign` to modify only some of the values:

# %%
# Overwrite only the second row
other[1].assign(-1, eager=True)
other.data_ro

# %%
mesh_dat["vertices"].assign(0, eager=True)
mesh_dat.data_ro

# %% [markdown]
# As seen above, using `assign` overwrites all entries of the Dat every time it's called. If we want to update values, instead of overwriting them, we can use the in-place operators instead.

# %%
# Adds 1 to every value
other += 1
other.data_ro

# %% [markdown]
# ### Lazy assignment

# %% [markdown]
# As previously mentioned, `assign` is a lazy operation: it does not modify the Dat, but returns an `Assignment` object that describes the operation. The assignment is only performed when this object is called:

# %%
# Define the assignment operation
insn = other.assign(0)

# Call it now: the Dat should have all 0s now
insn()
other.data_ro

# %% [markdown]
# ## Reshaping

# %% [markdown]
# The data of a Dat is not tied to a particular layoutt given by its `AxisTree`. The same values can be addressed through a different tree. `Dat.with_axes` returns a new Dat that refers to the same flat array, but describes it with the `AxisTree` that we pass into it. This is essentially `pyop3`'s equivalent of doing a `reshape` operation on a `numpy` array.

# %%
# Create a different view of `my_dat` using a new axis tree
ij_axes = op3.AxisTree.from_iterable([op3.Axis(5, "i"), op3.Axis(3, "j")])
my_dat_ij = my_dat.with_axes(ij_axes)

print(my_dat_ij.axes)
print(my_dat_ij.data_ro)  # same values as my_dat

# %% [markdown]
# The new tree can have a different structure from the original and is only required to have the same number of entries. The values are then read in the same order as before, only grouped differently. For example, we can view our 5x3 Dat as a single axis of 15 entries, or as a 3x5 array:

# %%
flat_axes = op3.Axis(15, "flat").as_tree()
print(my_dat.with_axes(flat_axes).data_ro)  # 1D array of 15 values

axes_3x5 = op3.AxisTree.from_iterable([op3.Axis(3, "a"), op3.Axis(5, "b")])
print(my_dat.with_axes(axes_3x5).data_ro)   # shape (3, 5)

# %% [markdown]
# Note that viewing a Dat with a different axis tree does not copy its data. Hence, writing values through the new Dat modifies the original:

# %%
my_dat_ij.data_wo[0, 0] = -5
print(my_dat.data_ro[0, 0])  # -5.0

# %% [markdown]
# ### Exercises

# %% [markdown]
# 1. Create a `Dat` for the `P3` axis tree you created earlier and then set all its edge values to -1 using `assign`.
# 2. Set the values of the vertex DoFs stored at odd-valued positions to twice their position index. That is, the DoF value stored at cell $i$ should be $2i$.
# 3. View the values of the P3 `Dat` as a 4x4 array using `with_axes`. Which value is at row 1, column 0? Does any value change position in the flat array?
