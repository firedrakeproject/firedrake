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

# %% [markdown]
# # Introduction to pyop3

# %% [markdown]
# This notebook's primary focus is to give Firedrake users an accessible introduction to `pyop3`. `pyop3` is the library that Firedrake uses to store finite element data and to run computations over the mesh. The values of every `Function` live in a `pyop3` data container, and operations such as assembly and interpolation are carried out as `pyop3` loops. In essence, `pyop3` is just `numpy` but tailored to facilitate exactly this kind of infrastructure that in finite-element computations rely on. Throughout this notebook we work with `pyop3` on its own, so we start by importing it as a standalone library.

# %%
import numpy as np
import pyop3 as op3

# %% [markdown]
# ## Axis trees

# %% [markdown]
# ### A first axis tree

# %% [markdown]
# Storing data associated with unstructured meshes is challenging because it cannot be stored in a regular array such as those provided by `numpy`. Different mesh entities carry different numbers of values, and the values themselves can be nested as (by field, entity, DoF, component etc.). In parallel, this becomes even more complex as data is split between processes. `pyop3` addresses these challenges by describing data using `AxisTree`s. These essentially generalise the shape of an array to a tree, in which each branch is allowed to have its own size and own sub-structure.
#
# In the example below, we describe a 2D 5x3 array where each dimension is specified as an `Axis` object. Each `Axis` is built by specifying the number of entries in it and a label which will be used to uniquely refer to the dimension described by that axis.
#
# Once we've defined the axes of our data structure, the `AxisTree` is built by calling `from_iterable` which nests the axes one after the other. The first axis becomes the root, the second its child and so on. The order in which the axes are listed when constructing the tree therefore matters, just as it does when specifying the shape of a `numpy` array: `shape=(5,3)` isn't the same as `shape=(3,5)`.

# %%
row = op3.Axis(5, "row")
col = op3.Axis(3, "col")
axes = op3.AxisTree.from_iterable([row, col])

# %% [markdown]
# Writing `i` for the index along the `row` axis and `j` for the index along the `col` axis, storing the 15 in a flat array described by this tree would give:
#
# `[i0j0, i0j1, i0j2, i1j0, i1j1, i1j2, i2j0, i2j1, i2j2, i3j0, i3j1, i3j2, i4j0, i4j1, i4j2]`
#
# In particular, since `row` is the root, the three `col` entries of each row are stored next to each other, and entry `ij` is stored at position `3i + j`.

# %% [markdown]
# Visualising the `AxisTree` shows this nesting, with the root axis `row` at the top and `col` axis below it.

# %%
print(axes)

# %% [markdown]
# ### Axis components

# %% [markdown]
# Unlike an axis in `numpy`, which is just a homogenous range of indices, an `Axis` can be split into several components, each with a different label. This lets `pyop3` express structure in the data that shape alone cannot express. For example, the points of a 2D mesh can be grouped by topological dimension into three components: vertices, edges and cells.
#
# Each component is specified as an `AxisComponent` and the collection of these forms an `Axis`. Below, we show two equivalent ways of defining an axis over all the points of a mesh made of two triangles.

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
# Importantly, each component's label must be unique within its axis. This label is used to select the part of the `Dat` that belongs to that component (e.g., `a["cells"]`), so it has to be unambiguous.

# %%
print(mesh_points["cells"])

# %% [markdown]
# To build a `Dat`, we need to convert our axis into an `AxisTree`. Since we only have one axis here, this can be done by calling the `Axis.as_tree` method.

# %%
mesh_axes = mesh_points.as_tree()
print(mesh_axes)
print(type(mesh_points))
print(type(mesh_axes))

# %% [markdown]
# ### Sub-axes

# %% [markdown]
# Each axis component can also have its own sub-axes allowing different groups to store different amounts of data. For example, we may wish to store two values per vertex but only one per cell and per edge. Without sub-axes, each entry of a component holds a single value, so one index is enough to identify it within its component. For the example above, the mesh points axis can be seen as the flat array:
#
# `[c0, c1 | e0, e1, e2, e3, e4 | v0, v1, v2, v3]`
#
# Adding a sub-axis of size 2 to the vertex component means that each vertex now holds two values. A second index is therefore needed to distinguish its individual entries:
#
# `[c0, c1 | e0, e1, e2, e3, e4 | v00, v01, v10, v11, v20, v21, v30, v31]`
#
# For instance, `v21` is the second entry stored at vertex 2. The array of values is still flat, but it now has 2 + 5 + 4 x 2 = 15 entries instead of 11.
#

# %% [markdown]
# In code, sub-axes are just other `Axis` objects and are attached to each component of the root `Axis` as needed.

# %%
# Create a sub-axis for the vertex component
v_sub_axis = op3.Axis(2, "vertex-sub-axis")

# `from_nest` maps an axis to the list of sub-axes attached to its components.
# The list needs one entry per component, in the same order as the components of `mesh_points`.
# Components without a sub-axis get `None`.
mesh_axes_with_subaxes = op3.AxisTree.from_nest({mesh_points: [None, None, v_sub_axis]})
print(mesh_axes_with_subaxes)

# %% [markdown]
# ### Tree paths

# %% [markdown]
# We have defined trees to be a collection of axes, which are themselves a collection of components. In the previous section, we have seen that components can also have axes of their own (sub-axes). The `AxisTree` conveniently summarises the hierarchy of axes in a `node_map`: a mapping from path to `Axis`. A path says how to reach a point in the tree by listing which component was chosen on each axis along the way starting from the tree's root.
#
# Let us look at the `node_map` of the tree without sub-axes.

# %%
for path, axis in mesh_axes.node_map.items():
    print(dict(path), "->", axis)

# %% [markdown]
# The empty path `{}` refers to the root of the tree where the "points" axis is defined. Each of the other paths selects one of its components. They map to `None` because these components have no sub-axes: they are the leaves of the tree.
#
# New axes can be attached to the leaves of a tree. This can be done using the `AxisTree.add_axis` method. It takes the path of a leaf, written in the same form as the keys of `node_map`, together with the axis to attach at that leaf. The result is a new tree with the axis attached at the given path.

# %%
# Create a sub-axis for the cell component
c_sub_axis = op3.Axis(3, "cell-sub-axis")

# Reuse the previous tree to which we have already attached
# a sub-axis to the vertices
mesh_axes_with_subaxes_new = mesh_axes_with_subaxes.add_axis({"points": "cells"}, c_sub_axis)

# %%
# We can now see the two sub-axes in the node_map
for path, axis in mesh_axes_with_subaxes_new.node_map.items():
    print(dict(path), "->", axis)

# %% [markdown]
# ### Layouts

# %% [markdown]
# While `node_map` tells us which axis sits at each path of the tree, the `layouts` property tells us where the corresponding values live in the flat array associated with the tree. It has the same structure as `node_map`, but maps each path to a symbolic expression for the offset.

# %%
for path, layout in mesh_axes_with_subaxes.layouts.items():
    print(dict(path), "->", layout)

# %% [markdown]
# The layout concretises the way data is accessed using the hierarchical data description encoded in the axis tree. For example, accessing the second value stored at vertex 2, `v21`, is done by first skipping the two cells and the five edges that are listed before it (having 1 entry each) then skipping the two vertices 0 and 1 listed before it in the same component (having 2 values each) and finally skipping the first value at that vertex. This gives an offset of `((2 * 2) + 7) + 1 = 12`, which is what the layout expression evaluates to for `i_{points} = 2` and `i_{vertex-sub-axis}` = 1 where `i_{points}` is an index of the selected component.
#
# ```
# offset
#   0    1    2    3    4    5    6    7    8    9    10   11   12   13   14
# +----+----+----+----+----+----+----+----+----+----+----+----+----+----+----+
# | c0 | c1 | e0 | e1 | e2 | e3 | e4 |v00 |v01 |v10 |v11 |v20 |v21 |v30 |v31 |
# +----+----+----+----+----+----+----+----+----+----+----+----+----+----+----+
# \__________________________________/\__________________/\__/  ^
#     2 cells + 5 edges                 vertices 0,1      vertex 2
#     1 value each                      2 values each     1st value
#     -> + 7                            -> 2 * 2          -> + 1
# ```
#
# Note that this is fundamentally the same thing that `numpy` does for N-dimensional arrays. If you have a `numpy` array with shape `(4, 2)` and address it with indices `2` and `1` (i.e. `array[2, 1]`) then `numpy` will compute the offset as `2 * i + j`, giving an offset of 5. The only real difference with `pyop3` is that a much greater range of offset expressions is supported. In the example above, the offset first skips the components listed before the selected one, and the stride then depends on the component we are in (2 for vertices and 1 for cell and edges). A single `numpy` array cannot have rows of different lengths and so it cannot describe this irregular structure in the mesh data.
#
# It is worth pointing out the advantage of representing a layout as a symbolic expression. A single expression describes every entry on a given path, with the indices left as symbols whose values are to be supplied at run time. This allows `pyop3` to insert the layout expression directly into the code it generates for loops over the mesh.

# %% [markdown]
# ### Exercises

# %% [markdown]
# 1. A 2D polynomial degree 3 function space (P3) stores one value per cell, two per edge and one per vertex. Build the `AxisTree` for that function space on our two-triangle mesh example. Check its size with `AxisTree.size` and make sure it agrees with the expected total number of degrees of freedom (DoFs).
# 2. Build the `AxisTree` with sub-axes for the same P3 space as above, assuming it is now vector-valued with dimension 2.
# 3. Using the P3 tree, at which offset in the flat array is the second value of edge 3 stored (i.e. `e31`)? Work it out by hand, then check it with the layouts.
# 4. Create a new `AxisTree` where components are listed in the order of vertices, edges then cells. Where is the same value stored in this new layout?

# %%

# %% [markdown]
# ## Dats

# %% [markdown]
# A `Dat` is the structure that stores the data carried by a Firedrake object such as a `Function`, a `Cofunction` or a `Constant` (which you can access by calling `object.dat`).

# %% [markdown]
# ### Creating a simple Dat

# %% [markdown]
# In the previous section, we saw how to describe the structure of our data with an `AxisTree`. To store actual values, we combine it with a flat 1D `numpy` array in a `Dat`. The array needs to have one value per entry in the tree.

# %%
# Let us recreate the `axes` tree which we created at the start of the notebook
# to define a Dat storing the equivalent of 5x3 matrix.
row = op3.Axis(5, "row")
col = op3.Axis(3, "col")
axes = op3.AxisTree.from_iterable([row, col])

vals = np.arange(15, dtype=float)
my_dat = op3.Dat(axes, data=vals, name="my-dat")

# %% [markdown]
# It is possible to create an empty `Dat` without needing to pre-prepare an array. This is useful in situations where the `Dat` is going to be populated at a later point in a program, such as in a loop. The API for doing so closely resembles for how we would instantiate an array in `numpy`. As in `numpy`, `zeros` initialises a `Dat`'s array with zeros, while `empty` only allocates memory for this array and leaves its values uninitialised.

# %%
# Below are two equivalent ways of creating an empty dat
zero_dat = op3.Dat.zeros(axes)
empty_dat = op3.Dat.empty(axes)

# %% [markdown]
# ### Exercises
#
# Build a `Dat` with three nested axes of sizes 4, 2 and 3, labelled "x", "y" and "z". How many values does it contain?

# %%

# %% [markdown]
# ### Attributes and data accessors

# %% [markdown]
# Internally, a `Dat` keeps the description of its data separate from the data itself. Its axis tree says what each value means based on its position in the layout, while its buffer holds the actual values in memory. Several `Dat`s can therefore share the same buffer while describing it with different axis trees, which, as we will see later, is exactly what happens when a `Dat` is indexed or reshaped. 
#
# Moreover, in parallel, each process also stores copies of values owned by its neighbours (the halo), and these copies must be kept up to date. For this reason, values are not read from the buffer directly but through accessors, each of which declares how the values are about to be used: read, written, or both.

# %% [markdown]
# The main attributes of a `Dat` are:
# - `Dat.axes` which refers to the `Dat`'s `AxisTree`
# - `Dat.buffer` which refers to the `Dat`s buffer that wraps the underlying 1D `numpy` array
#
# The values stored in a `Dat` are accessed as a `numpy` array through one of three properties:
# - `Dat.data_ro` (read-only): returns the values as an array that cannot be modified. Any out-of-date halo values are updated first.
# - `Dat.data_wo` (write-only): returns an array whose values are to be overwritten. Since the existing values will not be read, no halo update is needed.
# - `Dat.data_rw` (read-write): returns an array that can be both read and modified. Halo values are updated first, then marked as out of date, allowing for subsequent changes to take place.
#
# Although the values of a `Dat` are always stored in a flat array, accessing them returns them in the shape described by the `Dat`'s `AxisTree` unless the axis components have different sub-axes. In that case, the values are returned as a flat array.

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

# %% [markdown]
# ## Basic operations on Dats

# %% [markdown]
# ### Indexing

# %% [markdown]
# Indexing is one of the most common operations done on a `Dat`. When a `Dat`'s axis has a single component, the `Dat` can be indexed much like a `numpy` array, using integers or slices. When an axis has several components, we first select one by its label before indexing.

# %%
# Below are examples of indexing our simple 5x3 Dat
print(my_dat[1].data_ro)  # selects the second row
print(my_dat[:, 1].data_ro)  # selects the second column
print(my_dat[1] is my_dat)  # False as indexing produces a new Dat

# %%
# Below are examples of indexing our Dat built on mesh points
print(mesh_dat["cells"].data_ro)
print(mesh_dat["edges"].data_ro)
print(mesh_dat["vertices"].data_ro)
print(mesh_dat["vertices"][1:3].data_ro)

# %% [markdown]
# The result of indexing a `Dat` is **another** `Dat` that points to the same data, so modifying its data also modifies the data of the original `Dat`.
#
# Modifying a `Dat` can be done at the level of its underlying `numpy` array returned by the `Dat.data_wo` or `Dat.data_rw` accessors.

# %%
# Overwrite the first entry by indexing the Dat's array
my_dat.data_wo[0, 0] = 300
print(my_dat.data_ro)

# %%
# Equivalently, the same can be achieved by
# writing into the indexed Dat directly
my_dat[0, 0].data_wo = 400
print(my_dat.data_ro)

# %% [markdown]
# ### Assignment

# %% [markdown]
# As previously seen, the values of a `Dat` can be set or updated using the `data_wo` accessor. However, since that only modifies objects as `numpy` arrays, we are limited to only being able to apply operations that are valid in `numpy`. For more general modifications, `Dat.assign` can be used instead.
#
# Note that we pass `eager=True` to `Dat.assign` to make the assignment execute straight away. We will demonstrate what happens if you do not pass this option in a later section.

# %%
# We can reuse the same axis tree to create a new, empty Dat
other = op3.Dat.zeros(axes, name="other")
print(other.data_ro)

# overwites all entries with 1
other.assign(1, eager=True)
print(other.data_ro)

# overwrites all entries with the entries of `my_dat`
other.assign(my_dat, eager=True)
print(other.data_ro)

# overwrites all entries with the entries of the expression
other.assign(2*my_dat + 1, eager=True)
print(other.data_ro)

# %% [markdown]
# Since indexing a `Dat` returns a `Dat` that refers to the same data, we can use `assign` to modify only some of the values:

# %%
# Overwrite only the second row
other[1].assign(-1, eager=True)
other.data_ro

# %%
# Zero out the second entry of each vertex
mesh_dat["vertices", 1].assign(0, eager=True)
mesh_dat.data_ro

# %%
# Assign to both entries of vertex 0 only
mesh_dat["vertices"][0:1].assign(80, eager=True)
mesh_dat.data_ro

# %% [markdown]
# As seen above, using `assign` overwrites all entries of the `Dat` every time it's called. If we want to update values, instead of overwriting them, we can use the in-place operators instead.

# %%
# Adds 1 to every value
other += 1
other.data_ro

# %% [markdown]
# ##### Lazy assignment

# %% [markdown]
# As previously mentioned, `assign` is a lazy operation by default: it does not modify the `Dat` straight away, but returns an `Assignment` object that describes the underlying operation. The actual assignment is performed when only when this object is called.

# %%
# Define the assignment operation
insn = other.assign(0)

# But the data has not yet been modified
print(other.data_ro)

# Call it now: the Dat should have all 0s now
insn()
other.data_ro

# %% [markdown]
# The first time an `Assignment` object is called, `pyop3` generates and compiles code for it. This code is cached, so later calls to the same object are much cheaper. This becomes especially noticeable in the context of operations that repeatedly modify a `Dat`, such as when updating a solution at every step of a time-stepping loop. For one-off updates, on the other hand, passing `eager=True` is simpler and avoids the cost of generating code.

# %%
a = op3.Dat.zeros(axes, name="a")
b = op3.Dat.zeros(axes, name="b")
insn = a.assign(2*b + 1)  # nothing is computed yet

for step in range(3):
    b.assign(step, eager=True)
    insn()  # compiled on the first call, then reused
    print(a.data_ro[0, 0])  # 1.0, 3.0, 5.0

# %% [markdown]
# ### Reshaping

# %% [markdown]
# The data of a `Dat` is not tied to a particular layout given by its `AxisTree`. The same values can be addressed through a different tree. `Dat.with_axes` returns a new `Dat` that refers to the same flat array, but describes it with the `AxisTree` that we pass into it. This is essentially `pyop3`'s equivalent of doing a `reshape` operation on a `numpy` array.

# %%
# Create a different view of `my_dat` using a new axis tree (the axis sizes 
# are the same but the labels have changed)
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
# Note that viewing a `Dat` with a different axis tree does not copy its data. Hence, writing values through the indexed `Dat` modifies the values of the original (unindexed) `Dat`:

# %%
my_dat_ij.data_wo[0, 0] = -5
print(my_dat.data_ro[0, 0])  # -5.0

# %% [markdown]
# ### Exercises

# %% [markdown]
# 1. Create a `Dat` using the `P3` axis tree you created earlier and then set all its edge values to -1 using `assign`.
# 2. Use in-place multiplication to double the values stored at the vertices.
# 3. View the values of this `Dat` as a 4x4 array using `with_axes`. Which value is at row 1, column 0? Does any value change position in the flat array?

# %%
