```@meta
CurrentModule = Mantis.Topology
```

# Topology

```@docs
Topology
```

## [Defining a topology for your mesh](@id TopologyMesh)
Since the main goal of the `Topology`-module (nitpick: hyphen is not needed here) is to
represent the topology of an unstructured mesh, we start by looking at the main topology
struct:
```@docs
MeshTopology
```

::: details Internals: `MeshTopology` construction
issue(blocking): this block is broken in the docs, and capturing a few of the paragraphs
below. Maybe using `::::` with 4 `:` helps?
When constructing a [`MeshTopology`](@ref), the constructors call the following functions (where appropriate).
```@docs
_process_vertices
_process_facets
_process_ridges
```
These functions, in turn, call `MeshCore` to create the required incidence relations in sequence. 
See also [Krysl2021](@cite).
:::

## [Obtaining the skeleton topology](@id TopologySkeleton)
Once the topology of your mesh is characterised by a [`MeshTopology`](@ref), it is possible to obtain the topology of the skeleton of your mesh. This is handled by `SkeletonTopology`:
```@docs
SkeletonTopology
```

Since a [`SkeletonTopology`](@ref) is always connected to a parent, it is possible to obtain the parent patches connected to a skeleton patch.
```@docs
get_patch_parents
```

## [Common functionality for topologies](@id TopologyCommonFunctions)
The above [`MeshTopology`](@ref) and [`SkeletonTopology`](@ref) are both concrete subtypes of [`AbstractTopology`](@ref).
(typo: works)
Much of the functionality of the topology module work for both topologies.
(suggestion: this sentence needs restructuring)
An important part of the topology feature are obtained neighbour information using the following function.
```@docs
compute_neighbours
```
(issue: the title of this block is also broken)
::: details Internals: neighbour computations
The neighbour computations are handled with the following functions.
```@docs
_check_object_dim
_object_vertices_in_patch
_reference_vertices
_cyclic_position
_rotation_and_orientation
```
:::

Similarly, it is possible to obtain the topological objects that define the interfaces and boundary of your topology.
```@docs
get_boundaries_and_interfaces
get_interfaces_on_boundary
```

Topology distinguishes a global and local id. The global ids refer to the ids of the mesh, while the local ids refer to the patch-local ids. 
Switching between these two can be done using the following functions.
```@docs
get_local_id
get_global_id
```

More basic information can also be obtained as follows. 
(nitpick: the hyphen is not needed)
Note that you can also use Julia's `size`-function to obtain the number of geometric objects per dimension.
```@docs
get_local_size
get_topological_patch
```

Once the topology is connected to a geometry, it is also possible to plot the geometry and topology for visual inspection.
Note that this also requires using (GL)Makie, so that the plotting extension (see [Plot](@ref)) is activated.
(suggestion: the plot looks nice, but the labels on the top are cut-off)
```@example
using Mantis
using GLMakie
using DisplayAs #hide
topology = Topology.MeshTopology([(1, 2, 3, 4), (2, 5, 6, 3)], Topology.QUAD, Val(2));
geo = Mantis.Geometry.CartesianGeometry(
    (
        (LinRange(0.0, 1.0, 4), LinRange(1.0, 3.0, 6)),
        (LinRange(1.0, 3.0, 3), LinRange(1.0, 3.0, 4)),
    ),
    topology,
);
fig = Mantis.Plot.plot_topology(geo; draw_elements=true);
fig = DisplayAs.Text(DisplayAs.PNG(fig)) #hide
```

## [Topology Building Blocks](@id TopologyBuildingBlocks)
Every topology consists of a few common building blocks, which are detailed in this section.

### [Abstract Types](@id TopologyAbstractTypes)
The `Topology`-module defines the following abstract types.
```@docs
AbstractTopology
AbstractPatch
AbstractTensorProductPatch
```

### [Available Patch Types](@id TopologyPatchTypes)
(typo: is build)
Every [`AbstractTopology`](@ref) is build using patches of a given type. 
These are all subtypes of [`AbstractPatch`](@ref).
Currently, the following patch types are available:

```@docs
LINE
QUAD
HEX
```

The constants (in full caps) are the objects that you should use when creating a new mesh.

You can always choose yourself which patch type you would like to use. 
However, if you want to use a tensor product patch of a given manifold dimension, the following function will make this easier.

```@docs
tensor_product_patch
```

It is also possible to obtain the skeleton patch for a given patch type. 
That is, obtaining the patch type of which the boundaries of the given patch type are made. 
This can be done using the following function:

```@docs
get_skeleton_patch
```

Obtaining information from a patch can only be done through getters, since the patches don't store the data inside the struct.
The following getters are defined for the patches.
```@docs
get_meshcore_patch
get_incidence_relations
get_dof_placement
Base.size(::AbstractTensorProductPatch)
```

### [Numbering and Positions](@id TopologyNumberingPosition)

#### [Mesh numbering](@id TopologyMeshNumbering)
When creating a [`MeshTopology`](@ref) you determine the vertex and patch numbering.
The patch number follows from the order in which you provide them, the vertex numbers are the numbers explicitly given by you.
The numbering of all other topological objects is handled by `MeshCore`.
You can always inspect the numbering by plotting as shown above.

#### [Patch numbering](@id TopologyPatchNumbering)
The patch numbering for each patch type is shown in their respective docs. 
See [the section on the available patch types](@ref TopologyPatchTypes) for the specifics.

Every patch that is a subtype of [`AbstractTensorProductPatch`](@ref) also supports a position based id next to the generic integer ids.
The position id is expressed as an `NTuple{manifold_dim, Int}`, with each entry being `-1`, `0`, or `+1`.
Each entry encodes the position of the geometric object along each reference axis:
- `-1`: object is located at the minimum of that axis.
- `+1`: object is located at the maximum of that axis.
typo: double space
- `0`: object  extends along that axis (e.g. an edge aligned with it).

For example:

1D elements:
- Vertex 1: position `(-1,)` (at ξ = -1)
- Vertex 2: position `(1,)` (at ξ = +1)
- Edge 1: position `(0,)` (extends along ξ)

2D elements:
- Vertex 1: position `(-1, -1)` (at ξ = -1, η = -1)
- Edge 1: position `(-1, 0)` (at ξ = -1, extends along η)
- Edge 3: position `(0, -1)` (extends along ξ, at η = -1)
(typo: axis -> axes)
- Face 1: position `(0, 0)` (extends along the two axis ξ and η)

3D elements:
- Vertex 1: position `(-1, -1, -1)` (at ξ = -1, η = -1, ζ = -1)
- Edge 4: position `(0, 1, -1)` (extends along ξ, at η = +1, ζ = -1)
- Face 1: position `(-1, 0, 0)` (at ξ = -1, extends along η and ζ)
(typo: axis -> axes)
- Volume 1: position `(0, 0, 0)` (extends along the three axis, ξ, η, and ζ)

You can always convert between these two ids using the following functions.

```@docs
id_to_position
position_to_id
```

### [Dof placement](@id TopologyDOFPlacement)

typo: to known -> to know
Every function space in `Mantis` (see [`FunctionSpaces`](@ref)) stores a dof partition to known which functions are active on which part of the patch. 
This dof partition is split into different divisions, one per topological object of a patch.
To obtain the division located on a given topological object, the following function can be used.
```@docs
id_to_dof_division
```
