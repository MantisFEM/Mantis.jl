############################################################################################
#                                           Data                                           #
############################################################################################
include("Patches/LineData.jl")
include("Patches/QuadData.jl")
include("Patches/HexData.jl")

############################################################################################
#                                        Structures                                        #
############################################################################################
struct Line <: AbstractTensorProductPatch{1, 2} end
"""
    LINE = Line(), Line <: AbstractTensorProductPatch{1, 2}

Topological Line patch. Can be used to indicate the patch type in a given
[`MeshTopology`](@ref).

# Orientation and local numbering

Vertices:
```
1 --------- 2 --- ξ
```
Edge 1 is the element itself, oriented 1 → 2.
"""
const LINE = Line()

struct Quad <: AbstractTensorProductPatch{2, 4} end
# nitpick: the signature line of this docstring (and of the `HEX` one) has a 5-space indent.
"""
     QUAD = Quad(), Quad <: AbstractTensorProductPatch{2, 4}

Topological square (quadrilateral) patch. Can be used to indicate the patch type in a given
[`MeshTopology`](@ref).

# Orientation and local numbering

Vertices:
```
  η
  |
  |
  4 ---------- 3
  |            |
  |            |
  |            |
  1 ---------- 2 --- ξ
```
Edges (arrows indicate orientation):
```
  η
  |
  |
  * ----e4----> *
  ^             ^
  |             |
  e1            e2
  |             |
  * ----e3----> * --- ξ
```
- Edge 1: 1 → 4 (left, bottom to top)
- Edge 2: 2 → 3 (right, bottom to top)
- Edge 3: 1 → 2 (bottom, left to right)
- Edge 4: 4 → 3 (top, left to right)

Face 1 is the element itself, with cyclic vertex order 1 → 2 → 3 → 4.
"""
const QUAD = Quad()

struct Hex <: AbstractTensorProductPatch{3, 8} end
"""
     HEX = Hex(), Hex <: AbstractTensorProductPatch{3, 8}

(typo: hexagonal -> hexahedral)
Topological cube (hexagonal) patch. Can be used to indicate the patch type in a given
[`MeshTopology`](@ref).

# Orientation and local numbering
(praise: The diagrams look super cool :) )

Vertices:

```
         ζ
         |
         |
         5 --------- 8
       / .         / |
     /   .       /   |
   6 --------- 7     |
   |     1 . . | . . 4 --- η
   |   .       |   /
   | .         | /
   2 --------- 3
  /
ξ
```

Edges (arrows indicate orientation):

```
         ζ
         |
         |
         * ---e6----> *
       / ↑          ↙ ↑
     e2  e11      e1  |
    ↙    .       /    e10
   * ---e5----> *     |
   ↑     *. e7 .↑. . →* --- η
   e12  .       |    /
   |  e3       e9  e4
   | ↙          | ↙
   * ----e8---> *
  /
ξ
```

- Edge 1: 8 → 7
- Edge 2: 5 → 6
- Edge 3: 1 → 2
- Edge 4: 4 → 3
- Edge 5: 6 → 7
- Edge 6: 5 → 8
- Edge 7: 1 → 4
- Edge 8: 2 → 3
- Edge 9: 3 → 7
- Edge 10: 4 → 8
- Edge 11: 1 → 5
- Edge 12: 2 → 6

Faces (cyclic vertex order indicates orientation, normal using right hand rule):

- Face 1 (f1, back face, ξ = min): 1 → 5 → 8 → 4
- Face 2 (f2, front face, ξ = max): 2 → 3 → 7 → 6
- Face 3 (f3, left face, η = min): 1 → 2 → 6 → 5
- Face 4 (f4, right face, η = max): 4 → 8 → 7 → 3
- Face 5 (f5, bottom face, ζ = min): 1 → 4 → 3 → 2
- Face 6 (f6, top face, ζ = max): 5 → 6 → 7 → 8
"""
const HEX = Hex()

############################################################################################
#                                         Getters                                          #
############################################################################################
"""
    get_meshcore_patch(patch::AbstractTensorProductPatch)

(typo: is build -> is built)
Return the underlying MeshCore patch/element type on which `patch` is build.
"""
get_meshcore_patch(patch::AbstractTensorProductPatch) =
    throw(MethodError(get_meshcore_patch, (patch,)))
get_meshcore_patch(::Line) = MeshCore.L2
get_meshcore_patch(::Quad) = MeshCore.Q4
get_meshcore_patch(::Hex) = MeshCore.H8

"""
    get_incidence_relations(patch::AbstractTensorProductPatch)

Return the incidence relations (which geometric object is part of which other, e.g. which
vertices are part of which edge and vice versa) specific to this patch.
"""
get_incidence_relations(patch::AbstractTensorProductPatch) =
    throw(MethodError(get_incidence_relations, (patch,)))
get_incidence_relations(::Line) = LINE_incidence_relations
get_incidence_relations(::Quad) = QUAD_incidence_relations
get_incidence_relations(::Hex) = HEX_incidence_relations

"""
    get_dof_placement(patch::AbstractTensorProductPatch)

Return the mapping between the topological object and the dof divisions for this patch. Note
that this is the full map. To convert a geometric id to the related dof division, see
[`id_to_dof_division`](@ref).
"""
get_dof_placement(patch::AbstractTensorProductPatch) =
    throw(MethodError(get_dof_placement, (patch,)))
get_dof_placement(::Line) = LINE_dof_placement
get_dof_placement(::Quad) = QUAD_dof_placement
get_dof_placement(::Hex) = HEX_dof_placement

############################################################################################
#                                         Indexing                                         #
############################################################################################
Base.getindex(patch::AbstractTensorProductPatch, i::Int, k::Int) =
    get_incidence_relations(patch)[i][k]

############################################################################################
#                                          Sizes                                           #
############################################################################################
"""
    size(patch::AbstractTensorProductPatch)
    size(patch::AbstractTensorProductPatch, geometric_dim_id::Int)

Provide the number of local geometric objects in each dimension:
- (vertices, edges) in 1D,
- (vertices, edges, surfaces) in 2D,
- (vertices, edges, surfaces, volumes) in 3D.

(typo: "with at that index" -> "at that index")
If `geometric_dim_id` is specified, return only the number of objects with at that index.
Note that `geometric_dim_id` is the index associated to the geometric dimension, so
geometric dimension `n` has index (`n` + 1).
"""
Base.size(patch::AbstractTensorProductPatch) = throw(MethodError(Base.size, (patch,)))
Base.size(::Line) = LINE_n_geometric_objects
Base.size(::Quad) = QUAD_n_geometric_objects
Base.size(::Hex) = HEX_n_geometric_objects
Base.size(patch::AbstractTensorProductPatch, geometric_dim_id::Int) =
    size(patch)[geometric_dim_id]

############################################################################################
#                                   ID <-> position/dofs                                   #
############################################################################################
"""
    id_to_position(
        patch::AbstractTensorProductPatch, object_dim::Int, object_local_id::Int
    )

Return the reference-element position tuple (of length `manifold_dim`) of a geometric
object of dimension `object_dim` (0 = vertex, 1 = edge, 2 = face, 3 = volume) identified by
its local id.

# Examples
In 1D:
```jldoctest
julia> using Mantis

julia> Topology.id_to_position(Topology.LINE, 0, 1) # Vertex at ξ = -1.
(-1,)

julia> Topology.id_to_position(Topology.LINE, 0, 2) # Vertex at ξ = 1.
(1,)

julia> Topology.id_to_position(Topology.LINE, 1, 1) # Edge extending along ξ.
(0,)
```

In 2D:
```jldoctest
julia> using Mantis

julia> Topology.id_to_position(Topology.QUAD, 0, 1) # Vertex at ξ = -1, η = -1.
(-1, -1)

julia> Topology.id_to_position(Topology.QUAD, 1, 1) # Edge at ξ = -1, extending along η.
(-1, 0)

julia> Topology.id_to_position(Topology.QUAD, 1, 3) # Edge extending along ξ, at η = -1.
(0, -1)

julia> Topology.id_to_position(Topology.QUAD, 2, 1) # Face, i.e. the element itself.
(0, 0)
```

In 3D:
```jldoctest
julia> using Mantis

julia> Topology.id_to_position(Topology.HEX, 0, 1) # Vertex at ξ = -1, η = -1, ζ = -1.
(-1, -1, -1)

julia> Topology.id_to_position(Topology.HEX, 1, 4) # Edge extending along ξ, at η = +1, ζ = -1.
(0, 1, -1)

julia> Topology.id_to_position(Topology.HEX, 2, 1) # Face at ξ = -1, extending along η and ζ.
(-1, 0, 0)

julia> Topology.id_to_position(Topology.HEX, 3, 1) # Volume, i.e. the element itself.
(0, 0, 0)
```
"""
function id_to_position(
    patch::AbstractTensorProductPatch, object_dim::Int, object_local_id::Int
)
    # nitpick: negative ids are rejected here, but accepted (via `abs`) in
    # `id_to_dof_division`.
    if object_local_id <= 0
        return throw(
            ArgumentError(
                LazyString(
                    "Local object ids must be at least 1. Got ", object_local_id, "."
                ),
            ),
        )
    end

    # suggestion: these lookups (also `position_to_id` and `id_to_dof_division`) hash into a
    # `Dict` on every call, and `id_to_dof_division` is called in `get_dofs`. Constant tuple
    # tables indexed by `[object_dim + 1][id]` would avoid that.
    return _get_id_to_position_map(patch)[(object_dim, object_local_id)]
end

_get_id_to_position_map(patch::AbstractTensorProductPatch) =
    throw(MethodError(_get_id_to_position_map, (patch,)))
_get_id_to_position_map(::Line) = LINE_map_id_to_position
_get_id_to_position_map(::Quad) = QUAD_map_id_to_position
_get_id_to_position_map(::Hex) = HEX_map_id_to_position

"""
    position_to_id(
        patch::AbstractTensorProductPatch{manifold_dim}, position::NTuple{manifold_dim, Int}
    ) where {manifold_dim}

(typo: double space below)
Return the local id  of a geometric object identified by its reference-element `position`.

# Examples
In 1D:
```jldoctest
julia> using Mantis

julia> Topology.position_to_id(Topology.LINE, (-1,)) # Vertex 1.
1

julia> Topology.position_to_id(Topology.LINE, (1,)) # Vertex 2.
2

julia> Topology.position_to_id(Topology.LINE, (0,)) # Edge 1.
1
```

In 2D:
```jldoctest
julia> using Mantis

julia> Topology.position_to_id(Topology.QUAD, (-1, -1)) # Vertex 1.
1

julia> Topology.position_to_id(Topology.QUAD, (-1, 0)) # Edge 1.
1

julia> Topology.position_to_id(Topology.QUAD, (0, -1)) # Edge 3.
3

julia> Topology.position_to_id(Topology.QUAD, (0, 0)) # Face, i.e. the element itself.
1
```

In 3D:
```jldoctest
julia> using Mantis

julia> Topology.position_to_id(Topology.HEX, (-1, -1, -1)) # Vertex 1.
1

julia> Topology.position_to_id(Topology.HEX, (0, 1, -1)) # Edge 4.
4

julia> Topology.position_to_id(Topology.HEX, (-1, 0, 0)) # Face 1.
1

julia> Topology.position_to_id(Topology.HEX, (0, 0, 0)) # Volume, i.e. the element itself.
1
```
"""
function position_to_id(
    patch::AbstractTensorProductPatch{manifold_dim}, position::NTuple{manifold_dim, Int}
) where {manifold_dim}
    return _get_position_to_id_map(patch)[position]
end

_get_position_to_id_map(patch::AbstractTensorProductPatch) =
    throw(MethodError(_get_position_to_id_map, (patch,)))
_get_position_to_id_map(::Line) = LINE_map_position_to_id
_get_position_to_id_map(::Quad) = QUAD_map_position_to_id
_get_position_to_id_map(::Hex) = HEX_map_position_to_id

"""
    id_to_dof_division(
        patch::AbstractTensorProductPatch, object_dim::Int, object_local_id::Int
    )

Return the dof division which lies on the topological object of dimension `object_dim` and
(typo: `object_local_dim` -> `object_local_id`)
has local id `object_local_dim`.
"""
function id_to_dof_division(
    patch::AbstractTensorProductPatch, object_dim::Int, object_local_id::Int
)
    dof_placement = get_dof_placement(patch)

    return dof_placement[(object_dim, abs(object_local_id))]
end

############################################################################################
#                                     Skeleton Patches                                     #
############################################################################################
"""
    get_skeleton_patch(patch::AbstractPatch)

Return the [`AbstractPatch`](@ref) that makes up the patches of the skeleton of the `patch`.
Return `nothing` if there is no skeleton patch.
"""
get_skeleton_patch(patch::AbstractPatch) = throw(MethodError(get_skeleton_patch, (patch,)))
get_skeleton_patch(::Line) = nothing
get_skeleton_patch(::Quad) = LINE
get_skeleton_patch(::Hex) = QUAD

############################################################################################
#                                  Tensor-Product Patches                                  #
############################################################################################
"""
    tensor_product_patch(::Val{manifold_dim})

Return the [`AbstractTensorProductPatch`](@ref) of dimension `manifold_dim`, i.e.
[`LINE`](@ref), [`QUAD`](@ref) or [`HEX`](@ref).

Each geometric object of dimension `manifold_dim` of a topology made of tensor-product
patches is itself shaped like this patch, which fixes the local numbering of the objects it
contains.
"""
tensor_product_patch(::Val{1}) = LINE
tensor_product_patch(::Val{2}) = QUAD
tensor_product_patch(::Val{3}) = HEX
function tensor_product_patch(::Val{manifold_dim}) where {manifold_dim}
    return throw(
        ArgumentError(
            LazyString(
                "There is no tensor-product patch of dimension ",
                manifold_dim,
                "; supported dimensions are 1, 2 and 3.",
            ),
        ),
    )
end
