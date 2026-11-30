############################################################################################
#                                        Structure                                         #
############################################################################################
"""
    PatchTopology{manifold_dim}

Topology of the elements of a single patch, which form a tensor-product grid. All relations
are computed from the number of elements per direction, so no connectivity is stored.

# Numbering
- Elements are numbered as `CartesianIndices(factor_num_elements)`, i.e. with the first
  direction varying fastest.
- Facets are grouped by their normal direction `k`, first all facets normal to direction 1,
  then all normal to direction 2, and so on. The facets normal to `k` form a grid of size
  `factor_num_elements`, with entry `k` increased by one, and are numbered as the
  `CartesianIndices` of that grid.
- The local facets of an element are numbered `2k - 1` (at xₖ = -1) and `2k`
  (at xₖ = 1) for each direction `k`. For example, in 2D the four local facets are
  at x₁ = -1 (1), x₁ = 1 (2), x₂ = -1 (3) and x₂ = 1 (4).

# Fields
- `factor_num_elements::NTuple{manifold_dim, Int}`: Number of elements per direction.
- `num_elements::Int`: Total number of elements.
- `facet_offsets::NTuple{manifold_dim, Int}`: Number of facets before the first facet
  normal to each direction.
- `num_facets::Int`: Total number of facets.

# Examples
A patch with 2 × 3 elements:
```jldoctest
julia> using Mantis

julia> topology = Geometry.PatchTopology((2, 3));

julia> Geometry.get_num_elements(topology)
6

julia> Geometry.get_num_facets(topology)
17
```
"""
struct PatchTopology{manifold_dim}
    factor_num_elements::NTuple{manifold_dim, Int}
    num_elements::Int
    facet_offsets::NTuple{manifold_dim, Int}
    num_facets::Int

    function PatchTopology(
        factor_num_elements::NTuple{manifold_dim, Int}
    ) where {manifold_dim}
        if any(<(1), factor_num_elements)
            throw(
                ArgumentError(
                    LazyString(
                        "Number of elements must be strictly positive. Got ",
                        factor_num_elements,
                        ".",
                    ),
                ),
            )
        end

        num_elements = prod(factor_num_elements)
        num_facets_per_direction = ntuple(
            k -> prod(_facet_grid_size(factor_num_elements, k)), Val(manifold_dim)
        )
        facet_offsets = (0, Base.front(cumsum(num_facets_per_direction))...)
        num_facets = sum(num_facets_per_direction)

        return new{manifold_dim}(
            factor_num_elements, num_elements, facet_offsets, num_facets
        )
    end
end

get_factor_num_elements(topology::PatchTopology) = topology.factor_num_elements
get_num_elements(topology::PatchTopology) = topology.num_elements

"""
    get_num_facets(topology::PatchTopology)

Return the total number of facets of `topology`, including those on the boundary.
"""
get_num_facets(topology::PatchTopology) = topology.num_facets

############################################################################################
#                                     Facet relations                                      #
############################################################################################
"""
    element_to_facets(topology::PatchTopology{manifold_dim}, element_id::Int)

Return the global ids of the `2 * manifold_dim` facets of element `element_id`, ordered by
their local id (see [`PatchTopology`](@ref)).

# Examples
```jldoctest
julia> using Mantis

julia> topology = Geometry.PatchTopology((2, 3));

julia> Geometry.element_to_facets(topology, 1)
(1, 2, 10, 12)
```
"""
function element_to_facets(
    topology::PatchTopology{manifold_dim}, element_id::Int
) where {manifold_dim}
    position = _element_position(topology, element_id)

    return ntuple(Val(2 * manifold_dim)) do local_facet_id
        # there are two facets per dimension `k`
        k = div((local_facet_id + 1), 2)
        # `0` for the facet at xₖ = -1, `1` for the one at xₖ = 1.
        shift = local_facet_id - 2 * k + 1
        return _facet_id(topology, k, Base.setindex(position, position[k] + shift, k))
    end
end

"""
    facet_to_elements(topology::PatchTopology, facet_id::Int)

Return the ids `(minus_element, plus_element)` of the elements on either side of facet
`facet_id`. For a facet normal to direction `k`, `minus_element` is the element for which
it is at xₖ = 1 and `plus_element` the one for which it is at xₖ = -1. On
the boundary, the missing element is returned as `0`.

# Examples
```jldoctest
julia> using Mantis

julia> topology = Geometry.PatchTopology((2, 3));

julia> Geometry.facet_to_elements(topology, 1) # On the boundary.
(0, 1)

julia> Geometry.facet_to_elements(topology, 2)
(1, 2)
```
"""
function facet_to_elements(topology::PatchTopology, facet_id::Int)
    k, position = _facet_position(topology, facet_id)
    factor_num_elements = get_factor_num_elements(topology)
    element_ids = LinearIndices(factor_num_elements)

    # facet is a `left` boundary
    minus_element = if position[k] > 1
        element_ids[Base.setindex(position, position[k] - 1, k)...]
    else
        0
    end

    # facet is a `right` boundary
    plus_element = if position[k] <= factor_num_elements[k]
        element_ids[position...]
    else
        0
    end

    return minus_element, plus_element
end

"""
    is_boundary_facet(topology::PatchTopology, facet_id::Int)

Return whether facet `facet_id` lies on the boundary of the patch.

# Examples
```jldoctest
julia> using Mantis

julia> topology = Geometry.PatchTopology((2, 3));

julia> Geometry.is_boundary_facet(topology, 1)
true

julia> Geometry.is_boundary_facet(topology, 2)
false
```
"""
function is_boundary_facet(topology::PatchTopology, facet_id::Int)
    k, position = _facet_position(topology, facet_id)

    return position[k] == 1 || position[k] == get_factor_num_elements(topology)[k] + 1
end

############################################################################################
#                                   Neighbouring methods                                   #
############################################################################################
"""
    share_facet(topology::PatchTopology, element_id::Int, neighbour_id::Int)

Return whether elements `element_id` and `neighbour_id` share a facet.

# Examples
```jldoctest
julia> using Mantis

julia> topology = Geometry.PatchTopology((2, 3));

julia> Geometry.share_facet(topology, 1, 3)
true

julia> Geometry.share_facet(topology, 1, 4) # Diagonal neighbours.
false
```
"""
function share_facet(topology::PatchTopology, element_id::Int, neighbour_id::Int)
    k, _ = _shared_facet_direction(topology, element_id, neighbour_id)

    return k != 0
end

"""
    get_shared_facet(topology::PatchTopology, element_id::Int, neighbour_id::Int)

Return the global id of the facet shared by elements `element_id` and `neighbour_id`. Throws
an `ArgumentError` if they share none; see [`share_facet`](@ref).

# Examples
```jldoctest
julia> using Mantis

julia> topology = Geometry.PatchTopology((2, 3));

julia> Geometry.get_shared_facet(topology, 1, 3)
12
```
"""
function get_shared_facet(topology::PatchTopology, element_id::Int, neighbour_id::Int)
    k, direction = _shared_facet_direction(topology, element_id, neighbour_id)
    k == 0 && _throw_no_shared_facet(element_id, neighbour_id)

    position = _element_position(topology, element_id)
    # The shared facet is the one at xₖ = 1 of the element with the lowest position in
    # direction `k`.
    shift = direction == 1 ? 1 : 0

    return _facet_id(topology, k, Base.setindex(position, position[k] + shift, k))
end

"""
    get_shared_local_facets(topology::PatchTopology, element_id::Int, neighbour_id::Int)

Return the local ids, on `element_id` and on `neighbour_id` respectively, of the facet the
two elements share. Throws an `ArgumentError` if they share none; see [`share_facet`](@ref).

# Examples
```jldoctest
julia> using Mantis

julia> topology = Geometry.PatchTopology((2, 3));

julia> Geometry.get_shared_local_facets(topology, 1, 3) # At x₂ = 1 on 1, at x₂ = -1 on 3.
(4, 3)
```
"""
function get_shared_local_facets(
    topology::PatchTopology, element_id::Int, neighbour_id::Int
)
    k, direction = _shared_facet_direction(topology, element_id, neighbour_id)
    k == 0 && _throw_no_shared_facet(element_id, neighbour_id)

    return direction == 1 ? (2 * k, 2 * k - 1) : (2 * k - 1, 2 * k)
end

############################################################################################
#                                         Helpers                                          #
############################################################################################
# Size of the grid formed by the facets normal to direction `k`.
function _facet_grid_size(
    factor_num_elements::NTuple{manifold_dim, Int}, k::Int
) where {manifold_dim}
    return ntuple(
        j -> j == k ? factor_num_elements[j] + 1 : factor_num_elements[j], Val(manifold_dim)
    )
end

function _element_position(topology::PatchTopology, element_id::Int)
    return Tuple(CartesianIndices(get_factor_num_elements(topology))[element_id])
end

# Global id of the facet normal to direction `k` at `position` in its facet grid.
function _facet_id(topology::PatchTopology, k::Int, position::NTuple{N, Int}) where {N}
    grid_size = _facet_grid_size(get_factor_num_elements(topology), k)

    return topology.facet_offsets[k] + LinearIndices(grid_size)[position...]
end

# Normal direction `k` of facet `facet_id` and its position in the facet grid of `k`.
function _facet_position(
    topology::PatchTopology{manifold_dim}, facet_id::Int
) where {manifold_dim}
    if facet_id < 1 || facet_id > get_num_facets(topology)
        throw(BoundsError(1:get_num_facets(topology), facet_id))
    end

    k = manifold_dim
    while facet_id <= topology.facet_offsets[k]
        k -= 1
    end
    grid_size = _facet_grid_size(get_factor_num_elements(topology), k)
    position = Tuple(CartesianIndices(grid_size)[facet_id - topology.facet_offsets[k]])

    return k, position
end

# Direction `k` in which the two elements are neighbours and whether `neighbour_id` lies
# after (`1`) or before (`-1`) `element_id` in that direction. Returns `(0, 0)` if they do
# not share a facet.
function _shared_facet_direction(
    topology::PatchTopology{manifold_dim}, element_id::Int, neighbour_id::Int
) where {manifold_dim}
    element_ids = CartesianIndices(get_factor_num_elements(topology))
    difference = Tuple(element_ids[neighbour_id] - element_ids[element_id])
    sum(abs, difference) == 1 || return 0, 0
    for k in 1:manifold_dim
        difference[k] != 0 && return k, difference[k]
    end

    return 0, 0
end

@noinline function _throw_no_shared_facet(element_id::Int, neighbour_id::Int)
    throw(
        ArgumentError(
            LazyString(
                "Elements `element_id = ",
                element_id,
                "` and `neighbour_id = ",
                neighbour_id,
                "` do not share a facet. ",
                "Call `share_facet` to confirm the elements share a facet first.",
            ),
        ),
    )
end
