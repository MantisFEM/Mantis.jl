############################################################################################
#                                        Structure                                         #
############################################################################################
"""
    PatchGeometry{manifold_dim, image_dim, G} <: AbstractGeometry{manifold_dim, image_dim, 1}

Geometry formed by the facets of a single-patch `CartesianGeometry`. Its elements are the
facets of the Cartesian geometry, so it has one dimension less than it. The parent geometry
must be at least two-dimensional. The elements of the Cartesian geometry are called parent
elements. All relations are computed from the number of parent elements per direction, so
no connectivity is stored.

# Numbering
- Parent elements are numbered as in the parent geometry, i.e. as
  `CartesianIndices(factor_num_elements)` with the first direction varying fastest.
- Elements are grouped by their normal direction `k`, first all elements normal to
  direction 1, then all normal to direction 2, and so on. The elements normal to `k` form a
  grid of size `factor_num_elements`, with entry `k` increased by one, and are numbered as
  the `CartesianIndices` of that grid.
- The local elements of a parent element are numbered `2k - 1` (at xₖ = 0) and `2k`
  (at xₖ = 1) for each direction `k`. For example, on a 2D parent element the four local
  elements are at x₁ = 0 (1), x₁ = 1 (2), x₂ = 0 (3) and x₂ = 1 (4).

# Fields
- `parent_geometry::G`: The Cartesian geometry whose facets are the elements.
- `num_elements::Int`: Total number of elements.
- `element_offsets::Vector{Int}`: Number of elements before the first element normal to
  each direction.

# Examples
The facets of a geometry with 2 × 3 elements:
```jldoctest
julia> using Mantis

julia> cartesian = Geometry.create_cartesian_box((0.0, 0.0), (1.0, 1.0), (2, 3));

julia> patch = Geometry.PatchGeometry(cartesian);

julia> Geometry.get_manifold_dim(patch)
1

julia> Geometry.get_num_parent_elements(patch)
6

julia> Geometry.get_num_elements(patch)
17
```
"""
struct PatchGeometry{manifold_dim, image_dim, G} <:
       AbstractGeometry{manifold_dim, image_dim, 1}
    parent_geometry::G
    num_elements::Int
    element_offsets::Vector{Int}

    function PatchGeometry(
        parent_geometry::G
    ) where {manifold_dim, image_dim, G <: AbstractGeometry{manifold_dim, image_dim}}
        if manifold_dim == 1
            throw(ArgumentError("The parent geometry must be at least two-dimensional."))
        end

        if get_num_patches(parent_geometry) != 1
            throw(
                ArgumentError(
                    LazyString(
                        "The parent geometry must have a single patch. Got ",
                        get_num_patches(parent_geometry),
                        ".",
                    ),
                ),
            )
        end

        factor_num_elements = get_factor_num_elements(parent_geometry)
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

        num_elements_per_direction = ntuple(
            k -> prod(_element_grid_size(factor_num_elements, k)), Val(manifold_dim)
        )
        element_offsets = [0; cumsum(collect(num_elements_per_direction))[1:(end - 1)]]
        num_elements = sum(num_elements_per_direction)

        return new{manifold_dim - 1, image_dim, G}(
            parent_geometry, num_elements, element_offsets
        )
    end
end

"""
    get_parent_geometry(geometry::PatchGeometry)

Return the `CartesianGeometry` whose facets are the elements of `geometry`.
"""
get_parent_geometry(geometry::PatchGeometry) = geometry.parent_geometry

"""
    get_num_parent_elements(geometry::PatchGeometry)

Return the number of elements of the parent geometry of `geometry`.
"""
get_num_parent_elements(geometry::PatchGeometry) =
    get_num_elements(get_parent_geometry(geometry))

get_num_elements_per_patch(geometry::PatchGeometry) = (get_num_elements(geometry),)

############################################################################################
#                                       Evaluation                                         #
############################################################################################

function evaluate(
    geometry::PatchGeometry{manifold_dim},
    element_id::Int,
    xi::Points.AbstractPoints{manifold_dim, T},
) where {manifold_dim, T}
    parent_element, xi_parent, indices = _parent_eval_data(geometry, element_id, xi)

    return evaluate(get_parent_geometry(geometry), parent_element, xi_parent)
end

function jacobian(
    geometry::PatchGeometry{manifold_dim, image_dim},
    element_id::Int,
    xi::Points.AbstractPoints{manifold_dim, T},
) where {manifold_dim, image_dim, T}
    parent_element, xi_parent, indices = _parent_eval_data(geometry, element_id, xi)
    parent_jacobian = jacobian(get_parent_geometry(geometry), parent_element, xi_parent)

    return [J[:, indices] for J in parent_jacobian]
end

function hessian(
    geometry::PatchGeometry{manifold_dim, image_dim},
    element_id::Int,
    xi::Points.AbstractPoints{manifold_dim, T},
) where {manifold_dim, image_dim, T}
    parent_element, xi_parent, indices = _parent_eval_data(geometry, element_id, xi)
    parent_hessian = hessian(get_parent_geometry(geometry), parent_element, xi_parent)

    return [ntuple(i -> H[i][indices, indices], Val(image_dim)) for H in parent_hessian]
end

function _parent_eval_data(
    geometry::PatchGeometry{manifold_dim},
    element_id::Int,
    xi::Points.AbstractPoints{manifold_dim, T},
) where {manifold_dim, T}
    d, _ = _element_position(geometry, element_id)
    parent_elements = element_to_parents(geometry, element_id)
    # Take any element that is not a boundary
    side = findfirst(!=(0), parent_elements)
    parent_element = parent_elements[side]
    # T(2 - side) makes it so that we also evaluate boundary facets.
    xi_parent = Points.embed(xi, d, T(2 - side))
    indices = SVector(ntuple(k -> k < d ? k : k + 1, Val(manifold_dim)))

    return parent_element, xi_parent, indices
end

function get_element_vertices(
    geometry::PatchGeometry{manifold_dim}, element_id::Int
) where {manifold_dim}
    d, _ = _element_position(geometry, element_id)
    parent_elements = element_to_parents(geometry, element_id)
    side = findfirst(!=(0), parent_elements)
    parent_element = parent_elements[side]
    indices = SVector(ntuple(k -> k < d ? k : k + 1, Val(manifold_dim)))
    parent_vertices = get_element_vertices(get_parent_geometry(geometry), parent_element)

    return ntuple(k -> parent_vertices[indices[k]], manifold_dim)
end

function _unit_normal_scaling(geometry::PatchGeometry, element_id, xi)
    parent_element, xi_parent, _ = _parent_eval_data(geometry, element_id, xi)
    _, sqrt_g_facet = metric(geometry, element_id, xi)
    _, sqrt_g_parent = metric(get_parent_geometry(geometry), parent_element, xi_parent)

    return sqrt_g_facet ./ sqrt_g_parent
end

############################################################################################
#                                    Element relations                                     #
############################################################################################
"""
    parent_to_elements(
        geometry::PatchGeometry{manifold_dim}, parent_element_id::Int
    ) where {manifold_dim}

Return the ids of the `2 * (manifold_dim + 1)` elements of parent element
`parent_element_id`, ordered by their local id (see [`PatchGeometry`](@ref)).

# Examples
```jldoctest
julia> using Mantis

julia> cartesian = Geometry.create_cartesian_box((0.0, 0.0), (1.0, 1.0), (2, 3));

julia> patch = Geometry.PatchGeometry(cartesian);

julia> Geometry.parent_to_elements(patch, 1)
(1, 2, 10, 12)
```
"""
function parent_to_elements(
    geometry::PatchGeometry{manifold_dim}, parent_element_id::Int
) where {manifold_dim}
    position = _parent_element_position(geometry, parent_element_id)

    return ntuple(Val(2 * (manifold_dim + 1))) do local_element_id
        # there are two elements per dimension `k`
        k = div((local_element_id + 1), 2)
        # `0` for the element at xₖ = 0, `1` for the one at xₖ = 1.
        shift = local_element_id - 2 * k + 1
        return _element_id(geometry, k, Base.setindex(position, position[k] + shift, k))
    end
end

"""
    element_to_parents(geometry::PatchGeometry, element_id::Int)

Return the ids `(minus_parent_element, plus_parent_element)` of the parent elements on
either side of element `element_id`. For an element normal to direction `k`,
`minus_parent_element` is the parent element for which it is at xₖ = 1 and
`plus_parent_element` the one for which it is at xₖ = 0. On the boundary, the missing
parent element is returned as `0`.

# Examples
```jldoctest
julia> using Mantis

julia> cartesian = Geometry.create_cartesian_box((0.0, 0.0), (1.0, 1.0), (2, 3));

julia> patch = Geometry.PatchGeometry(cartesian);

julia> Geometry.element_to_parents(patch, 1) # On the boundary.
(0, 1)

julia> Geometry.element_to_parents(patch, 2)
(1, 2)
```
"""
function element_to_parents(geometry::PatchGeometry, element_id::Int)
    k, position = _element_position(geometry, element_id)
    factor_num_elements = _parent_factor_num_elements(geometry)
    parent_element_ids = LinearIndices(factor_num_elements)

    # element is a `left` boundary
    minus_parent_element = if position[k] > 1
        parent_element_ids[Base.setindex(position, position[k] - 1, k)...]
    else
        0
    end

    # element is a `right` boundary
    plus_parent_element = if position[k] <= factor_num_elements[k]
        parent_element_ids[position...]
    else
        0
    end

    return minus_parent_element, plus_parent_element
end

"""
    is_boundary_element(geometry::PatchGeometry, element_id::Int)

Return whether element `element_id` lies on the boundary of the parent geometry.

# Examples
```jldoctest
julia> using Mantis

julia> cartesian = Geometry.create_cartesian_box((0.0, 0.0), (1.0, 1.0), (2, 3));

julia> patch = Geometry.PatchGeometry(cartesian);

julia> Geometry.is_boundary_element(patch, 1)
true

julia> Geometry.is_boundary_element(patch, 2)
false
```
"""
function is_boundary_element(geometry::PatchGeometry, element_id::Int)
    k, position = _element_position(geometry, element_id)

    return position[k] == 1 || position[k] == _parent_factor_num_elements(geometry)[k] + 1
end

############################################################################################
#                                   Neighbouring methods                                   #
############################################################################################
"""
    share_element(
        geometry::PatchGeometry, parent_element_id::Int, parent_neighbour_id::Int
    )

Return whether parent elements `parent_element_id` and `parent_neighbour_id` share an
element.

# Examples
```jldoctest
julia> using Mantis

julia> cartesian = Geometry.create_cartesian_box((0.0, 0.0), (1.0, 1.0), (2, 3));

julia> patch = Geometry.PatchGeometry(cartesian);

julia> Geometry.share_element(patch, 1, 3)
true

julia> Geometry.share_element(patch, 1, 4) # Diagonal neighbours.
false
```
"""
function share_element(
    geometry::PatchGeometry, parent_element_id::Int, parent_neighbour_id::Int
)
    k, _ = _shared_element_direction(geometry, parent_element_id, parent_neighbour_id)

    return k != 0
end

"""
    get_shared_element(
        geometry::PatchGeometry, parent_element_id::Int, parent_neighbour_id::Int
    )

Return the id of the element shared by parent elements `parent_element_id` and
`parent_neighbour_id`. Throws an `ArgumentError` if they share none; see
[`share_element`](@ref).

# Examples
```jldoctest
julia> using Mantis

julia> cartesian = Geometry.create_cartesian_box((0.0, 0.0), (1.0, 1.0), (2, 3));

julia> patch = Geometry.PatchGeometry(cartesian);

julia> Geometry.get_shared_element(patch, 1, 3)
12
```
"""
function get_shared_element(
    geometry::PatchGeometry, parent_element_id::Int, parent_neighbour_id::Int
)
    k, direction = _shared_element_direction(
        geometry, parent_element_id, parent_neighbour_id
    )
    k == 0 && _throw_no_shared_element(parent_element_id, parent_neighbour_id)

    position = _parent_element_position(geometry, parent_element_id)
    # The shared element is the one at xₖ = 1 of the parent element with the lowest
    # position in direction `k`.
    shift = direction == 1 ? 1 : 0

    return _element_id(geometry, k, Base.setindex(position, position[k] + shift, k))
end

"""
    get_shared_local_elements(
        geometry::PatchGeometry, parent_element_id::Int, parent_neighbour_id::Int
    )

Return the local ids, on `parent_element_id` and on `parent_neighbour_id` respectively, of
the element the two parent elements share. Throws an `ArgumentError` if they share none; see
[`share_element`](@ref).

# Examples
```jldoctest
julia> using Mantis

julia> cartesian = Geometry.create_cartesian_box((0.0, 0.0), (1.0, 1.0), (2, 3));

julia> patch = Geometry.PatchGeometry(cartesian);

julia> Geometry.get_shared_local_elements(patch, 1, 3) # At x₂ = 1 on 1, at x₂ = 0 on 3.
(4, 3)
```
"""
function get_shared_local_elements(
    geometry::PatchGeometry, parent_element_id::Int, parent_neighbour_id::Int
)
    k, direction = _shared_element_direction(
        geometry, parent_element_id, parent_neighbour_id
    )
    k == 0 && _throw_no_shared_element(parent_element_id, parent_neighbour_id)

    return direction == 1 ? (2 * k, 2 * k - 1) : (2 * k - 1, 2 * k)
end

############################################################################################
#                                         Helpers                                          #
############################################################################################
function _parent_factor_num_elements(geometry::PatchGeometry)
    return get_factor_num_elements(get_parent_geometry(geometry))
end

# Size of the grid formed by the elements normal to direction `k`.
function _element_grid_size(factor_num_elements::NTuple{N, Int}, k::Int) where {N}
    return ntuple(j -> j == k ? factor_num_elements[j] + 1 : factor_num_elements[j], Val(N))
end

function _parent_element_position(geometry::PatchGeometry, parent_element_id::Int)
    return Tuple(CartesianIndices(_parent_factor_num_elements(geometry))[parent_element_id])
end

# Id of the element normal to direction `k` at `position` in its element grid.
function _element_id(geometry::PatchGeometry, k::Int, position::NTuple{N, Int}) where {N}
    grid_size = _element_grid_size(_parent_factor_num_elements(geometry), k)

    return geometry.element_offsets[k] + LinearIndices(grid_size)[position...]
end

# Normal direction `k` of element `element_id` and its position in the element grid of `k`.
function _element_position(
    geometry::PatchGeometry{manifold_dim}, element_id::Int
) where {manifold_dim}
    if element_id < 1 || element_id > get_num_elements(geometry)
        throw(BoundsError(1:get_num_elements(geometry), element_id))
    end

    k = manifold_dim + 1
    while element_id <= geometry.element_offsets[k]
        k -= 1
    end

    grid_size = _element_grid_size(_parent_factor_num_elements(geometry), k)
    position = Tuple(CartesianIndices(grid_size)[element_id - geometry.element_offsets[k]])

    return k, position
end

# Direction `k` in which the two parent elements are neighbours and whether
# `parent_neighbour_id` lies after (`1`) or before (`0`) `parent_element_id` in that
# direction. Returns `(0, 0)` if they do not share an element.
function _shared_element_direction(
    geometry::PatchGeometry{manifold_dim}, parent_element_id::Int, parent_neighbour_id::Int
) where {manifold_dim}
    parent_element_ids = CartesianIndices(_parent_factor_num_elements(geometry))
    difference = Tuple(
        parent_element_ids[parent_neighbour_id] - parent_element_ids[parent_element_id]
    )
    sum(abs, difference) == 1 || return 0, 0
    for k in 1:(manifold_dim + 1)
        difference[k] != 0 && return k, difference[k]
    end

    return 0, 0
end

@noinline function _throw_no_shared_element(
    parent_element_id::Int, parent_neighbour_id::Int
)
    throw(
        ArgumentError(
            LazyString(
                "Parent elements `parent_element_id = ",
                parent_element_id,
                "` and `parent_neighbour_id = ",
                parent_neighbour_id,
                "` do not share an element. ",
                "Call `share_element` to confirm the parent elements share an element ",
                "first.",
            ),
        ),
    )
end
