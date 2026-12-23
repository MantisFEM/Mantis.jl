################################################################################
# Some standard geometries
################################################################################

"""
    create_cartesian_box(
        starting_points::NTuple{manifold_dim, Float64},
        box_sizes::NTuple{manifold_dim, Float64},
        num_elements::NTuple{manifold_dim, Int},
    ) where {manifold_dim}

Create a Cartesian box geometry with `manifold_dim` dimensions, starting at
`starting_points` and with `box_sizes` and `num_elements` defining the size of the box.

# Arguments
  - `starting_points::NTuple{manifold_dim, Float64}`: The starting points of the box.
  - `box_sizes::NTuple{manifold_dim, Float64}`: The size of the box.
  - `num_elements::NTuple{manifold_dim, Int}`: The number of elements in each dimension.

# Output
  - `::CartesianGeometry{manifold_dim}`: The Cartesian box geometry.
"""
function create_cartesian_box(
    starting_points::NTuple{manifold_dim, Float64},
    box_sizes::NTuple{manifold_dim, Float64},
    num_elements::NTuple{manifold_dim, Int},
) where {manifold_dim}
    breakpoints = map(
        LinRange, starting_points, starting_points .+ box_sizes, num_elements .+ 1
    )
    return CartesianGeometry(breakpoints)
end

function create_curvilinear_mapping(
    starting_points::NTuple{2, Float64}, box_sizes::NTuple{2, Float64}, c::Float64=0.1
)
    # build curved mapping
    function mapping(x::AbstractVector)
        x1_new =
            (2.0 / (box_sizes[1])) * x[1] - 2.0 * starting_points[1] / (box_sizes[1]) - 1.0
        x2_new =
            (2.0 / (box_sizes[2])) * x[2] - 2.0 * starting_points[2] / (box_sizes[2]) - 1.0
        return [
            x[1] + ((box_sizes[1]) / 2.0) * c * sinpi(x1_new) * sinpi(x2_new),
            x[2] + ((box_sizes[2]) / 2.0) * c * sinpi(x1_new) * sinpi(x2_new),
        ]
    end

    function dmapping(x::AbstractVector)
        x1_new =
            (2.0 / (box_sizes[1])) * x[1] - 2.0 * starting_points[1] / (box_sizes[1]) - 1.0
        x2_new =
            (2.0 / (box_sizes[2])) * x[2] - 2.0 * starting_points[2] / (box_sizes[2]) - 1.0
        return SMatrix{2, 2}( # Note: SMatrix creates the matrix per column.
            1.0 + pi * c * cospi(x1_new) * sinpi(x2_new),
            (box_sizes[2] / box_sizes[1]) * pi * c * cospi(x1_new) * sinpi(x2_new),
            (box_sizes[1] / box_sizes[2]) * pi * c * sinpi(x1_new) * cospi(x2_new),
            1.0 + pi * c * sinpi(x1_new) * cospi(x2_new),
        )
    end

    function ddmapping(x::AbstractVector)
        x1_new =
            (2.0 / (box_sizes[1])) * x[1] - 2.0 * starting_points[1] / (box_sizes[1]) - 1.0
        x2_new =
            (2.0 / (box_sizes[2])) * x[2] - 2.0 * starting_points[2] / (box_sizes[2]) - 1.0
        return (
            [
                -(2.0 / box_sizes[1]) * pi^2 * c * sinpi(x1_new) * sinpi(x2_new) (2 / box_sizes[2]) * pi^2 * c * cospi(
                    x1_new
                ) * cospi(x2_new)
                (2.0 / box_sizes[2]) * pi^2 * c * cospi(x1_new) * cospi(x2_new) -(2 * box_sizes[1] / (box_sizes[2]^2)) * pi^2 * c * sinpi(x1_new) * sinpi(x2_new)
            ],
            [
                -(2 * box_sizes[2] / (box_sizes[1]^2)) * pi^2 * c * sinpi(x1_new) * sinpi(
                    x2_new
                ) (2.0 / box_sizes[1]) * pi^2 * c * cospi(x1_new) * cospi(x2_new)
                (2.0 / box_sizes[1]) * pi^2 * c * cospi(x1_new) * cospi(x2_new) -(2.0 / box_sizes[2]) * pi^2 * c * sinpi(x1_new) * sinpi(x2_new)
            ],
        )
    end
    dimension = (2, 2)
    curved_mapping = Mapping(dimension, mapping, dmapping, ddmapping)

    return curved_mapping
end

function create_curvilinear_mapping(
    starting_points::NTuple{3, Float64}, box_sizes::NTuple{3, Float64}, c::Float64=0.1
)
    # build curved mapping
    function mapping(x::AbstractVector)
        x1_new =
            (2.0 / (box_sizes[1])) * x[1] - 2.0 * starting_points[1] / (box_sizes[1]) - 1.0
        x2_new =
            (2.0 / (box_sizes[2])) * x[2] - 2.0 * starting_points[2] / (box_sizes[2]) - 1.0
        return [
            x[1] + ((box_sizes[1]) / 2.0) * c * sinpi(x1_new) * sinpi(x2_new),
            x[2] + ((box_sizes[2]) / 2.0) * c * sinpi(x1_new) * sinpi(x2_new),
            x[3],
        ]
    end
    function dmapping(x::AbstractVector)
        x1_new =
            (2.0 / (box_sizes[1])) * x[1] - 2.0 * starting_points[1] / (box_sizes[1]) - 1.0
        x2_new =
            (2.0 / (box_sizes[2])) * x[2] - 2.0 * starting_points[2] / (box_sizes[2]) - 1.0
        return [
            [
                1.0 + pi * c * cospi(x1_new) * sinpi(x2_new)
                (box_sizes[1] / box_sizes[2]) * pi * c * sinpi(x1_new) * cospi(x2_new)
                0.0
            ]
            [
                (box_sizes[2] / box_sizes[1]) * pi * c * cospi(x1_new) * sinpi(x2_new)
                1.0 + pi * c * sinpi(x1_new) * cospi(x2_new)
                0.0
            ]
            [
                0.0
                0.0
                1.0
            ]
        ]
    end
    dimension = (3, 3)
    curved_mapping = Mapping(dimension, mapping, dmapping)

    return curved_mapping
end

"""
    create_curvilinear_square(
        starting_points::NTuple{2, Float64},
        box_sizes::NTuple{2, Float64},
        num_elements::NTuple{2, Int};
        c::Float64=0.1,
    )

Create a single-patch curvilinear square geometry with `num_elements` elements in each
direction and a `c` parameter to change the deformation of the mapping. Not that the mapping
becomes singular with `c` = 0.3.

# Arguments
  - `num_elements::NTuple{2,Int}`: The number of elements in each direction.
  - `c::Float64 = 0.1`: The `c` parameter.

# Output
  - `geometry::MappedGeometry{2, 2, 1}`: The curvilinear square geometry.
"""
function create_curvilinear_square(
    starting_points::NTuple{2, Float64},
    box_sizes::NTuple{2, Float64},
    num_elements::NTuple{2, Int};
    c::Float64=0.1,
)
    # build underlying Cartesian geometry
    unit_square = create_cartesian_box(starting_points, box_sizes, num_elements)

    # build curved mapping
    curved_mapping = create_curvilinear_mapping(starting_points, box_sizes, c)

    return MappedGeometry(unit_square, curved_mapping)
end

############################################################################################
#                                         Mappings                                         #
############################################################################################

function affine_map(xi, A, b)
    return xi * A + b
end

function affine_map(
    xi::Points.AbstractPoints{manifold_dim}, A::Matrix, b::Vector
) where {manifold_dim}
    num_points = Points.get_num_points(xi)
    mapped_dim = size(A, 1)
    mapped_xi = ntuple(mapped_dim) do _
        return zeros(Float64, num_points)
    end

    for (point_id, point) in enumerate(xi)
        for j in axes(A, 2)
            for i in axes(A, 1)
                mapped_xi[i][point_id] += affine_map(point[j], A[i, j], 0.0)
            end
        end

        for i in axes(b, 1)
            mapped_xi[i][point_id] += b[i]
        end
    end

    return mapped_xi
end

############################################################################################
#                                     Immersed Methods                                     #
############################################################################################

const _AxisAlignedTensorProductGeometry{manifold_dim} = TensorProductGeometry{
    manifold_dim, <:Any, <:Any, <:Any, <:TensorProduct{<:Tuple{Vararg{CartesianGeometry}}}
}
const _AxisAlignedPatchGeometry{manifold_dim} = PatchGeometry{
    manifold_dim, <:Any, <:Union{CartesianGeometry, _AxisAlignedTensorProductGeometry}
}
const _AxisAlignedHierarchicalGeometry{manifold_dim} = HierarchicalGeometry{
    manifold_dim,
    <:Any,
    <:Any,
    <:TreeHierarchy{
        <:Hierarchical.AbstractScaling{
            <:Union{CartesianGeometry, _AxisAlignedTensorProductGeometry}
        },
    },
}

"""
    AxisAlignedGeometry{manifold_dim}

The geometries whose elements are axis-aligned boxes of dimension `manifold_dim`:
- a [`CartesianGeometry`](@ref);
- a [`TensorProductGeometry`](@ref) whose factors are all `CartesianGeometry`s;
- a [`HierarchicalGeometry`](@ref) whose levels are any of the above.

On each element, the Jacobian is diagonal and constant, with the element lengths on its
diagonal.

See also [`BackgroundGeometry`](@ref), which also includes the facets of these geometries.

# Examples
```jldoctest
julia> using Mantis

julia> cartesian = Geometry.create_cartesian_box((0.0, 0.0), (1.0, 1.0), (2, 2));

julia> cartesian isa Geometry.AxisAlignedGeometry
true

julia> curved = Geometry.create_curvilinear_square((0.0, 0.0), (1.0, 1.0), (2, 2));

julia> curved isa Geometry.AxisAlignedGeometry
false
```
"""
const AxisAlignedGeometry{manifold_dim} = Union{
    CartesianGeometry{manifold_dim},
    _AxisAlignedTensorProductGeometry{manifold_dim},
    _AxisAlignedHierarchicalGeometry{manifold_dim},
}

"""
    BackgroundGeometry{manifold_dim}

The geometries in which a domain can be immersed: an [`AxisAlignedGeometry`](@ref), or the
facets of a `CartesianGeometry` or of a Cartesian `TensorProductGeometry`, as a
[`PatchGeometry`](@ref). Their elements are axis-aligned boxes, so a level set can be
evaluated directly on the box spanned by the element vertices.

# Examples
```jldoctest
julia> using Mantis

julia> cartesian = Geometry.create_cartesian_box((0.0, 0.0), (1.0, 1.0), (2, 2));

julia> facets = Geometry.PatchGeometry(cartesian);

julia> facets isa Geometry.BackgroundGeometry
true

julia> facets isa Geometry.AxisAlignedGeometry
false
```
"""
const BackgroundGeometry{manifold_dim} = Union{
    AxisAlignedGeometry{manifold_dim}, _AxisAlignedPatchGeometry{manifold_dim}
}

"""
    element_identification(
        geometry::BackgroundGeometry{manifold_dim},
        level_set::Function;
        inside_tol=eps(Float64),
        num_facet_points=5,
    ) where {manifold_dim}

Identify the elements of `geometry` that intersect the domain
`{x : level_set(x) < inside_tol}`, and which of those are cut by its boundary.

An element is active if any of its vertices lies inside the domain; it is then cut if not
all of its vertices do. If no vertex lies inside, each facet is sampled on a grid of
`num_facet_points` points per direction, and the element is marked active and cut if any
sample lies inside. This check is therefore limited by the sampling resolution: a domain
that enters an element between samples is missed.

For a [`PatchGeometry`](@ref), the elements are the facets of its parent geometry. To select
the facets on which to apply a ghost penalty, see [`get_ghost_facets`](@ref) instead.

# Arguments
  - `geometry::BackgroundGeometry{manifold_dim}`: The geometry in which
    the domain is immersed.
  - `level_set::Function`: Level-set function of the domain; takes a point in physical
    coordinates and is negative inside the domain.
  - `inside_tol=eps(Float64)`: A point `x` is inside the domain if `level_set(x) <
    inside_tol`.
  - `num_facet_points=5`: Number of sample points per direction used to check whether an
    element facet intersects the boundary.

# Returns
  - `active_elements::Vector{Int}`: The ids of the background elements that intersect the
      domain.
  - `cut_elements::BitVector`: Whether each active element is cut. Indexed like
    `active_elements`, i.e. by the element ids of the immersed geometry, not those of
    `geometry`.
"""
function element_identification(
    geometry::BackgroundGeometry{manifold_dim},
    level_set::Function;
    inside_tol=eps(Float64),
    num_facet_points=5,
) where {manifold_dim}
    active_elements = Int[]
    cut_elements = BitVector()
    # We can re-use the same vectors to check the if vertices and edges are inside the
    # domain.
    vertex_checks = zeros(Bool, 2^manifold_dim)
    facet_points = ntuple(_ -> zeros(num_facet_points), manifold_dim)
    for element_id in 1:get_num_elements(geometry)
        vertices, element_level_set = _immersed_element_data(
            geometry, element_id, level_set
        )
        for (count, vertex) in enumerate(Iterators.product(vertices...))
            vertex_checks[count] = element_level_set(vertex) < inside_tol
        end

        # If any vertex of the element is inside the domain, then that element is
        # necessarily active.
        # Else, we still need to check whether any of the facets are cut, to avoid
        # incorrectly marking elements as inactive when a curve misses any of the vertices.
        # This is checked only up to a certain resolution, dictated by `num_facet_points`.
        if any(vertex_checks)
            push!(active_elements, element_id)
            push!(cut_elements, !all(vertex_checks))
        else
            cut = false
            for dim in 1:manifold_dim
                # We first generate the facet points points covering the two facets
                # orthogonal to `dim`, vertices[d] for d == dim, and a range of
                # `num_facet_points` otherwise.
                for d in 1:manifold_dim
                    if d == dim
                        facet_points[d][1] = vertices[d][1]
                        facet_points[d][2] = vertices[d][2]
                    else
                        facet_points[d] .= LinRange(
                            vertices[d][1], vertices[d][2], num_facet_points
                        )
                    end
                end
                # Then we check if any point of the facet lies inside the curve.
                for facet_point in Iterators.product(
                    (
                        d == dim ? view(facet_points[d], 1:2) : facet_points[d] for
                        d in 1:manifold_dim
                    )...,
                )
                    if element_level_set(facet_point) < inside_tol
                        push!(active_elements, element_id)
                        push!(cut_elements, true)
                        cut = true
                        break
                    end
                end

                cut && break
            end
        end
    end

    return active_elements, cut_elements
end

# Return the vertices of element `element_id`, and the level set as a function of the
# coordinates spanned by those vertices.
function _immersed_element_data(
    geometry::AxisAlignedGeometry, element_id::Int, level_set::Function
)
    return get_element_vertices(geometry, element_id), level_set
end

# The vertices of a facet only span its tangential directions, so the level set gets the
# coordinate of the facet in its normal direction `d` inserted.
function _immersed_element_data(
    geometry::_AxisAlignedPatchGeometry{manifold_dim}, element_id::Int, level_set::Function
) where {manifold_dim}
    d, _ = _element_position(geometry, element_id)
    minus_parent, plus_parent = element_to_parents(geometry, element_id)
    parent_geometry = get_parent_geometry(geometry)
    # The facet is at the upper end of the `minus` parent and at the lower end of the `plus`
    # parent, in direction `d`.
    facet_coordinate = if iszero(minus_parent)
        get_element_vertices(parent_geometry, plus_parent)[d][1]
    else
        get_element_vertices(parent_geometry, minus_parent)[d][2]
    end
    facet_level_set =
        y -> level_set(
            SVector(
                ntuple(
                    k -> if k < d
                        y[k]
                    elseif k == d
                        # NOTE: The conversion is needed because
                        # `ImplicitIntegration.quadgen` will recursively call
                        # `facet_level_set` with `Dual` and `Interval` types, as well as
                        # `Float64` or other number types.
                        convert(eltype(y), facet_coordinate)
                    else
                        y[k - 1]
                    end, Val(manifold_dim + 1)
                ),
            ),
        )

    return get_element_vertices(geometry, element_id), facet_level_set
end

"""
    get_ghost_facets(
        geometry::PatchGeometry, active_elements::Vector{Int}, cut_elements::BitVector
    )

Return the ids of the facets on which a ghost penalty is applied: the interior facets of
`geometry` whose two parent elements are active, with at least one of them cut.

`active_elements` and `cut_elements` classify the elements of the parent geometry, as
returned by [`element_identification`](@ref). The ghost facets only depend on this
classification, not on where the facets lie with respect to the domain. For example, a
facet between an uncut and a cut element lies fully inside the domain, but is a ghost facet.

The result can be passed as the base elements of a `Quadrature.ImmersedQuadrature` without
cut elements, which integrates over the whole of each ghost facet.

# Examples
The domain `x < 0.6` cuts the right column of a 2 × 2 grid. The ghost facets are the two
facets at `x = 0.5`, and the facet between the two cut elements.
```jldoctest
julia> using Mantis

julia> cartesian = Geometry.create_cartesian_box((0.0, 0.0), (1.0, 1.0), (2, 2));

julia> active_elements, cut_elements = Geometry.element_identification(
           cartesian, x -> x[1] - 0.6
       );

julia> patch = Geometry.PatchGeometry(cartesian);

julia> Geometry.get_ghost_facets(patch, active_elements, cut_elements)
3-element Vector{Int64}:
  2
  5
 10
```
"""
function get_ghost_facets(
    geometry::PatchGeometry, active_elements::Vector{Int}, cut_elements::BitVector
)
    if length(active_elements) != length(cut_elements)
        throw(
            ArgumentError(
                LazyString(
                    "The number of active elements must match the length of the ",
                    "cut-element identification vector. Got ",
                    length(active_elements),
                    " and ",
                    length(cut_elements),
                    ".",
                ),
            ),
        )
    end

    # Status of each parent element: 0 if inactive, 1 if active and uncut, 2 if cut.
    parent_status = zeros(Int8, get_num_parent_elements(geometry))
    for (active_id, parent_element) in enumerate(active_elements)
        parent_status[parent_element] = cut_elements[active_id] ? 2 : 1
    end

    ghost_facets = Int[]
    for element_id in 1:get_num_elements(geometry)
        minus_parent, plus_parent = element_to_parents(geometry, element_id)
        # Boundary facets have a single parent.
        (iszero(minus_parent) || iszero(plus_parent)) && continue
        minus_status = parent_status[minus_parent]
        plus_status = parent_status[plus_parent]
        if minus_status > 0 && plus_status > 0 && max(minus_status, plus_status) == 2
            push!(ghost_facets, element_id)
        end
    end

    return ghost_facets
end
