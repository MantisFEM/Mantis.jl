############################################################################################
#                                        Structure                                         #
############################################################################################
"""
    CartesianGeometry{manifold_dim, PT, NT} <:
        AbstractGeometry{manifold_dim, manifold_dim}

Cartesian geometry in `manifold_dim` dimensions. Has `num_patches` patches, even though
each patch is still a Cartesian grid. Note that the patches are not required to have a
matching grid. The `image_dim` is not part of the `CartesianGeometry` type, as it is always
equal to the `manifold_dim`. A Cartesian geometry can have non-uniformly spaced elements,
(typo: form -> from)
but every element is only a scaling and/or translation away form the canonical element.

# Constructors
- `CartesianGeometry(
        breakpoints::NTuple{num_patches, NTuple{manifold_dim, AbstractVector{NT}}},
        topology::Topology.MeshTopology{manifold_dim, num_patches, PT},
    ) where {manifold_dim, num_patches, PT, NT <: Number}`: General constructor.
- `CartesianGeometry(
        breakpoints::NTuple{manifold_dim, AbstractVector{NT}}
    ) where {manifold_dim, NT <: Number}`: manifold_dim-D, single-patch constructor.
- `CartesianGeometry(breakpoints::AbstractVector{NT}) where {NT <: Number}`: 1D, single-
    patch constructor.

# Fields
(issue: the field types `T`, `B`, `CI` and `LI` do not match the struct definition.)
- `topology::T`: A [`Topology.AbstractTopology`](@ref) specifying the connectivity
    information.
- `breakpoints::B`: Grid point locations per patch and per dimension.
- `cart_num_elements::CI`: A (tuple of) `CartesianIndices` for the elements on each patch.
- `lin_num_elements::LI`: A (tuple of) `LinearIndices` for the elements on each patch.

# Type parameters
- `manifold_dim`: See [`AbstractGeometry`](@ref) for the details.
- `PT`: Patch type, see [`Topology.AbstractPatch`](@ref) for the details.
- `NT`: Number type of the breakpoints.
"""
struct CartesianGeometry{manifold_dim, PT, NT} <:
       AbstractGeometry{manifold_dim, manifold_dim}
    topology::Topology.MeshTopology{manifold_dim, PT}
    breakpoints::Vector{NTuple{manifold_dim, Vector{NT}}}
    cart_num_elements::Vector{
        CartesianIndices{manifold_dim, NTuple{manifold_dim, Base.OneTo{Int}}}
    }
    lin_num_elements::Vector{
        LinearIndices{manifold_dim, NTuple{manifold_dim, Base.OneTo{Int}}}
    }

    function CartesianGeometry(
        breakpoints::NTuple{num_patches, NTuple{manifold_dim, AbstractVector{NT}}},
        topology::Topology.MeshTopology{manifold_dim, PT},
    ) where {manifold_dim, num_patches, PT, NT <: Number}
        for patch_breakpoints in breakpoints
            unique_breakpoints = map(unique, patch_breakpoints)
            are_unique = map(isequal, patch_breakpoints, unique_breakpoints)
            if !all(are_unique)
                index = findfirst(x -> x == false, are_unique)::Int
                throw(
                    ArgumentError(
                        LazyString(
                            "Breakpoints should be unique, but the breakpoints in ",
                            "direction ",
                            index,
                            " are ",
                            patch_breakpoints[index],
                            ".",
                        ),
                    ),
                )
            end
            sorted_breakpoints = map(sort, patch_breakpoints)
            are_sorted = map(isequal, patch_breakpoints, sorted_breakpoints)
            if !all(are_sorted)
                index = findfirst(x -> x == false, are_sorted)::Int
                throw(
                    ArgumentError(
                        LazyString(
                            "Breakpoints should be strictly increasing, but the ",
                            "breakpoints in direction ",
                            index,
                            " are ",
                            patch_breakpoints[index],
                            ".",
                        ),
                    ),
                )
            end
        end

        breakpoints_vec = [breakpoints...]

        cart_num_elements = [
            CartesianIndices(ntuple(dim -> length(breakpoints[i][dim]) - 1, manifold_dim))
            for i in 1:num_patches
        ]

        lin_num_elements = [
            LinearIndices(cart_num_elements[patch_id]) for patch_id in 1:num_patches
        ]

        return new{manifold_dim, PT, NT}(
            topology, breakpoints_vec, cart_num_elements, lin_num_elements
        )
    end

    # Convenience constructor for single patch geometries.
    function CartesianGeometry(
        breakpoints::NTuple{manifold_dim, AbstractVector{NT}}
    ) where {manifold_dim, NT <: Number}
        topology = Topology.single_patch_tensorproduct_topology(Val(manifold_dim))
        return CartesianGeometry((breakpoints,), topology)
    end

    # Convenience constructor for 1D, single patch geometries.
    function CartesianGeometry(breakpoints::AbstractVector{NT}) where {NT <: Number}
        return CartesianGeometry((breakpoints,))
    end
end

############################################################################################
#                                        Equality                                          #
############################################################################################
# Ensure that two CartesianGeometries are equal if their topologies and breakpoints are
# equal (the num elements are equal if the breakpoints are). Because the breakpoints are
# vectors, the default isequal (whose fallback uses ===) would distinguish them. Setting up
# a hash with these quantities ensures their equality.
function Base.hash(geometry::CartesianGeometry, h::UInt)
    h = hash(get_topology(geometry), h)
    return hash(get_breakpoints(geometry), h)
end

function Base.:(==)(a::CartesianGeometry, b::CartesianGeometry)
    return get_topology(a) == get_topology(b) && get_breakpoints(a) == get_breakpoints(b)
end

# Get types.
function Base.eltype(
    ::Type{CartesianGeometry{manifold_dim, PT, NT}}
) where {manifold_dim, PT, NT}
    return NT
end

# Get properties.
get_breakpoints(geometry::CartesianGeometry, patch_id::Int=1) =
    geometry.breakpoints[patch_id]
get_breakpoints_per_dim(geometry::CartesianGeometry, patch_id::Int=1, dim::Int=1) =
    geometry.breakpoints[patch_id][dim]
get_breakpoint(geometry::CartesianGeometry, patch_id::Int=1, dim::Int=1, point::Int=1) =
    geometry.breakpoints[patch_id][dim][point]

"""
	get_cart_num_elements(geometry::CartesianGeometry, patch_id::Int=1)

Returns a CartesianIndices iterator of all elements in the patch indicated by `patch_id`.
"""
get_cart_num_elements(geometry::CartesianGeometry, patch_id::Int=1) =
    geometry.cart_num_elements[patch_id]

"""
	get_lin_num_elements(geometry::CartesianGeometry, patch_id::Int=1)

Returns a LinearIndices iterator of all elements in the patch indicated by `patch_id`.
"""
get_lin_num_elements(geometry::CartesianGeometry, patch_id::Int=1) =
    geometry.lin_num_elements[patch_id]

############################################################################################
#                                  Topological information                                 #
############################################################################################
function get_elements(
    geometry::CartesianGeometry,
    patch_id::Int,
    local_object_id::Int,
    geometric_dim::Int,
    rotation::Int=0,
    orientation::Int=1,
)
    position = Topology.id_to_position(
        Topology.get_topological_patch(get_topology(geometry)),
        geometric_dim,
        local_object_id,
    )

    # Compute the element_ids on this patch from the topological position.
    num_elements_per_dim = get_factor_num_elements(geometry, patch_id)
    mask = ntuple(get_manifold_dim(geometry)) do i
        if position[i] == 0
            return 1:num_elements_per_dim[i]
        elseif position[i] == -1
            return 1:1
        else
            return num_elements_per_dim[i]:num_elements_per_dim[i]
        end
    end
    cart_elements = CartesianIndices(mask)
    lin_num_elements = get_lin_num_elements(geometry, patch_id)
    element_ids = [lin_num_elements[ci] for ci in cart_elements]

    # Compute the corresponding global element_id.
    offset = 0
    for i in 1:(patch_id - 1)
        offset += get_num_elements(geometry, i)
    end

    # Drop the dimensions the object is fixed along, so that the result is an array of
    # dimension geometric_dim. These dimensions are indicated by the zeros in the position.
    # issue(non-blocking): `dropdims` with `dims` computed at runtime (and the
    # `transpose`/`rotl90` below, which change the array type) might make this method infer
    # as `Any`. This propagates to `evaluate`/`jacobian` of `SkeletonGeometry` through
    # `get_parent_elements`. Building an `Array{Int, geometric_dim}` with a `Val`, or
    # computing the indices explicitly, would avoid this.
    dims_to_drop = Tuple(findall(!iszero, position))
    element_ids = dropdims(element_ids .+ offset; dims=dims_to_drop)

    # Match the element numbering to the requested rotation and orientation.
    if geometric_dim == 1
        # An edge has a single direction, so reversing it reverses the element order.
        orientation == -1 && (element_ids = reverse(element_ids))
    elseif geometric_dim == 2
        # A quadrilateral face is matched by transposing (reversed orientation) and then
        # rotating by quarter turns.
        orientation == -1 && (element_ids = transpose(element_ids))
        rotation != 0 && (element_ids = rotl90(element_ids, rotation))
    end

    # Return flattened (as vector) numbers
    return vec(element_ids)
end

############################################################################################
#                                     Factor information                                   #
############################################################################################
function get_factor_num_elements(
    geometry::CartesianGeometry{manifold_dim},
    patch_id::Int,
    local_object_id::Int=1,
    geometric_dim::Int=manifold_dim,
) where {manifold_dim}
    # The cartesian number of elements is always ordered and created with the number of
    # elements in each factor. So, its last entry is the total number of elements per
    # factor. This means we don't have to search for its maximum.
    num_elements_per_dimension = Tuple(last(get_cart_num_elements(geometry, patch_id)))

    if geometric_dim == manifold_dim && local_object_id == 1
        return num_elements_per_dimension
    else
        position = Topology.id_to_position(
            Topology.get_topological_patch(get_topology(geometry)),
            geometric_dim,
            local_object_id,
        )

        # issue(non-blocking): returning 0 for the fixed directions makes the keyword method
        # `get_num_elements(geometry, patch_id; geometric_dim=1)` (below) return 0 because
        # of `prod`, while the positional generic method returns the actual number of
        # elements on the object Should this be 1?
        constituent_num_elements = ntuple(manifold_dim) do i
            if position[i] == 0
                return num_elements_per_dimension[i]
            else
                return 0
            end
        end

        return constituent_num_elements
    end
end

# nitpick: this returns a generator, while the other `get_factor_num_elements` methods
# return tuples. The meaning of the function also changes with the number of arguments (per
# factor vs per direction). Maybe rename one of them?
function get_factor_num_elements(geometry::CartesianGeometry)
    return (get_factor_num_elements(geometry, i) for i in 1:get_num_patches(geometry))
end

function get_factor_element_ids(geometry::CartesianGeometry, element_id::Int)
    patch_id, local_element_id = get_patch_and_local_element_id(geometry, element_id)
    return Tuple(get_cart_num_elements(geometry, patch_id)[local_element_id]), patch_id
end

function get_factor_manifold_indices(::CartesianGeometry{manifold_dim}) where {manifold_dim}
    return ntuple(i -> (i,), manifold_dim)
end

function get_factor_evaluation_points(
    geometry::CartesianGeometry{manifold_dim}, xi::P
) where {manifold_dim, P <: Points.AbstractPoints{manifold_dim}}
    factor_manifold_indices = get_factor_manifold_indices(geometry)
    factor_points = Points.get_input_points(xi)
    constructor = Base.typename(P).wrapper
    factor_xi = ntuple(manifold_dim) do geo
        factor_indices = factor_manifold_indices[geo]
        factor_range = factor_indices[1]:factor_indices[end]

        return constructor(factor_points[factor_range])
    end

    return factor_xi
end

############################################################################################
#                               Sizes, shapes, lengths, etc.                               #
############################################################################################
# question: is this keyword method used anywhere? It disagrees with the positional one (see
# `get_factor_num_elements`).
function get_num_elements(
    geometry::CartesianGeometry{manifold_dim},
    patch_id::Int;
    local_object_id::Int=1,
    geometric_dim::Int=manifold_dim,
) where {manifold_dim}
    return prod(get_factor_num_elements(geometry, patch_id, local_object_id, geometric_dim))
end

function get_num_elements(
    geometry::CartesianGeometry{manifold_dim};
    local_object_id::Int=1,
    geometric_dim::Int=manifold_dim,
) where {manifold_dim}
    num_elements = 0
    for patch_id in 1:get_num_patches(geometry)
        num_elements += get_num_elements(
            geometry, patch_id; local_object_id=local_object_id, geometric_dim=geometric_dim
        )
    end
    return num_elements
end

function _num_elements_per_direction(geometry::CartesianGeometry, patch_id::Int)
    return get_factor_num_elements(geometry, patch_id)
end

function get_num_elements_per_patch(geometry::CartesianGeometry)
    return [
        get_num_elements(geometry, patch_id) for patch_id in 1:get_num_patches(geometry)
    ]
end

function get_element_vertices(geometry::CartesianGeometry, element_id::Int)
    factor_element_id, patch_id = get_factor_element_ids(geometry, element_id)
    element_vertices = ntuple(get_manifold_dim(geometry)) do dim
        vertex_1 = get_breakpoint(geometry, patch_id, dim, factor_element_id[dim])
        vertex_2 = get_breakpoint(geometry, patch_id, dim, factor_element_id[dim] + 1)

        return (vertex_1, vertex_2)
    end

    return element_vertices
end

function get_element_lengths(geometry::CartesianGeometry, element_id::Int)
    # Directly compute the element lengths without calling `get_element_vertices`. This
    # avoids the overhead of computing the vertices explicitly.
    factor_element_id, patch_id = get_factor_element_ids(geometry, element_id)
    element_lengths = ntuple(get_manifold_dim(geometry)) do dim
        return get_breakpoint(geometry, patch_id, dim, factor_element_id[dim] + 1) -
               get_breakpoint(geometry, patch_id, dim, factor_element_id[dim])
    end

    return element_lengths
end

function get_element_measure(geometry::CartesianGeometry, element_id::Int)
    return prod(get_element_lengths(geometry, element_id))
end

############################################################################################
#                                Evaluations and derivatives                               #
############################################################################################
function evaluate(
    geometry::CartesianGeometry{manifold_dim},
    element_id::Int,
    xi::Points.AbstractPoints{manifold_dim, T},
) where {manifold_dim, T}
    factor_element_id, patch_id = get_factor_element_ids(geometry, element_id)
    # nitpick: `get_element_lengths` calls `get_factor_element_ids` again, so it is computed
    # twice per evaluation.
    scaling = get_element_lengths(geometry, element_id)
    offset = ntuple(manifold_dim) do dim
        return get_breakpoint(geometry, patch_id, dim, factor_element_id[dim])
    end
    num_points = Points.get_num_points(xi)
    eval = zeros(T, num_points, manifold_dim)
    for (i, point) in enumerate(xi)
        for dim in axes(eval, 2)
            eval[i, dim] += point[dim] * scaling[dim] + offset[dim]
        end
    end

    return eval
end

_scaling_matrix(scaling::Tuple{T}, ::Val{1}) where {T} = SMatrix{1, 1, T, 1}(scaling[1])
_scaling_matrix(scaling::NTuple{2, T}, ::Val{2}) where {T} =
    SMatrix{2, 2, T, 4}(scaling[1], zero(T), zero(T), scaling[2])
_scaling_matrix(scaling::NTuple{3, T}, ::Val{3}) where {T} = SMatrix{3, 3, T, 9}(
    scaling[1],
    zero(T),
    zero(T),
    zero(T),
    scaling[2],
    zero(T),
    zero(T),
    zero(T),
    scaling[3],
)

function jacobian(
    geometry::CartesianGeometry{manifold_dim},
    element_id::Int,
    xi::Points.AbstractPoints{manifold_dim},
) where {manifold_dim}
    # Per point, the jacobian is a diagonal matrix with the cell spacings in each dimension.
    scaling = get_element_lengths(geometry, element_id)
    return [
        _scaling_matrix(scaling, Val(manifold_dim)) for _ in 1:Points.get_num_points(xi)
    ]
end

function hessian(
    geometry::CartesianGeometry{manifold_dim},
    element_id::Int,
    xi::Points.AbstractPoints{manifold_dim},
) where {manifold_dim}
    # The Hessian is zero for Cartesian geometries.
    num_points = Points.get_num_points(xi)
    return [
        ntuple(manifold_dim) do _
            return zeros(SMatrix{manifold_dim, manifold_dim, Points.get_point_type(xi)})
        end for _ in 1:num_points
    ]
end
