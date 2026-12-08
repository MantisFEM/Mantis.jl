"""
    TensorProductPoints{manifold_dim, T, TP} <: AbstractPoints{manifold_dim, T}

Represents a set of points tensored from `manifold_dim` lists of uni-dimensional points.

See also: [`TensorProducts.TensorProduct`](@ref).

# Constructors
- `TensorProductPoints(
        input_points::Vararg{AbstractVector{<:Number}, manifold_dim};
        iteration_order::NTuple{manifold_dim, Int}=ntuple(k -> k, manifold_dim),
    ) where {manifold_dim}`: General constructor. Performs validity checks on the given
    points and iteration order.
- `TensorProductPoints(input_points::Tuple; kwargs...)`: Convenience constructor that will
    splat the given tuple and keyword arguments.

# Fields
- `tensor_product::TensorProduct{TP, manifold_dim}`: The set of points per manifold
    dimension.
- `iteration_order::NTuple{manifold_dim, Int}`: Used to determine the iteration order over
    the tensored points. If the `k`-th entry has value `i`, then dimension `k` will be the
    `i`-th fastest changing index.
- `permuted_cart_num_points::CartesianIndices{
        manifold_dim, NTuple{manifold_dim, Base.OneTo{Int}}
    }`: A permuted version of tensored points, as given by `iteration_order`.

# Examples
```jldoctest
julia> using Mantis

julia> points = Points.TensorProductPoints([1,2], [1,2,3]; iteration_order=(1, 2));

julia> for point in points
           println(point)
       end
(1, 1)
(2, 1)
(1, 2)
(2, 2)
(1, 3)
(2, 3)

julia> points = Points.TensorProductPoints([1,2], [1,2,3]; iteration_order=(2, 1));

julia> for point in points
           println(point)
       end
(1, 1)
(1, 2)
(1, 3)
(2, 1)
(2, 2)
(2, 3)
```
"""
struct TensorProductPoints{manifold_dim, T, TP} <: AbstractPoints{manifold_dim, T}
    tensor_product::TensorProduct{TP, manifold_dim}
    iteration_order::NTuple{manifold_dim, Int}
    permuted_cart_num_points::CartesianIndices{
        manifold_dim, NTuple{manifold_dim, Base.OneTo{Int}}
    }

    function TensorProductPoints(
        input_points::Vararg{AbstractVector{<:Number}, manifold_dim};
        iteration_order::NTuple{manifold_dim, Int}=ntuple(k -> k, manifold_dim),
    ) where {manifold_dim}
        _construction_checks(input_points)

        if any(i -> i < 1 || i > manifold_dim, iteration_order)
            return throw(
                ArgumentError(
                    LazyString(
                        "The iteration order must range from 1 to ",
                        manifold_dim,
                        ". Got ",
                        iteration_order,
                    ),
                ),
            )
        end

        if !(allunique(iteration_order))
            return throw(
                ArgumentError(
                    LazyString(
                        "The iteration order must contain only unique entries. Got ",
                        iteration_order,
                    ),
                ),
            )
        end

        input_num_points = map(length, input_points)
        types = map(eltype, input_points)
        T = promote_type(types...)
        promoted_points = ntuple(manifold_dim) do k
            if types[k] != T
                return convert.(T, input_points[k])
            end

            return input_points[k]
        end

        tensor_product = TensorProducts.TensorProduct(promoted_points)
        inv_iteration_order = invperm(iteration_order)
        permuted_cart_num_points = CartesianIndices(
            ntuple(dim -> input_num_points[inv_iteration_order[dim]], manifold_dim)
        )

        return new{manifold_dim, T, typeof(promoted_points)}(
            tensor_product, iteration_order, permuted_cart_num_points
        )
    end
end

function TensorProductPoints(input_points::Tuple; kwargs...)
    return TensorProductPoints(input_points...; kwargs...)
end

get_tensor_product(points::TensorProductPoints) = points.tensor_product

"""
    get_factor_points(points::TensorProductPoints)

Equivalent to [`get_input_points`](@ref), but provides a consistent interface with
[`TensorProducts`](@ref).
"""
get_factor_points(points::TensorProductPoints) = get_input_points(points)

"""
    get_cart_num_points(points::TensorProductPoints)

Return the `CartesianIndices` used to convert from linear to cartesian indexing.
"""
function get_cart_num_points(points::TensorProductPoints)
    return TensorProducts.get_cart_ids(get_tensor_product(points))
end

function get_num_points(points::TensorProductPoints)
    return TensorProducts.get_num_objects(get_tensor_product(points))
end

"""
    get_lin_num_points(points::TensorProductPoints)

Returns the `LinearIndices` used to convert from cartesian to linear indexing.
"""
function get_lin_num_points(points::TensorProductPoints)
    return TensorProducts.get_lin_ids(get_tensor_product(points))
end

function get_input_points(points::TensorProductPoints)
    return TensorProducts.get_factors(get_tensor_product(points))
end

"""
	get_iteration_order(points::TensorProductPoints)

Returns the `iteration_order` order used to index `points`.
"""
get_iteration_order(points::TensorProductPoints) = points.iteration_order

"""
	get_permuted_cart_num_points(points::TensorProductPoints)

Returns the permuted tensored points used to index `points`, as given by iteration order.
"""
get_permuted_cart_num_points(points::TensorProductPoints) = points.permuted_cart_num_points

"""
    get_factor_num_points(points::TensorProductPoints)

Returns the number of input points per manifold dimension.
"""
get_factor_num_points(points::TensorProductPoints) = map(length, get_input_points(points))

function Base.getindex(
    points::TensorProductPoints{manifold_dim}, i::Int
) where {manifold_dim}
    unordered_point = get_permuted_cart_num_points(points)[i]
    iteration_order = get_iteration_order(points)
    ordered_point = ntuple(dim -> unordered_point[iteration_order[dim]], manifold_dim)

    return getindex(points, ordered_point)
end

function Base.getindex(
    points::TensorProductPoints{manifold_dim},
    i::Union{NTuple{manifold_dim}, CartesianIndex{manifold_dim}},
) where {manifold_dim}
    input_points = get_input_points(points)

    return ntuple(dim -> input_points[dim][i[dim]], manifold_dim)
end

# issue(non-blocking): missing docstring.
function get_canonical_points(
    topology::Topology.AbstractTopology{manifold_dim},
    local_object_id::Int,
    geometric_dim::Int,
    points_per_dim::Int=5,
    ::Type{T}=Float64,
) where {manifold_dim, T}
    # chore: remove the commented-out debug code (also below).
    # global_object_id = Topology.get_global_id(
    #     topology, patch_id, local_object_id, geometric_dim
    # )
    # shifts = Topology._cyclic_position(
    #     global_object_id, topology[manifold_dim + 1, 1][patch_id]
    # )
    # @show local_object_id
    # @show shifts
    # if shifts+1 != local_object_id
    #     num_vertices = 1:Topology.get_local_size(topology, geometric_dim + 1)
    #     @show num_vertices
    #     shifted_local_ids = circshift(num_vertices, shifts)
    #     @show shifted_local_ids
    #     new_local_id = findfirst(==(local_object_id), shifted_local_ids)
    #     @show new_local_id
    # else
    #     new_local_id = local_object_id
    # end

    # iteration_order = circshift(ntuple(k -> k, manifold_dim), shifts)
    patch = Topology.get_topological_patch(topology)
    position = Topology.id_to_position(patch, geometric_dim, local_object_id)
    # @show position
    # nitpick: `ntuple(Topology.get_manifold_dim(topology))` relies on constant propagation;
    # `ntuple(..., Val(manifold_dim))` is safer, since `manifold_dim` is already a type
    # parameter.
    return TensorProductPoints(
        ntuple(Topology.get_manifold_dim(topology)) do i
            if position[i] == 1
                return LinRange(one(T), one(T), 1)
            elseif position[i] == -1
                return LinRange(zero(T), zero(T), 1)
            else
                return LinRange(zero(T), one(T), points_per_dim)
            end
        end;
        # iteration_order=iteration_order,
    )
end
