"""
	TensorProductGeometry{
        manifold_dim, image_dim, num_geometries, PT, TP
	} <: AbstractGeometry{manifold_dim, image_dim}

A geometry built by globally tensoring multiple factor geometries. The resulting
tensor-product geometry has a `manifold_dim` equal to the sum of the factor geometries'
manifold dimensions, which is at most 3.

The interface with `TensorProducts` is done by defining the number of objects of a geometry
as the number of elements; the ids then refer to element ids. See [`TensorProducts`](@ref).

# Constructors
- `TensorProductGeometry(geometries::NTuple{num_geometries, AbstractGeometry})`: The
    topology is the tensor product of the factor topologies.
- `TensorProductGeometry(geometries...)`: Automatically creates the tuple of geometries
    before calling the above constructor.

# Fields
- `topology::Topology.MeshTopology{manifold_dim, PT}`: The
    [`Topology.AbstractTopology`](@ref) connecting the patches.
- `tensor_product::TensorProducts.TensorProduct{TP, num_geometries}`: A
    [`TensorProducts.TensorProduct`](@ref) of the factor geometries.
- `num_elements_per_patch::Vector{Int}`: The number of elements on each patch.

# Type parameters
- `manifold_dim`, `image_dim`: See [`AbstractGeometry`](@ref) for the details.
- `num_geometries`: The number of factor geometries.
- `PT`: Patch type, see [`Topology.AbstractPatch`](@ref) for the details.
- `TP`: Tuple of factor geometries.
"""
struct TensorProductGeometry{manifold_dim, image_dim, num_geometries, PT, TP} <:
       AbstractGeometry{manifold_dim, image_dim}
    topology::Topology.MeshTopology{manifold_dim, PT}
    tensor_product::TensorProducts.TensorProduct{TP, num_geometries}
    num_elements_per_patch::Vector{Int}

    function TensorProductGeometry(
        geometries::G
    ) where {num_geometries, G <: NTuple{num_geometries, AbstractGeometry}}
        topology = Topology.tensor_product_topology(map(get_topology, geometries))
        tensor_product = TensorProduct(geometries)
        manifold_dim = sum(get_manifold_dim, geometries)
        image_dim = sum(get_image_dim, geometries)
        num_patches = prod(get_num_patches, geometries)

        # The iteration over elements also works in the multi-patch case due to the (global)
        # tensor-product structure. However, to make it compatible with other multi -patch
        # functions, an efficient get_num_elements_per_patch is needed. This is easily and
        # efficiently done once here and then stored.
        factor_num_patches = map(get_num_patches, geometries)
        cart_num_patches = CartesianIndices(factor_num_patches)
        num_elements_per_patch = [
            prod(map(get_num_elements, geometries, Tuple(cart_num_patches[patch_id]))) for
            patch_id in 1:num_patches
        ]

        if manifold_dim != Topology.get_manifold_dim(topology)
            throw(
                ArgumentError(
                    LazyString(
                        "The given topology does not have the same manifold_dim (",
                        Topology.get_manifold_dim(topology),
                        ") as the sum of the manifold_dims of the input geometries (",
                        manifold_dim,
                        ").",
                    ),
                ),
            )
        end
        if num_patches != Topology.get_num_patches(topology)
            throw(
                ArgumentError(
                    LazyString(
                        "The given topology does not have the same number of patches (",
                        Topology.get_num_patches(topology),
                        ") as the product of the number of patches of the input ",
                        "geometries (",
                        num_patches,
                        ").",
                    ),
                ),
            )
        end

        return new{
            manifold_dim,
            image_dim,
            num_geometries,
            Topology.get_patch_type(topology),
            typeof(geometries),
        }(
            topology, tensor_product, num_elements_per_patch
        )
    end
end

TensorProductGeometry(geometries...) = TensorProductGeometry(geometries)

############################################################################################
#                                        Equality                                          #
############################################################################################
function Base.hash(geometry::TensorProductGeometry, h::UInt)
    h = hash(get_topology(geometry), h)
    h = hash(get_tensor_product(geometry), h)
    return hash(get_num_elements_per_patch(geometry), h)
end

function Base.:(==)(a::TensorProductGeometry, b::TensorProductGeometry)
    return get_topology(a) == get_topology(b) &&
           get_tensor_product(a) == get_tensor_product(b) &&
           get_num_elements_per_patch(a) == get_num_elements_per_patch(b)
end

function Base.eltype(
    ::Type{TensorProductGeometry{manifold_dim, image_dim, num_geometries, PT, TP}}
) where {manifold_dim, image_dim, num_geometries, PT, TP <: Tuple}
    # The factors may have different element types, so promote them.
    return promote_type(map(eltype, fieldtypes(TP))...)
end

get_tensor_product(geometry::TensorProductGeometry) = geometry.tensor_product

function get_elements(
    geometry::TensorProductGeometry,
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
    # The elements of a patch are numbered lexicographically, as for a CartesianGeometry.
    lin_num_elements = LinearIndices(num_elements_per_dim)
    element_ids = [lin_num_elements[ci] for ci in cart_elements]

    # Compute the corresponding global element_id.
    offset = 0
    for i in 1:(patch_id - 1)
        offset += get_num_elements(geometry, i)
    end

    # Drop the dimensions the object is fixed along, so that the result is an array of
    # dimension geometric_dim. These dimensions are indicated by the zeros in the position.
    # issue(non-blocking): same as `CartesianGeometry.get_elements`: the runtime `dims` in
    # `dropdims` and the `transpose`/`rotl90` make this infer as `Any`.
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

function get_factor_num_elements(
    geometry::TensorProductGeometry{manifold_dim},
    patch_id::Int,
    local_object_id::Int=1,
    geometric_dim::Int=manifold_dim,
) where {manifold_dim}
    # As for a CartesianGeometry, count the elements per manifold direction (not per
    # factor, which differs as soon as a factor is not one-dimensional).
    num_elements_per_dimension = _num_elements_per_direction(geometry, patch_id)

    if geometric_dim == manifold_dim && local_object_id == 1
        return num_elements_per_dimension
    else
        position = Topology.id_to_position(
            Topology.get_topological_patch(get_topology(geometry)),
            geometric_dim,
            local_object_id,
        )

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

"""
    _num_elements_per_direction(geometry::AbstractGeometry, patch_id::Int)

Return the number of elements of patch `patch_id` of `geometry` along each of its manifold
directions.

For a general geometry, these are the numbers of elements on the edges of the patch that
start at its first vertex. For a tensor-product geometry, they are the concatenation of the
numbers of its factors, whose directions it inherits in order.
"""
function _num_elements_per_direction(
    geometry::AbstractGeometry{manifold_dim}, patch_id::Int
) where {manifold_dim}
    manifold_dim == 1 && return (get_num_elements(geometry, patch_id),)

    patch = Topology.get_topological_patch(get_topology(geometry))
    return ntuple(Val(manifold_dim)) do direction
        position = ntuple(dim -> dim == direction ? 0 : -1, Val(manifold_dim))
        edge_id = Topology.position_to_id(patch, position)
        return get_num_elements(geometry, patch_id, edge_id, 1)
    end
end

function _num_elements_per_direction(geometry::TensorProductGeometry, patch_id::Int)
    factors = get_factor_geometries(geometry)
    factor_patch_ids = Tuple(CartesianIndices(map(get_num_patches, factors))[patch_id])
    factor_num_elements = map(_num_elements_per_direction, factors, factor_patch_ids)

    return merge_tuples(factor_num_elements...)
end

function get_num_elements(geometry::TensorProductGeometry)
    #=
    The `TensorProducts` module already implements a `get_num_objects` by checking the size
    of the `CartesianIndices` iterator.
    However, `TensorProducts` needs to call `get_num_objects` on the factor geometries,
    which is why there is also a
    `TensorProducts.get_num_objects(geometry::AbstractGeometry)`.
    =#
    return TensorProducts.get_num_objects(get_tensor_product(geometry))
end

"""
    get_cart_num_elements(geometry::TensorProductGeometry)

Return a `CartesianIndices` iterator over the number of elements in `geometry`.
"""
function get_cart_num_elements(geometry::TensorProductGeometry)
    # issue(blocking): `get_cart_num_elements`/`get_lin_num_elements` use the global
    # `TensorProducts` numbering, while `get_factor_element_ids` (below) now numbers the
    # elements patch by patch. With a multi-patch factor these disagree, e.g. for a 2-patch
    # line x a 3-element line, element 3 maps to factor ids `(1, 2)` in one numbering and to
    # `(3, 1)` in the other. `TensorProductSpace.get_support` and the two-scale relations
    # use these, while evaluation uses `get_factor_element_ids`, so supports may be wrong.
    # Which one should be used now?
    return TensorProducts.get_cart_ids(get_tensor_product(geometry))
end

"""
    get_lin_num_elements(geometry::TensorProductGeometry)

Return a `LinearIndices` iterator over the number of elements in `geometry`.
"""
function get_lin_num_elements(geometry::TensorProductGeometry)
    return TensorProducts.get_lin_ids(get_tensor_product(geometry))
end

function get_num_geometries(
    ::TensorProductGeometry{manifold_dim, image_dim, num_geometries}
) where {manifold_dim, image_dim, num_geometries}
    return num_geometries
end

TensorProducts.get_factors(geometry::TensorProductGeometry) =
    get_factor_geometries(geometry)

# issue(non-blocking): `get_factor_element_ids` now returns `(ids, patch_id)`, so this no
# longer satisfies what `TensorProducts.get_factor_ids` expects (just the ids).
function TensorProducts.get_factor_ids(geometry::TensorProductGeometry, element_id::Int)
    # first to remove patch id
    return first(get_factor_element_ids(geometry, element_id))
end

TensorProducts.get_lin_ids(geometry::TensorProductGeometry) = get_lin_num_elements(geometry)

"""
    get_factor_geometries(geometry::TensorProductGeometry)

Return a tuple with all the factor geometries tensored in `geometry`.
"""
function get_factor_geometries(geometry::TensorProductGeometry)
    return TensorProducts.get_factors(get_tensor_product(geometry))
end

"""
    get_factor_num_elements(geometry::TensorProductGeometry)

Return the number of elements in the factor geometries.
"""
function get_factor_num_elements(geometry::TensorProductGeometry)
    return TensorProducts.get_factor_num_objects(get_tensor_product(geometry))
end

function get_factor_element_ids(geometry::TensorProductGeometry, element_id::Int)
    patch_id, local_element_id = get_patch_and_local_element_id(geometry, element_id)
    factors = get_factor_geometries(geometry)
    factor_patch_ids = Tuple(CartesianIndices(map(get_num_patches, factors))[patch_id])

    # The elements of a patch are numbered lexicographically, so the factor element ids
    # follow from the number of elements of each factor patch.
    factor_num_elements = map(get_num_elements, factors, factor_patch_ids)
    local_factor_ids = Tuple(CartesianIndices(factor_num_elements)[local_element_id])

    # The factor geometries number their elements globally, so add the number of
    # elements in their preceding patches.
    offsets = map(_get_element_offset, factors, factor_patch_ids)

    return local_factor_ids .+ offsets, patch_id
end

function _get_element_offset(geometry::AbstractGeometry, patch_id)
    offset = 0
    for i in 1:(patch_id - 1)
        offset += get_num_elements(geometry, i)
    end

    return offset
end

"""
    get_factor_manifold_dims(geometry::TensorProductGeometry)

Return the manifold dimension of the factor geometries.
"""
function get_factor_manifold_dims(geometry::TensorProductGeometry)
    return TensorProducts.mapfactors(get_manifold_dim, get_tensor_product(geometry))
end

"""
    get_factor_image_dims(geometry::TensorProductGeometry)

Return the image dimension of the factor geometries.
"""
function get_factor_image_dims(geometry::TensorProductGeometry)
    return TensorProducts.mapfactors(get_image_dim, get_tensor_product(geometry))
end

"""
    get_factor_num_patches(geometry::TensorProductGeometry)

Return the number of patches of the factor geometries.
"""
function get_factor_num_patches(geometry::TensorProductGeometry)
    return TensorProducts.mapfactors(get_num_patches, get_tensor_product(geometry))
end

function get_factor_manifold_indices(geometry::TensorProductGeometry)
    factor_manifold_dims = get_factor_manifold_dims(geometry)
    cum_factor_manifold_dim = (0, cumsum(factor_manifold_dims)...)
    factor_manifold_indices = ntuple(
        geometry -> ntuple(
            i -> cum_factor_manifold_dim[geometry] + i, factor_manifold_dims[geometry]
        ),
        get_num_geometries(geometry),
    )

    return factor_manifold_indices
end

"""
    get_factor_image_indices(geometry::TensorProductGeometry)

See [`get_factor_manifold_indices`](@ref).
"""
function get_factor_image_indices(geometry::TensorProductGeometry)
    factor_image_dims = get_factor_image_dims(geometry)
    cum_factor_image_dim = (0, cumsum(factor_image_dims)...)
    factor_image_indices = ntuple(
        geometry ->
            ntuple(i -> cum_factor_image_dim[geometry] + i, factor_image_dims[geometry]),
        get_num_geometries(geometry),
    )

    return factor_image_indices
end

function get_factor_element_vertices(geometry::TensorProductGeometry, element_id::Int)
    factor_ids, _ = get_factor_element_ids(geometry, element_id)
    return map(get_element_vertices, get_factor_geometries(geometry), factor_ids)
end

function get_factor_element_lengths(geometry::TensorProductGeometry, element_id::Int)
    factor_ids, _ = get_factor_element_ids(geometry, element_id)
    return map(get_element_lengths, get_factor_geometries(geometry), factor_ids)
end

function get_factor_evaluation_points(
    geometry::TensorProductGeometry{manifold_dim, image_dim, num_geometries}, xi::P
) where {manifold_dim, image_dim, num_geometries, P <: Points.AbstractPoints{manifold_dim}}
    factor_manifold_indices = get_factor_manifold_indices(geometry)
    input_points = Points.get_input_points(xi)
    constructor = Base.typename(P).wrapper
    factor_xi = ntuple(num_geometries) do geo
        factor_indices = factor_manifold_indices[geo]
        factor_range = factor_indices[1]:factor_indices[end]

        return constructor(input_points[factor_range])
    end

    return factor_xi
end

function get_factor_evaluations(
    geometry::TensorProductGeometry{manifold_dim},
    element_id::Int,
    xi::Points.AbstractPoints{manifold_dim},
) where {manifold_dim}
    factor_geometries = get_factor_geometries(geometry)
    factor_element_ids, _ = get_factor_element_ids(geometry, element_id)
    factor_xi = get_factor_evaluation_points(geometry, xi)

    return map(evaluate, factor_geometries, factor_element_ids, factor_xi)
end

function get_factor_jacobians(
    geometry::TensorProductGeometry{manifold_dim},
    element_id::Int,
    xi::Points.AbstractPoints{manifold_dim},
) where {manifold_dim}
    factor_geometries = get_factor_geometries(geometry)
    factor_element_ids, _ = get_factor_element_ids(geometry, element_id)
    factor_xi = get_factor_evaluation_points(geometry, xi)

    return map(jacobian, factor_geometries, factor_element_ids, factor_xi)
end

function get_factor_hessians(
    geometry::TensorProductGeometry{manifold_dim},
    element_id::Int,
    xi::Points.AbstractPoints{manifold_dim},
) where {manifold_dim}
    factor_geometries = get_factor_geometries(geometry)
    factor_element_ids, _ = get_factor_element_ids(geometry, element_id)
    factor_xi = get_factor_evaluation_points(geometry, xi)

    return map(hessian, factor_geometries, factor_element_ids, factor_xi)
end

function get_element_vertices(geometry::TensorProductGeometry, element_id::Int)
    factor_element_vertices = get_factor_element_vertices(geometry, element_id)
    factor_manifold_dim = get_factor_manifold_dims(geometry)
    cum_factor_manifold_dim = (0, cumsum(factor_manifold_dim)...)
    element_vertices = ntuple(get_manifold_dim(geometry)) do dim
        factor_geometry_id = findfirst(
            cum_manifold_dim -> dim ≤ cum_manifold_dim, cum_factor_manifold_dim[2:end]
        )
        factor_dim_id = dim - cum_factor_manifold_dim[factor_geometry_id]

        return factor_element_vertices[factor_geometry_id][factor_dim_id]
    end

    return element_vertices
end

function get_element_lengths(geometry::TensorProductGeometry, element_id::Int)
    factor_element_lengths = get_factor_element_lengths(geometry, element_id)
    factor_manifold_dim = get_factor_manifold_dims(geometry)
    cum_factor_manifold_dim = (0, cumsum(factor_manifold_dim)...)
    element_lengths = ntuple(Val(get_manifold_dim(geometry))) do dim
        factor_geometry_id = findfirst(
            cum_manifold_dim -> dim ≤ cum_manifold_dim, cum_factor_manifold_dim[2:end]
        )
        factor_dim_id = dim - cum_factor_manifold_dim[factor_geometry_id]

        return factor_element_lengths[factor_geometry_id][factor_dim_id]
    end

    return element_lengths
end

function get_element_measure(geometry::TensorProductGeometry, element_id::Int)
    return prod(get_element_lengths(geometry, element_id))
end

# Evaluations and derivatives.
function evaluate(
    geometry::TensorProductGeometry{manifold_dim, image_dim, num_geometries},
    element_id::Int,
    xi::Points.TensorProductPoints{manifold_dim},
) where {manifold_dim, image_dim, num_geometries}
    factor_evaluations = get_factor_evaluations(geometry, element_id, xi)
    factor_eval_points = get_factor_evaluation_points(geometry, xi)
    num_points = Points.get_num_points(xi)
    # nitpick: hard-coded `Float64` (also in the methods below).
    eval = zeros(num_points, image_dim)
    factor_image_indices = get_factor_image_indices(geometry)
    factor_num_points = map(Points.get_num_points, factor_eval_points)
    cart_num_points = CartesianIndices(factor_num_points)
    # issue(blocking): this loops over `CartesianIndices` in the default order and ignores
    # the `iteration_order` of `xi`, which `CartesianGeometry` does respect.
    # `SkeletonGeometry` relies on `iteration_order` for 3D faces with orientation -1 or
    # rotation 1/3, so skeletons of 3D tensor-product parents return points in the wrong
    # order. Same for `jacobian` and `hessian` below.
    for geo_id in 1:num_geometries
        factor_image_range =
            factor_image_indices[geo_id][1]:factor_image_indices[geo_id][end]
        for point in axes(eval, 1)
            eval[point, factor_image_range] .= @view factor_evaluations[geo_id][
                cart_num_points[point][geo_id], :,
            ]
        end
    end

    return eval
end

function evaluate(
    geometry::TensorProductGeometry{manifold_dim, image_dim, num_geometries},
    element_id::Int,
    xi::Points.AbstractPoints{manifold_dim},
) where {manifold_dim, image_dim, num_geometries}
    factor_evaluations = get_factor_evaluations(geometry, element_id, xi)
    num_points = Points.get_num_points(xi)
    eval = zeros(num_points, image_dim)
    factor_image_indices = get_factor_image_indices(geometry)
    for geo_id in 1:num_geometries
        factor_image_range =
            factor_image_indices[geo_id][1]:factor_image_indices[geo_id][end]
        for point in axes(eval, 1)
            eval[point, factor_image_range] .= @view factor_evaluations[geo_id][point, :]
        end
    end

    return eval
end

# Block-diagonal concatenation of statically sized matrices. Note that `hcat` and `vcat` are
# used instead of hvcat since the latter is not specialised for StaticArrays.
_blockdiag(a::SMatrix) = a
# issue(non-blocking): this requires all factor Jacobians to have the same eltype, so
# `jacobian` of a tensor product of an `Int` and a `Float64` `CartesianGeometry` throws a
# `MethodError`. Promoting first would fix it. The tests use such mixed factors, but only
# check the vertex coordinates.
function _blockdiag(a::SMatrix{ra, ca, T}, b::SMatrix{rb, cb, T}) where {ra, ca, rb, cb, T}
    return hcat(vcat(a, zeros(SMatrix{rb, ca, T})), vcat(zeros(SMatrix{ra, cb, T}), b))
end
function _blockdiag(
    a::SMatrix{ra, ca, T}, b::SMatrix{rb, cb, T}, c::SMatrix{rc, cc, T}
) where {ra, ca, rb, cb, rc, cc, T}
    return hcat(
        vcat(a, zeros(SMatrix{rb, ca, T}), zeros(SMatrix{rc, ca, T})),
        vcat(zeros(SMatrix{ra, cb, T}), b, zeros(SMatrix{rc, cb, T})),
        vcat(zeros(SMatrix{ra, cc, T}), zeros(SMatrix{rb, cc, T}), c),
    )
end

function jacobian(
    geometry::TensorProductGeometry{manifold_dim, image_dim},
    element_id::Int,
    xi::Points.TensorProductPoints{manifold_dim},
) where {manifold_dim, image_dim}
    factor_jacobians = get_factor_jacobians(geometry, element_id, xi)
    factor_eval_points = get_factor_evaluation_points(geometry, xi)
    cart_num_points = CartesianIndices(map(Points.get_num_points, factor_eval_points))

    J = Vector{SMatrix{image_dim, manifold_dim, Float64, image_dim * manifold_dim}}(
        undef, length(cart_num_points)
    )
    for (point, point_ids) in enumerate(cart_num_points)
        # The Jacobian of the tensor product is the block-diagonal matrix of the factor
        # Jacobians.
        J[point] = _blockdiag(map(getindex, factor_jacobians, Tuple(point_ids))...)
    end

    return J
end

function jacobian(
    geometry::TensorProductGeometry{manifold_dim, image_dim, num_geometries},
    element_id::Int,
    xi::Points.AbstractPoints{manifold_dim},
) where {manifold_dim, image_dim, num_geometries}
    factor_jacobians = get_factor_jacobians(geometry, element_id, xi)

    num_eval_points = Points.get_num_points(xi)
    J = Vector{SMatrix{image_dim, manifold_dim, Float64, image_dim * manifold_dim}}(
        undef, num_eval_points
    )
    # issue(blocking, pre-existing): `ntuple(i -> i, ...)` indexes factor `j` at point
    # `j`, so every point gets the same Jacobian. Should be `map(J -> J[point],
    # factor_jacobians)`. The reference data in `TensorProductGeometryTests.jl` stored this
    # bug, so we should update it.
    for point in eachindex(J)
        J[point] = _blockdiag(
            map(getindex, factor_jacobians, ntuple(i -> i, Val(num_geometries)))...
        )
    end

    return J
end

function hessian(
    geometry::TensorProductGeometry{manifold_dim, image_dim},
    element_id::Int,
    xi::Points.TensorProductPoints{manifold_dim},
) where {manifold_dim, image_dim}
    factor_hessians = get_factor_hessians(geometry, element_id, xi)
    factor_eval_points = get_factor_evaluation_points(geometry, xi)
    cart_num_points = CartesianIndices(map(Points.get_num_points, factor_eval_points))

    return [
        _hessian_per_point(map(getindex, factor_hessians, Tuple(point_ids))) for
        point_ids in vec(cart_num_points)
    ]
end

function hessian(
    geometry::TensorProductGeometry{manifold_dim, image_dim, num_geometries},
    element_id::Int,
    xi::Points.AbstractPoints{manifold_dim},
) where {manifold_dim, image_dim, num_geometries}
    factor_hessians = get_factor_hessians(geometry, element_id, xi)

    num_eval_points = Points.get_num_points(xi)

    # issue(non-blocking, pre-existing): same as `jacobian` above: every point gets the
    # same Hessian.
    return [
        _hessian_per_point(
            map(getindex, factor_hessians, ntuple(i -> i, Val(num_geometries)))
        ) for _ in 1:num_eval_points
    ]
end

"""
    _hessian_per_point(factor_hessians_per_point::Tuple)

Return the Hessians of all the image components of a tensor-product geometry at one point,
given the Hessians of the factor geometries at that point. `factor_hessians_per_point` has
one entry per factor, which is the tuple with a Hessian for each of its image components.
The Hessian of an image component of the tensor product is zero, except in the block of the
factor to which that component belongs.
"""
function _hessian_per_point(factor_hessians_per_point::Tuple)
    zero_blocks = map(hessians -> zero(first(hessians)), factor_hessians_per_point)
    return _hessian_per_point((), factor_hessians_per_point, zero_blocks)
end

# Recursion over the factors. `zero_blocks_before` are the zero blocks of the factors that
# were already handled, and `zero_blocks` those of the factors that are still to do, the
# first of which is the factor that is currently handled.
_hessian_per_point(::Tuple, ::Tuple{}, ::Tuple{}) = ()
function _hessian_per_point(zero_blocks_before::Tuple, hessians::Tuple, zero_blocks::Tuple)
    zero_blocks_after = Base.tail(zero_blocks)
    factor_component_hessians = map(
        hessian -> _blockdiag(zero_blocks_before..., hessian, zero_blocks_after...),
        first(hessians),
    )

    return (
        factor_component_hessians...,
        _hessian_per_point(
            (zero_blocks_before..., first(zero_blocks)),
            Base.tail(hessians),
            zero_blocks_after,
        )...,
    )
end
