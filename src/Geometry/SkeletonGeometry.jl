# issue(non-blocking): the type parameters in the docstring header (`T`, `PG`) don't match
# the 8 type parameters of the struct.
"""
    SkeletonGeometry{manifold_dim, image_dim, num_patches, T, PG} <:
           AbstractGeometry{manifold_dim, image_dim, num_patches}

Contains the geometry of the skeleton of its `parent_geometry`, as well as the `topology`
of the skeleton.

# Fields
- `topology::T`: Skeleton topology, see [`Topology.SkeletonTopology`](@ref).
- `parent_geometry::PG`: The provided geometry of which to obtain the skeleton.

# Constructors
- `SkeletonGeometry(
        parent_geometry::PG
    ) where {
        parent_manifold_dim,
        image_dim,
        parent_num_patches,
        PG <: AbstractGeometry{parent_manifold_dim, image_dim, parent_num_patches},
    }`: General constructor.
"""
# issue(non-blocking): there is no `Base.eltype` for `SkeletonGeometry`, so it falls back to
# `Any` and the default `VT` of `get_vertex_coordinates`/`get_edge_coordinates` will fail
# with `zero(::Any)`. Can we forward it to the parent geometry?
struct SkeletonGeometry{
    manifold_dim,
    image_dim,
    num_patches,
    PT,
    manifold_dim_parent,
    num_patches_parent,
    PTP,
    PG,
} <: AbstractGeometry{manifold_dim, image_dim, num_patches}
    topology::Topology.SkeletonTopology{
        manifold_dim, num_patches, PT, manifold_dim_parent, num_patches_parent, PTP
    }
    parent_geometry::PG

    function SkeletonGeometry(
        parent_geometry::PG
    ) where {
        parent_manifold_dim,
        image_dim,
        num_patches_parent,
        PG <: AbstractGeometry{parent_manifold_dim, image_dim, num_patches_parent},
    }
        manifold_dim = parent_manifold_dim - 1
        topology = Topology.SkeletonTopology(Geometry.get_topology(parent_geometry))
        patch = Topology.get_topological_patch(topology)
        # thought: `num_patches` is a runtime value used as a type parameter, so this
        # constructor is not inferable, right? Also, `ntuple(num_patches)` in
        # `get_num_elements_per_patch` does not unroll for larger meshes with high
        # num_patches, and every mesh size triggers recompilation. Maybe use a function
        # barrier, or drop `num_patches` as a type parameter for skeletons? This goes in the
        # direction of what we discussed, I think. Is this the skeleton instability you
        # mentioned?
        num_patches = Topology.get_num_patches(topology)

        return new{
            manifold_dim,
            image_dim,
            num_patches,
            typeof(patch),
            parent_manifold_dim,
            get_num_patches(parent_geometry),
            typeof(Topology.get_topological_patch(Geometry.get_topology(parent_geometry))),
            PG,
        }(
            topology, parent_geometry
        )
    end
end

# note: skeletons have no `get_element_lengths`, `get_element_measure` or
# `get_element_vertices`, and only support `TensorProductPoints`. Callers that need a
# measure will fail.
function get_parent_geometry(geometry::SkeletonGeometry)
    return geometry.parent_geometry
end

function get_parent_elements(
    geometry::SkeletonGeometry{patch_dim, image_dim, num_patches},
    patch_id::Int,
    local_element_id::Int,
) where {patch_dim, image_dim, num_patches}
    # Get the parents of the patch, i.e., the patches in the parent geometry
    # where the current patch with patch_id lies
    # suggestion(non-blocking): this is called on every `evaluate`/`jacobian`/`hessian`, and
    # `get_patch_parents` recomputes the neighbours (allocating) every time. Since
    # topologies are immutable, the parents could be precomputed in `SkeletonTopology`.
    patch_parents = Topology.get_patch_parents(get_topology(geometry), patch_id)
    num_parents = size(patch_parents, 2)

    parent_elements_ids = Vector{Int}(undef, num_parents)

    # issue(blocking): in 3D, the parents of an interface disagree. Mapping a skeleton
    # element through `get_elements(parent, ..., rotation, orientation)[local_element_id]`
    # and `skeleton_element_to_parent_element_coords` gives different physical points per
    # parent on every shared face, even for two translated Cartesian hexes (local elements 2
    # and 3 come out swapped). 2D is fine. The (rotation, orientation) convention of
    # `get_elements` (transpose + `rotl90`) and of the coordinate map don't seem to match
    # the one defined in `Topology`.
    for k_parent in 1:num_parents
        parent_elements_ids[k_parent] = get_elements(
            get_parent_geometry(geometry),
            patch_parents[1, k_parent],
            patch_parents[2, k_parent],
            patch_dim,
            patch_parents[3, k_parent],
            patch_parents[4, k_parent],
        )[local_element_id]
    end

    return parent_elements_ids, patch_parents
end

function get_parent_elements(
    geometry::SkeletonGeometry{patch_dim, image_dim, num_patches}, element_id::Int
) where {patch_dim, image_dim, num_patches}
    patch_id, local_element_id = get_patch_and_local_element_id(geometry, element_id)

    return get_parent_elements(geometry, patch_id, local_element_id)
end

function get_elements(
    geometry::SkeletonGeometry,
    patch_id::Int,
    local_object_id::Int,
    geometric_dim::Int,
    rotation::Int=0,
    orientation::Int=1,
)
    # chore(blocking): remove this `@show` (and the one below).
    @show patch_id, local_object_id, geometric_dim, rotation, orientation
    position = Topology.id_to_position(
        Topology.get_topological_patch(get_topology(geometry)),
        geometric_dim,
        local_object_id,
    )

    # Compute the element_ids on this patch from the topological position.
    # chore(blocking): remove this `@show`.
    @show position
    num_elements_per_patch = get_num_elements_per_patch(geometry)
    if length(position) == 1
        # 1D
        # issue(blocking): this ignores `patch_id`:
        # `sum(Base.front(num_elements_per_patch))` is always the sum over all but the last
        # patch, and there is no `+ 1`. For a 2×2 single-patch parent, every skeleton patch
        # returns `[6, 7]`. Should be something like
        # `offset = sum(num_elements_per_patch[1:(patch_id - 1)]; init=0)` and
        # `offset .+ (1:n)`.
        starting_element_id = sum(Base.front(num_elements_per_patch))
        if position[1] == -1
            element_ids = [starting_element_id]
        elseif position[1] == 1
            element_ids = [starting_element_id + num_elements_per_patch[patch_id] - 1]
        else
            element_ids = collect(
                starting_element_id:(starting_element_id + num_elements_per_patch[patch_id] - 1),
            )
        end
    end
    # issue(blocking): when `length(position) != 1` (i.e. the skeleton of a 3D parent),
    # `element_ids` is never assigned, so the code below throws an `UndefVarError`. This
    # breaks `get_vertex_coordinates` and plotting of 2D skeletons.
    # chore: remove the commented-out code below.
    # num_elements_per_dim = get_factor_num_elements(geometry, patch_id)
    # mask = ntuple(get_manifold_dim(geometry)) do i
    #     if position[i] == 0
    #         return 1:num_elements_per_dim[i]
    #     elseif position[i] == -1
    #         return 1:1
    #     else
    #         return num_elements_per_dim[i]:num_elements_per_dim[i]
    #     end
    # end
    # cart_elements = CartesianIndices(mask)
    # lin_num_elements = get_lin_num_elements(geometry, patch_id)
    # element_ids = [lin_num_elements[ci] for ci in cart_elements]

    # Compute the corresponding global element_id.
    # offset = 0
    # for i in 1:(patch_id - 1)
    #     offset += get_num_elements(geometry, i)
    # end

    # Drop the dimensions the object is fixed along, so that the result is an array of
    # dimension geometric_dim. These dimensions are indicated by the zeros in the position.
    # dims_to_drop = Tuple(findall(!iszero, position))
    # element_ids = dropdims(element_ids .+ offset; dims=dims_to_drop)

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

function get_num_elements(
    geometry::SkeletonGeometry{manifold_dim, image_dim, num_patches}, patch_id::Int
) where {manifold_dim, image_dim, num_patches}
    # Get the current patch parents, i.e., the patches in the parent geometry that contain
    # the current patch. Since all parents must have the same elements on the current patch
    # of the skeleton, we can just pick any parent patch. We pick the first one.
    parent_patch = Topology.get_patch_parents(get_topology(geometry), patch_id)[:, 1]
    # Now we get the number of elements on the local geometric object of dimension
    # patch_dim that coincides with our current patch, since the current patch must have the
    # same element distribution.
    parent_patch_id = parent_patch[1]
    local_patch_id = parent_patch[2]

    return get_num_elements(
        get_parent_geometry(geometry), parent_patch_id, local_patch_id, manifold_dim
    )
end

function get_num_elements(geometry::SkeletonGeometry)
    return sum(get_num_elements_per_patch(geometry))
end

function get_num_elements_per_patch(
    geometry::SkeletonGeometry{manifold_dim, image_dim, num_patches}
) where {manifold_dim, image_dim, num_patches}
    return ntuple(num_patches) do patch_id
        return get_num_elements(geometry, patch_id)
    end
end

function evaluate(
    geometry::SkeletonGeometry{manifold_dim},
    element_id::Int,
    xi::Points.AbstractPoints{manifold_dim},
) where {manifold_dim}
    parent_element_id, xi_parent, _ = get_parent_element_and_points(
        geometry, element_id, xi
    )

    return evaluate(get_parent_geometry(geometry), parent_element_id, xi_parent)
end

"""
    get_parent_element_and_points(
        geometry::SkeletonGeometry{manifold_dim},
        element_id::Int,
        xi::Points.AbstractPoints{manifold_dim},
    ) where {manifold_dim}

Identify the element of the parent geometry that the skeleton element `element_id` lies on,
and the points `xi` of that skeleton element in the canonical coordinates of the parent
element.

# Returns
- `parent_element_id::Int`: The global element id of the parent element.
- `xi_parent::Points.TensorProductPoints{manifold_dim + 1}`: The points `xi`, in the canonical
    domain of the parent element. The order of the points is that of `xi`.
- `parent_patch_parent::Vector{Int}`: The column of the parent patches matrix of the skeleton
    patch that was used, as `[parent_patch_id, local_object_id, rotation, orientation]`.
"""
function get_parent_element_and_points(
    geometry::SkeletonGeometry{manifold_dim},
    element_id::Int,
    xi::Points.AbstractPoints{manifold_dim},
) where {manifold_dim}
    # Identify the parent elements (i.e., in the parent geometry) so that we
    # know which element to evaluate. Since all parents are the same for the geometry
    # of the skeleton element, we simply choose the first one. Additionally we also collect
    # the rotation information that allow us to know how we should translate evaluation of
    # the skeleton element (the current element) into evaluation of the parent.
    # question: since the first parent is always picked, the orientation of a skeleton
    # element (and thus of any normal computed from its Jacobian) depends on the parent
    # ordering. Is it guaranteed that boundary normals point outward?
    parent_elements_ids, patch_parents = get_parent_elements(geometry, element_id)

    # The local objects of the skeleton are numbered by the patch of the parent topology, so
    # that is the patch the coordinate mapping has to consult.
    parent_patch = Topology.get_topological_patch(
        Topology.get_parent_topology(get_topology(geometry))
    )
    xi_parent = skeleton_element_to_parent_element_coords(
        xi, parent_patch, patch_parents[2, 1], patch_parents[3, 1], patch_parents[4, 1]
    )

    return parent_elements_ids[1], xi_parent, patch_parents[:, 1]
end

"""
    skeleton_to_parent_jacobian(
        parent_patch::Topology.AbstractTensorProductPatch,
        local_geometric_object::Int,
        rotation::Int,
        orientation::Int,
        ::Val{manifold_dim},
    ) where {manifold_dim}

Return the constant `(manifold_dim + 1) × manifold_dim` matrix `T` with entries
`T[i, j] = ∂ξᵢ(parent) / ∂σⱼ(skeleton)`, i.e., the Jacobian of the map that takes the
canonical coordinates of a skeleton element to the canonical coordinates of the parent
element.

The map is affine for every combination of local object, rotation and orientation, so its
Jacobian follows from the images of the corners of the skeleton element. Computing it this
way keeps it consistent with `skeleton_element_to_parent_element_coords` by construction.
"""
function skeleton_to_parent_jacobian(
    parent_patch::Topology.AbstractTensorProductPatch,
    local_geometric_object::Int,
    rotation::Int,
    orientation::Int,
    ::Val{manifold_dim},
) where {manifold_dim}
    corners = Points.TensorProductPoints(ntuple(_ -> [0.0, 1.0], manifold_dim))
    xi_corners = skeleton_element_to_parent_element_coords(
        corners, parent_patch, local_geometric_object, rotation, orientation
    )

    # The first coordinate of the skeleton points runs fastest, so the corner with only
    # coordinate j equal to one is the point 1 + 2^(j - 1).
    origin = collect(xi_corners[1])
    columns = ntuple(Val(manifold_dim)) do j
        return collect(xi_corners[1 + 2 ^ (j - 1)]) .- origin
    end

    # suggestion(non-blocking): `collect` + splatting `Iterators.flatten(columns)...` is not
    # inferable and allocates. Building the `SMatrix` with `ntuple` would avoid both.
    return SMatrix{manifold_dim + 1, manifold_dim, Float64}(Iterators.flatten(columns)...)
end

function jacobian(
    geometry::SkeletonGeometry{manifold_dim},
    element_id::Int,
    xi::Points.AbstractPoints{manifold_dim},
) where {manifold_dim}
    parent_element_id, xi_parent, parent_patch_parent = get_parent_element_and_points(
        geometry, element_id, xi
    )
    parent_patch = Topology.get_topological_patch(
        Topology.get_parent_topology(get_topology(geometry))
    )
    T = skeleton_to_parent_jacobian(
        parent_patch,
        parent_patch_parent[2],
        parent_patch_parent[3],
        parent_patch_parent[4],
        Val(manifold_dim),
    )

    parent_jacobians = jacobian(get_parent_geometry(geometry), parent_element_id, xi_parent)

    return [J * T for J in parent_jacobians]
end

function hessian(
    geometry::SkeletonGeometry{manifold_dim, image_dim},
    element_id::Int,
    xi::Points.AbstractPoints{manifold_dim},
) where {manifold_dim, image_dim}
    parent_element_id, xi_parent, parent_patch_parent = get_parent_element_and_points(
        geometry, element_id, xi
    )
    parent_patch = Topology.get_topological_patch(
        Topology.get_parent_topology(get_topology(geometry))
    )

    # Since the map from the skeleton element to the parent element is affine, with Jacobian `T`
    # (see [`skeleton_to_parent_jacobian`](@ref)), the Hessian of every component of the geometry
    # is `Tᵗ H T`, with `H` the Hessian of that component on the parent element.
    T = skeleton_to_parent_jacobian(
        parent_patch,
        parent_patch_parent[2],
        parent_patch_parent[3],
        parent_patch_parent[4],
        Val(manifold_dim),
    )

    parent_hessians = hessian(get_parent_geometry(geometry), parent_element_id, xi_parent)

    return [
        ntuple(component -> transpose(T) * H[component] * T, Val(image_dim)) for
        H in parent_hessians
    ]
end

# For skeleton edges
function skeleton_element_to_parent_element_coords(
    skeleton_points::P,
    parent_patch::Topology.AbstractTensorProductPatch{2},
    local_geometric_object::Int,
    rotation::Int,
    orientation::Int,
) where {P <: Points.TensorProductPoints{1}}
    manifold_dim = 1
    # Get the constituent points
    skeleton_σ = Points.get_input_points(skeleton_points)

    # Step 1: Apply orientation
    if orientation == -1
        σ = (1.0 .- skeleton_σ[1],)
    elseif orientation == 1
        σ = skeleton_σ
    else
        throw(ArgumentError(LazyString("orientation must be 1 or -1, got ", orientation)))
    end

    # Step 2: Apply rotation
    # no rotation

    # Step 3: Map 1D edge coords to 2D element coords based on local edge
    # The logic here is the following
    # position contains for example (0, 1), this means that in the parent element
    # the skeleton element spans the ξ axis at the position η = 1.
    # Hence, a point (σ,) in the skeleton element (after orientation taken
    # into account) will be evaluated as (σ, 1) in the parent element.
    position = Topology.id_to_position(parent_patch, manifold_dim, local_geometric_object)

    # issue(non-blocking): `Vector{eltype(σ)}` + splatting it into `TensorProductPoints`
    # (below) is not type stable. It also fails for other containers (e.g. `StepRangeLen`,
    # or a `Vector{Float32}` combined with the Float64 constant), since
    # `single_coordinate_of_type` only has two methods. An `ntuple(..., Val(manifold_dim +
    # 1))` would fix both. Same for the face method below.
    constituent_points = Vector{eltype(σ)}(undef, manifold_dim + 1)

    skeleton_position_id = 1
    for position_id in 1:(manifold_dim + 1)
        if position[position_id] == 0
            constituent_points[position_id] = σ[skeleton_position_id]
            skeleton_position_id += 1
        else
            # Rescale to 0 or 1 instead of -1 or 1 as in position
            constituent_points[position_id] = single_coordinate_of_type(
                (position[position_id] + 1.0) / 2.0, eltype(σ)
            )
        end
    end

    # Step 4: Construct new Points of the same type, but evaluatable in parent geometry
    return Points.TensorProductPoints(constituent_points...)
end

# For skeleton faces
function skeleton_element_to_parent_element_coords(
    skeleton_points::P,
    parent_patch::Topology.AbstractTensorProductPatch{3},
    local_geometric_object::Int,
    rotation::Int,
    orientation::Int,
) where {P <: Points.TensorProductPoints{2}}
    manifold_dim = 2

    # Get the constituent points
    skeleton_σ_τ = Points.get_input_points(skeleton_points)

    # Step 1: Apply orientation
    iteration_order_rotation = collect(1:manifold_dim)
    if orientation == -1
        iteration_order_rotation[1], iteration_order_rotation[2] = iteration_order_rotation[2],
        iteration_order_rotation[1]
        σ_τ = (skeleton_σ_τ[2], skeleton_σ_τ[1])
    elseif orientation == 1
        σ_τ = skeleton_σ_τ
    else
        throw(ArgumentError("orientation must be 1 or -1, got $orientation"))
    end

    # Step 2: Apply rotation
    # issue(blocking): in the `rotation == 1` and `rotation == 3` branches, aren't the
    # iteration_order_rotation swaps discarded? Does this need a fix?
    σ_τ = if rotation == 0
        σ_τ
        # No iteration order swap needed
    elseif rotation == 1
        (1.0 .- σ_τ[2], σ_τ[1])
        iteration_order_rotation[1], iteration_order_rotation[2] = iteration_order_rotation[2],
        iteration_order_rotation[1]
    elseif rotation == 2
        (1.0 .- σ_τ[1], 1.0 .- σ_τ[2])
        # No iteration order swap needed
    elseif rotation == 3
        (σ_τ[2], 1.0 .- σ_τ[1])
        iteration_order_rotation[1], iteration_order_rotation[2] = iteration_order_rotation[2],
        iteration_order_rotation[1]
    else
        # typo: should interpolate `$rotation`, not `$orientation`.
        throw(ArgumentError("rotation must be 0, 1, 2, or 3, got $orientation"))
    end

    # Step 3: Map 2D surface coords to 3D element coords based on local face
    # The logic here is the following
    # position contains for example (0, 1, 0), this means that in the parent element
    # the skeleton element spans the ξ and ζ axis at the position η = 1.
    # Hence, a point (σ, τ) in the skeleton element (after rotation and orientation taken
    # into account) will be evaluated as (σ, 1, τ) in the parent element.
    position = Topology.id_to_position(parent_patch, manifold_dim, local_geometric_object)

    # issue(non-blocking): same type instability as in the edge method above.
    constituent_points = Vector{eltype(σ_τ)}(undef, manifold_dim + 1)

    # allocate the memory to store the final iteration order
    iteration_order = zeros(Int, manifold_dim + 1)
    skeleton_position_id = 1
    for position_id in 1:(manifold_dim + 1)
        if position[position_id] == 0
            iteration_order[position_id] = iteration_order_rotation[skeleton_position_id]
            constituent_points[position_id] = σ_τ[skeleton_position_id]
            skeleton_position_id += 1
        else
            iteration_order[position_id] = 3
            # Rescale to 0 or 1 instead of -1 or 1 as in position
            constituent_points[position_id] = single_coordinate_of_type(
                (position[position_id] + 1.0) / 2.0, eltype(σ_τ)
            )
        end
    end

    # Step 4: Construct new Points of the same type, but evaluatable in parent geometry
    return Points.TensorProductPoints(
        constituent_points...; iteration_order=Tuple(iteration_order)
    )
end

function single_coordinate_of_type(
    coordinate::F1, ::Type{LinRange{F2, Int}}
) where {F1 <: AbstractFloat, F2 <: AbstractFloat}
    return LinRange(convert(F2, coordinate), convert(F2, coordinate), 1)
end

function single_coordinate_of_type(coordinate::F, ::Type{Vector{F}}) where {F <: Real}
    return [coordinate]
end
