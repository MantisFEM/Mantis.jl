"""
    UnstructuredGeometry{manifold_dim, image_dim, PT, GT} <:
        AbstractGeometry{manifold_dim, image_dim}

A geometry consisting of multiple patches, each with its own geometry.

!!! warning "Avoid heterogeneous inputs."
    While the constructors allow different types of geometries, it is strongly recommended
    to use only a few different types. Failing to do so can cause type instabilities and
    therefore a significant performance penalty.

# Fields
- `topology::T`: A [`Topology.AbstractTopology`](@ref) specifying how the patches connect.
- `geometry_per_patch::GT`: The geometries for each patch.
- `num_elements::Int`: The total number of elements in the geometry.
(typo: elments -> elements)
- `num_elements_per_patch::Vector{Int}`: The number of elments per patch.
"""
struct UnstructuredGeometry{manifold_dim, image_dim, PT} <:
       AbstractGeometry{manifold_dim, image_dim}
    topology::Topology.MeshTopology{manifold_dim, PT}
    geometry_per_patch::Vector{AbstractGeometry{manifold_dim, image_dim}}
    num_elements::Int
    num_elements_per_patch::Vector{Int}

    function UnstructuredGeometry(
        geometry_per_patch::Tuple, topology::Topology.MeshTopology{manifold_dim, PT}
    ) where {manifold_dim, PT}
        return UnstructuredGeometry([geometry_per_patch...], topology)
    end
    function UnstructuredGeometry(
        geometry_per_patch::Vector{<:AbstractGeometry{manifold_dim, image_dim}},
        topology::Topology.MeshTopology{manifold_dim, PT},
    ) where {manifold_dim, image_dim, PT}
        for patch_id in eachindex(geometry_per_patch)
            if get_num_patches(geometry_per_patch[patch_id]) > 1
                throw(ArgumentError("Patch-wise geometries can only have 1 patch."))
            end
        end
        if length(geometry_per_patch) != Topology.get_num_patches(topology)
            throw(ArgumentError("Mismatched number of patches"))
        end
        num_elements_per_patch = [get_num_elements(geo_i) for geo_i in geometry_per_patch]
        num_elements = sum(num_elements_per_patch)

        return new{manifold_dim, image_dim, PT}(
            topology, geometry_per_patch, num_elements, num_elements_per_patch
        )
    end

    # Single patch constructor, which can inherit the underlying topology.
    function UnstructuredGeometry(
        geometry_per_patch::GT
    ) where {
        manifold_dim, image_dim, GT <: NTuple{1, AbstractGeometry{manifold_dim, image_dim}}
    }
        return UnstructuredGeometry(
            [geometry_per_patch...], get_topology(geometry_per_patch[1])
        )
    end
end

function Base.eltype(
    ::Type{UnstructuredGeometry{manifold_dim, image_dim, PT}}
) where {manifold_dim, image_dim, PT}
    # Patches may be of different types, so promote the element types of all of them.
    return Float64
end

############################################################################################
#                                         Getters                                          #
############################################################################################

get_geometry_per_patch(geometry::UnstructuredGeometry) = geometry.geometry_per_patch

function get_geometry(geometry::UnstructuredGeometry, patch_id::Int)
    return geometry.geometry_per_patch[patch_id]
end

# issue(blocking): there is no method with `rotation` and `orientation`, so
# `SkeletonGeometry(UnstructuredGeometry(...))` throws a `MethodError` on evaluation. This
# probably also affects `FEGeometry`s built on GTB-spline spaces, which forward 6 arguments.
function get_elements(
    geometry::UnstructuredGeometry, patch_id, local_object_id, geometric_dim
)
    element_ids = get_elements(
        get_geometry(geometry, patch_id), 1, local_object_id, geometric_dim
    )
    # Since the base geometries are stored as a tuple, we always need to offset here to get
    # the global ids.
    offset = 0
    for i in 1:(patch_id - 1)
        offset += get_num_elements(geometry, i)
    end

    return element_ids .+ offset
end

# Getters for numbers, sizes, shapes, lengths, etc.
function get_element_lengths(geometry::UnstructuredGeometry, element_id::Int)
    patch_id, local_element_id = get_patch_and_local_element_id(geometry, element_id)
    return get_element_lengths(get_geometry(geometry, patch_id), local_element_id)
end

function get_element_measure(geometry::UnstructuredGeometry, element_id::Int)
    patch_id, local_element_id = get_patch_and_local_element_id(geometry, element_id)
    return get_element_measure(get_geometry(geometry, patch_id), local_element_id)
end

function get_element_vertices(geometry::UnstructuredGeometry, element_id::Int)
    patch_id, local_element_id = get_patch_and_local_element_id(geometry, element_id)
    return get_element_vertices(get_geometry(geometry, patch_id), local_element_id)
end

############################################################################################
#                                        Evaluation                                        #
############################################################################################

function evaluate(
    geometry::UnstructuredGeometry{manifold_dim},
    element_id::Int,
    xi::Points.AbstractPoints{manifold_dim},
) where {manifold_dim}
    patch_id, local_element_id = get_patch_and_local_element_id(geometry, element_id)
    return evaluate(get_geometry(geometry, patch_id), local_element_id, xi)
end

function jacobian(
    geometry::UnstructuredGeometry{manifold_dim},
    element_id::Int,
    xi::Points.AbstractPoints{manifold_dim},
) where {manifold_dim}
    patch_id, local_element_id = get_patch_and_local_element_id(geometry, element_id)
    return jacobian(get_geometry(geometry, patch_id), local_element_id, xi)
end

function hessian(
    geometry::UnstructuredGeometry{manifold_dim},
    element_id::Int,
    xi::Points.AbstractPoints{manifold_dim},
) where {manifold_dim}
    patch_id, local_element_id = get_patch_and_local_element_id(geometry, element_id)
    return hessian(get_geometry(geometry, patch_id), local_element_id, xi)
end
