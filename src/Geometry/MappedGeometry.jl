
abstract type AbstractMapping{manifold_dim, image_dim} end

struct Mapping{manifold_dim, image_dim, M, dM, ddM} <:
       AbstractMapping{manifold_dim, image_dim}
    mapping::M
    dmapping::dM
    ddmapping::ddM

    function Mapping(
        dimensions::NTuple{2, Int}, mapping::M, dmapping::dM, ddmapping::ddM=nothing
    ) where {M <: Function, dM <: Function, ddM <: Union{Nothing, Function}}
        return new{dimensions[1], dimensions[2], M, dM, ddM}(mapping, dmapping, ddmapping)
    end

    function Mapping(
        ::Val{manifold_dim},
        ::Val{image_dim},
        mapping::M,
        dmapping::dM,
        ddmapping::ddM=nothing,
    ) where {
        manifold_dim,
        image_dim,
        M <: Function,
        dM <: Function,
        ddM <: Union{Nothing, Function},
    }
        return new{manifold_dim, image_dim, M, dM, ddM}(mapping, dmapping, ddmapping)
    end
end

"""
    get_manifold_dim(mapping::Mapping{manifold_dim, image_dim})

Returns the dimension of the domain manifold of the mapping.

# Arguments
- `::Mapping{manifold_dim, image_dim}`: The mapping structure.

# Returns
- `::Int`: The dimension of the domain manifold.
"""
function get_manifold_dim(
    ::Mapping{manifold_dim, image_dim}
) where {manifold_dim, image_dim}
    return manifold_dim
end

"""
    get_image_dim(mapping::Mapping{manifold_dim, image_dim})

Returns the dimension of the image manifold of the mapping.

# Arguments
- `::Mapping{manifold_dim, image_dim}`: The mapping structure.

# Returns
- `::Int`: The dimension of the image manifold.
"""
function get_image_dim(::Mapping{manifold_dim, image_dim}) where {manifold_dim, image_dim}
    return image_dim
end

"""
    evaluate(mapping::Mapping, x::Matrix{Float64})

(typo: mappping -> mapping)
Evaluates the mappping of the points `x` from the parametric space to physical space.

# Arguments
- `mapping::Mapping`: The mapping defining the transformation of the points `x`.
- `x::Matrix{Float64}`: The points in parametric space to be mapped.

# Returns
- `::Matrix{Float64}`: The mapped points in physical space. The size of the matrix is
    `(num_points, image_dim)`, where `num_points` is the number of rows in `x` and
    `image_dim` is the dimension of the mapped points.
"""
function evaluate(mapping::Mapping, x::Matrix{T}) where {T}
    image_dim = get_image_dim(mapping)
    num_points = size(x, 1)
    eval = zeros(T, num_points, image_dim)

    for point in 1:num_points
        eval[point, :] .= mapping.mapping(view(x, point, :))
    end

    return eval
end

# nitpick: `x::Matrix{Float64}` (also in `hessian`) means that Float32 points cannot be
# used :(
function jacobian(
    mapping::Mapping{manifold_dim, image_dim, M, dM}, x::Matrix{Float64}
) where {manifold_dim, image_dim, M <: Function, dM <: Function}
    num_points = size(x, 1)

    return [
        SMatrix{image_dim, manifold_dim}(mapping.dmapping(view(x, i, :))) for
        i in 1:num_points
    ]
end

function hessian(
    mapping::Mapping{manifold_dim, image_dim, M, dM, ddM}, x::Matrix{Float64}
) where {manifold_dim, image_dim, M <: Function, dM <: Function, ddM <: Function}
    return [
        ntuple(image_dim) do i
            return SMatrix{manifold_dim, manifold_dim}(mapping.ddmapping(view(x, p, :))[i])
        end for p in axes(x, 1)
    ]
end

struct MappedGeometry{manifold_dim, image_dim, num_patches, PT, G, Map} <:
       AbstractGeometry{manifold_dim, image_dim, num_patches}
    topology::Topology.MeshTopology{manifold_dim, num_patches, PT}
    geometry::G
    mapping::Map
    num_elements::Int
    num_elements_per_patch::NTuple{num_patches, Int}

    # Constructor for multiple mappings, one per patch, with each base geometry being a
    # different object for each patch.
    function MappedGeometry(
        geometry::G, mapping::M, topology::T
    ) where {
        manifold_dim,
        image_dim_base,
        image_dim,
        num_patches,
        PT,
        G <: NTuple{num_patches, AbstractGeometry{manifold_dim, image_dim_base, 1}},
        M <: NTuple{num_patches, AbstractMapping{manifold_dim, image_dim}},
        # issue(non-blocking): this accepts any `AbstractTopology`, but the field is a
        # `MeshTopology`, so other topologies fail with a somewhat opaque error on `new`
        T <: Topology.AbstractTopology{manifold_dim, num_patches, PT},
    }
        num_elements_per_patch = ntuple(num_patches) do geo_i
            return get_num_elements(geometry[geo_i])
        end

        return new{manifold_dim, image_dim, num_patches, PT, G, M}(
            topology, geometry, mapping, sum(num_elements_per_patch), num_elements_per_patch
        )
    end

    # Constructor for multiple mappings, one per patch, with the base geometry being only
    # one object. If the base geometry is a single patch geometry, this one geometry will
    # be used for every patch. If it is a multi-patch geometry, it must have the same
    # number of patches as the number of mappings.
    function MappedGeometry(
        geometry::G, mapping::M, topology::T
    ) where {
        manifold_dim,
        image_dim_base,
        image_dim,
        num_patches,
        num_patches_G,
        PT,
        G <: AbstractGeometry{manifold_dim, image_dim_base, num_patches_G},
        M <: NTuple{num_patches, AbstractMapping{manifold_dim, image_dim}},
        T <: Topology.AbstractTopology{manifold_dim, num_patches, PT},
    }
        if !(num_patches_G == 1 || num_patches_G == num_patches)
            throw(
                ArgumentError(
                    LazyString(
                        "The underlying geometry must have either one patch or the same ",
                        "number of patches as there are mappings, but the geometry has ",
                        num_patches_G,
                        " patches, while there are ",
                        num_patches,
                        " mappings.",
                    ),
                ),
            )
        end

        if num_patches_G == 1
            num_elements_per_patch = ntuple(num_patches) do i
                return get_num_elements(geometry)
            end
        else
            num_elements_per_patch = get_num_elements_per_patch(geometry)
        end

        return new{manifold_dim, image_dim, num_patches, PT, G, M}(
            topology, geometry, mapping, sum(num_elements_per_patch), num_elements_per_patch
        )
    end

    # Constructor for a single mapping for all patches.
    function MappedGeometry(
        geometry::G, mapping::Map, topology::T
    ) where {
        manifold_dim,
        image_dim_base,
        image_dim,
        num_patches,
        PT,
        G <: NTuple{num_patches, AbstractGeometry{manifold_dim, image_dim_base, 1}},
        Map <: AbstractMapping{manifold_dim, image_dim},
        T <: Topology.AbstractTopology{manifold_dim, num_patches, PT},
    }
        num_elements_per_patch = ntuple(num_patches) do geo_i
            return get_num_elements(geometry[geo_i])
        end

        return new{manifold_dim, image_dim, num_patches, PT, G, Map}(
            topology, geometry, mapping, sum(num_elements_per_patch), num_elements_per_patch
        )
    end

    # Constructor for a single mapping for a single patch.
    function MappedGeometry(
        geometry::G, mapping::Map
    ) where {
        manifold_dim,
        image_dim_base,
        image_dim,
        G <: AbstractGeometry{manifold_dim, image_dim_base, 1},
        Map <: AbstractMapping{manifold_dim, image_dim},
    }
        num_elements_per_patch = get_num_elements_per_patch(geometry)

        # typo: inherent -> inherit
        # Since this is a single-patch case, we can inherent the topology from the base.
        topology = get_topology(geometry)
        PT = typeof(Topology.get_topological_patch(topology))

        return new{manifold_dim, image_dim, 1, PT, G, Map}(
            topology, geometry, mapping, sum(num_elements_per_patch), num_elements_per_patch
        )
    end
end

# issue(blocking): when `G` is a tuple of geometries, `eltype(G)` returns the geometry type
# itself (e.g. `CartesianGeometry{...}`), so `get_vertex_coordinates(geometry, 1)` throws
# for the main multi-patch constructor. Something like
# `G <: Tuple ? promote_type(map(eltype, fieldtypes(G))...) : eltype(G)` should work, but is
# not ideal :/ What do you think?
function Base.eltype(
    ::Type{MappedGeometry{manifold_dim, image_dim, num_patches, PT, G, Map}}
) where {manifold_dim, image_dim, num_patches, PT, G, Map}
    return eltype(G)
end

# Get properties.
function get_base_geometry(
    geometry::MappedGeometry{manifold_dim, image_dim, num_patches, PT, G, Map},
    patch_id::Int=1,
) where {manifold_dim, image_dim, num_patches, PT, G <: AbstractGeometry, Map}
    return geometry.geometry
end

function get_base_geometry(
    geometry::MappedGeometry{manifold_dim, image_dim, num_patches, PT, G, Map},
    patch_id::Int=1,
) where {
    manifold_dim,
    image_dim,
    num_patches,
    PT,
    G <: NTuple{num_patches, AbstractGeometry},
    Map,
}
    return geometry.geometry[patch_id]
end

# nitpick: `get_mapping` dispatches on the concrete `Mapping`, while the constructors accept
# any `AbstractMapping`.
function get_mapping(
    geometry::MappedGeometry{manifold_dim, image_dim, num_patches, PT, G, Map},
    patch_id::Int=1,
) where {manifold_dim, image_dim, num_patches, PT, G, Map <: Mapping}
    return geometry.mapping
end

function get_mapping(
    geometry::MappedGeometry{manifold_dim, image_dim, num_patches, PT, G, Map},
    patch_id::Int=1,
) where {manifold_dim, image_dim, num_patches, PT, G, Map <: NTuple{num_patches, Mapping}}
    return geometry.mapping[patch_id]
end

"""
    get_base_patch_and_element_id(geometry::MappedGeometry, element_id::Int)
    get_base_patch_and_element_id(
        geometry::MappedGeometry{manifold_dim, image_dim, num_patches, PT, G, Map},
        element_id::Int,
    ) where {
        manifold_dim,
        image_dim,
        num_patches,
        PT,
        G <: AbstractGeometry{manifold_dim, image_dim, num_patches},
        Map,
    }

Compute the `patch_id` and `element_id` for the base geometry, given the `element_id` of
the `MappedGeometry`. Note that the returned `element_id` may still be global, depending on
the type of base geometry.
"""
function get_base_patch_and_element_id(geometry::MappedGeometry, element_id::Int)
    # This function is the default, which assumes that the base geometry is merely a
    # collection of unconnected patches. In that case, we need to compute the patch-local
    # element id to be able to evaluate the base geometry.
    return get_patch_and_local_element_id(geometry, element_id)
end
# issue(non-blocking, pre-existing): the `where` clause reuses the mapped `image_dim` for
# the base geometry, so a multi-patch base with a different image dimension (e.g. 2D -> 3D)
# falls back to the default method above. That one passes a local element id where the base
# expects a global one. Maybe we should use a separate `image_dim_base`?
function get_base_patch_and_element_id(
    geometry::MappedGeometry{manifold_dim, image_dim, num_patches, PT, G, Map},
    element_id::Int,
) where {
    manifold_dim,
    image_dim,
    num_patches,
    PT,
    G <: AbstractGeometry{manifold_dim, image_dim, num_patches},
    Map,
}
    # In this case, the base geometry is itself a multi-patch geometry with as many patches
    # as the MappedGeometry. Its elements will thus match, and we don't have to compute a
    # local element id here, since this geometry expects a global element id (and global
    # means the same thing on the base geometry as well as the MappedGeometry).
    base_patch_id = get_patch_id(geometry, element_id)
    return base_patch_id, element_id
end

# Getters using topological information
# issue(non-blocking): the docstring signature (`get_element_id`, `local_vertex_id`) doesn't
# match the method below (`get_elements`).
"""
    get_element_id(geometry::MappedGeometry, patch_id, local_vertex_id)

Compute the global `element_id` of the element on patch `patch_id` on which the vertex with
`local_vertex_id` is located.
"""
function get_elements(
    geometry::MappedGeometry{manifold_dim, image_dim, num_patches, PT, G, Map},
    patch_id::Int,
    local_object_id::Int,
    geometric_dim::Int,
    rotation::Int=0,
    orientation::Int=1,
) where {manifold_dim, image_dim, num_patches, PT, G <: AbstractGeometry, Map}
    # issue(blocking): `rotation` and `orientation` are never passed on to the base
    # geometry, so this could lead to issues, right? Same in the method below.
    if get_num_patches(get_base_geometry(geometry)) > 1
        element_ids = get_elements(
            get_base_geometry(geometry), patch_id, local_object_id, geometric_dim
        )
    else
        element_ids = get_elements(
            get_base_geometry(geometry), 1, local_object_id, geometric_dim
        )
        # Offset the obtained element id in the case where the same base geometry is used
        # for every patch.
        offset = 0
        for i in 1:(patch_id - 1)
            offset += get_num_elements(geometry, i)
        end
        # nitpick: `.+=` mutates the array returned by the base geometry in place; `.+` is
        # safer.
        element_ids .+= offset
    end
    return element_ids
end
# nitpick: no line break :(
function get_elements(
    geometry::MappedGeometry{manifold_dim, image_dim, num_patches, PT, G, Map},
    patch_id::Int,
    local_object_id::Int,
    geometric_dim::Int,
    rotation::Int=0,
    orientation::Int=1,
) where {
    manifold_dim,
    image_dim,
    num_patches,
    PT,
    G <: NTuple{num_patches, AbstractGeometry},
    Map,
}
    element_ids = get_elements(
        get_base_geometry(geometry, patch_id), 1, local_object_id, geometric_dim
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
function get_element_lengths(geometry::MappedGeometry, element_id::Int)
    base_patch_id, base_element_id = get_base_patch_and_element_id(geometry, element_id)
    return get_element_lengths(get_base_geometry(geometry, base_patch_id), base_element_id)
end

function get_element_measure(geometry::MappedGeometry, element_id::Int)
    base_patch_id, base_element_id = get_base_patch_and_element_id(geometry, element_id)
    return get_element_measure(get_base_geometry(geometry, base_patch_id), base_element_id)
end

function get_element_vertices(geometry::MappedGeometry, element_id::Int)
    base_patch_id, base_element_id = get_base_patch_and_element_id(geometry, element_id)
    return get_element_vertices(get_base_geometry(geometry, base_patch_id), base_element_id)
end

# Evaluations and derivatives.
function evaluate(
    geometry::MappedGeometry{manifold_dim, image_dim, num_patches},
    element_id::Int,
    xi::Points.AbstractPoints{manifold_dim},
) where {manifold_dim, image_dim, num_patches}
    base_patch_id, base_element_id = get_base_patch_and_element_id(geometry, element_id)
    x = evaluate(get_base_geometry(geometry, base_patch_id), base_element_id, xi)
    x_mapped = evaluate(get_mapping(geometry, base_patch_id), x)

    return x_mapped
end

function jacobian(
    geometry::MappedGeometry{manifold_dim, image_dim, num_patches},
    element_id::Int,
    xi::Points.AbstractPoints{manifold_dim},
) where {manifold_dim, image_dim, num_patches}
    # the Jacobian for the mapping from the elements to base geometry image
    base_patch_id, base_element_id = get_base_patch_and_element_id(geometry, element_id)
    base_geometry = get_base_geometry(geometry, base_patch_id)
    J_1 = jacobian(base_geometry, base_element_id, xi)
    x = evaluate(base_geometry, base_element_id, xi)
    # the mapping from the image of the  base geometry to the image of the mapping
    J_2 = jacobian(get_mapping(geometry, base_patch_id), x)

    return J_2 .* J_1
end

function hessian(
    geometry::MappedGeometry{manifold_dim, image_dim, num_patches},
    element_id::Int,
    xi::Points.AbstractPoints{manifold_dim},
) where {manifold_dim, image_dim, num_patches}
    # Jacobian and Hessian of the base geometry
    base_patch_id, base_element_id = get_base_patch_and_element_id(geometry, element_id)
    base_geometry = get_base_geometry(geometry, base_patch_id)
    x = evaluate(base_geometry, base_element_id, xi)
    Jb = jacobian(base_geometry, base_element_id, xi)
    Hb = hessian(base_geometry, base_element_id, xi)

    Jm = jacobian(get_mapping(geometry, base_patch_id), x)
    Hm = hessian(get_mapping(geometry, base_patch_id), x)

    return [ntuple(image_dim) do i
        Hp = transpose(Jb[p]) * Hm[p][i] * Jb[p]
        for j in 1:manifold_dim
            Hp += Jm[p][i, j] * Hb[p][j]
        end
        return Hp
    end for p in eachindex(Jb, Jm, Hm, Hb)]
end
