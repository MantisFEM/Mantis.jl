############################################################################################
#                                        FEGeometry                                        #
############################################################################################

"""
    FEGeometry{manifold_dim, image_dim, num_patches, PT, F, V} <:
    Geometry.AbstractGeometry{manifold_dim, image_dim, num_patches}

Geometry represented using an [`AbstractFESpace`](@ref).

!!! note "FEGeometry is defined in FunctionSpaces."
    The FEGeometry struct is defined inside the FunctionSpaces module. So, when creating an
    FEGeometry, you should use FunctionSpaces.FEGeometry. Alternatively, if you are
    # issue(non-blocking): this is not true
    `using Mantis`, you can call FEGeometry directly (it is exported).
"""
struct FEGeometry{manifold_dim, image_dim, num_patches, PT, F, V} <:
       Geometry.AbstractGeometry{manifold_dim, image_dim, num_patches}
    topology::Topology.MeshTopology{manifold_dim, num_patches, PT}
    space::F
    coefficients::Matrix{V}

    function FEGeometry(
        space::F,
        coefficients::Matrix{V},
        topology::T=Geometry.get_topology(get_geometry(space)),
    ) where {
        manifold_dim,
        num_patches,
        F <: AbstractFESpace{manifold_dim, 1, num_patches},
        T <: Topology.AbstractTopology{manifold_dim, num_patches},
        # issue(non-blocking): This will go wrong with integer coefficients (when they are
        # combined the with Float64 values in evaluate)
        V <: Real,
    }
        # praise: great comment!
        # We get the type of the patch here, rather than introducing PT in the where
        # statement. This avoids an erroneous warning about declaring but not using the type
        # parameter PT. This is a known Julia bug:
        # https://github.com/JuliaLang/julia/issues/49275.
        
        # suggestion: we should check that the number of rows in coefficients matches
        # num_basis of space
        PT = typeof(Topology.get_topological_patch(topology))
        return new{manifold_dim, size(coefficients, 2), num_patches, PT, F, V}(
            topology, space, coefficients
        )
    end
end

function Base.eltype(
    ::Type{FEGeometry{manifold_dim, image_dim, num_patches, PT, F, V}}
) where {manifold_dim, image_dim, num_patches, PT, F, V}
    return V
end

function get_space(geometry::FEGeometry)
    return geometry.space
end
function get_coefficients(geometry::FEGeometry)
    return geometry.coefficients
end

function Geometry.get_num_elements(geometry::FEGeometry)
    return Geometry.get_num_elements(get_geometry(get_space(geometry)))
end

function Geometry.get_num_elements_per_patch(geometry::FEGeometry)
    return Geometry.get_num_elements_per_patch(get_geometry(get_space(geometry)))
end

function Geometry.get_elements(
    geometry::FEGeometry,
    patch_id::Int,
    local_object_id::Int,
    geometric_dim::Int,
    rotation::Int=0,
    orientation::Int=1,
)
    # question: are all geometries meant to provide this method? I think
    # `UnstructuredGeometry` does not
    return Geometry.get_elements(
        get_geometry(get_space(geometry)),
        patch_id,
        local_object_id,
        geometric_dim,
        rotation,
        orientation,
    )
end

function Geometry.get_element_vertices(geometry::FEGeometry, element_id::Int)
    return Geometry.get_element_vertices(get_geometry(get_space(geometry)), element_id)
end

function Geometry.get_element_lengths(geometry::FEGeometry, element_id::Int)
    return Geometry.get_element_lengths(get_geometry(get_space(geometry)), element_id)
end

function Geometry.get_element_measure(geometry::FEGeometry, element_id::Int)
    return Geometry.get_element_measure(get_geometry(get_space(geometry)), element_id)
end

function Geometry.evaluate(
    geometry::FEGeometry{manifold_dim},
    element_id::Int,
    xi::Points.AbstractPoints{manifold_dim},
) where {manifold_dim}
    space = get_space(geometry)
    coefficients = get_coefficients(geometry)

    # suggestion(non-blocking): In this method and the two below, we end up evaluating the
    # basis multiple times, with different coefficients.
    # In this case, I think it would be better performance wise to just evaluate once
    # without cofficients and then explicitly write the linear combination.

    return mapreduce(
        c -> evaluate(space, element_id, xi, 0, c)[1][1][1], hcat, eachcol(coefficients)
    )
end

function Geometry.jacobian(
    geometry::FEGeometry{manifold_dim, image_dim},
    element_id::Int,
    xi::Points.AbstractPoints{manifold_dim},
) where {manifold_dim, image_dim}
    space = get_space(geometry)
    coefficients = get_coefficients(geometry)
    x_per_image_dim = ntuple(image_dim) do c
        return evaluate(space, element_id, xi, 1, coefficients[:, c])
    end
    T = eltype(eltype(eltype(eltype(eltype(x_per_image_dim)))))

    # Generate derivatives indices. For derivative order 1, each dimension is derivated
    # once. Then, the corresponding derivative index for the given key is computed.
    der_idxs = ntuple(manifold_dim) do k
        key = ntuple(manifold_dim) do dim
            return dim == k ? 1 : 0
        end

        return GeneralHelpers.get_derivative_idx(key)
    end

    num_eval_points = Points.get_num_points(xi)
    J = Vector{StaticArrays.SMatrix{image_dim, manifold_dim, T, image_dim * manifold_dim}}(
        undef, num_eval_points
    )
    for point in eachindex(J)
        # An SMatrix is filled column by column, so the image index must run fastest to
        # obtain J[ki, km] = ∂x_ki / ∂ξ_km.
        J[point] = StaticArrays.SMatrix{image_dim, manifold_dim, T}(
            x_per_image_dim[ki][2][der_idxs[km]][1][point] for
            ki in 1:image_dim, km in 1:manifold_dim
        )
    end

    return J
end

function get_der_idx_from(i, j, ::Val{manifold_dim}) where {manifold_dim}
    if i == j
        key = ntuple(dim -> dim == i ? 2 : 0, manifold_dim)
        return GeneralHelpers.get_derivative_idx(key)
    else
        key = ntuple(dim -> dim == i ? 1 : (dim == j ? 1 : 0), manifold_dim)
        return GeneralHelpers.get_derivative_idx(key)
    end
end

function Geometry.hessian(
    geometry::FEGeometry{manifold_dim, image_dim},
    element_id::Int,
    xi::Points.AbstractPoints{manifold_dim},
) where {manifold_dim, image_dim}
    space = get_space(geometry)
    coefficients = get_coefficients(geometry)
    x_per_image_dim = ntuple(image_dim) do c
        return evaluate(space, element_id, xi, 2, coefficients[:, c])
    end
    T = eltype(eltype(eltype(eltype(eltype(x_per_image_dim)))))

    num_eval_points = Points.get_num_points(xi)

    return [
        ntuple(image_dim) do ki
            return StaticArrays.SMatrix{manifold_dim, manifold_dim, T}(
                x_per_image_dim[ki][3][get_der_idx_from(km1, km2, Val(manifold_dim))][1][p]
                for km1 in 1:manifold_dim, km2 in 1:manifold_dim
            )
        end

        for p in 1:num_eval_points
    ]
end
