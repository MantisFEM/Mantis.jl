"""
    TensorProductSpace{
        manifold_dim, num_patches, num_spaces, TP, G, GP, D
    } <: AbstractFESpace{manifold_dim, 1, num_patches}

A structure representing  the tensor product of `num_spaces` factor spaces. The resulting
tensor product has a `manifold_dim` equal to the sum of the factor spaces' manifold
dimensions.

The interface with `TensorProducts` is done by defining the number of objects of a function
space as the number of basis functions; the ids then refer to basis ids. See
[`TensorProducts`](@ref).

# Fields
- `tensor_product::TP`: A `TensorProducts.TensorProduct` of the factor spaces.
- `geometry::G`: The underlying physical geometry.
- `parametric_geometry::GP`: The underlying parametric geometry. The function space is
    defined with respect to this.
- `dof_partition::D`: See [`get_dof_partition`](@ref).
"""
struct TensorProductSpace{manifold_dim, num_patches, num_spaces, TP, G, GP, D} <:
       AbstractFESpace{manifold_dim, 1, num_patches}
    tensor_product::TP
    geometry::G
    parametric_geometry::GP
    dof_partition::D

    function TensorProductSpace(
        spaces::T,
        geometry::Geometry.AbstractGeometry{manifold_dim_G, image_dim, num_patches_G},
        parametric_geometry::Geometry.AbstractGeometry{
            manifold_dim_G, manifold_dim_G, num_patches_G
        },
    ) where {
        manifold_dim_G,
        image_dim,
        num_patches_G,
        num_spaces,
        T <: NTuple{num_spaces, AbstractFESpace},
    }
        if !(all(s -> get_num_components(s) == 1, spaces))
            throw(
                ArgumentError(
                    LazyString(
                        "All factor spaces must have only one component. Got ",
                        get_num_components.(spaces),
                        "as the number of components for each space.",
                    ),
                ),
            )
        end

        tensor_product = TensorProduct(spaces)
        # Parameters for the Tensor-product space
        manifold_dim = sum(get_manifold_dim, spaces)
        num_patches = prod(get_num_patches, spaces)
        if manifold_dim != manifold_dim_G
            throw(
                ArgumentError(
                    LazyString(
                        "The sum of the `manifold_dim`s of each of the ",
                        "`factor_spaces` must match the `manifold_dim` of the ",
                        "`geometry`, but got ",
                        manifold_dim,
                        "and ",
                        manifold_dim_G,
                        ", respectively.",
                    ),
                ),
            )
        end

        if num_patches != num_patches_G
            throw(
                ArgumentError(
                    LazyString(
                        "The product of the `num_patches` of each of the ",
                        "`factor_spaces` must match the `num_patches` of the ",
                        "`geometry`, but got ",
                        num_patches,
                        "and ",
                        num_patches_G,
                        ", resprectively.",
                    ),
                ),
            )
        end

        check_num_elements(spaces, geometry, parametric_geometry)

        # Pre-allocate memory for degree of freedom partitioning
        dof_partition = Vector{Vector{Vector{Int}}}(undef, num_patches)
        # factor spaces
        factor_dof_partitions = map(get_dof_partition, spaces)
        factor_num_patches = map(length, factor_dof_partitions)
        lin_num_basis = TensorProducts.get_lin_ids(tensor_product)
        # Loop over all spaces and build the appropriate index subsets
        for (patch_count, patch_ids) in enumerate(CartesianIndices(factor_num_patches))
            factor_patches = ntuple(
                space -> factor_dof_partitions[space][patch_ids[space]], num_spaces
            )
            factor_partition_lengths = ntuple(
                space -> length(factor_patches[space]), num_spaces
            )
            dof_partition[patch_count] = Vector{Vector{Int}}(
                undef, prod(factor_partition_lengths)
            )
            for (partition_count, partition_ids) in
                enumerate(CartesianIndices(factor_partition_lengths))
                factor_partition_dofs = ntuple(
                    space -> factor_patches[space][partition_ids[space]], num_spaces
                )
                dof_partition[patch_count][partition_count] = Vector{Int}(
                    undef, prod(length, factor_partition_dofs)
                )
                for (dof_count, factor_basis_id) in
                    enumerate(Iterators.product(factor_partition_dofs...))
                    basis_id = lin_num_basis[factor_basis_id...]
                    dof_partition[patch_count][partition_count][dof_count] = basis_id
                end
            end
        end

        return new{
            manifold_dim,
            num_patches,
            num_spaces,
            typeof(tensor_product),
            typeof(geometry),
            typeof(parametric_geometry),
            typeof(dof_partition),
        }(
            tensor_product, geometry, parametric_geometry, dof_partition
        )
    end

    function TensorProductSpace(
        factor_spaces::T
    ) where {num_spaces, T <: NTuple{num_spaces, AbstractFESpace}}
        # Create a tensor-product geometry from the factor ones.
        factor_geometries = map(get_geometry, factor_spaces)
        geometry = Geometry.TensorProductGeometry(factor_geometries)
        factor_parametric_geometries = map(get_parametric_geometry, factor_spaces)
        parametric_geometry = Geometry.TensorProductGeometry(factor_parametric_geometries)
        return TensorProductSpace(factor_spaces, geometry, parametric_geometry)
    end

    function TensorProductSpace(
        factor_spaces::T, mapping::Geometry.Mapping
    ) where {num_spaces, T <: NTuple{num_spaces, AbstractFESpace}}
        factor_geometries = map(get_geometry, factor_spaces)
        geometry = Geometry.TensorProductGeometry(factor_geometries)
        return TensorProductSpace(
            factor_spaces, Geometry.MappedGeometry(geometry, mapping), geometry
        )
    end

    function TensorProductSpace(
        factor_spaces::T, ::Type{G}
    ) where {
        num_spaces,
        T <: NTuple{num_spaces, AbstractFESpace},
        G <: Geometry.CartesianGeometry,
    }
        factor_geometries = map(get_geometry, factor_spaces)
        geometry = Geometry.TensorProductGeometry(factor_geometries)
        cartesian_geometry = convert(G, geometry)
        return TensorProductSpace(factor_spaces, cartesian_geometry, cartesian_geometry)
    end

    function TensorProductSpace(
        factor_spaces::T, ::Type{G}, mapping::Geometry.AbstractMapping
    ) where {
        num_spaces,
        T <: NTuple{num_spaces, AbstractFESpace},
        G <: Geometry.CartesianGeometry,
    }
        factor_geometries = map(get_geometry, factor_spaces)
        geometry = Geometry.TensorProductGeometry(factor_geometries)
        cartesian_geometry = convert(G, geometry)
        return TensorProductSpace(
            factor_spaces,
            Geometry.MappedGeometry(cartesian_geometry, mapping),
            cartesian_geometry,
        )
    end
end

TensorProductSpace(spaces...) = TensorProductSpace(spaces)

"""
    check_num_elements(spaces, geometry, parametric_geometry)

Check that the factor `spaces` of a `TensorProductSpace` have the same elements as its
`geometry` and `parametric_geometry`. The parametric geometry splits each element id into
factor element ids, so a mismatch would make the space evaluate the wrong factor elements.

The total numbers of elements are always compared. If the parametric geometry is a
single-patch `Geometry.CartesianGeometry`, the number of elements of each factor space is
also compared with the number of elements in the directions it spans.

# Arguments
- `spaces::NTuple{num_spaces, AbstractFESpace}`: The factor spaces.
- `geometry::Geometry.AbstractGeometry`: The physical geometry.
- `parametric_geometry::Geometry.AbstractGeometry`: The parametric geometry.

# Returns
- `nothing`

# Throws
- `ArgumentError`: If the numbers of elements do not match.
"""
function check_num_elements(spaces, geometry, parametric_geometry)
    factor_num_elements = map(get_num_elements, spaces)
    num_elements = Geometry.get_num_elements(geometry)
    num_parametric_elements = Geometry.get_num_elements(parametric_geometry)
    if prod(factor_num_elements) != num_parametric_elements ||
        num_elements != num_parametric_elements
        throw(
            ArgumentError(
                LazyString(
                    "The factor spaces, the geometry and the parametric geometry must have ",
                    "the same number of elements, but the factor spaces have ",
                    factor_num_elements,
                    " elements, the geometry has ",
                    num_elements,
                    " and the parametric geometry has ",
                    num_parametric_elements,
                    ".",
                ),
            ),
        )
    end

    expected_factor_num_elements = get_expected_factor_num_elements(
        spaces, parametric_geometry
    )
    if factor_num_elements != expected_factor_num_elements
        throw(
            ArgumentError(
                LazyString(
                    "The factor spaces have ",
                    factor_num_elements,
                    " elements, but the parametric geometry has ",
                    expected_factor_num_elements,
                    " elements in the directions spanned by each factor space.",
                ),
            ),
        )
    end

    return nothing
end

# In general, only the total number of elements of the parametric geometry is known, which
# has already been checked.
function get_expected_factor_num_elements(spaces, parametric_geometry)
    return map(get_num_elements, spaces)
end

function get_expected_factor_num_elements(
    spaces, parametric_geometry::Geometry.CartesianGeometry{manifold_dim, manifold_dim, 1}
) where {manifold_dim}
    num_elements_per_dim = Geometry.get_factor_num_elements(parametric_geometry, 1)
    factor_manifold_dims = map(get_manifold_dim, spaces)
    factor_last_dims = cumsum(factor_manifold_dims)

    return map(factor_manifold_dims, factor_last_dims) do factor_manifold_dim, last_dim
        num_elements = 1
        for dim in (last_dim - factor_manifold_dim + 1):last_dim
            num_elements *= num_elements_per_dim[dim]
        end

        return num_elements
    end
end

TensorProducts.get_factors(space::TensorProductSpace) = get_factor_spaces(space)

"""
    get_tensor_product(space::TensorProductSpace)

Return the `TensorProducts.TensorProduct` object of the factor spaces of `space`.
"""
get_tensor_product(space::TensorProductSpace) = space.tensor_product

"""
    get_factor_spaces(space::TensorProductSpace)

Return the factor spaces of `space`.
"""
function get_factor_spaces(space::TensorProductSpace)
    return TensorProducts.get_factors(get_tensor_product(space))
end

function get_num_basis(space::TensorProductSpace)
    #=
    The `TensorProducts` module already implements a `get_num_objects` by checking the size
    of the `CartesianIndices` iterator.
    However, `TensorProducts` needs to call `get_num_objects` on the factor geometries,
    which is why there is also a `TensorProducts.get_num_objects(space::AbstractFESpace)`.
    =#
    return TensorProducts.get_num_objects(get_tensor_product(space))
end

"""
	get_cart_num_elements(space::TensorProductSpace)

See [`Geometry.get_cart_num_elements`](@ref).
"""
function get_cart_num_elements(space::TensorProductSpace)
    return Geometry.get_cart_num_elements(get_parametric_geometry(space))
end

"""
	get_lin_num_elements(space::TensorProductSpace)

See [`Geometry.get_lin_num_elements`](@ref).
"""
function get_lin_num_elements(space::TensorProductSpace)
    return Geometry.get_lin_num_elements(get_parametric_geometry(space))
end

"""
    get_num_spaces(
        ::TensorProductSpace{manifold_dim, num_patches, num_spaces}
    ) where {manifold_dim, num_patches, num_spaces}

Returns the number of factor spaces in a given `TensorProductSpace`.
"""
function get_num_spaces(
    ::TensorProductSpace{manifold_dim, num_patches, num_spaces}
) where {manifold_dim, num_patches, num_spaces}
    return num_spaces
end

"""
    get_factor_element_ids(space::TensorProductSpace, element_id::Int)

Returns a tuple corresponding to the conversion of `element_id` in tensor-product numbering
to factor-wise numbering.
"""
function get_factor_element_ids(space::TensorProductSpace, element_id::Int)
    return Geometry.get_factor_element_ids(get_parametric_geometry(space), element_id)
end

"""
    get_cart_num_basis(space::TensorProductSpace)

Return a `CartesianIndices` iterator over the number of basis functions in `space`.
"""
function get_cart_num_basis(space::TensorProductSpace)
    return TensorProducts.get_cart_ids(get_tensor_product(space))
end

"""
    get_lin_num_basis(space::TensorProductSpace)

Return a `LinearIndices` iterator over the number of basis functions in `space`.
"""
function get_lin_num_basis(space::TensorProductSpace)
    return TensorProducts.get_lin_ids(get_tensor_product(space))
end

function TensorProducts.get_factor_ids(space::TensorProductSpace, basis_id::Int)
    return get_factor_basis_ids(space, basis_id)
end

TensorProducts.get_lin_ids(space::TensorProductSpace) = get_lin_num_basis(space)

"""
    get_factor_basis_ids(space::TensorProductSpace, basis_id::Int)

Returns a tuple corresponding to the conversion of `basis_id` in tensor-product numbering to
factor-wise numbering.
"""
function get_factor_basis_ids(space::TensorProductSpace, basis_id::Int)
    return Tuple(get_cart_num_basis(space)[basis_id])
end

"""
    get_factor_num_basis(space::TensorProductSpace)

Returns a tuple corresponding to the factor-wise number of basis functions — or
dimension.
"""
function get_factor_num_basis(space::TensorProductSpace)
    return TensorProducts.get_factor_num_objects(get_tensor_product(space))
end

"""
    get_factor_num_basis(space::TensorProductSpace, element_id::Int)

Returns a tuple corresponding to the factor-wise number of basis functions supported on
`element_id`.
"""
function get_factor_num_basis(space::TensorProductSpace, element_id::Int)
    factor_element_ids, _ = get_factor_element_ids(space, element_id)

    return map(get_num_basis, get_factor_spaces(space), factor_element_ids)
end

function get_num_basis(space::TensorProductSpace, element_id::Int)
    return prod(get_factor_num_basis(space, element_id))
end

"""
    get_factor_manifold_dims(space::TensorProductSpace)

Returns a tuple corresponding to the factor-wise manifold dimension.
"""
function get_factor_manifold_dims(space::TensorProductSpace)
    return TensorProducts.mapfactors(get_manifold_dim, get_tensor_product(space))
end

"""
    get_factor_basis_indices(space::TensorProductSpace, element_id::Int)

Returns a tuple corresponding to the factor-wise basis indices supported on `element_id`.

See also [`get_basis_indices`](@ref).
"""
function get_factor_basis_indices(space::TensorProductSpace, element_id::Int)
    factor_element_ids, _ = get_factor_element_ids(space, element_id)

    return map(get_basis_indices, get_factor_spaces(space), factor_element_ids)
end

"""
    get_factor_supports(space::TensorProductSpace, basis_id::Int)

Returns a tuple corresponding to the factor-wise support of the basis function
identified by `basis_id`.

See also [`get_support`](@ref).
"""
function get_factor_supports(space::TensorProductSpace, basis_id::Int)
    return TensorProducts.mapfactors(get_support, get_tensor_product(space), basis_id)
end

"""
    get_factor_extractions(space::TensorProductSpace, element_id::Int)

Returns a tuple corresponding to the factor-wise extraction coefficients at `element_id`.

See also [`get_extraction_coefficients`](@ref).
"""
function get_factor_extractions(space::TensorProductSpace, element_id::Int)
    factor_element_ids, _ = get_factor_element_ids(space, element_id)

    return map(get_extraction_coefficients, get_factor_spaces(space), factor_element_ids)
end

"""
    get_factor_polynomial_degrees(space::TensorProductSpace)

Returns a tuple corresponding to the factor-wise polynomial degree. Note that
`get_polynomial_degree` is not necessarily defined for every factor space.

See also [`get_polynomial_degree`](@ref).
"""
function get_factor_polynomial_degrees(space::TensorProductSpace)
    return TensorProducts.mapfactors(get_polynomial_degree, get_tensor_product(space))
end

"""
    get_factor_local_basis(
        space::TensorProductSpace{manifold_dim},
        element_id::Int,
        xi::Points.AbstractPoints{manifold_dim},
        nderivatives::Int=0,
    ) where {manifold_dim}

Returns a tuple corresponding to the factor-wise local basis evaluation at `element_id`
and points `xi`.

See also [`get_local_basis`](@ref).
"""
function get_factor_local_basis(
    space::TensorProductSpace{manifold_dim},
    element_id::Int,
    xi::Points.AbstractPoints{manifold_dim},
    nderivatives::Int=0,
) where {manifold_dim}
    factor_spaces = get_factor_spaces(space)
    factor_element_id, _ = get_factor_element_ids(space, element_id)
    factor_xi = get_factor_evaluation_points(space, xi)
    num_spaces = get_num_spaces(space)
    factor_local_basis = ntuple(
        space -> get_local_basis(
            factor_spaces[space],
            factor_element_id[space],
            factor_xi[space],
            nderivatives,
        ),
        num_spaces,
    )

    return factor_local_basis
end

"""
    get_factor_evaluations(
        space::TensorProductSpace{manifold_dim},
        element_id::Int,
        xi::Points.AbstractPoints{manifold_dim},
        nderivatives::Int=0,
    ) where {manifold_dim}

Get evaluations of all factor spaces at `element_id` and points `xi`.
"""
function get_factor_evaluations(
    space::TensorProductSpace{manifold_dim},
    element_id::Int,
    xi::Points.AbstractPoints{manifold_dim},
    nderivatives::Int=0,
) where {manifold_dim}
    factor_spaces = get_factor_spaces(space)
    factor_element_id, _ = get_factor_element_ids(space, element_id)
    factor_xi = get_factor_evaluation_points(space, xi)
    num_spaces = get_num_spaces(space)
    tup_ders = ntuple(i -> nderivatives, num_spaces)
    factor_eval = map(evaluate, factor_spaces, factor_element_id, factor_xi, tup_ders)

    return factor_eval
end

"""
    get_factor_evaluation_points(
        space::TensorProductSpace{manifold_dim}, xi::Points.AbstractPoints{manifold_dim}
    ) where {manifold_dim}

See [`Geometry.get_factor_evaluation_points`](@ref).
"""
function get_factor_evaluation_points(
    space::TensorProductSpace{manifold_dim}, xi::Points.AbstractPoints{manifold_dim}
) where {manifold_dim}
    return Geometry.get_factor_evaluation_points(get_parametric_geometry(space), xi)
end

"""
    get_factor_manifold_indices(space::TensorProductSpace)

See [`Geometry.get_factor_manifold_indices`](@ref).
"""
function get_factor_manifold_indices(space::TensorProductSpace)
    return Geometry.get_factor_manifold_indices(get_parametric_geometry(space))
end

"""
    get_factor_element_vertices(space::TensorProductSpace, element_id::Int)

Return the factor-wise element vertices of the element given by `element_id`.

See also [`Geometry.get_element_vertices`](@ref).
"""
function get_factor_element_vertices(space::TensorProductSpace, element_id::Int)
    return Geometry.get_factor_element_vertices(get_parametric_geometry(space), element_id)
end

"""
    get_factor_element_lengths(space::TensorProductSpace, element_id::Int)

Return the factor-wise element lengths of the element given by `element_id`.

See also [`Geometry.get_element_lengths`](@ref).
"""
function get_factor_element_lengths(space::TensorProductSpace, element_id::Int)
    return Geometry.get_factor_element_lengths(get_parametric_geometry(space), element_id)
end

function get_basis_indices(space::TensorProductSpace, element_id::Int)
    factor_basis_indices = get_factor_basis_indices(space, element_id)
    product = Iterators.product(factor_basis_indices...)
    lin_num_basis = get_lin_num_basis(space)
    basis_indices = Vector{Int}(undef, length(product))
    for (i, basis) in enumerate(product)
        basis_indices[i] = lin_num_basis[basis...]
    end

    return basis_indices
end

function get_support(space::TensorProductSpace, basis_id::Int)
    factor_supports = get_factor_supports(space, basis_id)
    iterator = Iterators.product(factor_supports...)
    lin_num_elements = get_lin_num_elements(space)
    support = Vector{Int}(undef, length(iterator))
    for (i, el) in enumerate(iterator)
        support[i] = lin_num_elements[el...]
    end

    return support
end

function get_max_local_dim(space::TensorProductSpace)
    return prod(get_max_local_dim, get_factor_spaces(space))
end

"""
    get_extraction_coefficients(space::TensorProductSpace, element_id::Int)

Returns the extraction coefficients of `space` on element `element_id`. These are the
Kronecker product of the factor-wise extraction coefficients, with the last factor varying
slowest.
"""
function get_extraction_coefficients(space::TensorProductSpace, element_id::Int)
    return _kron_factor_extractions(
        get_factor_extractions(space, element_id), get_factor_num_basis(space, element_id)
    )
end

function _kron_factor_extractions(
    ::NTuple{num_spaces, LinearAlgebra.UniformScaling}, ::Tuple
) where {num_spaces}
    return LinearAlgebra.I
end

function _kron_factor_extractions(factor_extractions::Tuple, factor_num_basis::Tuple)
    factor_matrices = map(_as_extraction_matrix, factor_extractions, factor_num_basis)

    return _kron(reverse(factor_matrices))
end

_as_extraction_matrix(extraction::AbstractMatrix, _) = extraction

function _as_extraction_matrix(extraction::LinearAlgebra.UniformScaling, num_basis::Int)
    return Matrix(extraction, num_basis, num_basis)
end

# `kron` has no single-argument method.
_kron(matrices::Tuple{Any}) = only(matrices)
_kron(matrices::Tuple) = kron(matrices...)

function get_extraction_blocks(space::TensorProductSpace, element_id::Int)
    return (get_extraction_coefficients(space, element_id),)
end

get_block_pattern(::TensorProductSpace) = ((1, 1),)
get_num_input_components(::TensorProductSpace) = 1

function get_basis_indices(space::TensorProductSpace, element_id::Int, component_id::Int)
    _check_single_component_id(component_id)

    return get_basis_indices(space, element_id)
end

function get_local_basis_indices(
    space::TensorProductSpace, element_id::Int, component_id::Int
)
    _check_single_component_id(component_id)

    return 1:get_num_basis(space, element_id)
end

function get_local_basis(
    space::TensorProductSpace{manifold_dim},
    element_id::Int,
    xi::Points.TensorProductPoints{manifold_dim},
    nderivatives::Int,
) where {manifold_dim}
    factor_local_basis = get_factor_local_basis(space, element_id, xi, nderivatives)
    num_spaces = get_num_spaces(space)
    factor_sizes = ntuple(space -> size(factor_local_basis[space][1][1][1]), num_spaces)
    local_basis = Vector{Vector{Vector{Matrix{Float64}}}}(undef, nderivatives + 1)
    for der_order in 0:nderivatives
        num_der_ids = GeneralHelpers.num_der_indices(manifold_dim, der_order)
        # `TensorProductSpace` is only allowed 1 component.
        local_basis[der_order + 1] = [
            Vector{Matrix{Float64}}(undef, 1) for _ in 1:num_der_ids
        ]
    end

    der_keys = integer_sums(0, nderivatives, Val(manifold_dim))
    factor_manifold_indices = get_factor_manifold_indices(space)
    der_keys = integer_sums(0, nderivatives, Val(manifold_dim))
    factor_eval = ntuple(space -> Matrix{Float64}(undef, factor_sizes[space]), num_spaces)
    space_der_order = zeros(Int, num_spaces)
    space_der_id = zeros(Int, num_spaces)
    for key in der_keys
        der_order = sum(key)
        der_id = get_derivative_idx(key)
        for space in 1:num_spaces
            space_der_order, space_der_id = _get_key_info(
                key, factor_manifold_indices, space
            )
            space_eval = factor_local_basis[space][space_der_order + 1][space_der_id][1]
            factor_eval[space] .= space_eval
        end

        if manifold_dim == 1
            local_basis[der_order + 1][der_id][1] = factor_eval[1]
        else
            local_basis[der_order + 1][der_id][1] = kron(
                (factor_eval[space] for space in num_spaces:-1:1)...
            )
        end
    end

    return local_basis
end

function get_local_basis(
    space::TensorProductSpace{manifold_dim},
    element_id::Int,
    xi::Points.AbstractPoints{manifold_dim},
    nderivatives::Int,
) where {manifold_dim}
    factor_local_basis = get_factor_local_basis(space, element_id, xi, nderivatives)
    num_spaces = get_num_spaces(space)
    factor_sizes = ntuple(space -> size(factor_local_basis[space][1][1][1]), num_spaces)
    num_points = Points.get_num_points(xi)
    num_basis = get_num_basis(space, element_id)
    local_basis = Vector{Vector{Vector{Matrix{Float64}}}}(undef, nderivatives + 1)
    for der_order in 0:nderivatives
        num_der_ids = GeneralHelpers.num_der_indices(manifold_dim, der_order)
        # `TensorProductSpace` is only allowed 1 component.
        local_basis[der_order + 1] = [
            [Matrix{Float64}(undef, (num_points, num_basis))] for _ in 1:num_der_ids
        ]
    end

    der_keys = integer_sums(0, nderivatives, Val(manifold_dim))
    factor_manifold_indices = get_factor_manifold_indices(space)
    der_keys = integer_sums(0, nderivatives, Val(manifold_dim))
    factor_eval = ntuple(space -> Matrix{Float64}(undef, factor_sizes[space]), num_spaces)
    space_der_order = zeros(Int, num_spaces)
    space_der_id = zeros(Int, num_spaces)
    for key in der_keys
        der_order = sum(key)
        der_id = get_derivative_idx(key)
        for space in 1:num_spaces
            space_der_order, space_der_id = _get_key_info(
                key, factor_manifold_indices, space
            )
            space_eval = factor_local_basis[space][space_der_order + 1][space_der_id][1]
            factor_eval[space] .= space_eval
        end

        if num_spaces == 1
            local_basis[der_order + 1][der_id][1] .= factor_eval[1]
        else
            for point in axes(local_basis[der_order + 1][der_id][1], 1)
                @views local_basis[der_order + 1][der_id][1][point, :] .= kron(
                    (factor_eval[space][point, :] for space in num_spaces:-1:1)...
                )
            end
        end
    end

    return local_basis
end

function get_factor_derivative_key(
    key::NTuple{manifold_dim, Int}, factor_indices, factor_id::Int
) where {manifold_dim}
    key_size = length(factor_indices[factor_id])
    factor_key = ntuple(i -> key[factor_indices[factor_id][i]], key_size)

    return factor_key
end

function evaluate(
    space::TensorProductSpace{manifold_dim},
    element_id::Int,
    xi::Points.TensorProductPoints{manifold_dim},
    nderivatives::Int=0,
) where {manifold_dim}
    basis_indices = get_basis_indices(space, element_id)
    factor_eval = get_factor_evaluations(space, element_id, xi, nderivatives)
    eval = Vector{Vector{Vector{Matrix{Float64}}}}(undef, nderivatives + 1)
    for der_order in 0:nderivatives
        num_der_ids = GeneralHelpers.num_der_indices(manifold_dim, der_order)
        # `TensorProductSpace` is only allowed 1 component.
        eval[der_order + 1] = [Vector{Matrix{Float64}}(undef, 1) for _ in 1:num_der_ids]
    end

    factor_manifold_indices = get_factor_manifold_indices(space)
    der_keys = integer_sums(0, nderivatives, Val(manifold_dim))
    num_spaces = get_num_spaces(space)
    space_der_order = zeros(Int, num_spaces)
    space_der_id = zeros(Int, num_spaces)
    for key in der_keys
        der_order = sum(key)
        der_id = get_derivative_idx(key)
        _update_key_info!(space_der_order, space_der_id, key, factor_manifold_indices)
        if num_spaces == 1
            eval[der_order + 1][der_id][1] = factor_eval[1][space_der_order[1] + 1][space_der_id[1]][1]
        else
            eval[der_order + 1][der_id][1] = kron(
                (
                    factor_eval[space][space_der_order[space] + 1][space_der_id[space]][1]
                    for space in num_spaces:-1:1
                )...,
            )
        end
    end

    return eval
end

function evaluate(
    space::TensorProductSpace{manifold_dim},
    element_id::Int,
    xi::Points.AbstractPoints{manifold_dim},
    nderivatives::Int=0,
) where {manifold_dim}
    num_basis = get_num_basis(space, element_id)
    factor_eval = get_factor_evaluations(space, element_id, xi, nderivatives)
    num_points = Points.get_num_points(xi)
    eval = Vector{Vector{Vector{Matrix{Float64}}}}(undef, nderivatives + 1)
    for der_order in 0:nderivatives
        num_der_ids = GeneralHelpers.num_der_indices(manifold_dim, der_order)
        # We assume that there is only one component.
        eval[der_order + 1] = [
            [Matrix{Float64}(undef, (num_points, num_basis))] for _ in 1:num_der_ids
        ]
    end

    factor_manifold_indices = get_factor_manifold_indices(space)
    der_keys = integer_sums(0, nderivatives, Val(manifold_dim))
    num_spaces = get_num_spaces(space)
    space_der_order = zeros(Int, num_spaces)
    space_der_id = zeros(Int, num_spaces)
    for key in der_keys
        der_order = sum(key)
        der_id = get_derivative_idx(key)
        _update_key_info!(space_der_order, space_der_id, key, factor_manifold_indices)
        if num_spaces == 1
            eval[der_order + 1][der_id][1] .= factor_eval[1][space_der_order[1] + 1][space_der_id[1]][1]
        else
            for point in axes(eval[der_order + 1][der_id][1], 1)
                @views eval[der_order + 1][der_id][1][point, :] .= kron(
                    (
                        factor_eval[space][space_der_order[space] + 1][space_der_id[space]][1][
                            point, :,
                        ] for space in num_spaces:-1:1
                    )...,
                )
            end
        end
    end

    return eval
end

function _update_key_info!(space_der_order, space_der_id, key, factor_manifold_indices)
    for space in eachindex(space_der_order, space_der_id)
        der_order, der_id = _get_key_info(key, factor_manifold_indices, space)
        space_der_order[space] = der_order
        space_der_id[space] = der_id
    end

    return space_der_order, space_der_id
end

function _get_key_info(key, factor_manifold_indices, space)
    factor_key = get_factor_derivative_key(key, factor_manifold_indices, space)
    space_der_order = sum(factor_key)
    space_der_id = get_derivative_idx(factor_key)

    return space_der_order, space_der_id
end

function assemble_global_extraction_matrix(space::TensorProductSpace)
    extraction_factors = map(assemble_global_extraction_matrix, get_factor_spaces(space))

    return kron(Iterators.reverse(extraction_factors)...)
end

# Methods for tensor product B-spline spaces
include("BSplines.jl")
