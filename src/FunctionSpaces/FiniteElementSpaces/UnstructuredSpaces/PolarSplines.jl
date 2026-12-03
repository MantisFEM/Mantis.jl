############################################################################################
#                                        Polar data                                        #
############################################################################################

# Maps the (scaled) in-plane coordinates `[x; y; 1]` of a point to its barycentric
# coordinates with respect to the equilateral triangle with vertices `(2, 0)`,
# `(-1, √3)` and `(-1, -√3)`. This triangle contains the unit disk. See
# [Toshniwal2021](@cite), Eq. (66).
const _POLAR_BARYCENTRIC_MAP = [
    1 / 3 0.0 1 / 3
    -1 / 6 sqrt(3) / 6 1 / 3
    -1 / 6 (-sqrt(3) / 6) 1 / 3
]

"""
    PolarData{S, G, GP}

The data of a polar domain, i.e., a domain obtained by collapsing one edge (one pole) or
two opposite edges (two poles) of a rectangular parametric domain; see
[Toshniwal2021](@cite).

The domain is the image of a spline map: the tensor-product spline of a periodic
[`GTBSplineSpace`](@ref) `θ_space` in the first (angular) direction and a non-periodic
space `ρ_space` with interpolatory end points in the second (radial) direction, with a
tensor-product `control_net` as coefficients. The pole is at ``ρ = 0`` and, with two
poles, also at ``ρ = 1``: the control points of the first (and last) ring of the control
net are identical. The rings next to the poles must be coplanar with their pole, so that
the map is ``C^1`` at the poles.

All polar spline spaces on the same polar domain share its `PolarData`, which provides their
geometry, and the data at the poles that is needed to build them.

# Fields
- `univariate_spaces::S`: The univariate spaces `(θ_space, ρ_space)` of the map.
- `control_net::Array{Float64, 3}`: The control net, of size `(num_basis_θ, num_basis_ρ,
    image_dim)` with `image_dim` equal to 2 or 3.
- `two_poles::Bool`: Whether the domain has a second pole at ``ρ = 1``.
- `pole_coordinates::NTuple{2, Matrix{Float64}}`: The barycentric coordinates of the ring
    next to each pole; see `_pole_barycentric_coordinates`. Without a second pole, the
    second matrix is empty.
- `geometry::G`: The physical geometry, i.e. the spline map.
- `parametric_geometry::GP`: The parametric geometry, i.e. the rectangular domain of
    `θ_space ⊗ ρ_space`.

# Constructors
- `PolarData(θ_space::GTBSplineSpace, ρ_space, control_net; two_poles=false)`.
"""
struct PolarData{S, G, GP}
    univariate_spaces::S
    control_net::Array{Float64, 3}
    two_poles::Bool
    pole_coordinates::NTuple{2, Matrix{Float64}}
    geometry::G
    parametric_geometry::GP

    function PolarData(
        θ_space::GTBSplineSpace,
        ρ_space::AbstractFESpace{1, 1},
        control_net::Array{Float64, 3};
        two_poles::Bool=false,
    )
        _check_polar_control_net(
            control_net, get_num_basis(θ_space), get_num_basis(ρ_space), two_poles
        )
        if !is_periodic(θ_space)
            throw(ArgumentError("The angular space must be periodic."))
        end
        _check_radial_end_points(ρ_space; first_derivatives=true)

        # Barycentric coordinates of the rings next to the poles.
        λ_bottom = _pole_barycentric_coordinates(control_net[1, 1, :], control_net[:, 2, :])
        λ_top = if two_poles
            _pole_barycentric_coordinates(control_net[1, end, :], control_net[:, end - 1, :])
        else
            zeros(3, 0)
        end

        tp_space = TensorProductSpace((θ_space, ρ_space))
        geometry = DiscreteGeometry(tp_space, reshape(control_net, :, size(control_net, 3)))
        parametric_geometry = get_parametric_geometry(tp_space)
        univariate_spaces = (θ_space, ρ_space)

        return new{typeof(univariate_spaces), typeof(geometry), typeof(parametric_geometry)}(
            univariate_spaces,
            control_net,
            two_poles,
            (λ_bottom, λ_top),
            geometry,
            parametric_geometry,
        )
    end
end

"""
    get_univariate_spaces(polar_data::PolarData)

Returns the univariate spaces `(θ_space, ρ_space)` of `polar_data`.
"""
get_univariate_spaces(polar_data::PolarData) = polar_data.univariate_spaces

"""
    get_control_net(polar_data::PolarData)

Returns the control net of `polar_data`, of size `(num_basis_θ, num_basis_ρ, image_dim)`.
"""
get_control_net(polar_data::PolarData) = polar_data.control_net

"""
    has_two_poles(polar_data::PolarData)

Returns whether `polar_data` has a second pole at ``ρ = 1``.
"""
has_two_poles(polar_data::PolarData) = polar_data.two_poles

get_geometry(polar_data::PolarData) = polar_data.geometry
get_parametric_geometry(polar_data::PolarData) = polar_data.parametric_geometry

############################################################################################
#                                  Polar spline spaces                                     #
############################################################################################

"""
    AbstractPoleCondition{num_components}

The condition that the functions of a [`PolarSplineSpace`](@ref) with `num_components`
components satisfy at the poles. The number of components is part of the type, so that
conditions can only be combined with spaces with a matching number of components.
"""
abstract type AbstractPoleCondition{num_components} end

"""
    C1AtPole <: AbstractPoleCondition{1}

Scalar functions that are ``C^1`` at the poles (with respect to the spline map). At each
pole, the tensor-product basis functions of the first two rings are replaced by 3 functions
whose coefficients are `1/3` on the first ring and the barycentric coordinates of the
control points on the second ring; see [Toshniwal2021](@cite), Eqs. (68)-(69). These
functions are nonnegative and form a partition of unity.
"""
struct C1AtPole <: AbstractPoleCondition{1} end

"""
    GradientAtPole <: AbstractPoleCondition{2}

Two-component functions ``(u_θ, u_ρ)`` that, at the poles, are the parametric gradients of
the [`C1AtPole`](@ref) functions. The components are built on `dθ_space ⊗ ρ_space` and
`θ_space ⊗ dρ_space`, where `dθ_space` and `dρ_space` are the derivative spaces of the
univariate spaces of the polar data. At each pole, the ``u_θ`` functions of the first ring
are removed, and the ``u_θ`` functions of the second ring and the first ``u_ρ`` functions
are replaced by the parts of the gradients of the second and third `C1AtPole` functions
at that pole; see [Toshniwal2021](@cite), Eq. (84). Consequently, the parametric gradient
maps the `C1AtPole` space of a polar domain into its `GradientAtPole` space, and acts on the
coefficients at a pole as ``g_s = f_{s+1} - f_1``, ``s = 1, 2``.
"""
struct GradientAtPole <: AbstractPoleCondition{2} end

"""
    VanishingAtPole <: AbstractPoleCondition{1}

Scalar functions that vanish at the poles. At each pole, the tensor-product basis
functions that do not vanish there (the first, and last, radial ring) are removed.
"""
struct VanishingAtPole <: AbstractPoleCondition{1} end

"""
    PolarSplineSpace{num_components, C, D, T, TE, TI} <:
        AbstractFESpace{2, num_components, 1}

Polar spline space on the polar domain of a [`PolarData`](@ref), whose functions satisfy the
pole condition `C <: AbstractPoleCondition{num_components}`; see [`C1AtPole`](@ref),
[`GradientAtPole`](@ref) and [`VanishingAtPole`](@ref). The functions are linear
combinations of tensor-product spline functions, given by the extraction matrix
`get_extraction_matrix`, whose rows are the polar basis functions and whose columns are the
tensor-product basis functions of all components, stacked. Away from the poles, every
polar basis function is identical to a tensor-product basis function.

The tensor-product basis functions are used as they are (e.g., partition-of-unity B-splines
for both spline and derivative spaces). The derivatives between the univariate spaces and
their derivative spaces, needed for [`GradientAtPole`](@ref), are computed from these
spaces in the coordinates of the parametric geometry (see `_univariate_derivative_matrix`),
so the polar basis functions at the poles absorb the knot-dependent derivative scalings.

# Basis numbering
- `C1AtPole`: `[pole at ρ = 0 (3); remaining tensor-product functions; pole at ρ = 1 (3)]`.
- `GradientAtPole`: `[pole at ρ = 0 (2); remaining u_θ functions; remaining u_ρ functions;
    pole at ρ = 1 (2)]`.
- `VanishingAtPole`: remaining tensor-product functions.
The remaining tensor-product functions are always in tensor-product order.

# Fields
- `polar_data::D`: The polar data, which provides the geometry.
- `tensor_product_spaces::T`: The tensor-product space of each component.
- `extraction_matrix::SparseArrays.SparseMatrixCSC{Float64, Int}`: The polar extraction
    matrix (polar basis functions × stacked tensor-product basis functions).
- `global_extraction_matrix::SparseArrays.SparseMatrixCSC{Float64, Int}`: Its transpose,
    which maps polar coefficients to tensor-product coefficients.
- `extraction_op::ExtractionOperator`: The element-wise extraction; the block pattern is
    diagonal since the `i`-th tensor-product space only contributes to the `i`-th
    component.
- `dof_partition::Vector{Vector{Vector{Int}}}`: The d.o.f. partition. Poles are interior;
    with one pole, the only boundary is at ``ρ = 1``.

# Constructors
- `PolarSplineSpace(polar_data::PolarData, ::C1AtPole)`: On `θ_space ⊗ ρ_space` of
    `polar_data`.
- `PolarSplineSpace(polar_data::PolarData, ::GradientAtPole)`: On `dθ_space ⊗ ρ_space` and
    `θ_space ⊗ dρ_space` of `polar_data`.
- `PolarSplineSpace(polar_data::PolarData, factor_spaces, ::VanishingAtPole)`: On the
    tensor product of the given univariate `factor_spaces`, which must have the elements of
    `polar_data`, a periodic [`GTBSplineSpace`](@ref) as first space, and a second space in
    which only the first (and, with two poles, the last) function is non-zero at the end
    points.
"""
struct PolarSplineSpace{
    num_components, C <: AbstractPoleCondition{num_components}, D <: PolarData, T, TE, TI
} <: AbstractFESpace{2, num_components, 1}
    polar_data::D
    tensor_product_spaces::T
    extraction_matrix::SparseArrays.SparseMatrixCSC{Float64, Int}
    global_extraction_matrix::SparseArrays.SparseMatrixCSC{Float64, Int}
    extraction_op::ExtractionOperator{
        num_components, num_components, num_components, TE, TI
    }
    dof_partition::Vector{Vector{Vector{Int}}}

    function PolarSplineSpace(polar_data::PolarData, ::C1AtPole)
        θ_space, ρ_space = get_univariate_spaces(polar_data)
        tensor_product_spaces = (TensorProductSpace((θ_space, ρ_space)),)
        E, E_tp = _c1_pole_extraction(polar_data)
        extraction_op, dof_partition = _polar_extraction_data(
            polar_data, tensor_product_spaces, E, E_tp
        )

        return new{
            1,
            C1AtPole,
            typeof(polar_data),
            typeof(tensor_product_spaces),
            get_EI_types(extraction_op)...,
        }(
            polar_data,
            tensor_product_spaces,
            E,
            permutedims(E),
            extraction_op,
            dof_partition,
        )
    end

    function PolarSplineSpace(polar_data::PolarData, ::GradientAtPole)
        θ_space, ρ_space = get_univariate_spaces(polar_data)
        dθ_space = get_derivative_space(θ_space)
        dρ_space = get_derivative_space(ρ_space)
        tensor_product_spaces = (
            TensorProductSpace((dθ_space, ρ_space)), TensorProductSpace((θ_space, dρ_space))
        )
        D_θ = _univariate_derivative_matrix(θ_space, dθ_space)
        D_ρ = _univariate_derivative_matrix(ρ_space, dρ_space)
        num_basis_θ, num_basis_ρ = get_num_basis(θ_space), get_num_basis(ρ_space)
        _check_polar_derivative_matrices(D_θ, D_ρ, num_basis_θ, num_basis_ρ)
        E_c1, _ = _c1_pole_extraction(polar_data)
        E, E_tp = _gradient_pole_extraction(
            E_c1, D_θ, D_ρ, num_basis_θ, num_basis_ρ, has_two_poles(polar_data)
        )
        extraction_op, dof_partition = _polar_extraction_data(
            polar_data, tensor_product_spaces, E, E_tp
        )

        return new{
            2,
            GradientAtPole,
            typeof(polar_data),
            typeof(tensor_product_spaces),
            get_EI_types(extraction_op)...,
        }(
            polar_data,
            tensor_product_spaces,
            E,
            permutedims(E),
            extraction_op,
            dof_partition,
        )
    end

    function PolarSplineSpace(
        polar_data::PolarData,
        factor_spaces::Tuple{GTBSplineSpace, AbstractFESpace{1, 1}},
        ::VanishingAtPole,
    )
        if !is_periodic(factor_spaces[1])
            throw(ArgumentError("The angular space must be periodic."))
        end
        _check_radial_end_points(factor_spaces[2]; two_poles=has_two_poles(polar_data))
        tensor_product_spaces = (TensorProductSpace(factor_spaces),)
        E, E_tp = _vanishing_pole_extraction(
            get_num_basis(factor_spaces[1]),
            get_num_basis(factor_spaces[2]),
            has_two_poles(polar_data),
        )
        extraction_op, dof_partition = _polar_extraction_data(
            polar_data, tensor_product_spaces, E, E_tp
        )

        return new{
            1,
            VanishingAtPole,
            typeof(polar_data),
            typeof(tensor_product_spaces),
            get_EI_types(extraction_op)...,
        }(
            polar_data,
            tensor_product_spaces,
            E,
            permutedims(E),
            extraction_op,
            dof_partition,
        )
    end
end

############################################################################################
#                                         Getters                                          #
############################################################################################

"""
    get_pole_condition(space::PolarSplineSpace)

Returns the condition at the poles of the functions of `space`; see
[`AbstractPoleCondition`](@ref).
"""
get_pole_condition(::PolarSplineSpace{num_components, C}) where {num_components, C} = C()

"""
    get_polar_data(space::PolarSplineSpace)

Returns the [`PolarData`](@ref) of `space`.
"""
get_polar_data(space::PolarSplineSpace) = space.polar_data

"""
    get_tensor_product_spaces(space::PolarSplineSpace)

Returns the tensor-product spaces of the components of `space`.
"""
get_tensor_product_spaces(space::PolarSplineSpace) = space.tensor_product_spaces

get_control_net(space::PolarSplineSpace) = get_control_net(get_polar_data(space))
has_two_poles(space::PolarSplineSpace) = has_two_poles(get_polar_data(space))
get_geometry(space::PolarSplineSpace) = get_geometry(get_polar_data(space))
function get_parametric_geometry(space::PolarSplineSpace)
    return get_parametric_geometry(get_polar_data(space))
end

"""
    get_extraction_matrix(space::PolarSplineSpace)

Returns the polar extraction matrix of `space`. Its rows are the polar basis functions and
its columns the tensor-product basis functions of all components, stacked in the order of
`get_tensor_product_spaces`.
"""
get_extraction_matrix(space::PolarSplineSpace) = space.extraction_matrix

"""
    assemble_global_extraction_matrix(space::PolarSplineSpace)

Returns the matrix that maps the coefficients of the polar basis functions to those of the
(stacked) tensor-product basis functions, i.e. the transpose of `get_extraction_matrix`.
"""
function assemble_global_extraction_matrix(space::PolarSplineSpace)
    return space.global_extraction_matrix
end

function get_max_local_dim(space::PolarSplineSpace)
    return sum(get_max_local_dim, get_tensor_product_spaces(space))
end

"""
    get_support(space::PolarSplineSpace, basis_id::Int)

Returns the elements on which the polar basis function `basis_id` of `space` is supported:
the union of the supports of the tensor-product basis functions it combines.
"""
function get_support(space::PolarSplineSpace, basis_id::Int)
    E = assemble_global_extraction_matrix(space)
    tp_ids = view(SparseArrays.rowvals(E), SparseArrays.nzrange(E, basis_id))
    support = Int[]
    map(get_tensor_product_spaces(space), _component_offsets(space)) do tp_space, offset
        num_basis = get_num_basis(tp_space)
        for id in tp_ids
            if offset < id <= offset + num_basis
                append!(support, get_support(tp_space, id - offset))
            end
        end

        return nothing
    end

    return sort!(unique!(support))
end

# Offsets of the tensor-product basis functions of each component in the stacked numbering
# of the extraction matrix.
_component_offsets(::PolarSplineSpace{1}) = (0,)
function _component_offsets(space::PolarSplineSpace{2})
    return (0, get_num_basis(first(get_tensor_product_spaces(space))))
end

# The elements are those of the parametric (rectangular) domain of the tensor-product
# spaces; the polar geometry is a `DiscreteGeometry`, which does not provide element
# vertices.
function get_element_lengths(space::PolarSplineSpace, element_id::Int)
    return get_element_lengths(first(get_tensor_product_spaces(space)), element_id)
end

function get_element_vertices(space::PolarSplineSpace, element_id::Int)
    return get_element_vertices(first(get_tensor_product_spaces(space)), element_id)
end

function get_local_basis(
    space::PolarSplineSpace{1},
    element_id::Int,
    xi::Points.AbstractPoints{2},
    nderivatives::Int,
)
    return evaluate(only(get_tensor_product_spaces(space)), element_id, xi, nderivatives)
end

# For multi-component spaces, the component spaces are the tensor-product spaces of the
# input components of the extraction, so the default `get_local_basis` evaluates them.
get_component_spaces(space::PolarSplineSpace{2}) = get_tensor_product_spaces(space)

############################################################################################
#                                     Construction helpers                                 #
############################################################################################

"""
    _polar_extraction_data(
        polar_data::PolarData,
        tensor_product_spaces::NTuple{num_components, TensorProductSpace},
        E::SparseArrays.SparseMatrixCSC{Float64, Int},
        E_tp::Vector{Int},
    ) where {num_components}

Checks that the tensor-product spaces have the elements of the polar domain, and builds the
element-wise extraction operator and the d.o.f. partition of a polar spline space with
extraction matrix `E`; see `_build_polar_extraction_operator` and
`_build_polar_dof_partition`.
"""
function _polar_extraction_data(
    polar_data::PolarData,
    tensor_product_spaces::T,
    E::SparseArrays.SparseMatrixCSC{Float64, Int},
    E_tp::Vector{Int},
) where {num_components, T <: NTuple{num_components, TensorProductSpace}}
    num_elements = Geometry.get_num_elements(get_geometry(polar_data))
    if any(space -> get_num_elements(space) != num_elements, tensor_product_spaces)
        throw(
            ArgumentError(
                LazyString(
                    "The polar domain has ",
                    num_elements,
                    " elements, but the tensor-product spaces have ",
                    map(get_num_elements, tensor_product_spaces),
                    ".",
                ),
            ),
        )
    end
    extraction_op = _build_polar_extraction_operator(E, tensor_product_spaces)
    dof_partition = _build_polar_dof_partition(
        E_tp, tensor_product_spaces, has_two_poles(polar_data)
    )

    return extraction_op, dof_partition
end

"""
    _check_radial_end_points(
        space::AbstractFESpace{1, 1}; two_poles::Bool=true, first_derivatives::Bool=false
    )

Checks that, at the start of the univariate `space` (and at its end if `two_poles`), only
the first (last) basis function is non-zero and, if `first_derivatives`, that only the first
(last) two basis functions have a non-zero first derivative. These are the properties of
the radial spaces that the constructions at the poles rely on.

# Exceptions
- `ArgumentError`: If one of the above does not hold.
"""
function _check_radial_end_points(
    space::AbstractFESpace{1, 1}; two_poles::Bool=true, first_derivatives::Bool=false
)
    num_basis = get_num_basis(space)
    nderivatives = first_derivatives ? 1 : 0
    for at_start in (two_poles ? (true, false) : (true,))
        values = _global_end_point_values(space, at_start, nderivatives)
        ends = at_start ? (1, 1:2) : (num_basis, (num_basis - 1):num_basis)
        nonzero = map(v -> findall(x -> abs(x) > 1e-12 * maximum(abs, v), v), values)
        if nonzero[1] != [ends[1]] || (first_derivatives && !issubset(nonzero[2], ends[2]))
            throw(
                ArgumentError(
                    "The radial space must be non-periodic with interpolatory end points."
                ),
            )
        end
    end

    return nothing
end

"""
    _global_end_point_values(space::AbstractFESpace{1, 1}, at_start::Bool, nderivatives::Int)

Evaluates all basis functions of the univariate `space` and their derivatives up to order
`nderivatives` at the start (or end) of its domain.

# Returns
- `::Vector{Vector{Float64}}`: The values of the derivatives of order `0, …, nderivatives`
    of all basis functions, with respect to the canonical coordinate of the element.
"""
function _global_end_point_values(
    space::AbstractFESpace{1, 1}, at_start::Bool, nderivatives::Int
)
    element_id = at_start ? 1 : get_num_elements(space)
    xi = Points.TensorProductPoints(([at_start ? 0.0 : 1.0],))
    evaluations = evaluate(space, element_id, xi, nderivatives)
    indices = get_basis_indices(space, element_id)
    values = [zeros(get_num_basis(space)) for _ in 0:nderivatives]
    for k in 0:nderivatives
        values[k + 1][indices] .= evaluations[k + 1][1][1][1, :]
    end

    return values
end

"""
    _check_polar_control_net(
        control_net::Array{Float64, 3}, num_basis_θ::Int, num_basis_ρ::Int, two_poles::Bool
    )

Checks the size of the polar `control_net` and that it is collapsed at the poles.

# Exceptions
- `ArgumentError`: If the size of the control net does not match the number of basis
    functions, if there are too few radial basis functions, or if a pole ring is not
    collapsed to a single point.
"""
function _check_polar_control_net(
    control_net::Array{Float64, 3}, num_basis_θ::Int, num_basis_ρ::Int, two_poles::Bool
)
    if size(control_net, 1) != num_basis_θ || size(control_net, 2) != num_basis_ρ
        throw(
            ArgumentError(
                LazyString(
                    "The control net has size ",
                    size(control_net)[1:2],
                    ", but the spaces have ",
                    (num_basis_θ, num_basis_ρ),
                    " basis functions.",
                ),
            ),
        )
    end

    if !(2 <= size(control_net, 3) <= 3)
        throw(ArgumentError("The control points must be 2- or 3-dimensional."))
    end

    if num_basis_θ < 3
        throw(ArgumentError("At least 3 angular basis functions are required."))
    end

    min_num_basis_ρ = two_poles ? 4 : 3
    if num_basis_ρ < min_num_basis_ρ
        throw(
            ArgumentError(
                LazyString(
                    "At least ",
                    min_num_basis_ρ,
                    " radial basis functions are required. Got ",
                    num_basis_ρ,
                    ".",
                ),
            ),
        )
    end

    scale = maximum(abs, control_net)
    pole_rings = two_poles ? (1, num_basis_ρ) : (1,)
    for j in pole_rings
        pole = control_net[1, j, :]
        if any(
            i -> maximum(abs, control_net[i, j, :] .- pole) > 1e-12 * scale, 1:num_basis_θ
        )
            throw(
                ArgumentError(
                    LazyString(
                        "The control points of radial index ",
                        j,
                        " must all be identical (collapsed to a pole).",
                    ),
                ),
            )
        end
    end

    return nothing
end

"""
    _univariate_derivative_matrix(
        space::AbstractFESpace{1, 1}, derivative_space::AbstractFESpace{1, 1}
    )

Computes the matrix `D` such that the derivative of the `i`-th basis function of `space` is
``\\sum_j D_{ji} B_j``, where ``B_j`` are the basis functions of `derivative_space`. The
derivative is taken with respect to the coordinate of the (parametric) geometry of `space`,
so `D` contains the knot-dependent scalings of the derivative (e.g., ``p/(t_{i+p+1} -
t_{i+1})`` for partition-of-unity B-splines).

In general, `D` is computed element by element, by fitting the derivatives of the local
basis functions of `space` with the local basis functions of `derivative_space`; see
`_fitted_derivative_matrix`. This fit is exact since the derivatives lie in
`derivative_space`. For polynomial B-splines, `D` is known explicitly; see the method for
`BSplineSpace{Bernstein}` below.

# Returns
- `::SparseArrays.SparseMatrixCSC{Float64, Int}`: The derivative matrix of size
    `(get_num_basis(derivative_space), get_num_basis(space))`.
"""
function _univariate_derivative_matrix(
    space::AbstractFESpace{1, 1}, derivative_space::AbstractFESpace{1, 1}
)
    return _fitted_derivative_matrix(space, derivative_space)
end

"""
    _univariate_derivative_matrix(
        space::BSplineSpace{Bernstein}, derivative_space::BSplineSpace{Bernstein}
    )

For polynomial B-splines of degree ``p`` with knots ``t_1, …, t_{n+p+1}``, the derivative of
the ``i``-th B-spline is ``c_{i-1} B_{i-1} - c_i B_i``, with ``c_j = p / (t_{j+p+1} -
t_{j+1})`` and ``B_j`` the B-splines of degree ``p - 1`` on the knots without the first and
last one (with ``c_0 = c_n = 0``). `D` is thus bidiagonal, with ``D_{jj} = -c_j`` and
``D_{j,j+1} = c_j``, and is assembled directly from the knots.

This requires `derivative_space` to be the B-spline space of degree ``p - 1`` on those knots,
as returned by `get_derivative_space`, and `space` to have open end knots and continuous
interior breakpoints. Otherwise, `D` is fitted as in the general method.
"""
function _univariate_derivative_matrix(
    space::BSplineSpace{Bernstein}, derivative_space::BSplineSpace{Bernstein}
)
    if !_is_bspline_derivative_space(space, derivative_space)
        return _fitted_derivative_matrix(space, derivative_space)
    end

    knot_vector = get_knot_vector(space)
    degree = get_polynomial_degree(space)
    num_basis = get_num_basis(space)
    rows = Int[]
    cols = Int[]
    vals = Float64[]
    for j in 1:(num_basis - 1)
        c =
            degree / (
                get_knot_value(knot_vector, j + degree + 1) -
                get_knot_value(knot_vector, j + 1)
            )
        append!(rows, (j, j))
        append!(cols, (j, j + 1))
        append!(vals, (-c, c))
    end

    return SparseArrays.sparse(rows, cols, vals, num_basis - 1, num_basis)
end

"""
    _is_bspline_derivative_space(
        space::BSplineSpace{Bernstein}, derivative_space::BSplineSpace{Bernstein}
    )

Returns whether the explicit derivative formula of `_univariate_derivative_matrix` applies
to `space` and `derivative_space`. The formula writes the derivative of each B-spline of
`space` (degree ``p``, knots ``t``) in terms of the B-splines of degree ``p - 1`` on ``t``
without its first and last knot, numbered in the same order. This requires that:
- `derivative_space` is exactly that space (same breakpoints, degree ``p - 1``, the same
    interior multiplicities and multiplicity ``p`` at the ends), as returned by
    `get_derivative_space`;
- `space` has open end knots (multiplicity ``p + 1``);
- every interior breakpoint of `space` has multiplicity at most ``p`` (`space` is at least
    ``C^0`` there). At a ``C^{-1}`` breakpoint, one of the B-splines of degree ``p - 1`` is
    identically zero; `get_derivative_space` leaves it out, which shifts the numbering.
"""
function _is_bspline_derivative_space(
    space::BSplineSpace{Bernstein}, derivative_space::BSplineSpace{Bernstein}
)
    degree = get_polynomial_degree(space)
    multiplicity = get_multiplicity_vector(space)
    interior = multiplicity[2:(end - 1)]

    return degree >= 1 &&
           get_polynomial_degree(derivative_space) == degree - 1 &&
           first(multiplicity) == last(multiplicity) == degree + 1 &&
           all(<=(degree), interior) &&
           get_multiplicity_vector(derivative_space) == [degree; interior; degree] &&
           get_breakpoints(get_knot_vector(derivative_space)) ==
           get_breakpoints(get_knot_vector(space))
end

"""
    _fitted_derivative_matrix(
        space::AbstractFESpace{1, 1}, derivative_space::AbstractFESpace{1, 1}
    )

Computes the derivative matrix of `_univariate_derivative_matrix` element by element, by
fitting the derivatives of the local basis functions of `space` with the local basis
functions of `derivative_space`.
"""
function _fitted_derivative_matrix(
    space::AbstractFESpace{1, 1}, derivative_space::AbstractFESpace{1, 1}
)
    D = zeros(get_num_basis(derivative_space), get_num_basis(space))
    for element_id in 1:get_num_elements(space)
        indices = get_basis_indices(space, element_id)
        derivative_indices = get_basis_indices(derivative_space, element_id)
        num_points = max(length(indices), length(derivative_indices)) + 2
        xi = Points.TensorProductPoints((collect(range(0.0, 1.0; length=num_points)),))
        # Derivatives w.r.t. the canonical coordinate, scaled to the parametric coordinate.
        element_length = get_element_lengths(space, element_id)[1]
        derivatives = evaluate(space, element_id, xi, 1)[2][1][1] ./ element_length
        derivative_basis = evaluate(derivative_space, element_id, xi, 0)[1][1][1]
        D[derivative_indices, indices] .= derivative_basis \ derivatives
    end
    D[abs.(D) .< 1e-12 * maximum(abs, D)] .= 0.0

    return SparseArrays.sparse(D)
end

"""
    _check_polar_derivative_matrices(
        D_θ::AbstractMatrix, D_ρ::AbstractMatrix, num_basis_θ::Int, num_basis_ρ::Int
    )

Checks the structure that the polar construction requires from the univariate derivative
matrices: the angular space must be periodic (its derivative space has the same dimension
and annihilates constants), and the first and last radial derivative basis functions must
only involve the first two and last two radial basis functions, respectively.

# Exceptions
- `ArgumentError`: If one of the above does not hold.
"""
function _check_polar_derivative_matrices(
    D_θ::AbstractMatrix, D_ρ::AbstractMatrix, num_basis_θ::Int, num_basis_ρ::Int
)
    if size(D_θ) != (num_basis_θ, num_basis_θ) ||
        maximum(abs, D_θ * ones(num_basis_θ)) > 1e-10 * maximum(abs, D_θ)
        throw(ArgumentError("The angular space must be periodic."))
    end

    first_row = findall(!iszero, D_ρ[1, :])
    last_row = findall(!iszero, D_ρ[end, :])
    if size(D_ρ) != (num_basis_ρ - 1, num_basis_ρ) ||
        !issubset(first_row, 1:2) ||
        !issubset(last_row, (num_basis_ρ - 1):num_basis_ρ)
        throw(
            ArgumentError(
                "The radial space must be non-periodic with interpolatory end points."
            ),
        )
    end

    return nothing
end

"""
    _pole_barycentric_coordinates(pole::AbstractVector, ring::AbstractMatrix)

Computes the barycentric coordinates of the control points of the ring around a pole.

The points `ring[i, :]` are first expressed in coordinates relative to the `pole`; for
3-dimensional control points, these are in-plane coordinates in the plane through the pole
that contains the ring. The coordinates are then scaled by the largest distance to the
pole, so that all points lie in the unit disk, and the barycentric coordinates are taken
with respect to the triangle with vertices `(2, 0)`, `(-1, √3)` and `(-1, -√3)` (which
contains the unit disk, and has the pole as its centroid); see [Toshniwal2021](@cite), Eq.
(66).

# Returns
- `::Matrix{Float64}`: The barycentric coordinates, of size `(3, size(ring, 1))`. They are
    nonnegative and every column sums to one.

# Exceptions
- `ArgumentError`: If the ring points coincide with the pole, are collinear with it, or (in
    3 dimensions) are not coplanar with it.
"""
function _pole_barycentric_coordinates(pole::AbstractVector, ring::AbstractMatrix)
    num_points, dim = size(ring)
    X = ring .- permutedims(pole)
    scale = maximum(LinearAlgebra.norm, eachrow(X))
    if iszero(scale)
        throw(ArgumentError("The control points around a pole coincide with the pole."))
    end

    if dim == 2
        Y = X
    else
        normal = sum(
            LinearAlgebra.cross(X[i, :], X[mod1(i + 1, num_points), :]) for
            i in 1:num_points
        )
        normal_norm = LinearAlgebra.norm(normal)
        if normal_norm <= 1e-12 * scale^2
            throw(ArgumentError("The control points around a pole do not fan around it."))
        end
        normal ./= normal_norm
        if maximum(abs, X * normal) > 1e-10 * scale
            throw(
                ArgumentError(
                    "The control points around a pole must be coplanar with the pole."
                ),
            )
        end
        e_1 = X[1, :] .- LinearAlgebra.dot(X[1, :], normal) .* normal
        e_1 ./= LinearAlgebra.norm(e_1)
        e_2 = LinearAlgebra.cross(normal, e_1)
        Y = [X * e_1 X * e_2]
    end

    if LinearAlgebra.rank(Y; rtol=1e-10) < 2
        throw(ArgumentError("The control points around a pole are collinear with it."))
    end

    Y = Y ./ maximum(LinearAlgebra.norm, eachrow(Y))
    λ = _POLAR_BARYCENTRIC_MAP * vcat(permutedims(Y), ones(1, num_points))
    λ[abs.(λ) .< 1e-14] .= 0.0

    return λ
end

"""
    _sparse_from_triplets(rows, cols, vals, num_rows, num_cols)

Assembles a sparse matrix and removes entries with magnitude below `1e-14`.
"""
function _sparse_from_triplets(
    rows::Vector{Int},
    cols::Vector{Int},
    vals::Vector{Float64},
    num_rows::Int,
    num_cols::Int,
)
    M = SparseArrays.sparse(rows, cols, vals, num_rows, num_cols)
    SparseArrays.fkeep!((i, j, x) -> abs(x) > 1e-14, M)

    return M
end

"""
    _c1_pole_extraction(polar_data::PolarData)

Builds the extraction matrix of the [`C1AtPole`](@ref) space of `polar_data`.

# Returns
- `::SparseArrays.SparseMatrixCSC{Float64, Int}`: The extraction matrix.
- `::Vector{Int}`: For every polar basis function, the tensor-product basis function it is
    identical to, or `0` for the basis functions at the poles.
"""
function _c1_pole_extraction(polar_data::PolarData)
    θ_space, ρ_space = get_univariate_spaces(polar_data)
    num_basis_θ, num_basis_ρ = get_num_basis(θ_space), get_num_basis(ρ_space)
    λ_bottom, λ_top = polar_data.pole_coordinates
    two_poles = has_two_poles(polar_data)
    tp_index(i, j) = i + (j - 1) * num_basis_θ
    last_interior_ring = two_poles ? num_basis_ρ - 2 : num_basis_ρ
    num_basis = 3 * (1 + two_poles) + num_basis_θ * (last_interior_ring - 2)

    rows, cols, vals = Int[], Int[], Float64[]
    E_tp = zeros(Int, num_basis)
    # Pole at ρ = 0.
    for s in 1:3, i in 1:num_basis_θ
        append!(rows, (s, s))
        append!(cols, (tp_index(i, 1), tp_index(i, 2)))
        append!(vals, (1 / 3, λ_bottom[s, i]))
    end
    # Remaining tensor-product basis functions.
    row = 3
    for j in 3:last_interior_ring, i in 1:num_basis_θ
        row += 1
        push!(rows, row)
        push!(cols, tp_index(i, j))
        push!(vals, 1.0)
        E_tp[row] = tp_index(i, j)
    end
    # Pole at ρ = 1.
    if two_poles
        for s in 1:3, i in 1:num_basis_θ
            append!(rows, (row + s, row + s))
            append!(cols, (tp_index(i, num_basis_ρ), tp_index(i, num_basis_ρ - 1)))
            append!(vals, (1 / 3, λ_top[s, i]))
        end
    end

    E = _sparse_from_triplets(rows, cols, vals, num_basis, num_basis_θ * num_basis_ρ)

    return E, E_tp
end

"""
    _gradient_pole_extraction(
        E_c1::SparseArrays.SparseMatrixCSC{Float64, Int},
        D_θ::AbstractMatrix,
        D_ρ::AbstractMatrix,
        num_basis_θ::Int,
        num_basis_ρ::Int,
        two_poles::Bool,
    )

Builds the extraction matrix of the [`GradientAtPole`](@ref) space from the extraction
`E_c1` of the [`C1AtPole`](@ref) space and the univariate derivative matrices. The columns
are the tensor-product ``u_θ`` basis functions (`dθ_space ⊗ ρ_space`) followed by the
``u_ρ`` basis functions (`θ_space ⊗ dρ_space`).

# Returns
- `::SparseArrays.SparseMatrixCSC{Float64, Int}`: The extraction matrix.
- `::Vector{Int}`: For every polar basis function, the (stacked) tensor-product basis
    function it is identical to, or `0` for the basis functions at the poles.
"""
function _gradient_pole_extraction(
    E_c1::SparseArrays.SparseMatrixCSC{Float64, Int},
    D_θ::AbstractMatrix,
    D_ρ::AbstractMatrix,
    num_basis_θ::Int,
    num_basis_ρ::Int,
    two_poles::Bool,
)
    # Tensor-product indices of the u_θ (component 1) and u_ρ (component 2) functions.
    offset = num_basis_θ * num_basis_ρ
    tp_index_1(i, j) = i + (j - 1) * num_basis_θ
    tp_index_2(i, j) = offset + i + (j - 1) * num_basis_θ
    num_tp = offset + num_basis_θ * (num_basis_ρ - 1)

    # Tensor-product gradient, with stacked components.
    D_tp = vcat(
        kron(SparseArrays.sparse(LinearAlgebra.I, num_basis_ρ, num_basis_ρ), D_θ),
        kron(D_ρ, SparseArrays.sparse(LinearAlgebra.I, num_basis_θ, num_basis_θ)),
    )

    last_ring_1 = two_poles ? num_basis_ρ - 2 : num_basis_ρ
    last_ring_2 = two_poles ? num_basis_ρ - 2 : num_basis_ρ - 1
    num_basis =
        2 * (1 + two_poles) +
        num_basis_θ * (last_ring_1 - 2) +
        num_basis_θ * (last_ring_2 - 1)

    rows, cols, vals = Int[], Int[], Float64[]
    E_tp = zeros(Int, num_basis)

    # Adds the parts of ∇Pₛ₊₁, s = 1, 2, on the u_θ functions of `ring_1` and the u_ρ
    # functions of `ring_2` as the rows `row + s`. Here P are the C1AtPole functions at a
    # pole, given by the rows `pole_rows` of E_c1. The u_θ functions of the collapsed ring,
    # `ring_0`, are removed, and the gradient must vanish there (P is constant on that
    # ring). Since the P at the pole sum to one on the replaced functions, ∇P₁ is minus the
    # sum of the two added functions there; see [Toshniwal2021, Eq. (84)].
    function add_pole!(row, pole_rows, ring_0, ring_1, ring_2)
        for s in 1:2
            d_coeffs = D_tp * Vector(E_c1[pole_rows[s + 1], :])
            scale = maximum(abs, d_coeffs)
            for i in 1:num_basis_θ
                if abs(d_coeffs[tp_index_1(i, ring_0)]) > 1e-12 * scale
                    throw(
                        ArgumentError(
                            "The gradient of the C¹ functions does not vanish on " *
                            "the collapsed ring.",
                        ),
                    )
                end
                append!(rows, (row + s, row + s))
                append!(cols, (tp_index_1(i, ring_1), tp_index_2(i, ring_2)))
                append!(
                    vals, (d_coeffs[tp_index_1(i, ring_1)], d_coeffs[tp_index_2(i, ring_2)])
                )
            end
        end

        return row + 2
    end

    # Pole at ρ = 0.
    row = add_pole!(0, 1:3, 1, 2, 1)
    # Remaining u_θ and u_ρ tensor-product basis functions.
    for j in 3:last_ring_1, i in 1:num_basis_θ
        row += 1
        push!(rows, row)
        push!(cols, tp_index_1(i, j))
        push!(vals, 1.0)
        E_tp[row] = tp_index_1(i, j)
    end
    for j in 2:last_ring_2, i in 1:num_basis_θ
        row += 1
        push!(rows, row)
        push!(cols, tp_index_2(i, j))
        push!(vals, 1.0)
        E_tp[row] = tp_index_2(i, j)
    end
    # Pole at ρ = 1.
    if two_poles
        num_basis_c1 = size(E_c1, 1)
        add_pole!(
            row,
            (num_basis_c1 - 2):num_basis_c1,
            num_basis_ρ,
            num_basis_ρ - 1,
            num_basis_ρ - 1,
        )
    end

    E = _sparse_from_triplets(rows, cols, vals, num_basis, num_tp)

    return E, E_tp
end

"""
    _vanishing_pole_extraction(num_basis_1::Int, num_basis_2::Int, two_poles::Bool)

Builds the extraction matrix of the [`VanishingAtPole`](@ref) space on a tensor-product
space with `num_basis_1 × num_basis_2` basis functions: the functions of the first (and,
with two poles, the last) radial index are removed.

# Returns
- `::SparseArrays.SparseMatrixCSC{Float64, Int}`: The extraction matrix.
- `::Vector{Int}`: For every polar basis function, the tensor-product basis function it is
    identical to.
"""
function _vanishing_pole_extraction(num_basis_1::Int, num_basis_2::Int, two_poles::Bool)
    last_ring = two_poles ? num_basis_2 - 1 : num_basis_2
    E_tp = [i + (j - 1) * num_basis_1 for j in 2:last_ring for i in 1:num_basis_1]
    num_basis = length(E_tp)
    E = _sparse_from_triplets(
        collect(1:num_basis), E_tp, ones(num_basis), num_basis, num_basis_1 * num_basis_2
    )

    return E, E_tp
end

"""
    _build_polar_extraction_operator(
        E::SparseArrays.SparseMatrixCSC{Float64, Int},
        tensor_product_spaces::NTuple{num_components, TensorProductSpace},
    ) where {num_components}

Converts the global polar extraction matrix `E` into an element-wise
[`ExtractionOperator`](@ref) with a diagonal block pattern.
"""
function _build_polar_extraction_operator(
    E::SparseArrays.SparseMatrixCSC{Float64, Int}, tensor_product_spaces::T
) where {num_components, T <: NTuple{num_components, TensorProductSpace}}
    num_elements = get_num_elements(tensor_product_spaces[1])
    offsets = cumsum([0; collect(map(get_num_basis, tensor_product_spaces))])
    extraction_coefficients = Vector{NTuple{num_components, Matrix{Float64}}}(
        undef, num_elements
    )
    basis_indices = Vector{Indices{num_components, Vector{Int}}}(undef, num_elements)
    for element_id in 1:num_elements
        component_indices = ntuple(num_components) do component
            cols =
                collect(get_basis_indices(tensor_product_spaces[component], element_id)) .+
                offsets[component]
            return sort!(unique!(SparseArrays.findnz(E[:, cols])[1]))
        end
        blocks = ntuple(num_components) do component
            cols =
                collect(get_basis_indices(tensor_product_spaces[component], element_id)) .+
                offsets[component]
            return Matrix(permutedims(E[component_indices[component], cols]))
        end
        all_indices = sort!(unique!(vcat(component_indices...)))
        basis_indices[element_id] = Indices(all_indices, component_indices)
        extraction_coefficients[element_id] = blocks
    end
    block_pattern = ntuple(component -> (component, component), num_components)

    return ExtractionOperator{num_components}(
        block_pattern, extraction_coefficients, basis_indices, num_elements, size(E, 1)
    )
end

"""
    _build_polar_dof_partition(
        E_tp::Vector{Int},
        tensor_product_spaces::NTuple{num_components, TensorProductSpace},
        two_poles::Bool,
    ) where {num_components}

Builds the d.o.f. partition of a polar spline space from those of its tensor-product
spaces. The poles and the periodic angular direction are not boundaries, so the only
boundary is at ``ρ = 1`` (with a single pole), where each polar basis function inherits the
part of the tensor-product basis function it is identical to.
"""
function _build_polar_dof_partition(
    E_tp::Vector{Int}, tensor_product_spaces::T, two_poles::Bool
) where {num_components, T <: NTuple{num_components, TensorProductSpace}}
    offsets = cumsum([0; collect(map(get_num_basis, tensor_product_spaces))])
    # Whether every (stacked) tensor-product basis function is in a part at ρ = 1.
    at_top = falses(offsets[end])
    for component in 1:num_components
        tp_space = tensor_product_spaces[component]
        tp_partition = only(get_dof_partition(tp_space))
        factor_num_parts = map(
            space -> length(only(get_dof_partition(space))), get_factor_spaces(tp_space)
        )
        part_ids = CartesianIndices(factor_num_parts)
        for (part, indices) in enumerate(tp_partition)
            radial_part = part_ids[part][2]
            if radial_part == factor_num_parts[2] && factor_num_parts[2] > 1
                at_top[collect(indices) .+ offsets[component]] .= true
            end
        end
    end

    # The partition of a 2D space has 3 × 3 parts: (angular, radial) with the angular part
    # running fastest. Only the interior angular parts are used, since θ is periodic.
    interior_part, top_part = 5, 8
    dof_partition = [Int[] for _ in 1:9]
    for (polar_id, tp_id) in enumerate(E_tp)
        if !two_poles && !iszero(tp_id) && at_top[tp_id]
            push!(dof_partition[top_part], polar_id)
        else
            push!(dof_partition[interior_part], polar_id)
        end
    end

    return [dof_partition]
end
