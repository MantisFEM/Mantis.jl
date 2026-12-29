################################################################################
# Univariate and tensor-product B-spline space creation functions
################################################################################

"""
    create_bspline_space(
        starting_point::Float64,
        box_size::Float64,
        num_elements::Int,
        section_space::F,
        regularity::Int;
        n_dofs_left::Int=1,
        n_dofs_right::Int=1,
    ) where {F <: AbstractCanonicalSpace}

Create a 1D B-spline space based on the provided starting point, box size, number of
elements, section space, and regularity. It constructs a uniform distribution of
breakpoints and uses them to define a `Geometry.CartesianGeometry` object. The function
then creates a regularity vector, with the first and last entries set to -1 to ensure an
open knot vector, and returns the corresponding `BSplineSpace`. Optional arguments include
the number of degrees of freedom on the left and right boundaries.

# Arguments
- `starting_point::Float64`: The coordinate of the starting point of the B-spline space.
- `box_size::Float64`: The size of the space along the single dimension.
- `num_elements::Int`: The number of elements along the dimension.
- `section_space::F`: The section space to use for the B-spline basis functions.
- `regularity::Int`: The regularity (smoothness) between consecutive B-spline basis
    functions, typically between 0 and `degree - 1`.
- `n_dofs_left::Int`: The number of degrees of freedom on the left boundary.
- `n_dofs_right::Int`: The number of degrees of freedom on the right boundary.

# Returns
- `::BSplineSpace`: The generated B-spline space.

# Examples
```julia
# Create a 1D B-spline space
start_1d = 0.0
size_1d = 10.0
elements_1d = 100
degree = 3
regularity = 2
section_space = Bernstein(degree)
bspline_space_1d = create_bspline_space(start_1d, size_1d, elements_1d, section_space, regularity)
```
"""
function create_bspline_space(
    starting_point::Float64,
    box_size::Float64,
    num_elements::Int,
    section_space::F,
    regularity::Int;
    n_dofs_left::Int=1,
    n_dofs_right::Int=1,
) where {F <: AbstractCanonicalSpace}
    if box_size > 0.0
        nothing
    else
        throw(ArgumentError("The argument 'box_size' must be greater than 0."))
    end

    breakpoints = LinRange(starting_point, starting_point + box_size, num_elements + 1)
    geometry = Geometry.CartesianGeometry(breakpoints) # parametric & physical
    regularity_vector = fill(regularity, (num_elements + 1,))
    regularity_vector[1] = regularity_vector[end] = -1 # Open knot vector

    return BSplineSpace(
        geometry, geometry, section_space, regularity_vector, n_dofs_left, n_dofs_right
    )
end

"""
    create_bspline_space(
        starting_point::Float64,
        box_size::Float64,
        num_elements::Int,
        degree::Int,
        regularity::Int;
        n_dofs_left::Int=1,
        n_dofs_right::Int=1,
    )

Create a piecewise-polynomial 1D B-spline space based on the provided starting point, box
size, number of elements, polynomial degree, and regularity. It constructs a uniform
distribution of breakpoints and uses them to define a `Geometry.CartesianGeometry` object.
The function then creates a regularity vector, with the first and last entries set to -1 to
ensure an open knot vector, and returns the corresponding `BSplineSpace`. Optional
arguments include the number of degrees of freedom on the left and right boundaries.

# Arguments
- `starting_point::Float64`: The coordinate of the starting point of the B-spline space.
- `box_size::Float64`: The size of the space along the single dimension.
- `num_elements::Int`: The number of elements along the dimension.
- `degree::Int`: The polynomial degree on each element.
- `regularity::Int`: The regularity (smoothness) between consecutive B-spline basis
    functions, typically between 0 and `degree - 1`.
- `n_dofs_left::Int`: The number of degrees of freedom on the left boundary.
- `n_dofs_right::Int`: The number of degrees of freedom on the right boundary.

# Returns
- `::BSplineSpace`: The generated B-spline space.
"""
function create_bspline_space(
    starting_point::Float64,
    box_size::Float64,
    num_elements::Int,
    degree::Int,
    regularity::Int;
    n_dofs_left::Int=1,
    n_dofs_right::Int=1,
)
    return create_bspline_space(
        starting_point,
        box_size,
        num_elements,
        Bernstein(degree),
        regularity;
        n_dofs_left=n_dofs_left,
        n_dofs_right=n_dofs_right,
    )
end

"""
    create_bspline_space(
        starting_point::NTuple{1, Float64},
        box_size::NTuple{1, Float64},
        num_elements::NTuple{1, Int},
        section_space::NTuple{1, F},
        regularity::NTuple{1, Int};
        n_dofs_left::NTuple{1, Int}=(1,),
        n_dofs_right::NTuple{1, Int}=(1,),
    ) where {F <: AbstractCanonicalSpace}

Create a 1D B-spline space based on the provided starting point, box size, number of
elements, section space, and regularity. It constructs a uniform distribution of
breakpoints and uses them to define a `Geometry.CartesianGeometry` object. The function
then creates a regularity vector, with the first and last entries set to -1 to ensure an
open knot vector, and returns the corresponding `BSplineSpace`. Optional arguments include
the number of degrees of freedom on the left and right boundaries.

# Arguments
- `starting_point::NTuple{1, Float64}`: The coordinate of the starting point of the
    B-spline space.
- `box_size::NTuple{1, Float64}`: The size of the space along the single dimension.
- `num_elements::NTuple{1, Int}`: The number of elements along the dimension.
- `section_space::NTuple{1,F}`: The section space to use for the B-spline basis functions.
- `regularity::NTuple{1, Int}`: The regularity (smoothness) between consecutive B-spline
    basis functions, typically between 0 and `degree - 1`.
- `n_dofs_left::NTuple{1,Int}`: The number of degrees of freedom on the left boundary.
- `n_dofs_right::NTuple{1,Int}`: The number of degrees of freedom on the right boundary.

# Returns
- `::BSplineSpace`: The generated B-spline space.

# Examples
```julia
# Create a 1D B-spline space
start_1d = 0.0
size_1d = 10.0
elements_1d = 100
degree = 3
regularity = 2
section_space = Bernstein(degree)
bspline_space_1d = create_bspline_space((start_1d,), (size_1d,), (elements_1d,), (section_space,), (regularity,))
```
"""
function create_bspline_space(
    starting_point::NTuple{1, Float64},
    box_size::NTuple{1, Float64},
    num_elements::NTuple{1, Int},
    section_space::NTuple{1, F},
    regularity::NTuple{1, Int};
    n_dofs_left::NTuple{1, Int}=(1,),
    n_dofs_right::NTuple{1, Int}=(1,),
) where {F <: AbstractCanonicalSpace}
    return create_bspline_space(
        starting_point[1],
        box_size[1],
        num_elements[1],
        section_space[1],
        regularity[1];
        n_dofs_left=n_dofs_left[1],
        n_dofs_right=n_dofs_right[1],
    )
end

"""
    create_bspline_space(
        starting_point::NTuple{1, Float64},
        box_size::NTuple{1, Float64},
        num_elements::NTuple{1, Int},
        degree::NTuple{1, Int},
        regularity::NTuple{1, Int};
        n_dofs_left::NTuple{1, Int}=(1,),
        n_dofs_right::NTuple{1, Int}=(1,),
    )

Create a piecewise-polynomial 1D B-spline space based on the provided starting point,
box size, number of elements, polynomial degree, and regularity. It constructs a uniform
distribution of breakpoints and uses them to define a `Geometry.CartesianGeometry` object.
The function then creates a regularity vector, with the first and last entries set to -1 to
ensure an open knot vector, and returns the corresponding `BSplineSpace`. Optional
arguments include the number of degrees of freedom on the left and right boundaries.

# Arguments
- `starting_point::Float64`: The coordinate of the starting point of the B-spline space.
- `box_size::Float64`: The size of the space along the single dimension.
- `num_elements::Int`: The number of elements along the dimension.
- `degree::Int`: The polynomial degree on each element.
- `regularity::Int`: The regularity (smoothness) between consecutive B-spline basis
    functions, typically between 0 and `degree - 1`.
- `n_dofs_left::Int`: The number of degrees of freedom on the left boundary.
- `n_dofs_right::Int`: The number of degrees of freedom on the right boundary.

# Returns
- `::BSplineSpace`: The generated B-spline space.
"""
function create_bspline_space(
    starting_point::NTuple{1, Float64},
    box_size::NTuple{1, Float64},
    num_elements::NTuple{1, Int},
    degree::NTuple{1, Int},
    regularity::NTuple{1, Int};
    n_dofs_left::NTuple{1, Int}=(1,),
    n_dofs_right::NTuple{1, Int}=(1,),
)
    return create_bspline_space(
        starting_point[1],
        box_size[1],
        num_elements[1],
        Bernstein(degree[1]),
        regularity[1];
        n_dofs_left=n_dofs_left[1],
        n_dofs_right=n_dofs_right[1],
    )
end

"""
    create_bspline_space(
        starting_points::NTuple{manifold_dim, Float64},
        box_sizes::NTuple{manifold_dim, Float64},
        num_elements::NTuple{manifold_dim, Int},
        section_spaces::F,
        regularities::NTuple{manifold_dim, Int};
        n_dofs_left::NTuple{manifold_dim, Int}=Tuple(ones(Int, manifold_dim)),
        n_dofs_right::NTuple{manifold_dim, Int}=Tuple(ones(Int, manifold_dim)),
    ) where {manifold_dim, F <: NTuple{manifold_dim, AbstractCanonicalSpace}}

Create a tensor product B-spline space based on the specified parameters for each dimension.

# Arguments
- `starting_points::NTuple{manifold_dim, Float64}`: The starting point of the B-spline
    space in each dimension.
- `box_sizes::NTuple{manifold_dim, Float64}`: The size of the box in each dimension.
- `num_elements::NTuple{manifold_dim, Int}`: The number of elements in each dimension.
- `section_spaces::NTuple{manifold_dim, AbstractCanonicalSpace}`: The section spaces for
    each dimension.
- `regularities::NTuple{manifold_dim, Int}`: The regularities of the B-spline in each
    dimension.

# Returns
- `::TensorProductSpace`: The resulting tensor product B-spline space.
"""
function create_bspline_space(
    starting_points::NTuple{manifold_dim, Float64},
    box_sizes::NTuple{manifold_dim, Float64},
    num_elements::NTuple{manifold_dim, Int},
    section_spaces::NTuple{manifold_dim, AbstractCanonicalSpace},
    regularities::NTuple{manifold_dim, Int};
    n_dofs_left::NTuple{manifold_dim, Int}=ntuple(i -> 1, manifold_dim),
    n_dofs_right::NTuple{manifold_dim, Int}=ntuple(i -> 1, manifold_dim),
) where {manifold_dim}
    spaces = create_dim_wise_bspline_spaces(
        starting_points,
        box_sizes,
        num_elements,
        section_spaces,
        regularities;
        n_dofs_left=n_dofs_left,
        n_dofs_right=n_dofs_right,
    )

    return TensorProductSpace(spaces, Geometry.CartesianGeometry)
end

"""
    create_dim_wise_bspline_spaces(
        starting_points::NTuple{manifold_dim, Float64},
        box_sizes::NTuple{manifold_dim, Float64},
        num_elements::NTuple{manifold_dim, Int},
        section_spaces::F,
        regularities::NTuple{manifold_dim, Int},
        n_dofs_left::NTuple{manifold_dim, Int},
        n_dofs_right::NTuple{manifold_dim, Int},
    ) where {manifold_dim, F <: NTuple{manifold_dim, AbstractCanonicalSpace}}

Create `manifold_dim` univariate B-spline spaces based on the specified parameters for each
dimension.

# Arguments
- `starting_points::NTuple{manifold_dim, Float64}`: The starting point of the B-spline
    space in each dimension.
- `box_sizes::NTuple{manifold_dim, Float64}`: The size of the box in each dimension.
- `num_elements::NTuple{manifold_dim, Int}`: The number of elements in each dimension.
- `section_spaces::NTuple{manifold_dim, F}`: The section spaces for each dimension.
- `regularities::NTuple{manifold_dim, Int}`: The regularities of the B-spline in each
    dimension.

# Returns
- `::Tuple{BSplineSpace}`: The resulting univariate B-spline spaces.
"""
function create_dim_wise_bspline_spaces(
    starting_points::NTuple{manifold_dim, Float64},
    box_sizes::NTuple{manifold_dim, Float64},
    num_elements::NTuple{manifold_dim, Int},
    section_spaces::F,
    regularities::NTuple{manifold_dim, Int};
    n_dofs_left::NTuple{manifold_dim, Int}=ntuple(i -> 1, manifold_dim),
    n_dofs_right::NTuple{manifold_dim, Int}=ntuple(i -> 1, manifold_dim),
) where {manifold_dim, F <: NTuple{manifold_dim, AbstractCanonicalSpace}}
    return ntuple(manifold_dim) do i
        return create_bspline_space(
            starting_points[i],
            box_sizes[i],
            num_elements[i],
            section_spaces[i],
            regularities[i];
            n_dofs_left=n_dofs_left[i],
            n_dofs_right=n_dofs_right[i],
        )
    end
end

"""
    create_bspline_space(
        starting_points::NTuple{manifold_dim, Float64},
        box_sizes::NTuple{manifold_dim, Float64},
        num_elements::NTuple{manifold_dim, Int},
        degrees::NTuple{manifold_dim, Int},
        regularities::NTuple{manifold_dim, Int};
        n_dofs_left::NTuple{manifold_dim, Int}=Tuple(ones(Int, manifold_dim)),
        n_dofs_right::NTuple{manifold_dim, Int}=Tuple(ones(Int, manifold_dim)),
    ) where {manifold_dim}

Create a tensor product B-spline space based on the specified parameters for each dimension.

# Arguments
- `starting_points::NTuple{manifold_dim, Float64}`: The starting point of the B-spline
    space in each dimension.
- `box_sizes::NTuple{manifold_dim, Float64}`: The size of the box in each dimension.
- `num_elements::NTuple{manifold_dim, Int}`: The number of elements in each dimension.
- `degrees::NTuple{manifold_dim, Int}`: The polynomial degree in each dimension.
- `regularities::NTuple{manifold_dim, Int}`: The regularities of the B-spline in each
    dimension.

# Returns
- `::TensorProductSpace`: The resulting tensor product B-spline space.
"""
function create_bspline_space(
    starting_points::NTuple{manifold_dim, Float64},
    box_sizes::NTuple{manifold_dim, Float64},
    num_elements::NTuple{manifold_dim, Int},
    degrees::NTuple{manifold_dim, Int},
    regularities::NTuple{manifold_dim, Int};
    n_dofs_left::NTuple{manifold_dim, Int}=ntuple(i -> 1, manifold_dim),
    n_dofs_right::NTuple{manifold_dim, Int}=ntuple(i -> 1, manifold_dim),
) where {manifold_dim}
    breakpoints = map(
        LinRange, starting_points, starting_points .+ box_sizes, num_elements .+ 1
    )
    geometry = Geometry.CartesianGeometry(breakpoints)
    spaces = create_dim_wise_bspline_spaces(
        starting_points,
        box_sizes,
        num_elements,
        degrees,
        regularities;
        n_dofs_left=n_dofs_left,
        n_dofs_right=n_dofs_right,
    )

    return TensorProductSpace(
        spaces,
        geometry,
        geometry, # The parametric geometry is the same as the physical geometry here.
    )
end

"""
    create_dim_wise_bspline_spaces(
        starting_points::NTuple{manifold_dim, Float64},
        box_sizes::NTuple{manifold_dim, Float64},
        num_elements::NTuple{manifold_dim, Int},
        degrees::NTuple{manifold_dim, Int},
        regularities::NTuple{manifold_dim, Int},
        n_dofs_left::NTuple{manifold_dim, Int},
        n_dofs_right::NTuple{manifold_dim, Int},
    ) where {manifold_dim}

Create `manifold_dim` univariate B-spline spaces based on the specified parameters for
each dimension.

# Arguments
- `starting_points::NTuple{manifold_dim, Float64}`: The starting point of the B-spline
    space in each dimension.
- `box_sizes::NTuple{manifold_dim, Float64}`: The size of the box in each dimension.
- `num_elements::NTuple{manifold_dim, Int}`: The number of elements in each dimension.
- `degrees::NTuple{manifold_dim, Int}`: The polynomial degree in each dimension.
- `regularities::NTuple{manifold_dim, Int}`: The regularities of the B-spline in each
    dimension.

# Returns
- `::Tuple{BSplineSpace}`: The resulting univariate B-spline spaces.
"""
function create_dim_wise_bspline_spaces(
    starting_points::NTuple{manifold_dim, Float64},
    box_sizes::NTuple{manifold_dim, Float64},
    num_elements::NTuple{manifold_dim, Int},
    degrees::NTuple{manifold_dim, Int},
    regularities::NTuple{manifold_dim, Int};
    n_dofs_left::NTuple{manifold_dim, Int}=ntuple(i -> 1, manifold_dim),
    n_dofs_right::NTuple{manifold_dim, Int}=ntuple(i -> 1, manifold_dim),
) where {manifold_dim}
    return ntuple(manifold_dim) do i
        return create_bspline_space(
            starting_points[i],
            box_sizes[i],
            num_elements[i],
            degrees[i],
            regularities[i];
            n_dofs_left=n_dofs_left[i],
            n_dofs_right=n_dofs_right[i],
        )
    end
end

################################################################################
# Polar spline helpers
################################################################################

"""
    create_polar_control_net(
        θ_space::AbstractFESpace{1, 1},
        ρ_space::AbstractFESpace{1, 1};
        R::Float64=1.0,
        two_poles::Bool=false,
    )

Builds a standard tensor-product control net for a polar geometry built from the periodic
angular space `θ_space` and the radial space `ρ_space`.

The angles of the control points are ``θ_i = 2π + (1 - 2i)π / n_θ``, where ``n_θ`` is the
dimension of `θ_space`; see [Toshniwal2021](@cite), Eq. (64). In the radial
direction, the control points are the coefficients of the best fit (in the least-squares
sense, and exact whenever the profile is in `ρ_space`) of a smooth profile in `ρ_space`.
This gives a parametrization that does not depend on the mesh, so the geometries of refined
meshes are equally smooth and convergence rates are not polluted by the geometry. (Equally
spaced radial control points do not have this property.) Writing ``t ∈ [0, 1]`` for the
normalized radial coordinate:
- With one pole, the control net describes a disk of radius `R` in ``\\mathbb{R}^2``, and
    the radial profile is ``r(t) = R t``. For polynomial splines, the radial control points
    are thus the Greville abscissae scaled by `R`, and the radius is exactly linear in
    ``t``.
- With two poles, the control net describes a sphere-like surface of radius `R` in
    ``\\mathbb{R}^3`` with poles at ``(0, 0, \\mp R)``, with the profiles ``r(t) = R \\sin(π
    t)`` and ``z(t) = -R \\cos(π t)``. The heights of the rings next to the poles are fixed
    to those of the poles, so that the surface is ``C^1`` there.
In both cases, the radii of the pole rings are fixed to zero.

# Returns
- `::Array{Float64, 3}`: The control net, of size `(n_θ, n_ρ, image_dim)` with `n_ρ` the
    dimension of `ρ_space`, and `image_dim` equal to 2 (one pole) or 3 (two poles).
"""
function create_polar_control_net(
    θ_space::AbstractFESpace{1, 1},
    ρ_space::AbstractFESpace{1, 1};
    R::Float64=1.0,
    two_poles::Bool=false,
)
    num_basis_θ = get_num_basis(θ_space)
    num_basis_ρ = get_num_basis(ρ_space)
    θ = 2 * pi .+ (1 .- 2 .* (1:num_basis_θ)) .* pi ./ num_basis_θ

    # normalized radial coordinate
    ρ_start = get_element_vertices(ρ_space, 1)[1][1]
    ρ_end = get_element_vertices(ρ_space, get_num_elements(ρ_space))[1][2]
    t(ρ) = (ρ - ρ_start) / (ρ_end - ρ_start)

    if !two_poles
        radii = _fit_univariate_profile(ρ_space, ρ -> R * t(ρ), Dict(1 => 0.0))
        control_net = zeros(num_basis_θ, num_basis_ρ, 2)
        for j in 1:num_basis_ρ, i in 1:num_basis_θ
            control_net[i, j, 1] = radii[j] * cos(θ[i])
            control_net[i, j, 2] = radii[j] * sin(θ[i])
        end
    else
        n = num_basis_ρ
        radii = _fit_univariate_profile(
            ρ_space, ρ -> R * sin(pi * t(ρ)), Dict(1 => 0.0, n => 0.0)
        )
        heights = _fit_univariate_profile(
            ρ_space, ρ -> -R * cos(pi * t(ρ)), Dict(1 => -R, 2 => -R, n - 1 => R, n => R)
        )
        control_net = zeros(num_basis_θ, num_basis_ρ, 3)
        for j in 1:num_basis_ρ, i in 1:num_basis_θ
            control_net[i, j, 1] = radii[j] * cos(θ[i])
            control_net[i, j, 2] = radii[j] * sin(θ[i])
            control_net[i, j, 3] = heights[j]
        end
    end

    return control_net
end

"""
    _fit_univariate_profile(
        space::AbstractFESpace{1, 1}, profile::Function, fixed::Dict{Int, Float64}
    )

Computes the coefficients of the least-squares fit of `profile` in the univariate `space`,
sampled on every element, with the coefficients in `fixed` prescribed. The fit is exact if
`profile` is in `space` and the prescribed coefficients are those of `profile`.

# Returns
- `::Vector{Float64}`: The coefficients of the fit.
"""
function _fit_univariate_profile(
    space::AbstractFESpace{1, 1}, profile::Function, fixed::Dict{Int, Float64}
)
    num_basis = get_num_basis(space)
    rows, cols, vals = Int[], Int[], Float64[]
    rhs = Float64[]
    for element_id in 1:get_num_elements(space)
        indices = get_basis_indices(space, element_id)
        num_points = length(indices) + 2
        ξ = collect(range(0.0, 1.0; length=num_points))
        basis = evaluate(space, element_id, Points.TensorProductPoints((ξ,)), 0)[1][1][1]
        for (j, index) in enumerate(indices), i in 1:num_points
            push!(rows, length(rhs) + i)
            push!(cols, index)
            push!(vals, basis[i, j])
        end
        (a, b), = get_element_vertices(space, element_id)
        append!(rhs, profile.(a .+ ξ .* (b - a)))
    end
    A = SparseArrays.sparse(rows, cols, vals, length(rhs), num_basis)

    coefficients = zeros(num_basis)
    for (i, value) in fixed
        coefficients[i] = value
    end
    free_ids = setdiff(1:num_basis, keys(fixed))
    if isempty(free_ids)
        return coefficients
    end

    LinearAlgebra.mul!(rhs, A, coefficients, -1, 1)
    coefficients[free_ids] = A[:, free_ids] \ rhs

    return coefficients
end

"""
    create_polar_data(
        num_elements::NTuple{2, Int},
        section_spaces::NTuple{2, AbstractCanonicalSpace},
        regularities::NTuple{2, Int};
        R::Float64=1.0,
        two_poles::Bool=false,
        box_sizes::NTuple{2, Float64}=(1.0, 1.0),
        control_net::Union{Nothing, Array{Float64, 3}}=nothing,
    )

Creates a [`PolarData`](@ref) on the box `[0, box_sizes[1]] × [0, box_sizes[2]]`.

The angular space is a periodic spline space and the radial space a spline space, built with
`num_elements`, `section_spaces` and `regularities`. Unless a `control_net` is given, the
map is the standard polar geometry of `create_polar_control_net`.

# Returns
- `::PolarData`: The polar data.
"""
function create_polar_data(
    num_elements::NTuple{2, Int},
    section_spaces::NTuple{2, AbstractCanonicalSpace},
    regularities::NTuple{2, Int};
    R::Float64=1.0,
    two_poles::Bool=false,
    box_sizes::NTuple{2, Float64}=(1.0, 1.0),
    control_net::Union{Nothing, Array{Float64, 3}}=nothing,
)
    Bθ, Bρ = create_dim_wise_bspline_spaces(
        (0.0, 0.0),
        box_sizes,
        num_elements,
        section_spaces,
        regularities;
        n_dofs_left=(1, 1),
        n_dofs_right=(1, 1),
    )
    # impose periodicity in the angular direction
    GBθ = GTBSplineSpace((Bθ,), [regularities[1]])
    if isnothing(control_net)
        control_net = create_polar_control_net(GBθ, Bρ; R=R, two_poles=two_poles)
    end

    return PolarData(GBθ, Bρ, control_net; two_poles=two_poles)
end

"""
    create_polar_data(
        num_elements::NTuple{2, Int},
        degrees::NTuple{2, Int},
        regularities::NTuple{2, Int};
        kwargs...
    )

Same as above, with Bernstein polynomials of the given `degrees` as section spaces.
"""
function create_polar_data(
    num_elements::NTuple{2, Int},
    degrees::NTuple{2, Int},
    regularities::NTuple{2, Int};
    kwargs...,
)
    return create_polar_data(num_elements, Bernstein.(degrees), regularities; kwargs...)
end

# ################################################################################
# # Masking for hierarchical spaces
# ################################################################################

# function create_evaluation_mask_from_hierarchical_mesh(
#     hierarchical_space::FunctionSpaces.HierarchicalFiniteElementSpace{manifold_dim, S, T};
#     exclude_elements::Vector{Int}=Int[],
# ) where {
#     manifold_dim,
#     S <: FunctionSpaces.AbstractFESpace{manifold_dim, 1},
#     T <: FunctionSpaces.AbstractTwoScaleOperator,
# }
#     # initialize trivial evaluation mask for first level space
#     base_space = FunctionSpaces.get_space(hierarchical_space, 1)
#     # number of elements in base mesh
#     num_elements_base = FunctionSpaces.get_num_elements(base_space)
#     # get element vertices for the base space
#     base_element_vertices = [
#         FunctionSpaces.get_element_vertices(base_space, i) for i in 1:num_elements_base
#     ]

#     # number of elements in evaluation mask (i.e., the active hierarchical mesh)
#     num_elements = FunctionSpaces.get_num_elements(hierarchical_space)
#     # get eval to base element index map
#     element_idx_map = zeros(Int64, num_elements)
#     # get element vertices for the eval mask
#     eval_element_vertices = Vector{NTuple{manifold_dim, Vector{Float64}}}(
#         undef, num_elements
#     )
#     for i in 1:num_elements
#         element_level, element_level_id = FunctionSpaces.convert_to_element_level_and_level_id(
#             hierarchical_space, i
#         )
#         eval_element_vertices[i] = FunctionSpaces.get_element_vertices(
#             FunctionSpaces.get_space(hierarchical_space, element_level), element_level_id
#         )
#         element_idx_map[i] = FunctionSpaces.get_element_ancestor(
#             hierarchical_space.two_scale_operators,
#             element_level_id,
#             element_level,
#             element_level - 1,
#         )
#     end

#     # allocate memory for translations and scalings
#     translations = Vector{NTuple{manifold_dim, Float64}}(undef, num_elements)
#     scalings = Vector{NTuple{manifold_dim, Float64}}(undef, num_elements)

#     # create length scales (i.e., ratios of child and ancestor)
#     for element_idx in 1:num_elements
#         element_idx_base = element_idx_map[element_idx]
#         base_el_verts = base_element_vertices[element_idx_base]
#         eval_el_verts = eval_element_vertices[element_idx]

#         length_scales =
#             [eval_el_verts[k][2] - eval_el_verts[k][1] for k in 1:manifold_dim] ./ [base_el_verts[k][2] - base_el_verts[k][1] for k in 1:manifold_dim]
#         scalings[element_idx] = tuple(length_scales...)

#         translations[element_idx] = tuple(
#             [
#                 (eval_el_verts[k][1] - base_el_verts[k][1]) /
#                 (base_el_verts[k][2] - base_el_verts[k][1]) for k in 1:manifold_dim
#             ]...,
#         )
#     end

#     # create corresponding evaluation mask
#     E = EvaluationMask.AffineEvaluationMask(
#         num_elements, num_elements_base, element_idx_map, translations, scalings
#     )
#     # return trimmed mask
#     return EvaluationMask.trim_evaluation_mask(E, exclude_elements)
# end

############################################################################################
#                                     DiscreteGeometry                                     #
############################################################################################

function DiscreteGeometry(
    space::S, coefficients::Matrix{T}
) where {
    manifold_dim, num_patches, S <: AbstractFESpace{manifold_dim, 1, num_patches}, T <: Real
}
    image_dim = size(coefficients, 2)
    num_elements = get_num_elements(space)
    num_elements_per_patch = get_num_elements_per_patch(space)
    function evaluable_function(
        element_id::Int, xi::Points.AbstractPoints{manifold_dim}, num_derivatives::Int=0
    )
        space_basis = evaluate(space, element_id, xi, num_derivatives)
        basis_indices = get_basis_indices(space, element_id)
        eval = Vector{Vector{Matrix{Float64}}}(undef, num_derivatives + 1) # 1 component
        num_points = Points.get_num_points(xi)
        for i in eachindex(eval)
            num_ders = length(space_basis[i])
            eval[i] = Vector{Matrix{Float64}}(undef, num_ders)
            for j in eachindex(eval[i])
                eval[i][j] = Matrix{Float64}(undef, num_points, image_dim)
                for l in 1:image_dim
                    eval[i][j][:, l] = space_basis[i][j][1] * coefficients[basis_indices, l]
                end
            end
        end

        return eval
    end

    function element_length_function(element_id::Int)
        return Geometry.get_element_lengths(get_geometry(space), element_id)
    end

    return Geometry.DiscreteGeometry(
        manifold_dim,
        image_dim,
        num_elements,
        evaluable_function,
        element_length_function,
        num_elements_per_patch,
    )
end
