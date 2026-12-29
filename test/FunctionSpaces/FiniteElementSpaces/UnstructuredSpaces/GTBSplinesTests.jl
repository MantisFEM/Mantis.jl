module GTBSplineTests

using Mantis

using LinearAlgebra: I
using Test

deg1 = 3
breakpoints = [0.0, 0.5, 1.0]
patch1 = Geometry.CartesianGeometry(breakpoints)
B1_univariate_bs = FunctionSpaces.BSplineSpace(patch1, deg1, [-1, 1, -1])

breakpoints2 = [0.0, 0.5, 0.6, 1.0]
deg2 = 4
patch2 = Geometry.CartesianGeometry(breakpoints2)
B2_univariate_bs = FunctionSpaces.BSplineSpace(patch2, deg2, [-1, 1, 3, -1])

GB = FunctionSpaces.GTBSplineSpace((B1_univariate_bs, B2_univariate_bs), [1, -1])
quad_rule3 = Quadrature.gauss_legendre(max(deg1, deg2) + 1)
x = Quadrature.get_nodes(quad_rule3)
for el in 1:1:FunctionSpaces.get_num_elements(GB)
    # check extraction coefficients
    ex_coeffs = FunctionSpaces.get_extraction_coefficients(GB, el)
    # Test for non-negativity
    @test all(ex_coeffs .>= 0.0)
    # Test for partition of unity
    @test all(isapprox.(sum(ex_coeffs; dims=2) .- 1.0, 0.0, atol=1e-14))

    # Single-component extraction framework
    @test FunctionSpaces.get_block_pattern(GB) == ((1, 1),)
    @test FunctionSpaces.get_extraction_blocks(GB, el) == (ex_coeffs,)
    @test FunctionSpaces.get_extraction_coefficients(GB, el, 1, 1) == ex_coeffs
    @test FunctionSpaces.get_extraction_coefficients(GB, el, 1) == ex_coeffs
    @test_throws ArgumentError FunctionSpaces.get_extraction_coefficients(GB, el, 1, 2)
    @test FunctionSpaces.get_basis_indices(GB, el, 1) ==
        FunctionSpaces.get_basis_indices(GB, el)
    @test FunctionSpaces.get_num_basis(GB, el, 1) == FunctionSpaces.get_num_basis(GB, el)
    # The component can be omitted for single-component spaces, but must be 1 if given.
    @test FunctionSpaces.get_local_basis(GB, el, x, 1) ==
        FunctionSpaces.get_local_basis(GB, el, x, 1, 1)
    @test_throws ArgumentError FunctionSpaces.get_local_basis(GB, el, x, 1, 2)

    # check GTB-spline evaluation
    GB_eval = FunctionSpaces.evaluate(GB, el, x, 1)
    @test size(GB_eval[1][1][1]) ==
        (Points.get_num_points(x), FunctionSpaces.get_num_basis(GB, el))
end

# Test C1-smooth TrigonometricSplineSpace ----------------------------------------------------
deg = 2
Wt = pi / 2
b = FunctionSpaces.GeneralizedTrigonometric(deg, Wt)
breakpoints = [0.0, 1.0, 2.0, 3.0, 4.0]
patch = Geometry.CartesianGeometry(breakpoints)
B = FunctionSpaces.BSplineSpace(patch, b, [-1, 1, 1, 1, -1])
GB = FunctionSpaces.GTBSplineSpace((B,), ones(Int, 1))
nel = FunctionSpaces.get_num_elements(GB)
for el in 1:1:nel
    # check extraction coefficients
    ex_coeffs = FunctionSpaces.get_extraction_coefficients(GB, el)
    @test all(ex_coeffs .>= 0.0) # Test for non-negativity
    @test all(isapprox.(sum(ex_coeffs; dims=2) .- 1.0, 0.0, atol=1e-14)) # Test for partition of unity
end

# interpolate a cosine and a sine
x2 = Points.TensorProductPoints(([0.5],))
x_const = Points.get_input_points(x)
x2_const = Points.get_input_points(x2)
LHS = zeros(nel, nel)
RHS_C = zeros(nel)
RHS_S = zeros(nel)
for el in 1:1:FunctionSpaces.get_num_elements(GB)
    GB_eval = FunctionSpaces.evaluate(GB, el, x2, 0)
    inds = FunctionSpaces.get_basis_indices(GB, el)
    LHS[el, inds] = GB_eval[1][1][1]
    RHS_C[el] = cos(Wt * (x2_const[1][1] + el - 1))
    RHS_S[el] = sin(Wt * (x2_const[1][1] + el - 1))
end
coeffs_C = LHS \ RHS_C
coeffs_S = LHS \ RHS_S
for el in 1:1:FunctionSpaces.get_num_elements(GB)
    GB_eval = FunctionSpaces.evaluate(GB, el, x, 0)
    inds = FunctionSpaces.get_basis_indices(GB, el)
    @test all(
        isapprox.(
            maximum(
                abs.(
                    GB_eval[1][1][1] * coeffs_C[inds] - cos.(Wt * (x_const[1] .+ (el - 1)))
                ),
            ),
            0.0,
            atol=1e-14,
        ),
    )
    @test all(
        isapprox.(
            maximum(
                abs.(
                    GB_eval[1][1][1] * coeffs_S[inds] - sin.(Wt * (x_const[1] .+ (el - 1)))
                ),
            ),
            0.0,
            atol=1e-14,
        ),
    )
end

# Periodicity with regularity r needs at least 2(r + 1) B-splines; with fewer, the
# constructor throws instead of returning a space that is not periodic. -----------------
function uniform_bspline_space(num_elements, degree, regularity)
    geometry = Geometry.CartesianGeometry((LinRange(0.0, 1.0, num_elements + 1),))
    return FunctionSpaces.BSplineSpace(geometry, degree, regularity)
end
for (num_elements, degree, regularity) in ((1, 2, 1), (1, 3, 2), (2, 3, 2))
    B = uniform_bspline_space(num_elements, degree, regularity)
    @test_throws ArgumentError FunctionSpaces.GTBSplineSpace((B,), [regularity])
    @test FunctionSpaces.get_num_basis(FunctionSpaces.GTBSplineSpace((B,), [-1])) ==
        FunctionSpaces.get_num_basis(B)
end
# With exactly 2(r + 1) B-splines, periodicity removes r + 1 functions.
B = uniform_bspline_space(3, 3, 2)
@test FunctionSpaces.get_num_basis(B) == 6
GB_periodic = FunctionSpaces.GTBSplineSpace((B,), [2])
@test FunctionSpaces.get_num_basis(GB_periodic) == 3
@test FunctionSpaces.is_periodic(GB_periodic)
@test !FunctionSpaces.is_periodic(FunctionSpaces.GTBSplineSpace((B,), [-1]))
@test !FunctionSpaces.is_periodic(
    FunctionSpaces.GTBSplineSpace((B1_univariate_bs, B2_univariate_bs), [1, -1])
)

# Lowest regularity in the interior of the domain. ------------------------------------------
@test FunctionSpaces.get_min_regularity(uniform_bspline_space(4, 3, 2)) == 2
@test FunctionSpaces.get_min_regularity(uniform_bspline_space(4, 3, -1)) == -1
@test FunctionSpaces.get_min_regularity(uniform_bspline_space(1, 3, 2)) == 3
# The weights of a rational space do not change its regularity.
@test FunctionSpaces.get_min_regularity(
    FunctionSpaces.RationalFESpace(uniform_bspline_space(4, 3, 1), collect(1.0:10.0))
) == 1
# The last interface only counts for periodic spaces.
patches = (B1_univariate_bs, B2_univariate_bs)
for (regularity, min_regularity) in
    (([1, -1], 1), ([0, -1], 0), ([1, 0], 0), ([-1, -1], -1), ([-1, 1], -1))
    space = FunctionSpaces.GTBSplineSpace(patches, regularity)
    @test FunctionSpaces.get_min_regularity(space) == min_regularity
end

# Interfaces without smoothness (regularity -1) impose no constraints. ---------------------
num_bsplines = sum(FunctionSpaces.get_num_basis, patches)
for regularity in ([-1, -1], [-1, 1], [0, -1], [1, 0])
    space = FunctionSpaces.GTBSplineSpace(patches, regularity)
    @test FunctionSpaces.get_num_basis(space) == num_bsplines - sum(regularity .+ 1)
    # Differentiating reduces the regularity at the interfaces to no less than -1.
    derivative_space = FunctionSpaces.get_derivative_space(space)
    @test FunctionSpaces.get_patch_interface_regularities(derivative_space) ==
        max.(regularity .- 1, -1)
    @test FunctionSpaces.get_num_basis(derivative_space) ==
        num_bsplines - 2 - sum(max.(regularity, 0))
end
# If no interface is smooth, the GTB-splines are the B-splines of the patches.
space = FunctionSpaces.GTBSplineSpace(patches, [-1, -1])
@test FunctionSpaces.assemble_global_extraction_matrix(space) == I
# With smoothness at the periodic interface only, the first and last elements still match.
space = FunctionSpaces.GTBSplineSpace(patches, [-1, 1])
function end_point_derivatives(element_id, ξ)
    evaluation = FunctionSpaces.evaluate(
        space, element_id, Points.TensorProductPoints(([ξ],)), 1
    )
    values = zeros(FunctionSpaces.get_num_basis(space), 2)
    element_length = FunctionSpaces.get_element_lengths(space, element_id)[1]
    for j in 0:1
        indices = FunctionSpaces.get_basis_indices(space, element_id)
        values[indices, j + 1] .= evaluation[j + 1][1][1][1, :] ./ element_length^j
    end

    return values
end
num_elements = FunctionSpaces.get_num_elements(space)
@test isapprox(
    end_point_derivatives(1, 0.0), end_point_derivatives(num_elements, 1.0); atol=1e-12
)

end
