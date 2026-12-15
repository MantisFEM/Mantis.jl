module JumpTests

using Mantis
using Test

include("../../TestHelpers.jl")

############################################################################################
#                                         Helpers                                          #
############################################################################################

const atol = 1e-12

# Normal direction of `facet_id`, counted independently of `Geometry.PatchGeometry`: the
# facets normal to direction `k` form a grid of size `factor_num_elements` with entry `k`
# increased by one, and are numbered direction by direction.
function facet_direction(
    factor_num_elements::NTuple{manifold_dim, Int}, facet_id::Int
) where {manifold_dim}
    offset = 0
    for k in 1:manifold_dim
        offset += prod(ntuple(j -> factor_num_elements[j] + (j == k), manifold_dim))
        facet_id <= offset && return k
    end

    return throw(ArgumentError("Facet $(facet_id) out of range."))
end

# Facet points `xi` placed on the face xₖ = `value` of an element, built without
# `Points.embed`.
function element_points(xi::Points.TensorProductPoints, k::Int, value::Float64)
    input_points = Points.get_input_points(xi)
    points = (input_points[1:(k - 1)]..., [value], input_points[k:end]...)

    return Points.TensorProductPoints(points)
end

function element_points(xi::Points.PointSet, k::Int, value::Float64)
    input_points = Points.get_input_points(xi)
    num_points = Points.get_num_points(xi)
    points = (input_points[1:(k - 1)]..., fill(value, num_points), input_points[k:end]...)

    return Points.PointSet(points)
end

# Values of one form component keyed by their tuple of global basis indices, one index per
# expression rank. An expression of rank 0 has a single key `()`.
function by_global_index(values::AbstractArray, indices, expression_rank::Int)
    expression_rank == 0 && return Dict(() => collect(values))
    local_ids = CartesianIndices(ntuple(r -> length(indices[r]), expression_rank))

    return Dict(
        ntuple(r -> indices[r][I[r]], expression_rank) => values[:, Tuple(I)...] for
        I in local_ids
    )
end

# Non-zero values of the jump of an expression-rank 1 form with a single component, at a
# single point, keyed by global basis index.
function nonzero_jump(jump::Forms.Jump, facet_id::Int, xi)
    jump_eval, jump_indices = Forms.evaluate(jump, facet_id, xi)

    return Dict(
        index => value for
        (index, value) in zip(jump_indices[1], vec(jump_eval[1])) if abs(value) > atol
    )
end

function approx_dict(a::Dict, b::Dict)
    return keys(a) == keys(b) && all(isapprox(a[k], b[k]; atol=atol) for k in keys(a))
end

# Checks that hold for the jump of any form on any facet. Every failing check is reported to
# `stderr`.
function check_jump_properties(form, xi)
    jump = Forms.Jump(form)
    geometry = Forms.get_geometry(jump)
    factor_num_elements = Geometry.get_factor_num_elements(
        Geometry.get_parent_geometry(geometry), 1
    )
    expression_rank = Forms.get_expression_rank(form)
    num_points = Points.get_num_points(xi)
    all_passed = true
    for facet_id in 1:Geometry.get_num_elements(geometry)
        check(passed, what) = begin
            label = Forms.get_label(form)
            passed || println(stderr, "Jump of $(label), facet $(facet_id): $(what)")
            all_passed &= passed
        end

        jump_eval, jump_indices = Forms.evaluate(jump, facet_id, xi)
        minus_id, plus_id = Geometry.element_to_parents(geometry, facet_id)
        k = facet_direction(factor_num_elements, facet_id)
        # The facet is at xₖ = 1 of the minus element and at xₖ = 0 of the plus element.
        sides = ((minus_id, 1.0), (plus_id, 0.0))
        side_evals = map(sides) do (element_id, value)
            iszero(element_id) && return nothing
            return Forms.evaluate(form, element_id, element_points(xi, k, value))
        end
        minus_eval, plus_eval = side_evals

        # Basis indices.
        for r in 1:max(expression_rank, 1)
            minus_indices = isnothing(minus_eval) ? Int[] : minus_eval[2][r]
            plus_indices = isnothing(plus_eval) ? Int[] : plus_eval[2][r]
            check(allunique(jump_indices[r]), "duplicate indices")
            check(
                jump_indices[r][1:length(minus_indices)] == minus_indices,
                "minus indices first",
            )
            check(
                issetequal(jump_indices[r], union(minus_indices, plus_indices)),
                "union of indices",
            )
        end

        # Values: [u] = u⁺ - u⁻, with a missing side or basis function taken as zero.
        some_side_eval = something(minus_eval, plus_eval)
        check(length(jump_eval) == length(some_side_eval[1]), "number of components")
        for c in eachindex(jump_eval)
            check(size(jump_eval[c], 1) == num_points, "number of points")
            jump_values = by_global_index(jump_eval[c], jump_indices, expression_rank)
            minus_values, plus_values = map((minus_eval, plus_eval)) do side_eval
                isnothing(side_eval) && return Dict()
                return by_global_index(side_eval[1][c], side_eval[2], expression_rank)
            end
            check(issubset(keys(minus_values), keys(jump_values)), "missing minus indices")
            check(issubset(keys(plus_values), keys(jump_values)), "missing plus indices")
            for (index, value) in jump_values
                expected_value =
                    get(plus_values, index, zeros(num_points)) -
                    get(minus_values, index, zeros(num_points))
                check(isapprox(value, expected_value; atol=atol), "value of $(index)")
            end
        end
    end

    return all_passed
end

# Facets with an element on both sides.
function interior_facets(
    factor_num_elements::NTuple{manifold_dim, Int}
) where {manifold_dim}
    cartesian = Geometry.create_cartesian_box(
        ntuple(_ -> 0.0, manifold_dim), ntuple(_ -> 1.0, manifold_dim), factor_num_elements
    )
    geometry = Geometry.PatchGeometry(cartesian)

    return filter(
        f -> all(!iszero, Geometry.element_to_parents(geometry, f)),
        1:Geometry.get_num_elements(geometry),
    )
end

function has_zero_jump(jump::Forms.Jump, facet_id::Int, xi)
    jump_eval, _ = Forms.evaluate(jump, facet_id, xi)

    return all(c -> all(v -> isapprox(v, 0.0; atol=atol), c), jump_eval)
end

function create_test_space(
    num_elements::NTuple{manifold_dim, Int}, degrees, regularities
) where {manifold_dim}
    return FunctionSpaces.create_bspline_space(
        ntuple(_ -> 0.0, manifold_dim),
        ntuple(_ -> 1.0, manifold_dim),
        num_elements,
        degrees,
        regularities,
    )
end

############################################################################################
##                                     Hand-checked cases                                 ##
############################################################################################

@testset "2D" begin
    # Degrees (2, 1), regularities (-1, 0), 2 × 2 elements.
    # Direction 1: 6 discontinuous quadratic Bernstein functions, 3 per element.
    # Direction 2: 3 continuous linear functions.
    # Global basis index: i₁ + 6(i₂ - 1).
    #
    # Elements:      Facets normal to direction 1 (│) and to direction 2 (─):
    #   3 4               ─11─ ─12─
    #   1 2              4    5    6
    #                     ─9── ─10─
    #                    1    2    3
    #                     ─7── ─8──
    B = create_test_space((2, 2), (2, 1), (-1, 0))
    u = Forms.FormSpace(0, B, "u")
    jump_u = Forms.Jump(u)
    xi = Points.TensorProductPoints(([0.5],))

    @testset "Label" begin
        # The jump is taken in the canonical domain, so `u` is pulled back first.
        @test Forms.get_label(jump_u) == "[\$\\Phi^*\$(u)]"
    end

    @testset "Geometry" begin
        # The jump lives on the facets: its geometry has one element per facet, 12 here.
        @test Forms.get_geometry(jump_u) isa Geometry.PatchGeometry
        @test Forms.get_num_elements(jump_u) == 12
        # Pointwise it is still a 0-form on the 2D manifold.
        @test Forms.get_manifold_dim(jump_u) == 2
        @test Forms.get_form_rank(jump_u) == 0
    end

    @testset "Values" begin
        # At ξ = 0.5 on the facet: the linear functions are 1/2 each and the quadratic
        # Bernstein functions are (1/4, 1/2, 1/4). Across a facet normal to direction 1
        # only the last quadratic function of the minus element (with sign -) and the
        # first of the plus element (with sign +) are non-zero at the facet. The facets
        # normal to direction 2 have a C0 trace, so their interior jumps vanish.
        expected_jumps = Dict(
            1 => Dict(1 => 0.5, 7 => 0.5),
            2 => Dict(3 => -0.5, 9 => -0.5, 4 => 0.5, 10 => 0.5),
            3 => Dict(6 => -0.5, 12 => -0.5),
            4 => Dict(7 => 0.5, 13 => 0.5),
            5 => Dict(9 => -0.5, 15 => -0.5, 10 => 0.5, 16 => 0.5),
            6 => Dict(12 => -0.5, 18 => -0.5),
            7 => Dict(1 => 0.25, 2 => 0.5, 3 => 0.25),
            8 => Dict(4 => 0.25, 5 => 0.5, 6 => 0.25),
            9 => Dict{Int, Float64}(),
            10 => Dict{Int, Float64}(),
            11 => Dict(13 => -0.25, 14 => -0.5, 15 => -0.25),
            12 => Dict(16 => -0.25, 17 => -0.5, 18 => -0.25),
        )
        @test @expected expected_jumps f -> nonzero_jump(jump_u, f, xi) op = approx_dict
    end

    @testset "Indices" begin
        # Minus element first, then the indices only present on the plus element.
        expected_indices = Dict(
            1 => [1, 2, 3, 7, 8, 9],
            2 => [1, 2, 3, 7, 8, 9, 4, 5, 6, 10, 11, 12],
            9 => [1, 2, 3, 7, 8, 9, 13, 14, 15],
            12 => [10, 11, 12, 16, 17, 18],
        )
        @test @expected expected_indices f -> only(Forms.evaluate(jump_u, f, xi)[2])
    end

    @testset "Regularity" begin
        # Jumps are non-zero across the discontinuous direction 1 and zero across the C0
        # direction 2. A field is a combination of the basis functions, so its jump
        # vanishes wherever all of theirs do.
        xi_multi = Points.TensorProductPoints(([0.1, 0.5, 0.8],))
        @test all(f -> !has_zero_jump(jump_u, f, xi_multi), (2, 5))
        @test all(f -> has_zero_jump(jump_u, f, xi_multi), (9, 10))
    end
end

@testset "3D" begin
    # Degrees (2, 1, 1), regularities (-1, 0, 0), 2 × 2 × 1 elements.
    # Direction 1: 6 discontinuous quadratic Bernstein functions, 3 per element.
    # Directions 2 and 3: 3 and 2 continuous linear functions.
    # Global basis index: i₁ + 6(i₂ - 1) + 18(i₃ - 1).
    # Elements 1 to 4 are laid out as in 2D. Facets 1-6 are normal to direction 1 (as in
    # 2D), 7-12 to direction 2 (as in 2D) and 13-20 to direction 3 (13-16 at x₃ = 0 and
    # 17-20 at x₃ = 1, all on the boundary).
    B = create_test_space((2, 2, 1), (2, 1, 1), (-1, 0, 0))
    u = Forms.FormSpace(0, B, "u")
    jump_u = Forms.Jump(u)
    xi = Points.TensorProductPoints(([0.5], [0.5]))

    @testset "Values" begin
        # At ξ = (0.5, 0.5) on the facet: every linear function is 1/2 and the quadratic
        # Bernstein functions are (1/4, 1/2, 1/4). The products follow as in 2D, with an
        # extra factor 1/2 from the third direction.
        expected_jumps = Dict(
            1 => Dict(1 => 0.25, 7 => 0.25, 19 => 0.25, 25 => 0.25),
            2 => Dict(
                3 => -0.25,
                9 => -0.25,
                21 => -0.25,
                27 => -0.25,
                4 => 0.25,
                10 => 0.25,
                22 => 0.25,
                28 => 0.25,
            ),
            5 => Dict(
                9 => -0.25,
                15 => -0.25,
                27 => -0.25,
                33 => -0.25,
                10 => 0.25,
                16 => 0.25,
                28 => 0.25,
                34 => 0.25,
            ),
            9 => Dict{Int, Float64}(),
            10 => Dict{Int, Float64}(),
            13 =>
                Dict(1 => 0.125, 2 => 0.25, 3 => 0.125, 7 => 0.125, 8 => 0.25, 9 => 0.125),
            20 => Dict(
                28 => -0.125,
                29 => -0.25,
                30 => -0.125,
                34 => -0.125,
                35 => -0.25,
                36 => -0.125,
            ),
        )
        @test @expected expected_jumps f -> nonzero_jump(jump_u, f, xi) op = approx_dict
    end

    @testset "Indices" begin
        expected_indices = Dict(
            # Element 1 has i₁ ∈ 1:3, i₂ ∈ 1:2, i₃ ∈ 1:2, element 2 has i₁ ∈ 4:6, element 3
            # has i₂ ∈ 2:3.
            2 => [1:3; 7:9; 19:21; 25:27; 4:6; 10:12; 22:24; 28:30],
            9 => [1:3; 7:9; 19:21; 25:27; 13:15; 31:33],
        )
        @test @expected expected_indices f -> only(Forms.evaluate(jump_u, f, xi)[2])
    end

    @testset "Regularity" begin
        # Non-zero across the discontinuous direction 1, zero across the C⁰ direction 2.
        # Direction 3 has a single element, so it has no interior facets.
        xi_multi = Points.TensorProductPoints(([0.1, 0.8], [0.3, 0.6]))
        @test interior_facets((2, 2, 1)) == [2, 5, 9, 10]
        @test all(f -> !has_zero_jump(jump_u, f, xi_multi), (2, 5))
        @test all(f -> has_zero_jump(jump_u, f, xi_multi), (9, 10))
    end
end

############################################################################################
##                                        Properties                                      ##
############################################################################################

@testset "Properties" begin
    # (number of elements, degrees, regularities, facet points)
    cases = (
        ((1, 1), (2, 3), (-1, 1), Points.TensorProductPoints(([0.2, 0.7],))),
        ((2, 3), (2, 3), (-1, 1), Points.TensorProductPoints(([0.2, 0.7],))),
        ((3, 1), (1, 2), (0, -1), Points.TensorProductPoints(([0.2, 0.7],))),
        ((2, 2, 1), (2, 1, 2), (0, -1, 1), Points.TensorProductPoints(([0.2, 0.7], [0.4]))),
        ((1, 2, 2), (1, 2, 2), (0, -1, 1), Points.TensorProductPoints(([0.3], [0.2, 0.7]))),
    )

    @testset "Jump of $(num_elements) elements" for (
            num_elements, degrees, regularities, xi
        ) in cases

        B = create_test_space(num_elements, degrees, regularities)
        u = Forms.FormSpace(0, B, "u")
        # Any non-constant coefficients work. Not all ones: the B-splines sum to one, so
        # that field would be constant and have no interior jumps.
        coeffs = collect(1.0:Forms.get_num_basis(u))
        f = Forms.FormField(u, coeffs, "f")
        # Expression ranks 1, 0, 1 with several components, and 2.
        forms = (u, f, Forms.ExteriorDerivative(u), Forms.Wedge(u, u))
        @test all(form -> check_jump_properties(form, xi), forms)

        # The jump is linear: the jump of a field is the jump of the basis functions
        # combined with the field's coefficients.
        facets = 1:Forms.get_num_elements(Forms.Jump(u))
        @test @compare facets (facet -> only(Forms.evaluate(Forms.Jump(f), facet, xi)[1])) (
            facet -> begin
                jump_eval, jump_indices = Forms.evaluate(Forms.Jump(u), facet, xi)
                only(jump_eval) * coeffs[only(jump_indices)]
            end
        ) op = (a, b) -> isapprox(a, b; atol=atol)
    end

    @testset "Maximal regularity has no interior jumps" begin
        for (num_elements, degrees) in (((2, 3), (2, 3)), ((2, 2, 2), (2, 2, 3)))
            dim = length(num_elements)
            xi = Points.TensorProductPoints(ntuple(_ -> [0.2, 0.7], dim - 1))
            B = create_test_space(num_elements, degrees, degrees .- 1)
            u = Forms.FormSpace(0, B, "u")
            # Cᵖ⁻¹ with p ≥ 2, so the gradient is continuous too.
            for form in (u, Forms.ExteriorDerivative(u))
                jump = Forms.Jump(form)
                @test all(
                    facet -> has_zero_jump(jump, facet, xi), interior_facets(num_elements)
                )
            end
        end
    end

    @testset "Discontinuous spaces have disjoint supports" begin
        for num_elements in ((2, 3), (2, 2, 2))
            dim = length(num_elements)
            xi = Points.TensorProductPoints(ntuple(_ -> [0.2, 0.7], dim - 1))
            B = create_test_space(num_elements, ntuple(_ -> 2, dim), ntuple(_ -> -1, dim))
            u = Forms.FormSpace(0, B, "u")
            jump = Forms.Jump(u)
            # Each element has 3ᵈⁱᵐ local basis functions, none shared with a neighbour.
            @test all(
                facet -> length(only(Forms.evaluate(jump, facet, xi)[2])) == 2 * 3^dim,
                interior_facets(num_elements),
            )
        end
    end

    @testset "PointSet and TensorProductPoints agree" begin
        # The same points, in the order of the tensor product (first direction fastest).
        point_pairs = (
            (Points.TensorProductPoints(([0.2, 0.7],)), Points.PointSet(([0.2, 0.7],))),
            (
                Points.TensorProductPoints(([0.2, 0.7], [0.1, 0.4])),
                Points.PointSet(([0.2, 0.7, 0.2, 0.7], [0.1, 0.1, 0.4, 0.4])),
            ),
        )
        for (num_elements, (xi_tp, xi_ps)) in zip(((2, 3), (2, 2, 2)), point_pairs)
            dim = length(num_elements)
            B = create_test_space(
                num_elements, ntuple(_ -> 2, dim), ntuple(k -> k - 2, dim)
            )
            jump = Forms.Jump(Forms.ExteriorDerivative(Forms.FormSpace(0, B, "u")))
            facets = 1:Forms.get_num_elements(jump)
            @test @compare facets (facet -> Forms.evaluate(jump, facet, xi_tp)) (
                facet -> Forms.evaluate(jump, facet, xi_ps)
            ) op = (a, b) -> a[2] == b[2] && all(isapprox.(a[1], b[1]; atol=atol))
        end
    end
end

############################################################################################
##                                         Errors                                         ##
############################################################################################

@testset "Errors" begin
    B_1D = create_test_space((2,), (2,), (-1,))
    B_2D = create_test_space((2, 2), (2, 1), (-1, 0))
    B_3D = create_test_space((2, 2, 1), (2, 1, 1), (-1, 0, 0))
    jump_2D = Forms.Jump(Forms.FormSpace(0, B_2D, "u"))
    jump_3D = Forms.Jump(Forms.FormSpace(0, B_3D, "u"))
    xi_1D = Points.TensorProductPoints(([0.5],))
    xi_2D = Points.TensorProductPoints(([0.5], [0.5]))

    @testset "Facet out of range" begin
        # 12 facets in 2D, 20 in 3D (see the hand-checked cases).
        @test_throws BoundsError Forms.evaluate(jump_2D, 0, xi_1D)
        @test_throws BoundsError Forms.evaluate(jump_2D, 13, xi_1D)
        @test_throws BoundsError Forms.evaluate(jump_3D, 0, xi_2D)
        @test_throws BoundsError Forms.evaluate(jump_3D, 21, xi_2D)
    end

    @testset "Wrong facet dimension" begin
        @test_throws MethodError Forms.evaluate(jump_2D, 2, xi_2D)
        @test_throws MethodError Forms.evaluate(jump_3D, 2, xi_1D)
    end

    @testset "1D" begin
        # The facets would be points: `PatchGeometry` does not support 1D parents.
        @test_throws ArgumentError Forms.Jump(Forms.FormSpace(0, B_1D, "u"))
    end
end

end
