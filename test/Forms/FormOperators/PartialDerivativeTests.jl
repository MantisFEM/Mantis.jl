module PartialDerivativeTests

using Mantis
using Test

using LinearAlgebra

include("../../TestHelpers.jl")

############################################################################################
#                                         Helpers                                          #
############################################################################################

const atol = 1e-12

approx(v, e) = length(v) == length(e) && all(isapprox.(v, e; atol=atol))

# Unit vector of orders in direction `k`.
unit_orders(::Val{dim}, k) where {dim} = ntuple(i -> Int(i == k), Val(dim))

partial_eval(form, orders, element_id, xi) =
    first(Forms.evaluate(Forms.∂(form, orders), element_id, xi))

# The de Rham complex of B-splines of degree `degree` on a box of size `box_sizes`, as a
# tuple of the 0- to `manifold_dim`-form spaces. Unlike
# `Forms.create_tensor_product_bspline_de_rham_complex`, the parametric geometry is a
# `Geometry.CartesianGeometry` instead of a `Geometry.TensorProductGeometry`.
function create_complex(
    box_sizes::NTuple{manifold_dim, Float64}, num_elements, degree::Int
) where {manifold_dim}
    spaces_0 = FunctionSpaces.create_dim_wise_bspline_spaces(
        ntuple(_ -> 0.0, manifold_dim),
        box_sizes,
        num_elements,
        ntuple(_ -> FunctionSpaces.Bernstein(degree), manifold_dim),
        ntuple(_ -> degree - 1, manifold_dim),
    )
    spaces_1 = map(FunctionSpaces.get_derivative_space, spaces_0)

    return ntuple(manifold_dim + 1) do k
        components = map(Forms.get_basis_index_combinations(manifold_dim, k - 1)) do dirs
            factors = ntuple(i -> i in dirs ? spaces_1[i] : spaces_0[i], manifold_dim)
            return FunctionSpaces.TensorProductSpace(factors, Geometry.CartesianGeometry)
        end
        space = if length(components) == 1
            only(components)
        else
            FunctionSpaces.DirectSumSpace(Tuple(components))
        end

        return Forms.FormSpace(k - 1, space, "ω$(k - 1)")
    end
end

# The same de Rham complex on each kind of axis-aligned parametric geometry, as tuples
# `(geometry type, complex)`. If `refine`, the first and last elements of the hierarchical
# complex are refined, so that it has elements on two levels.
function axis_aligned_complexes(
    box_sizes::NTuple{manifold_dim, Float64}, num_elements, degree::Int; refine::Bool=true
) where {manifold_dim}
    starting_points = ntuple(_ -> 0.0, manifold_dim)
    degrees = ntuple(_ -> degree, manifold_dim)
    regularities = ntuple(_ -> degree - 1, manifold_dim)
    tensor_product = Forms.create_tensor_product_bspline_de_rham_complex(
        starting_points,
        box_sizes,
        num_elements,
        map(FunctionSpaces.Bernstein, degrees),
        regularities,
    )
    hierarchical = Forms.create_hierarchical_de_rham_complex(
        starting_points,
        box_sizes,
        num_elements,
        degrees,
        regularities,
        ntuple(_ -> 2, manifold_dim),
        FunctionSpaces.SelectionStandard,
        FunctionSpaces.THB,
    )
    if refine
        hierarchical = Forms.update_hierarchical_de_rham_complex(
            hierarchical, [1, prod(num_elements)]
        )
    end

    return (
        (Geometry.CartesianGeometry, create_complex(box_sizes, num_elements, degree)),
        (Geometry.TensorProductGeometry, tensor_product),
        (Geometry.HierarchicalGeometry, hierarchical),
    )
end

parametric_geometry(form) = Forms.get_geometry(form, Forms.Parametric)

# Maximally smooth B-splines of degree `degree` on [0, 1]² (by default a single quadratic
# element) mapped by `mapping`, as a 0-form in the physical domain.
function create_physical_zero_form(mapping; degree::Int=2, num_elements=(1, 1))
    factors = ntuple(
        k -> FunctionSpaces.create_bspline_space(
            (0.0,), (1.0,), (num_elements[k],), (degree,), (degree - 1,)
        ),
        2,
    )
    space = FunctionSpaces.TensorProductSpace(factors, Geometry.CartesianGeometry, mapping)

    return Forms.FormSpace(0, space, "u", Forms.Physical)
end

# The partial derivative with orders `orders` of the bubble `∏ₖ xₖ²(1 - xₖ)²`, at the rows
# of `x`. The bubble is a polynomial of degree 4 in each direction, which vanishes, together
# with its first derivatives, on the boundary of [0, 1]ⁿ.
function bubble(x::Matrix{Float64}, orders)
    result = ones(size(x, 1))
    for k in axes(x, 2)
        xk = view(x, :, k)
        if orders[k] == 0
            @. result *= xk^2 * (1.0 - xk)^2
        elseif orders[k] == 1
            @. result *= 4.0 * xk^3 - 6.0 * xk^2 + 2.0 * xk
        elseif orders[k] == 2
            @. result *= 12.0 * xk^2 - 12.0 * xk + 2.0
        elseif orders[k] == 3
            @. result *= 24.0 * xk - 12.0
        elseif orders[k] == 4
            result .*= 24.0
        else
            result .= 0.0
        end
    end

    return [result]
end

bubble_field(orders, geometry) =
    Forms.AnalyticalFormField(0, x -> bubble(x, orders), geometry, "∂$(orders)f")

# Gauss-Legendre rules for assembly (exact for products of two degree-`degree` polynomials)
# and, with twice as many points, for computing errors.
function quadrature_rules(form, degree::Int)
    manifold_dim = Forms.get_manifold_dim(form)
    num_points = ntuple(_ -> degree + 1, manifold_dim)
    canonical_rules = Quadrature.get_canonical_quadrature_rules(
        Quadrature.gauss_legendre, num_points, 2 .* num_points
    )
    num_elements = Forms.get_num_elements(form)

    return map(rule -> Quadrature.StandardQuadrature(rule, num_elements), canonical_rules)
end

# The L² error of `∂ˢ(field)` with respect to the derivative of the bubble, times `hˢ`, with
# `hₖ` the smallest element length in direction `k`. Even when `field` is exact, its
# coefficients carry round-off errors, which grow as `h⁻ˢ` when differentiated. The scaling
# undoes this, so that the result can be compared with zero for any orders and meshes.
function partial_bubble_error(field, orders, dΩ)
    error = Analysis.L2_norm(
        Forms.∂(field, orders) - bubble_field(orders, Forms.get_geometry(field)), dΩ
    )
    geometry = parametric_geometry(field)
    h = mapreduce(
        e -> Geometry.get_element_lengths(geometry, e),
        (a, b) -> min.(a, b),
        1:Geometry.get_num_elements(geometry),
    )

    return error * prod(h .^ orders)
end

# Find `uₕ` in the 0-form space `u` such that
# `-∫ ∂ᵢv ∧ ★∂ˢ⁻ᵉⁱuₕ = ∫ v ∧ ★∂ˢf` for all `v`, where `f` is the bubble, `s` the `orders` and
# `i` the first direction with a nonzero order. By integration by parts, `uₕ = f` is a
# solution, since the boundary term `∫ v ∂ˢ⁻ᵉⁱf nᵢ` vanishes. The kernel of the left-hand
# side is removed by fixing `uₕ = 0` on the side `xₖ = 0` for each direction `k` with
# `sₖ > 0`, which `f` satisfies. The degrees of freedom of `u` are assumed to be a tensor
# product with `num_basis` functions per direction, the first index running fastest.
function solve_partial_problem(u, orders, dΩ, num_basis)
    i = findfirst(>(0), orders)
    e_i = unit_orders(Val(2), i)
    f = bubble_field(orders, Forms.get_geometry(u))
    A = -∫(Forms.∂(u, e_i) ∧ ★(Forms.∂(u, orders .- e_i)), dΩ)
    b = ∫(u ∧ ★(f), dΩ)
    weak_form = Assemblers.WeakForm(((A,),), ((b,),), Assemblers.WeakFormInputs(u, f))

    indices = LinearIndices(num_basis)
    fixed = Int[]
    orders[1] > 0 && append!(fixed, indices[1, :])
    orders[2] > 0 && append!(fixed, indices[:, 1])
    lhs, rhs = Assemblers.assemble(weak_form, Dict(j => 0.0 for j in fixed))

    return Forms.FormField(u, vec(lhs \ rhs), "uₕ")
end

const xi_2D = Points.TensorProductPoints(([0.1, 0.5, 0.8], [0.3, 0.9]))
const xi_3D = Points.TensorProductPoints(([0.1, 0.8], [0.3, 0.9], [0.4]))
const xi_mid_2D = Points.TensorProductPoints(([0.5], [0.5]))

const bubble_orders_2D = ((1, 0), (0, 1), (1, 1), (2, 0), (0, 2), (2, 1), (1, 2), (2, 2))

############################################################################################
#                                          Tests                                           #
############################################################################################

@testset "Constructor" begin
    complex_2D = create_complex((2.0, 0.5), (2, 3), 2)
    u = complex_2D[1]
    curved_u = create_physical_zero_form(
        Geometry.create_curvilinear_mapping((0.0, 0.0), (1.0, 1.0), 0.2)
    )

    @testset "Label and orders" begin
        partial_u = Forms.∂(u, (2, 1))
        @test Forms.get_label(partial_u) == "∂(2, 1)(ω0)"
        @test Forms.get_orders(partial_u) == (2, 1)
        @test Forms.get_form_rank(Forms.∂(complex_2D[2], (1, 0))) == 1
        @test Forms.get_source_location(partial_u) == Forms.Parametric
    end

    @testset "Errors" begin
        @test_throws ArgumentError Forms.∂(u, (-1, 0))
        @test_throws ArgumentError Forms.∂(u, (1,))
        @test_throws ArgumentError Forms.∂(u, (1, 0, 0))
        @test_throws ArgumentError Forms.∂(curved_u, (2, 0))
        @test_throws ArgumentError Forms.∂(curved_u, (1, 1))
    end

    @testset "First orders on any geometry" begin
        @test Forms.∂(curved_u, (0, 1)) isa Forms.PartialDerivative
        @test Forms.∂(curved_u, (0, 0)) isa Forms.PartialDerivative
    end

    @testset "Any order on axis-aligned geometries" begin
        for (geometry_type, complex) in axis_aligned_complexes((2.0, 0.5), (2, 3), 2)
            u = complex[1]
            @test parametric_geometry(u) isa geometry_type
            @test parametric_geometry(u) isa Geometry.AxisAlignedGeometry
            @test Forms.∂(u, (0, 2)) isa Forms.PartialDerivative
            @test Forms.∂(u, (3, 1)) isa Forms.PartialDerivative
        end
    end
end

@testset "Axis-aligned" begin
    # One quadratic element on [0, 2] × [0, 1]. The basis functions are products of the
    # Bernstein polynomials (1 - ξ)², 2ξ(1 - ξ), ξ², with the first index running fastest.
    # At ξ = 0.5 these are (0.25, 0.5, 0.25), their first derivatives are (-1, 0, 1) and
    # their second derivatives (2, -4, 2). Each derivative in x is divided by the element
    # length 2.
    expected_values = Dict(
        # (0.25, 0.5, 0.25) ⊗ (0.25, 0.5, 0.25)
        (0, 0) => [[0.0625 0.125 0.0625 0.125 0.25 0.125 0.0625 0.125 0.0625]],
        # (0.5, -1, 0.5) ⊗ (0.25, 0.5, 0.25)
        (2, 0) => [[0.125 -0.25 0.125 0.25 -0.5 0.25 0.125 -0.25 0.125]],
        # (-0.5, 0, 0.5) ⊗ (-1, 0, 1)
        (1, 1) => [[0.5 0.0 -0.5 0.0 0.0 0.0 -0.5 0.0 0.5]],
        # (0.25, 0.5, 0.25) ⊗ (2, -4, 2)
        (0, 2) => [[0.5 1.0 0.5 -1.0 -2.0 -1.0 0.5 1.0 0.5]],
        # Cubic derivatives of quadratics vanish.
        (3, 0) => [zeros(1, 9)],
    )
    @testset "Hand-checked, $(geometry_type)" for (geometry_type, complex) in
                                                  axis_aligned_complexes(
        (2.0, 1.0), (1, 1), 2; refine=false
    )
        u = complex[1]
        @test @expected expected_values orders -> partial_eval(u, orders, 1, xi_mid_2D) op =
            approx
    end

    # The exterior derivative is computed in canonical coordinates, where the components
    # of a k-form are scaled by the element lengths hₖ. For example, for a 1-form α in 2D,
    # d(α) = ∂ξ₁(h₂α₂) - ∂ξ₂(h₁α₁) = h₁h₂ (∂x₁α₂ - ∂x₂α₁).
    @testset "Exterior derivative 2D, $(geometry_type)" for (geometry_type, complex) in
                                                            axis_aligned_complexes(
        (2.0, 0.5), (2, 3), 3
    )
        u, α = complex[1], complex[2]
        geometry = parametric_geometry(u)
        h(e) = Geometry.get_element_lengths(geometry, e)
        elements = 1:Geometry.get_num_elements(geometry)
        # 0-forms: d(u) = (h₁ ∂x₁u, h₂ ∂x₂u).
        for k in 1:2
            @test @compare elements (
                e -> h(e)[k] .* partial_eval(u, unit_orders(Val(2), k), e, xi_2D)[1]
            ) (e -> first(Forms.evaluate(Forms.d(u), e, xi_2D))[k]) op = approx
        end

        # 1-forms.
        @test @compare elements (
            e ->
                prod(h(e)) .* (
                    partial_eval(α, (1, 0), e, xi_2D)[2] .-
                    partial_eval(α, (0, 1), e, xi_2D)[1]
                )
        ) (e -> first(Forms.evaluate(Forms.d(α), e, xi_2D))[1]) op = approx
    end

    # For a 2-form β in 3D, d(β) = h₁h₂h₃ (∂x₁β₁ + ∂x₂β₂ + ∂x₃β₃).
    @testset "Exterior derivative 3D, $(geometry_type)" for (geometry_type, complex) in
                                                            axis_aligned_complexes(
        (2.0, 0.5, 1.5), (2, 1, 2), 2
    )
        β = complex[3]
        geometry = parametric_geometry(β)
        elements = 1:Geometry.get_num_elements(geometry)
        @test @compare elements (
            e ->
                prod(Geometry.get_element_lengths(geometry, e)) .*
                sum(partial_eval(β, unit_orders(Val(3), k), e, xi_3D)[k] for k in 1:3)
        ) (e -> first(Forms.evaluate(Forms.d(β), e, xi_3D))[1]) op = approx
    end
end

@testset "Curvilinear" begin
    # By the chain rule, the physical gradient is J⁻ᵀ times the canonical gradient, which
    # is the exterior derivative of the 0-form in canonical coordinates.
    @testset "Square Jacobian" begin
        u = create_physical_zero_form(
            Geometry.create_curvilinear_mapping((0.0, 0.0), (1.0, 1.0), 0.2)
        )
        geometry = Forms.get_geometry(u)
        function physical_gradient(k)
            J = Geometry.jacobian(geometry, 1, xi_2D)
            du = first(Forms.evaluate(Forms.d(u), 1, xi_2D))
            gradient = zeros(size(du[1]))
            for p in axes(gradient, 1), b in axes(gradient, 2)
                gradient[p, b] = (inv(J[p])' * [du[1][p, b], du[2][p, b]])[k]
            end

            return [gradient]
        end

        @test @compare 1:2 physical_gradient (
            k -> partial_eval(u, unit_orders(Val(2), k), 1, xi_2D)
        ) op = approx
    end

    @testset "Surface in 3D" begin
        # The plane (x₁, x₂) ↦ (x₁, x₂, x₁), so J = [1 0; 0 1; 1 0] and
        # J⁺ = (JᵀJ)⁻¹Jᵀ = [1/2 0 1/2; 0 1 0]. Then ∂x₁ = ∂x₃ = ∂ξ₁ / 2 and ∂x₂ = ∂ξ₂. The
        # basis is as in the Cartesian hand-checked case, at ξ = (0.5, 0.5).
        mapping = Geometry.Mapping(
            (2, 3), x -> [x[1], x[2], x[1]], x -> [1.0 0.0; 0.0 1.0; 1.0 0.0]
        )
        u = create_physical_zero_form(mapping)
        expected_values = Dict(
            # (-0.5, 0, 0.5) ⊗ (0.25, 0.5, 0.25)
            (1, 0, 0) => [[-0.125 0.0 0.125 -0.25 0.0 0.25 -0.125 0.0 0.125]],
            # (0.25, 0.5, 0.25) ⊗ (-1, 0, 1)
            (0, 1, 0) => [[-0.25 -0.5 -0.25 0.0 0.0 0.0 0.25 0.5 0.25]],
            (0, 0, 1) => [[-0.125 0.0 0.125 -0.25 0.0 0.25 -0.125 0.0 0.125]],
        )
        @test @expected expected_values orders -> partial_eval(u, orders, 1, xi_mid_2D) op =
            approx
        @test_throws ArgumentError Forms.∂(u, (1, 0))
    end
end

@testset "FormField" begin
    complex = create_complex((2.0, 0.5), (2, 3), 2)
    curved_u = create_physical_zero_form(
        Geometry.create_curvilinear_mapping((0.0, 0.0), (1.0, 1.0), 0.2)
    )
    @testset "$(Forms.get_label(space)), orders $(orders)" for (space, orders) in (
        (complex[1], (2, 1)), (complex[2], (0, 1)), (curved_u, (1, 0))
    )
        coefficients = collect(range(-1.0, 2.0; length=Forms.get_num_basis(space)))
        field = Forms.FormField(space, coefficients, "f")
        elements = 1:Forms.get_num_elements(space)
        @test @compare elements (e -> partial_eval(field, orders, e, xi_2D)) (
            e -> begin
                space_eval, indices = Forms.evaluate(Forms.∂(space, orders), e, xi_2D)
                [component * coefficients[indices[1]] for component in space_eval]
            end
        ) op = approx
    end

    # B-splines form a partition of unity, so all derivatives of the field with unit
    # coefficients vanish.
    @testset "Partition of unity" begin
        complex_3D = create_complex((2.0, 0.5, 1.5), (2, 1, 2), 3)
        for (u, orders, xi) in (
            (complex[1], (1, 2), xi_2D),
            (curved_u, (0, 1), xi_2D),
            (complex_3D[1], (1, 2, 1), xi_3D),
        )
            field = Forms.FormField(u, ones(Forms.get_num_basis(u)), "1")
            elements = 1:Forms.get_num_elements(u)
            @test @compare elements (e -> partial_eval(field, orders, e, xi)) (
                e -> [zeros(Points.get_num_points(xi))]
            ) op = approx
        end
    end
end

# The bubble is a polynomial of degree 4 in each direction, so its L² projection onto
# B-splines of degree 4 is exact, and so are all partial derivatives of the projection.
@testset "L2 projection" begin
    degree = 4
    # Elements of different lengths per direction, so that the scaling of the derivatives
    # differs per direction. The derivative of order 5 of a quartic vanishes.
    @testset "Projected bubble, $(geometry_type)" for (geometry_type, complex) in
                                                      axis_aligned_complexes(
        (1.0, 1.0), (2, 3), degree
    )
        u = complex[1]
        dΩₐ, dΩₑ = quadrature_rules(u, degree)
        fₕ = Assemblers.solve_L2_projection(
            u, bubble_field((0, 0), Forms.get_geometry(u)), dΩₐ
        )
        @test @compare (bubble_orders_2D..., (3, 1), (4, 1), (0, 4), (5, 0)) (_ -> 0.0) (
            orders -> partial_bubble_error(fₕ, orders, dΩₑ)
        ) op = approx
    end

    @testset "Projected bubble 3D" begin
        u = create_complex((1.0, 1.0, 1.0), (2, 1, 2), degree)[1]
        dΩₐ, dΩₑ = quadrature_rules(u, degree)
        fₕ = Assemblers.solve_L2_projection(
            u, bubble_field((0, 0, 0), Forms.get_geometry(u)), dΩₐ
        )
        @test @compare ((1, 0, 0), (0, 2, 1), (1, 1, 1), (2, 2, 2), (0, 0, 5)) (_ -> 0.0) (
            orders -> partial_bubble_error(fₕ, orders, dΩₑ)
        ) op = approx
    end

    # Partial derivatives of form spaces inside an assembled weak form; see
    # `solve_partial_problem`. The hierarchical complex is left out, because its degrees of
    # freedom on the boundary do not have a tensor-product layout.
    @testset "Weak form, $(geometry_type)" for (geometry_type, complex) in
                                               axis_aligned_complexes(
        (1.0, 1.0), (2, 3), degree
    )[1:2]
        u = complex[1]
        dΩₐ, dΩₑ = quadrature_rules(u, degree)
        num_basis = degree .+ (2, 3)
        @test @compare filter(orders -> sum(orders) <= 2, bubble_orders_2D) (_ -> 0.0) (
            orders -> partial_bubble_error(
                solve_partial_problem(u, orders, dΩₐ, num_basis), orders, dΩₑ
            )
        ) op = approx
    end

    # With the identity mapping, the general first derivatives (computed with the
    # pseudo-inverse of the Jacobian, here the identity) must agree with those on the
    # Cartesian geometry.
    @testset "Identity mapping" begin
        mapping = Geometry.Mapping((2, 2), x -> [x[1], x[2]], _ -> [1.0 0.0; 0.0 1.0])
        mapped_u = create_physical_zero_form(mapping; degree=degree, num_elements=(2, 3))
        u = create_complex((1.0, 1.0), (2, 3), degree)[1]
        dΩₐ, dΩₑ = quadrature_rules(u, degree)
        mapped_fₕ, fₕ = map((mapped_u, u)) do space
            return Assemblers.solve_L2_projection(
                space, bubble_field((0, 0), Forms.get_geometry(space)), dΩₐ
            )
        end

        first_orders = ((1, 0), (0, 1))
        @test @compare first_orders (_ -> 0.0) (
            orders -> partial_bubble_error(mapped_fₕ, orders, dΩₑ)
        ) op = approx
        elements = 1:Forms.get_num_elements(u)
        @test @compare Iterators.product(first_orders, elements) (
            ((orders, e),) -> partial_eval(fₕ, orders, e, xi_2D)
        ) (((orders, e),) -> partial_eval(mapped_fₕ, orders, e, xi_2D)) op = approx
    end
end

end
