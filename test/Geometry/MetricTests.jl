module MetricTests

using Mantis
using LinearAlgebra
using StaticArrays
using Test

include("../TestHelpers.jl")

############################################################################################
#                                         Helpers                                          #
############################################################################################
# Comparison of nested arrays, tuples and numbers up to rounding.
approx_deep(a::Number, b::Number) = isapprox(a, b; atol=1e-12, rtol=1e-12)
function approx_deep(a, b)
    return length(a) == length(b) && all(approx_deep(x, y) for (x, y) in zip(a, b))
end

"""
    cartesian_quantities(element_lengths, num_points)

The quantities returned by `metric_derivatives` for an element of a Cartesian geometry with
the given `element_lengths`, evaluated in `num_points` points: the Jacobian is diagonal and
constant, so all derivatives vanish.
"""
function cartesian_quantities(element_lengths, num_points)
    D = length(element_lengths)
    h = collect(element_lengths)
    J = SMatrix{D, D}(Diagonal(h))
    g = SMatrix{D, D}(Diagonal(h .^ 2))
    inv_g = SMatrix{D, D}(Diagonal(h .^ (-2)))
    zero_matrix = zeros(SMatrix{D, D})
    return (
        fill(J, num_points),
        fill(inv_g, num_points),
        fill(g, num_points),
        fill(prod(h), num_points),
        ntuple(_ -> fill(zero_matrix, num_points), D),
        ntuple(_ -> fill(zero_matrix, num_points), D),
        ntuple(_ -> zeros(num_points), D),
        fill(ntuple(_ -> zero_matrix, D), num_points),
    )
end

"""
    reference_quantities(Js, Hs)

The quantities returned by `metric_derivatives`, computed from the Jacobian `Js[p]` and the
Hessians `Hs[p]` (one per component of the image) of a geometry in every point `p`:
`g = Jᵗ J`, `∂ₘg = (∂ₘJ)ᵗ J + Jᵗ ∂ₘJ`, `∂ₘg⁻¹ = -g⁻¹ ∂ₘg g⁻¹` and
`∂ₘ√det(g) = √det(g) tr(g⁻¹ ∂ₘg) / 2`, with `(∂ₘJ)ᵢⱼ = (Hᵢ)ₘⱼ`.
"""
function reference_quantities(Js, Hs)
    num_points = length(Js)
    image_dim, manifold_dim = size(Js[1])
    gs = [transpose(J) * J for J in Js]
    inv_gs = [inv(g) for g in gs]
    sqrt_gs = [sqrt(abs(det(g))) for g in gs]
    dJ(p, m) = [Hs[p][i][m, j] for i in 1:image_dim, j in 1:manifold_dim]
    dgs = ntuple(
        m -> [
            SMatrix{manifold_dim, manifold_dim}(
                transpose(dJ(p, m)) * Js[p] + transpose(Js[p]) * dJ(p, m)
            ) for p in 1:num_points
        ],
        manifold_dim,
    )
    dinv_gs = ntuple(
        m -> [-inv_gs[p] * dgs[m][p] * inv_gs[p] for p in 1:num_points], manifold_dim
    )
    dsqrt_gs = ntuple(
        m -> [0.5 * sqrt_gs[p] * tr(inv_gs[p] * dgs[m][p]) for p in 1:num_points],
        manifold_dim,
    )

    return Js, inv_gs, gs, sqrt_gs, dgs, dinv_gs, dsqrt_gs, Hs
end

"""
    points_of(xi)

The points of `xi` as a vector of tuples.
"""
points_of(xi) = [xi[p] for p in 1:Points.get_num_points(xi)]

# The expected results of `metric` and `inv_metric` follow from those of `metric_derivatives`.
expected_metric(quantities) = Dict(k => (q[3], q[4]) for (k, q) in quantities)
expected_inv_metric(quantities) = Dict(k => (q[2], q[3], q[4]) for (k, q) in quantities)

############################################################################################
#                                    CartesianGeometry                                     #
############################################################################################
@testset "CartesianGeometry" verbose = true begin
    @testset "1D: homogeneous grid" verbose = true begin
        geometry = Geometry.CartesianGeometry((LinRange(0.0, 1.0, 6),))
        xi = Points.TensorProductPoints((LinRange(0.0, 1.0, 4),))

        # Every element has length 1/5.
        expected = Dict(k => cartesian_quantities((0.2,), 4) for k in 1:5)
        @test @expected expected_metric(expected) k -> Geometry.metric(geometry, k, xi) op=approx_deep
        @test @expected expected_inv_metric(expected) k ->
            Geometry.inv_metric(geometry, k, xi) op=approx_deep
        @test @expected expected k -> Geometry.metric_derivatives(geometry, k, xi) op=approx_deep
    end

    @testset "2D: homogeneous grid" verbose = true begin
        geometry = Geometry.CartesianGeometry((
            collect(LinRange(0.0, 1.0, 5)), collect(LinRange(0.0, 2.0, 6))
        ))
        xi = Points.TensorProductPoints((LinRange(0.0, 1.0, 4), LinRange(0.0, 1.0, 3)))

        # Every element has lengths (1/4, 2/5).
        expected = Dict(k => cartesian_quantities((0.25, 0.4), 12) for k in 1:20)
        @test @expected expected_metric(expected) k -> Geometry.metric(geometry, k, xi) op=approx_deep
        @test @expected expected_inv_metric(expected) k ->
            Geometry.inv_metric(geometry, k, xi) op=approx_deep
        @test @expected expected k -> Geometry.metric_derivatives(geometry, k, xi) op=approx_deep
    end

    @testset "2D: inhomogeneous grid" verbose = true begin
        geometry = Geometry.CartesianGeometry(([0.0, 0.25, 1.0], [0.0, 0.5, 0.9, 1.0]))
        xi = Points.TensorProductPoints((LinRange(0.0, 1.0, 4), LinRange(0.0, 1.0, 3)))

        # The element lengths per element, with the first direction running fastest.
        lengths = Dict(
            1 => (0.25, 0.5),
            2 => (0.75, 0.5),
            3 => (0.25, 0.4),
            4 => (0.75, 0.4),
            5 => (0.25, 0.1),
            6 => (0.75, 0.1),
        )
        expected = Dict(k => cartesian_quantities(lengths[k], 12) for k in 1:6)
        @test @expected expected_metric(expected) k -> Geometry.metric(geometry, k, xi) op=approx_deep
        @test @expected expected_inv_metric(expected) k ->
            Geometry.inv_metric(geometry, k, xi) op=approx_deep
        @test @expected expected k -> Geometry.metric_derivatives(geometry, k, xi) op=approx_deep
    end

    @testset "create_cartesian_box" verbose = true begin
        geometry = Geometry.create_cartesian_box((0.0, 0.0), (1.0, 1.0), (7, 8))
        xi = Points.TensorProductPoints((LinRange(0.0, 1.0, 3), LinRange(0.0, 1.0, 4)))

        expected = Dict(k => cartesian_quantities((1 / 7, 1 / 8), 12) for k in 1:56)
        @test @expected expected_metric(expected) k -> Geometry.metric(geometry, k, xi) op=approx_deep
        @test @expected expected_inv_metric(expected) k ->
            Geometry.inv_metric(geometry, k, xi) op=approx_deep
        @test @expected expected k -> Geometry.metric_derivatives(geometry, k, xi) op=approx_deep
    end
end

############################################################################################
#                                      MappedGeometry                                      #
############################################################################################
@testset "MappedGeometry" verbose = true begin
    # The surface Φ(u, v) = (u, v, u v) in 3D: the image dimension differs from the manifold
    # dimension.
    surface(x) = [x[1], x[2], x[1] * x[2]]
    dsurface(x) = [[1.0 0.0]; [0.0 1.0]; [x[2] x[1]]]
    ddsurface(x) = ([0.0 0.0; 0.0 0.0], [0.0 0.0; 0.0 0.0], [0.0 1.0; 1.0 0.0])

    @testset "surface in 3D: without Hessian of the mapping" verbose = true begin
        mapping = Geometry.Mapping((2, 3), surface, dsurface)
        geometry = Geometry.MappedGeometry(
            Geometry.CartesianGeometry((0.0:0.25:1.0, 0.0:0.25:1.0)), mapping
        )
        xi = Points.TensorProductPoints(([0.0, 1.0], [0.0, 1.0]))

        # The elements are squares of size h = 1/4, so that u = (i - 1) h + h ξ₁ and
        # v = (j - 1) h + h ξ₂ on element (i, j). The Jacobian is [h 0; 0 h; h v h u], so
        # g = h² [1 + v², u v; u v, 1 + u²] and √det(g) = h² √(1 + u² + v²).
        h = 0.25
        function quantities(k)
            i, j = Tuple(CartesianIndices((4, 4))[k])
            uv = [((i - 1 + a) * h, (j - 1 + b) * h) for b in (0, 1) for a in (0, 1)]
            gs = [h^2 * [1 + v^2 u * v; u * v 1 + u^2] for (u, v) in uv]
            sqrt_gs = [h^2 * sqrt(1 + u^2 + v^2) for (u, v) in uv]
            inv_gs = [
                1 / (h^4 * (1 + u^2 + v^2)) * h^2 * [1 + u^2 -u * v; -u * v 1 + v^2] for
                (u, v) in uv
            ]
            return (nothing, inv_gs, gs, sqrt_gs)
        end
        expected = Dict(k => quantities(k) for k in 1:16)
        @test @expected expected_metric(expected) k -> Geometry.metric(geometry, k, xi) op=approx_deep
        @test @expected expected_inv_metric(expected) k ->
            Geometry.inv_metric(geometry, k, xi) op=approx_deep

        # The derivatives of the metric need the Hessian of the mapping.
        @test_throws MethodError Geometry.metric_derivatives(geometry, 1, xi)
    end

    @testset "surface in 3D: single element" verbose = true begin
        mapping = Geometry.Mapping((2, 3), surface, dsurface, ddsurface)
        geometry = Geometry.MappedGeometry(
            Geometry.CartesianGeometry((0.0:1.0:1.0, 0.0:1.0:1.0)), mapping
        )
        xi = Points.TensorProductPoints((LinRange(0.0, 1.0, 4), LinRange(0.0, 1.0, 3)))

        # The element is the unit square, so (u, v) = ξ.
        function quantities(u, v)
            s = sqrt(1 + u^2 + v^2)
            return (
                [1.0 0.0; 0.0 1.0; v u],
                1 / s^2 * [1 + u^2 -u * v; -u * v 1 + v^2],
                [1 + v^2 u * v; u * v 1 + u^2],
                s,
                ([0.0 v; v 2u], [2v u; u 0.0]),
                (
                    1 / s^4 *
                    [2u * v^2 -v + u^2 * v - v^3; -v + u^2 * v - v^3 -2u - 2u * v^2],
                    1 / s^4 *
                    [-2v - 2u^2 * v -u + u * v^2 - u^3; -u + u * v^2 - u^3 2u^2 * v],
                ),
                (u / s, v / s),
                ([0.0 0.0; 0.0 0.0], [0.0 0.0; 0.0 0.0], [0.0 1.0; 1.0 0.0]),
            )
        end
        # Collect the quantities per point into the layout of `metric_derivatives`.
        function collect_quantities(points)
            per_point = [quantities(u, v) for (u, v) in points]
            return (
                [q[1] for q in per_point],
                [q[2] for q in per_point],
                [q[3] for q in per_point],
                [q[4] for q in per_point],
                ntuple(m -> [q[5][m] for q in per_point], 2),
                ntuple(m -> [q[6][m] for q in per_point], 2),
                ntuple(m -> [q[7][m] for q in per_point], 2),
                [q[8] for q in per_point],
            )
        end
        expected = Dict(1 => collect_quantities(points_of(xi)))
        @test @expected expected_metric(expected) k -> Geometry.metric(geometry, k, xi) op=approx_deep
        @test @expected expected_inv_metric(expected) k ->
            Geometry.inv_metric(geometry, k, xi) op=approx_deep
        @test @expected expected k -> Geometry.metric_derivatives(geometry, k, xi) op=approx_deep
    end

    @testset "surface in 3D: several elements" verbose = true begin
        mapping = Geometry.Mapping((2, 3), surface, dsurface, ddsurface)
        base = Geometry.CartesianGeometry((0.0:(1 / 3):1.0, 0.0:(1 / 4):1.0))
        geometry = Geometry.MappedGeometry(base, mapping)
        xi = Points.TensorProductPoints((LinRange(0.0, 1.0, 4), LinRange(0.0, 1.0, 3)))

        # The elements have sizes (1/3, 1/4): the Jacobian is [1/3 0; 0 1/4; v/3 u/4], and the
        # derivatives with respect to the canonical coordinates carry the factors 1/3 and 1/4.
        function quantities(u, v)
            s = sqrt(1 + u^2 + v^2)
            return (
                [1 / 3 0.0; 0.0 1 / 4; v / 3 u / 4],
                144 / s^2 * [(1 + u^2) / 16 (-u * v) / 12; (-u * v) / 12 (1 + v^2) / 9],
                [(1 + v^2) / 9 (u * v) / 12; (u * v) / 12 (1 + u^2) / 16],
                s / 12,
                ([0.0 v / 36; v / 36 (2u) / 48], [(2v) / 36 u / 48; u / 48 0.0]),
                (
                    144 / s^4 * [
                        (2u * v^2) / 16 / 3 (-v + u^2 * v - v^3) / 12 / 3
                        (-v + u^2 * v - v^3) / 12 / 3 (-2u - 2u * v^2) / 9 / 3
                    ],
                    144 / s^4 * [
                        (-2v - 2u^2 * v) / 16 / 4 (-u + u * v^2 - u^3) / 12 / 4
                        (-u + u * v^2 - u^3) / 12 / 4 (2u^2 * v) / 9 / 4
                    ],
                ),
                (u / s / 36, v / s / 48),
                ([0.0 0.0; 0.0 0.0], [0.0 0.0; 0.0 0.0], [0.0 1 / 12; 1 / 12 0.0]),
            )
        end
        function collect_quantities(points)
            per_point = [quantities(u, v) for (u, v) in points]
            return (
                [q[1] for q in per_point],
                [q[2] for q in per_point],
                [q[3] for q in per_point],
                [q[4] for q in per_point],
                ntuple(m -> [q[5][m] for q in per_point], 2),
                ntuple(m -> [q[6][m] for q in per_point], 2),
                ntuple(m -> [q[7][m] for q in per_point], 2),
                [q[8] for q in per_point],
            )
        end
        # The physical coordinates (u, v) of the points on every element.
        expected = Dict(
            k => collect_quantities(Tuple.(eachrow(Geometry.evaluate(base, k, xi)))) for
            k in 1:12
        )
        @test @expected expected_metric(expected) k -> Geometry.metric(geometry, k, xi) op=approx_deep
        @test @expected expected_inv_metric(expected) k ->
            Geometry.inv_metric(geometry, k, xi) op=approx_deep
        @test @expected expected k -> Geometry.metric_derivatives(geometry, k, xi) op=approx_deep
    end

    @testset "curve in 3D: twisted cubic" verbose = true begin
        # The curve t -> (t, t², t³): manifold dimension 1 in an image of dimension 3.
        S11 = SMatrix{1, 1, Float64, 1}
        curve(t) = (t[1], t[1]^2, t[1]^3)
        dcurve(t) = SMatrix{3, 1, Float64, 3}(1.0, 2.0 * t[1], 3.0 * t[1]^2)
        ddcurve(t) = (S11(0.0), S11(2.0), S11(6.0 * t[1]))
        mapping = Geometry.Mapping((1, 3), curve, dcurve, ddcurve)
        geometry = Geometry.MappedGeometry(
            Geometry.CartesianGeometry([0.0, 0.25, 0.5, 1.0]), mapping
        )
        xi = Points.TensorProductPoints((LinRange(0.0, 1.0, 3),))

        # On an element [a, b] of length h, t = a + h ξ, J = h (1, 2t, 3t²), H = h² (0, 2, 6t).
        element_bounds = Dict(1 => (0.0, 0.25), 2 => (0.25, 0.5), 3 => (0.5, 1.0))
        function quantities(k)
            a, b = element_bounds[k]
            h = b - a
            ts = [a + h * ξ for ξ in (0.0, 0.5, 1.0)]
            Js = [SMatrix{3, 1}(h, 2h * t, 3h * t^2) for t in ts]
            Hs = [(S11(0.0), S11(2h^2), S11(6h^2 * t)) for t in ts]
            return reference_quantities(Js, Hs)
        end
        expected = Dict(k => quantities(k) for k in 1:3)
        @test @expected expected_metric(expected) k -> Geometry.metric(geometry, k, xi) op=approx_deep
        @test @expected expected_inv_metric(expected) k ->
            Geometry.inv_metric(geometry, k, xi) op=approx_deep
        @test @expected expected k -> Geometry.metric_derivatives(geometry, k, xi) op=approx_deep
    end

    @testset "composition of a mapping and its inverse" verbose = true begin
        # The second mapping is the inverse of the first, so that the composition is the
        # identity, and the base Hessian is non-zero in the process.
        geo_exp1(x) = SVector{2}(exp(x[1]) + exp(x[2]), x[2])
        dgeo_exp1(x) = SMatrix{2, 2}(exp(x[1]), 0.0, exp(x[2]), 1.0)
        function ddgeo_exp1(x)
            return (SMatrix{2, 2}(exp(x[1]), 0.0, 0.0, exp(x[2])), zeros(SMatrix{2, 2}))
        end
        mapping_exp1 = Geometry.Mapping((2, 2), geo_exp1, dgeo_exp1, ddgeo_exp1)
        geometry_exp1 = Geometry.MappedGeometry(
            Geometry.CartesianGeometry((0.0:1.0:1.0, 0.0:1.0:1.0)), mapping_exp1
        )

        geo_exp2(x) = SVector{2}(log(x[1] - exp(x[2])), x[2])
        function dgeo_exp2(x)
            return SMatrix{2, 2}(
                1.0 / (x[1] - exp(x[2])), 0.0, -exp(x[2]) / (x[1] - exp(x[2])), 1.0
            )
        end
        function ddgeo_exp2(x)
            return (
                SMatrix{2, 2}(
                    -1.0 / (x[1] - exp(x[2]))^2,
                    exp(x[2]) / (x[1] - exp(x[2]))^2,
                    exp(x[2]) / (x[1] - exp(x[2]))^2,
                    -x[1] * exp(x[2]) / (x[1] - exp(x[2]))^2,
                ),
                zeros(SMatrix{2, 2}),
            )
        end
        mapping_exp2 = Geometry.Mapping((2, 2), geo_exp2, dgeo_exp2, ddgeo_exp2)
        geometry = Geometry.MappedGeometry(geometry_exp1, mapping_exp2)
        xi = Points.TensorProductPoints((LinRange(0.0, 1.0, 4), LinRange(0.0, 1.0, 3)))

        expected = Dict(1 => cartesian_quantities((1.0, 1.0), 12))
        @test @expected expected_metric(expected) k -> Geometry.metric(geometry, k, xi) op=approx_deep
        @test @expected expected_inv_metric(expected) k ->
            Geometry.inv_metric(geometry, k, xi) op=approx_deep
        @test @expected expected k -> Geometry.metric_derivatives(geometry, k, xi) op=approx_deep
    end

    @testset "create_curvilinear_square" verbose = true begin
        # The helper does not provide the Hessian of its mapping, so only the Jacobian and the
        # metric can be computed.
        c = 0.1
        l, r, b, t = 0.0, 1.0, 0.0, 1.0
        hx, hy = 1 / 3, 1 / 4
        square = Geometry.create_cartesian_box((l, b), (r - l, t - b), (3, 4))
        geometry = Geometry.create_curvilinear_square((l, b), (r - l, t - b), (3, 4); c=c)
        xi = Points.TensorProductPoints((LinRange(0.0, 1.0, 4), LinRange(0.0, 1.0, 3)))

        function jacobian_at(u, v)
            return SMatrix{2, 2}(
                (1.0 + pi * c * cospi(u) * sinpi(v)) * hx,
                (t - b) / (r - l) * hx * pi * c * cospi(u) * sinpi(v),
                (r - l) / (t - b) * hy * pi * c * sinpi(u) * cospi(v),
                (1.0 + pi * c * sinpi(u) * cospi(v)) * hy,
            )
        end
        function quantities(k)
            # The coordinates of the mapping are those of the square, rescaled to [-1, 1].
            xy = Geometry.evaluate(square, k, xi)
            Js = [
                jacobian_at(
                    (2.0 / (r - l)) * x - 2.0 * l / (r - l) - 1.0,
                    (2.0 / (t - b)) * y - 2.0 * b / (t - b) - 1.0,
                ) for (x, y) in eachrow(xy)
            ]
            gs = [transpose(J) * J for J in Js]
            return (Js, [inv(g) for g in gs], gs, [sqrt(det(g)) for g in gs])
        end
        expected = Dict(k => quantities(k) for k in 1:12)
        @test @expected Dict(k => q[1] for (k, q) in expected) k ->
            Geometry.jacobian(geometry, k, xi) op=approx_deep
        @test @expected expected_metric(expected) k -> Geometry.metric(geometry, k, xi) op=approx_deep
        @test @expected expected_inv_metric(expected) k ->
            Geometry.inv_metric(geometry, k, xi) op=approx_deep
    end
end

############################################################################################
#                                    TensorProductGeometry                                 #
############################################################################################
@testset "TensorProductGeometry" verbose = true begin
    @testset "Cartesian box" verbose = true begin
        # The product of two Cartesian lines with 6 and 7 elements.
        geometry = Geometry.TensorProductGeometry((
            Geometry.CartesianGeometry(LinRange(0.0, 1.0, 7)),
            Geometry.CartesianGeometry(LinRange(0.0, 1.0, 8)),
        ))
        xi = Points.TensorProductPoints((LinRange(0.0, 1.0, 3), LinRange(0.0, 1.0, 4)))

        expected = Dict(k => cartesian_quantities((1 / 6, 1 / 7), 12) for k in 1:42)
        @test @expected expected_metric(expected) k -> Geometry.metric(geometry, k, xi) op=approx_deep
        @test @expected expected_inv_metric(expected) k ->
            Geometry.inv_metric(geometry, k, xi) op=approx_deep
        @test @expected expected k -> Geometry.metric_derivatives(geometry, k, xi) op=approx_deep
    end

    @testset "cylinder surface: circle and line" verbose = true begin
        R = 2.0
        H = 3.0
        n_theta = 4
        n_z = 5
        dθ = 2π / n_theta
        dz = H / n_z

        circle_cart = Geometry.CartesianGeometry((LinRange(0.0, 2π, n_theta + 1),))
        circle_map(θ) = [R * cos(θ[1]), R * sin(θ[1])]
        dcircle_map(θ) = [-R * sin(θ[1]) R * cos(θ[1])]
        ddcircle_map(θ) = ([-R * cos(θ[1]);;], [-R * sin(θ[1]);;])
        circle = Geometry.MappedGeometry(
            circle_cart, Geometry.Mapping((1, 2), circle_map, dcircle_map, ddcircle_map)
        )
        line = Geometry.CartesianGeometry((LinRange(0.0, H, n_z + 1),))
        geometry = Geometry.TensorProductGeometry((circle, line))
        # The parametric domain (θ, z) of the cylinder, to find the coordinates of the points.
        domain = Geometry.CartesianGeometry((
            LinRange(0.0, 2π, n_theta + 1), LinRange(0.0, H, n_z + 1)
        ))
        xi = Points.TensorProductPoints((LinRange(0.0, 1.0, 3), LinRange(0.0, 1.0, 3)))

        # J = [-R sin θ dθ, 0; R cos θ dθ, 0; 0, dz] and g = diag(R² dθ², dz²) are constant
        # in z, and the metric does not change with θ.
        function quantities(k)
            θs = [θ for (θ, z) in Tuple.(eachrow(Geometry.evaluate(domain, k, xi)))]
            Js = [
                SMatrix{3, 2}(-R * sin(θ) * dθ, R * cos(θ) * dθ, 0.0, 0.0, 0.0, dz) for
                θ in θs
            ]
            Hs = [
                (
                    SMatrix{2, 2}(-R * cos(θ) * dθ^2, 0.0, 0.0, 0.0),
                    SMatrix{2, 2}(-R * sin(θ) * dθ^2, 0.0, 0.0, 0.0),
                    zeros(SMatrix{2, 2}),
                ) for θ in θs
            ]
            n = length(θs)
            zero_matrix = zeros(SMatrix{2, 2})
            return (
                Js,
                fill(SMatrix{2, 2}(1 / (R^2 * dθ^2), 0.0, 0.0, 1 / dz^2), n),
                fill(SMatrix{2, 2}(R^2 * dθ^2, 0.0, 0.0, dz^2), n),
                fill(R * dθ * dz, n),
                ntuple(_ -> fill(zero_matrix, n), 2),
                ntuple(_ -> fill(zero_matrix, n), 2),
                ntuple(_ -> zeros(n), 2),
                Hs,
            )
        end
        expected = Dict(k => quantities(k) for k in 1:(n_theta * n_z))
        @test @expected expected_metric(expected) k -> Geometry.metric(geometry, k, xi) op=approx_deep
        @test @expected expected_inv_metric(expected) k ->
            Geometry.inv_metric(geometry, k, xi) op=approx_deep
        @test @expected expected k -> Geometry.metric_derivatives(geometry, k, xi) op=approx_deep
    end

    @testset "solid cylinder: disk and line" verbose = true begin
        R = 2.0
        H = 3.0
        n_r = 3
        n_θ = 4
        n_z = 5
        dr = R / n_r
        dθ = 2π / n_θ
        dz = H / n_z

        disk_cart = Geometry.CartesianGeometry((
            LinRange(0.0, R, n_r + 1), LinRange(0.0, 2π, n_θ + 1)
        ))
        disk_map(x) = [x[1] * cos(x[2]), x[1] * sin(x[2])]
        dimension_disk_map(x) = [cos(x[2]) -x[1] * sin(x[2]); sin(x[2]) x[1] * cos(x[2])]
        function ddisk_map(x)
            return (
                [0.0 -sin(x[2]); -sin(x[2]) -x[1] * cos(x[2])],
                [0.0 cos(x[2]); cos(x[2]) -x[1] * sin(x[2])],
            )
        end
        disk = Geometry.MappedGeometry(
            disk_cart, Geometry.Mapping((2, 2), disk_map, dimension_disk_map, ddisk_map)
        )
        line = Geometry.CartesianGeometry((LinRange(0.0, H, n_z + 1),))
        geometry = Geometry.TensorProductGeometry((disk, line))
        # The parametric domain (r, θ, z) of the solid cylinder.
        domain = Geometry.CartesianGeometry((
            LinRange(0.0, R, n_r + 1), LinRange(0.0, 2π, n_θ + 1), LinRange(0.0, H, n_z + 1)
        ))
        # The first coordinate stays away from r = 0, where the metric is singular.
        xi = Points.TensorProductPoints((
            LinRange(0.1, 1.0, 3), LinRange(0.0, 1.0, 3), LinRange(0.0, 1.0, 2)
        ))

        # With the scaling dr, dθ and dz of the canonical coordinates, J = [cos θ dr, -r sin θ dθ, 0;
        # sin θ dr, r cos θ dθ, 0; 0, 0, dz], g = diag(dr², r² dθ², dz²) and
        # √det(g) = r dr dθ dz.
        function quantities(k)
            rθz = Tuple.(eachrow(Geometry.evaluate(domain, k, xi)))
            n = length(rθz)
            Js = [
                SMatrix{3, 3}(
                    cos(θ) * dr,
                    sin(θ) * dr,
                    0.0,
                    -r * sin(θ) * dθ,
                    r * cos(θ) * dθ,
                    0.0,
                    0.0,
                    0.0,
                    dz,
                ) for (r, θ, z) in rθz
            ]
            gs = [
                SMatrix{3, 3}(dr^2, 0.0, 0.0, 0.0, r^2 * dθ^2, 0.0, 0.0, 0.0, dz^2) for
                (r, θ, z) in rθz
            ]
            inv_gs = [
                SMatrix{3, 3}(
                    1 / dr^2, 0.0, 0.0, 0.0, 1 / (r^2 * dθ^2), 0.0, 0.0, 0.0, 1 / dz^2
                ) for (r, θ, z) in rθz
            ]
            zero_matrix = zeros(SMatrix{3, 3})
            # Only the metric component of θ changes with r (the first canonical coordinate).
            dg_dr = [
                SMatrix{3, 3}(0.0, 0.0, 0.0, 0.0, 2r * dθ^2 * dr, 0.0, 0.0, 0.0, 0.0) for
                (r, θ, z) in rθz
            ]
            dinv_g_dr = [
                SMatrix{3, 3}(0.0, 0.0, 0.0, 0.0, -2dr / (r^3 * dθ^2), 0.0, 0.0, 0.0, 0.0)
                for (r, θ, z) in rθz
            ]
            Hs = [
                (
                    SMatrix{3, 3}(
                        0.0,
                        -sin(θ) * dr * dθ,
                        0.0,
                        -sin(θ) * dr * dθ,
                        -r * cos(θ) * dθ^2,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                    ),
                    SMatrix{3, 3}(
                        0.0,
                        cos(θ) * dr * dθ,
                        0.0,
                        cos(θ) * dr * dθ,
                        -r * sin(θ) * dθ^2,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                    ),
                    zero_matrix,
                ) for (r, θ, z) in rθz
            ]
            return (
                Js,
                inv_gs,
                gs,
                [r * dr * dθ * dz for (r, θ, z) in rθz],
                (dg_dr, fill(zero_matrix, n), fill(zero_matrix, n)),
                (dinv_g_dr, fill(zero_matrix, n), fill(zero_matrix, n)),
                ([dr^2 * dθ * dz for _ in 1:n], zeros(n), zeros(n)),
                Hs,
            )
        end
        expected = Dict(k => quantities(k) for k in 1:(n_r * n_θ * n_z))
        @test @expected expected_metric(expected) k -> Geometry.metric(geometry, k, xi) op=approx_deep
        @test @expected expected_inv_metric(expected) k ->
            Geometry.inv_metric(geometry, k, xi) op=approx_deep
        @test @expected expected k -> Geometry.metric_derivatives(geometry, k, xi) op=approx_deep
    end
end

############################################################################################
#                                         FEGeometry                                       #
############################################################################################
@testset "FEGeometry" verbose = true begin
    @testset "polynomial surface" verbose = true begin
        # The surface Φ(ξ) = (ξ₁³ + ξ₁ξ₂, ξ₁ξ₂², ξ₁² + ξ₂²) is represented exactly by a single
        # Bézier element of degrees (3, 2). Its Jacobian and Hessians vary over the element.
        B3 = FunctionSpaces.BSplineSpace(
            Geometry.CartesianGeometry([0.0, 1.0]), 3, [-1, -1]
        )
        B2 = FunctionSpaces.BSplineSpace(
            Geometry.CartesianGeometry([0.0, 1.0]), 2, [-1, -1]
        )
        geom_coeffs = [
            0.0 0.0 0.0
            0.0 0.0 0.0
            0.0 0.0 1 / 3
            1.0 0.0 1.0
            0.0 0.0 0.0
            1 / 6 0.0 0.0
            1 / 3 0.0 1 / 3
            3 / 2 0.0 1.0
            0.0 0.0 1.0
            1 / 3 1 / 3 1.0
            2 / 3 2 / 3 4 / 3
            2.0 1.0 2.0
        ]
        geometry = FunctionSpaces.FEGeometry(
            FunctionSpaces.TensorProductSpace((B3, B2)), geom_coeffs
        )
        # The Jacobian vanishes in the origin, where the metric is singular, so the points
        # stay away from it.
        xi = Points.TensorProductPoints((LinRange(0.2, 1.0, 3), LinRange(0.2, 1.0, 3)))

        points = [(ξ₁, ξ₂) for ξ₂ in (0.2, 0.6, 1.0) for ξ₁ in (0.2, 0.6, 1.0)]
        Js = [
            SMatrix{3, 2}(3ξ₁^2 + ξ₂, ξ₂^2, 2ξ₁, ξ₁, 2ξ₁ * ξ₂, 2ξ₂) for (ξ₁, ξ₂) in points
        ]
        Hs = [
            (
                SMatrix{2, 2}(6ξ₁, 1.0, 1.0, 0.0),
                SMatrix{2, 2}(0.0, 2ξ₂, 2ξ₂, 2ξ₁),
                SMatrix{2, 2}(2.0, 0.0, 0.0, 2.0),
            ) for (ξ₁, ξ₂) in points
        ]
        expected = Dict(1 => reference_quantities(Js, Hs))
        @test @expected expected_metric(expected) k -> Geometry.metric(geometry, k, xi) op=approx_deep
        @test @expected expected_inv_metric(expected) k ->
            Geometry.inv_metric(geometry, k, xi) op=approx_deep
        @test @expected expected k -> Geometry.metric_derivatives(geometry, k, xi) op=approx_deep
    end
end

end
