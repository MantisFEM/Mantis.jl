module TensorProductPointsTests

using Mantis
using Test

include("../TestHelpers.jl")

# iteration order with excessive manifold dimensions
@test_throws TypeError Points.TensorProductPoints(1:2, 1:2; iteration_order=(1, 2, 3))
# iteration order out-of-bounds
@test_throws ArgumentError Points.TensorProductPoints(
    [1], [2], [3]; iteration_order=(1, 2, 4)
)
# iteration order contains duplicates
@test_throws ArgumentError Points.TensorProductPoints(
    [1], [2], [3]; iteration_order=(1, 2, 1)
)

input_points = [
    ([0.1, 0.7],),
    ([0.0, 0.25, 0.5, 1.0], [0.2, 0.4, 0.9]),
    ([0.3, 0.8], [0.5], [0.0, 0.1, 0.45, 0.6, 1.0]),
]
num_input_points = [(2,), (4, 3), (2, 1, 5)]
num_points = [prod(num_input_points[dim]) for dim in 1:3]
for manifold_dim in 1:3
    points = input_points[manifold_dim]
    range = 1:num_points[manifold_dim]
    xi = Points.TensorProductPoints(points)

    @test Points.get_manifold_dim(xi) == manifold_dim
    @test firstindex(xi) == 1
    @test lastindex(xi) == num_points[manifold_dim]
    @test keys(xi) == 1:num_points[manifold_dim]
    @test Points.get_input_points(xi) == points
    @test Points.get_factor_points(xi) == points
    @test Points.get_factor_num_points(xi) == num_input_points[manifold_dim]
    @test Points.get_num_points(xi) == num_points[manifold_dim]
    for (j, original_point) in zip(eachindex(xi), Iterators.product(points...))
        @test j == range[j]
        @test xi[j] == original_point
    end
end

points = (1:2, 1:2, 1:2)
order_1 = (1, 2, 3)
order_2 = (1, 3, 2)
order_3 = (2, 1, 3)
order_4 = (2, 3, 1)
order_5 = (3, 1, 2)
order_6 = (3, 2, 1)
points_0 = Points.TensorProductPoints(points)
points_1 = Points.TensorProductPoints(points; iteration_order=order_1)
points_2 = Points.TensorProductPoints(points; iteration_order=order_2)
points_3 = Points.TensorProductPoints(points; iteration_order=order_3)
points_4 = Points.TensorProductPoints(points; iteration_order=order_4)
points_5 = Points.TensorProductPoints(points; iteration_order=order_5)
points_6 = Points.TensorProductPoints(points; iteration_order=order_6)
num_points = Points.get_num_points(points_0)

for p in 1:num_points
    @test points_0[p] == points_1[p]
end

# points_1
@test points_1[1] == (1, 1, 1)
@test points_1[2] == (2, 1, 1)
@test points_1[3] == (1, 2, 1)
@test points_1[4] == (2, 2, 1)
@test points_1[5] == (1, 1, 2)
@test points_1[6] == (2, 1, 2)
@test points_1[7] == (1, 2, 2)
@test points_1[8] == (2, 2, 2)
@test collect(points_1) == [
    (1, 1, 1), (2, 1, 1), (1, 2, 1), (2, 2, 1), (1, 1, 2), (2, 1, 2), (1, 2, 2), (2, 2, 2)
]

# points_2
@test points_2[1] == (1, 1, 1)
@test points_2[2] == (2, 1, 1)
@test points_2[3] == (1, 1, 2)
@test points_2[4] == (2, 1, 2)
@test points_2[5] == (1, 2, 1)
@test points_2[6] == (2, 2, 1)
@test points_2[7] == (1, 2, 2)
@test points_2[8] == (2, 2, 2)
@test collect(points_2) == [
    (1, 1, 1), (2, 1, 1), (1, 1, 2), (2, 1, 2), (1, 2, 1), (2, 2, 1), (1, 2, 2), (2, 2, 2)
]

# points_3
@test points_3[1] == (1, 1, 1)
@test points_3[2] == (1, 2, 1)
@test points_3[3] == (2, 1, 1)
@test points_3[4] == (2, 2, 1)
@test points_3[5] == (1, 1, 2)
@test points_3[6] == (1, 2, 2)
@test points_3[7] == (2, 1, 2)
@test points_3[8] == (2, 2, 2)
@test collect(points_3) == [
    (1, 1, 1), (1, 2, 1), (2, 1, 1), (2, 2, 1), (1, 1, 2), (1, 2, 2), (2, 1, 2), (2, 2, 2)
]

# points_4
@test points_4[1] == (1, 1, 1)
@test points_4[2] == (1, 1, 2)
@test points_4[3] == (2, 1, 1)
@test points_4[4] == (2, 1, 2)
@test points_4[5] == (1, 2, 1)
@test points_4[6] == (1, 2, 2)
@test points_4[7] == (2, 2, 1)
@test points_4[8] == (2, 2, 2)
@test collect(points_4) == [
    (1, 1, 1), (1, 1, 2), (2, 1, 1), (2, 1, 2), (1, 2, 1), (1, 2, 2), (2, 2, 1), (2, 2, 2)
]

# points_5
@test points_5[1] == (1, 1, 1)
@test points_5[2] == (1, 2, 1)
@test points_5[3] == (1, 1, 2)
@test points_5[4] == (1, 2, 2)
@test points_5[5] == (2, 1, 1)
@test points_5[6] == (2, 2, 1)
@test points_5[7] == (2, 1, 2)
@test points_5[8] == (2, 2, 2)
@test collect(points_5) == [
    (1, 1, 1), (1, 2, 1), (1, 1, 2), (1, 2, 2), (2, 1, 1), (2, 2, 1), (2, 1, 2), (2, 2, 2)
]

# points_6
@test points_6[1] == (1, 1, 1)
@test points_6[2] == (1, 1, 2)
@test points_6[3] == (1, 2, 1)
@test points_6[4] == (1, 2, 2)
@test points_6[5] == (2, 1, 1)
@test points_6[6] == (2, 1, 2)
@test points_6[7] == (2, 2, 1)
@test points_6[8] == (2, 2, 2)
@test collect(points_6) == [
    (1, 1, 1), (1, 1, 2), (1, 2, 1), (1, 2, 2), (2, 1, 1), (2, 1, 2), (2, 2, 1), (2, 2, 2)
]

# Test different number of points

points = Mantis.Points.TensorProductPoints(1:2, 1:3, 1:4; iteration_order=(3, 1, 2))
@test points[1] == (1, 1, 1)
@test points[2] == (1, 2, 1)
@test points[3] == (1, 3, 1)
@test points[4] == (1, 1, 2)
@test points[5] == (1, 2, 2)
@test points[6] == (1, 3, 2)
@test points[7] == (1, 1, 3)
@test points[8] == (1, 2, 3)
@test points[9] == (1, 3, 3)
@test points[10] == (1, 1, 4)
@test points[11] == (1, 2, 4)
@test points[12] == (1, 3, 4)
@test points[13] == (2, 1, 1)
@test points[14] == (2, 2, 1)
@test points[15] == (2, 3, 1)
@test points[16] == (2, 1, 2)
@test points[17] == (2, 2, 2)
@test points[18] == (2, 3, 2)
@test points[19] == (2, 1, 3)
@test points[20] == (2, 2, 3)
@test points[21] == (2, 3, 3)
@test points[22] == (2, 1, 4)
@test points[23] == (2, 2, 4)
@test points[24] == (2, 3, 4)
@test collect(points) == [
    (1, 1, 1),
    (1, 2, 1),
    (1, 3, 1),
    (1, 1, 2),
    (1, 2, 2),
    (1, 3, 2),
    (1, 1, 3),
    (1, 2, 3),
    (1, 3, 3),
    (1, 1, 4),
    (1, 2, 4),
    (1, 3, 4),
    (2, 1, 1),
    (2, 2, 1),
    (2, 3, 1),
    (2, 1, 2),
    (2, 2, 2),
    (2, 3, 2),
    (2, 1, 3),
    (2, 2, 3),
    (2, 3, 3),
    (2, 1, 4),
    (2, 2, 4),
    (2, 3, 4),
]

# Test heterogeneous types
@test typeof(Points.get_input_points(Points.TensorProductPoints([1, 2], [1.0, 2.0]))) ==
    Tuple{Vector{Float64}, Vector{Float64}}
@test typeof(
    Points.get_input_points(Points.TensorProductPoints(LinRange(0, 1, 2), [1.0, 2.0]))
) == Tuple{LinRange{Float64, Int}, Vector{Float64}}
@test typeof(
    Points.get_input_points(Points.TensorProductPoints(LinRange(0, 1, 2), [1, 2]))
) == Tuple{LinRange{Float64, Int}, Vector{Float64}}
@test typeof(
    Points.get_input_points(
        Points.TensorProductPoints(1:2, [1, 2], LinRange(0, 1, 2), zeros(Float32, 2))
    ),
) == Tuple{Vector{Float64}, Vector{Float64}, LinRange{Float64, Int}, Vector{Float64}}

@testset "embed" begin
    insert_at(p::Tuple, d, v) = (p[1:(d - 1)]..., v, p[d:end]...)

    @testset "1D into 2D" begin
        xi = Points.TensorProductPoints([0.0, 0.5, 1.0])
        # The factor [0.25] is inserted at position d, so the factors are
        # ([0.25], [0, .5, 1]) for d = 1 and ([0, .5, 1], [0.25]) for d = 2.
        expected_points = Dict(
            1 => [(0.25, 0.0), (0.25, 0.5), (0.25, 1.0)],
            2 => [(0.0, 0.25), (0.5, 0.25), (1.0, 0.25)],
        )
        @test @expected expected_points d -> collect(Points.embed(xi, d, 0.25))
        # The old rank 1 is kept and the new dimension d gets the slowest rank, 2.
        expected_order = Dict(1 => (2, 1), 2 => (1, 2))
        @test @expected expected_order d ->
            Points.get_iteration_order(Points.embed(xi, d, 0.25))
    end

    @testset "2D into 3D" begin
        xi = Points.TensorProductPoints([0.0, 1.0], [0.1, 0.9])
        # The factor [0.5] is inserted at position d; the first dimension changes fastest.
        expected_points = Dict(
            1 => [(0.5, 0.0, 0.1), (0.5, 1.0, 0.1), (0.5, 0.0, 0.9), (0.5, 1.0, 0.9)],
            2 => [(0.0, 0.5, 0.1), (1.0, 0.5, 0.1), (0.0, 0.5, 0.9), (1.0, 0.5, 0.9)],
            3 => [(0.0, 0.1, 0.5), (1.0, 0.1, 0.5), (0.0, 0.9, 0.5), (1.0, 0.9, 0.5)],
        )
        @test @expected expected_points d -> collect(Points.embed(xi, d, 0.5))
        # Same thing with `LinRange`
        xi = Points.TensorProductPoints(LinRange(0.0, 1.0, 2), LinRange(0.1, 0.9, 2))
        @test @expected expected_points d -> collect(Points.embed(xi, d, 0.5))
    end

    @testset "2D into 3D, iteration_order=(2, 1)" begin
        xi = Points.TensorProductPoints([0.0, 1.0], [0.1, 0.9]; iteration_order=(2, 1))
        # The second dimension changes fastest: xi gives (0, .1), (0, .9), (1, .1), (1, .9).
        # Inserting the singleton factor [0.5] at d keeps that order.
        expected_points = Dict(
            1 => [(0.5, 0.0, 0.1), (0.5, 0.0, 0.9), (0.5, 1.0, 0.1), (0.5, 1.0, 0.9)],
            2 => [(0.0, 0.5, 0.1), (0.0, 0.5, 0.9), (1.0, 0.5, 0.1), (1.0, 0.5, 0.9)],
            3 => [(0.0, 0.1, 0.5), (0.0, 0.9, 0.5), (1.0, 0.1, 0.5), (1.0, 0.9, 0.5)],
        )
        @test @expected expected_points d -> collect(Points.embed(xi, d, 0.5))
        # The old ranks (2, 1) are kept and the new dimension d gets the slowest rank, 3.
        expected_order = Dict(1 => (3, 2, 1), 2 => (2, 3, 1), 3 => (2, 1, 3))
        @test @expected expected_order d ->
            Points.get_iteration_order(Points.embed(xi, d, 0.5))
    end

    @testset "Properties" begin
        # All iteration orders for 1D, 2D and 3D.
        iteration_orders = [
            [(1,)],
            [(1, 2), (2, 1)],
            [(1, 2, 3), (1, 3, 2), (2, 1, 3), (2, 3, 1), (3, 1, 2), (3, 2, 1)],
        ]
        for manifold_dim in 1:3, order in iteration_orders[manifold_dim]
            xi = Points.TensorProductPoints(
                input_points[manifold_dim]; iteration_order=order
            )
            for d in 1:(manifold_dim + 1)
                embedded = Points.embed(xi, d, 0.3)
                @test embedded isa Points.TensorProductPoints{manifold_dim + 1, Float64}
                @test Points.get_factor_points(embedded) ==
                    insert_at(Points.get_factor_points(xi), d, [0.3])
                @test Points.get_num_points(embedded) == Points.get_num_points(xi)
                @test isperm(Points.get_iteration_order(embedded))
                @test collect(embedded) == [insert_at(p, d, 0.3) for p in xi]
            end
        end
    end

    @testset "Errors" begin
        xi = Points.TensorProductPoints([0.0, 1.0], [2.0, 3.0])
        # d must lie in 1:manifold_dim+1.
        @test_throws BoundsError Points.embed(xi, 0, 0.5)
        @test_throws BoundsError Points.embed(xi, 4, 0.5)
        # Only homogeneous types are supported
        mixed = Points.TensorProductPoints([0.0, 1.0], LinRange(0.0, 1.0, 2))
        @test_throws MethodError Points.embed(mixed, 1, 0.5)
    end
end

end
