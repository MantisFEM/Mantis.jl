module PointSetTests

using Mantis
using Test

include("../TestHelpers.jl")

@test_throws ArgumentError Points.PointSet([1, 2], [1, 2, 3])

input_points = [
    [(0.0,), (0.1,), (0.25,), (0.4,), (0.6,), (0.85,), (1.0,)],
    [
        (0.0, 0.0),
        (0.1, 0.9),
        (0.2, 0.3),
        (0.35, 0.75),
        (0.5, 0.5),
        (0.65, 0.15),
        (0.8, 0.6),
        (1.0, 1.0),
    ],
    [
        (0.0, 0.0, 0.0),
        (0.1, 0.5, 0.9),
        (0.2, 0.8, 0.3),
        (0.3, 0.1, 0.6),
        (0.45, 0.45, 0.45),
        (0.6, 0.9, 0.2),
        (0.7, 0.3, 0.8),
        (0.85, 0.65, 0.1),
        (1.0, 1.0, 1.0),
    ],
]
num_points = [7, 8, 9]
for manifold_dim in 1:3
    points = input_points[manifold_dim]
    range = 1:num_points[manifold_dim]
    xi = Points.PointSet(points)

    @test Points.get_manifold_dim(xi) == manifold_dim
    @test firstindex(xi) == 1
    @test lastindex(xi) == num_points[manifold_dim]
    @test keys(xi) == 1:num_points[manifold_dim]
    @test Points.get_num_points(xi) == num_points[manifold_dim]
    for (j, original_point) in zip(eachindex(xi), points)
        @test j == range[j]
        @test xi[j] == original_point
    end
    @test collect(xi) == points
end

# Test heterogeneous types
@test typeof(Points.PointSet([1, 2], [1.0, 2.0]).input_points) ==
    Tuple{Vector{Float64}, Vector{Float64}}
@test typeof(Points.PointSet(LinRange(0, 1, 2), [1.0, 2.0]).input_points) ==
    Tuple{LinRange{Float64, Int}, Vector{Float64}}
@test typeof(Points.PointSet(LinRange(0, 1, 2), [1, 2]).input_points) ==
    Tuple{LinRange{Float64, Int}, Vector{Float64}}
@test typeof(
    Points.PointSet(1:2, [1, 2], LinRange(0, 1, 2), zeros(Float32, 2)).input_points
) == Tuple{Vector{Float64}, Vector{Float64}, LinRange{Float64, Int}, Vector{Float64}}

@testset "embed" begin
    insert_at(p::Tuple, d, v) = (p[1:(d - 1)]..., v, p[d:end]...)

    @testset "1D into 2D" begin
        xi = Points.PointSet([0.0, 0.5, 1.0])
        # Each point (x,) of xi becomes (0.25, x) for d = 1 and (x, 0.25) for d = 2.
        expected_points = Dict(
            1 => [(0.25, 0.0), (0.25, 0.5), (0.25, 1.0)],
            2 => [(0.0, 0.25), (0.5, 0.25), (1.0, 0.25)],
        )
        @test @expected expected_points d -> collect(Points.embed(xi, d, 0.25))
    end

    @testset "2D into 3D" begin
        xi = Points.PointSet([0.0, 1.0, 2.0], [3.0, 4.0, 5.0])
        # Each point (x, y) of xi becomes (x, y) with 0.5 inserted at position d.
        expected_points = Dict(
            1 => [(0.5, 0.0, 3.0), (0.5, 1.0, 4.0), (0.5, 2.0, 5.0)],
            2 => [(0.0, 0.5, 3.0), (1.0, 0.5, 4.0), (2.0, 0.5, 5.0)],
            3 => [(0.0, 3.0, 0.5), (1.0, 4.0, 0.5), (2.0, 5.0, 0.5)],
        )
        @test @expected expected_points d -> collect(Points.embed(xi, d, 0.5))
        # Same thing with LinRange
        xi = Points.PointSet(LinRange(0.0, 2.0, 3), LinRange(3.0, 5.0, 3))
        @test @expected expected_points d -> collect(Points.embed(xi, d, 0.5))
    end

    @testset "Properties" begin
        for manifold_dim in 1:3, d in 1:(manifold_dim + 1)
            xi = Points.PointSet(input_points[manifold_dim])
            embedded = Points.embed(xi, d, 0.3)
            @test embedded isa Points.PointSet{manifold_dim + 1, Float64}
            @test Points.get_num_points(embedded) == Points.get_num_points(xi)
            @test collect(embedded) == [insert_at(p, d, 0.3) for p in xi]
        end
    end

    @testset "Errors" begin
        xi = Points.PointSet([0.0, 1.0], [2.0, 3.0])
        # d must lie in 1:manifold_dim+1.
        @test_throws BoundsError Points.embed(xi, 0, 0.5)
        @test_throws BoundsError Points.embed(xi, 4, 0.5)
        # Only homogeneous types are supported.
        mixed = Points.PointSet([0.0, 1.0], LinRange(0.0, 1.0, 2))
        @test_throws MethodError Points.embed(mixed, 1, 0.5)
    end
end

end
