module PointSetTests

using Mantis
using Test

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

end
