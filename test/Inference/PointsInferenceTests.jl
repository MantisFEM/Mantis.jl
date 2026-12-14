module PointsInferenceTests

using Mantis
using Test
using JET

input_points_float = [
    ([0.1, 0.7],),
    ([0.0, 0.25, 0.5, 1.0], [0.2, 0.4, 0.9]),
    ([0.3, 0.8], [0.5, 0.6], [0.0, 0.1]),
]
input_points_linrange = [
    (LinRange(0.0, 1.0, 3),),
    (LinRange(0.0, 1.0, 4), LinRange(0.0, 1.0, 3)),
    (LinRange(0.2, 0.4, 3), LinRange(0.5, 0.6, 2), LinRange(0.0, 1.0, 2)),
]

@testset "embed" begin
    for input_points in (input_points_float, input_points_linrange), points in input_points
        manifold_dim = length(points)
        point_set = Points.PointSet(map(p -> p[1:2], points))
        tensor_points = Points.TensorProductPoints(points)
        reversed_order = ntuple(k -> manifold_dim + 1 - k, manifold_dim)
        reversed_tensor_points = Points.TensorProductPoints(
            points; iteration_order=reversed_order
        )
        for d in 1:(manifold_dim + 1)
            @test_opt Points.embed(point_set, d, 0.5)
            @test_opt Points.embed(tensor_points, d, 0.5)
            @test_opt Points.embed(reversed_tensor_points, d, 0.5)
        end
    end
end

end
