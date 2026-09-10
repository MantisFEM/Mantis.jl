module SkeletonGeometryTests

using Mantis
using StaticArrays
using Test

include("../TestHelpers.jl")

############################################################################################
#                                         Helpers                                          #
############################################################################################
"""
    corner_points(dim)

Points at the corners of the canonical `dim`-dimensional element, as a
`Points.TensorProductPoints`.
"""
corner_points(dim) = Points.TensorProductPoints(ntuple(_ -> [0.0, 1.0], dim))

"""
    evaluated_points(geometry, element_id, xi)

Return the evaluation of `geometry` on `element_id` as a vector of coordinate tuples, which
is easier to compare than the `(num_points, image_dim)` matrix that `evaluate` returns.
"""
function evaluated_points(geometry, element_id, xi)
    values = Geometry.evaluate(geometry, element_id, xi)
    return [Tuple(values[i, :]) for i in axes(values, 1)]
end

# Comparison of arrays (of arrays) and of vectors of tuples of matrices up to rounding.
approx_array(a, b) = all(isapprox.(a, b; atol=1e-13, rtol=1e-13))
function approx_hessian(a, b)
    return length(a) == length(b) &&
           all(all(isapprox.(pa, pb; atol=1e-13, rtol=1e-13)) for (pa, pb) in zip(a, b))
end

"""
    matches_finite_differences(geometry, element_id, points; step=1e-6)

Check, at every point in `points` (a vector of tuples with canonical coordinates), that the
Jacobian of `geometry` is the derivative of its evaluation, and that its Hessian is the
derivative of its Jacobian, up to the error of central finite differences.
"""
function matches_finite_differences(geometry, element_id, points; step=1e-6)
    manifold_dim = Geometry.get_manifold_dim(geometry)
    single(point) = Points.TensorProductPoints(map(coordinate -> [coordinate], point))
    evaluation(point) = vec(Geometry.evaluate(geometry, element_id, single(point)))
    jacobian(point) = Matrix(Geometry.jacobian(geometry, element_id, single(point))[1])
    shifted(point, dim, δ) = ntuple(i -> i == dim ? point[i] + δ : point[i], manifold_dim)

    matches = true
    for point in points
        # J[i, j] = ∂xᵢ / ∂ξⱼ
        J_fd = reduce(
            hcat,
            [
                (
                    evaluation(shifted(point, dim, step)) -
                    evaluation(shifted(point, dim, -step))
                ) / (2step) for dim in 1:manifold_dim
            ],
        )
        matches &= isapprox(jacobian(point), J_fd; atol=1e-6, rtol=1e-6)

        # H[component][j, k] = ∂²x_component / ∂ξⱼ∂ξₖ
        hessians = Geometry.hessian(geometry, element_id, single(point))[1]
        for component in eachindex(hessians)
            H_fd = reduce(
                vcat,
                [
                    transpose(
                        (
                            jacobian(shifted(point, dim, step))[component, :] -
                            jacobian(shifted(point, dim, -step))[component, :]
                        ) / (2step),
                    ) for dim in 1:manifold_dim
                ],
            )
            matches &= isapprox(Matrix(hessians[component]), H_fd; atol=1e-5, rtol=1e-5)
        end
    end

    return matches
end

############################################################################################
#                            1D skeleton, i.e. of a 2D geometry                            #
############################################################################################
@testset "skeleton of a 2D geometry" begin
    # Two unit squares meeting along x = 1, so the mesh spans [0, 2] x [0, 1] and has
    # 7 edges: 3 vertical and 4 horizontal.
    topology = Topology.MeshTopology([(1, 2, 3, 4), (2, 5, 6, 3)], Topology.QUAD, Val(2))
    parent = Geometry.CartesianGeometry(
        (
            (LinRange(0.0, 1.0, 3), LinRange(0.0, 1.0, 3)),
            (LinRange(1.0, 2.0, 3), LinRange(0.0, 1.0, 3)),
        ),
        topology,
    )
    skeleton = Geometry.SkeletonGeometry(parent)

    @test Geometry.get_manifold_dim(skeleton) == 1
    @test Geometry.get_parent_geometry(skeleton) === parent
    # The patches of the skeleton are the edges of the parent.
    @test Geometry.get_num_patches(skeleton) == size(topology, 2) == 7
    # Each parent patch is 2 x 2, so every edge carries 2 elements.
    @test Geometry.get_num_elements(skeleton) == 14

    xi = corner_points(1)

    @testset "every skeleton element lies on a parent edge" begin
        # An edge of an axis-aligned mesh is constant along one coordinate, and its points
        # must stay inside the parent domain.
        function lies_on_parent_edge(element_id)
            points = evaluated_points(skeleton, element_id, xi)
            constant_x = points[1][1] == points[2][1]
            constant_y = points[1][2] == points[2][2]
            return length(points) == 2 &&
                   (constant_x || constant_y) &&
                   all(p -> 0.0 <= p[1] <= 2.0 && 0.0 <= p[2] <= 1.0, points)
        end
        expected_on_parent_edge = Dict(
            element_id => true for element_id in 1:Geometry.get_num_elements(skeleton)
        )
        @test @expected expected_on_parent_edge lies_on_parent_edge
    end

    @testset "the skeleton covers the parent's edges" begin
        # Collect every evaluated point; the four corners of the mesh have to appear.
        all_points = Set(
            Iterators.flatten(
                evaluated_points(skeleton, element_id, xi) for
                element_id in 1:Geometry.get_num_elements(skeleton)
            ),
        )
        @test all(
            corner -> corner in all_points, ((0.0, 0.0), (2.0, 0.0), (0.0, 1.0), (2.0, 1.0))
        )
        # The interface x = 1 is a single skeleton patch, not one per parent patch.
        @test (1.0, 0.0) in all_points
    end
end

############################################################################################
#                            2D skeleton, i.e. of a 3D geometry                            #
############################################################################################
@testset "skeleton of a 3D geometry" begin
    # A single unit cube: its skeleton is the six faces of the cube.
    parent = Geometry.CartesianGeometry((
        LinRange(0.0, 1.0, 2), LinRange(0.0, 1.0, 2), LinRange(0.0, 1.0, 2)
    ))
    skeleton = Geometry.SkeletonGeometry(parent)

    @test Geometry.get_manifold_dim(skeleton) == 2
    @test Geometry.get_num_patches(skeleton) == 6
    @test Geometry.get_num_elements(skeleton) == 6

    xi = corner_points(2)

    @testset "each face is a distinct side of the cube" begin
        # A face of the unit cube is flat: exactly one coordinate is constant, and it is
        # either 0 or 1. The four corners of a face are distinct.
        constant_coordinates(points) =
            [dim for dim in 1:3 if all(p -> p[dim] == points[1][dim], points)]
        function is_side_of_cube(element_id)
            points = evaluated_points(skeleton, element_id, xi)
            constant_dims = constant_coordinates(points)
            return length(points) == 4 &&
                   length(Set(points)) == 4 &&
                   length(constant_dims) == 1 &&
                   points[1][only(constant_dims)] in (0.0, 1.0)
        end
        expected_sides_of_cube = Dict(element_id => true for element_id in 1:6)
        @test @expected expected_sides_of_cube is_side_of_cube

        # All six sides of the cube are covered, each exactly once. A side is given by its
        # constant coordinate and the value of that coordinate.
        function side_of_cube(element_id)
            points = evaluated_points(skeleton, element_id, xi)
            dim = only(constant_coordinates(points))
            return (dim, points[1][dim])
        end
        @test length(Set(side_of_cube(element_id) for element_id in 1:6)) == 6
    end
end

############################################################################################
#                   Skeleton data: elements, evaluation and derivatives                    #
############################################################################################
@testset "2D parent: two Cartesian patches" verbose = true begin
    # The first patch has 2 x 2 elements and the second one 3 x 2 elements, so that the edges
    # of the skeleton carry different numbers of elements.
    topology = Topology.MeshTopology(((1, 2, 3, 4), (2, 5, 6, 3)), Topology.QUAD)
    parent = Geometry.CartesianGeometry(
        (
            (LinRange(0.0, 1.0, 3), LinRange(0.0, 1.0, 3)),
            (LinRange(1.0, 2.5, 4), LinRange(0.0, 1.0, 3)),
        ),
        topology,
    )
    geometry = Geometry.SkeletonGeometry(parent)

    @test Geometry.get_manifold_dim(geometry) == 1
    @test Geometry.get_image_dim(geometry) == 2
    @test Geometry.get_num_patches(geometry) == 7
    @test Geometry.get_num_elements(geometry) == 16
    @test Geometry.get_num_elements_per_patch(geometry) == (2, 2, 2, 3, 2, 3, 2)
    @test Geometry.get_topology(geometry) isa Topology.SkeletonTopology

    expected_num_elements = Dict{Int, Int}(
        1 => 2, 2 => 2, 3 => 2, 4 => 3, 5 => 2, 6 => 3, 7 => 2
    )
    @test @expected expected_num_elements k -> Geometry.get_num_elements(geometry, k)
    expected_patch_and_local_element_ids = Dict{Int, Tuple{Int, Int}}(
        1 => (1, 1),
        2 => (1, 2),
        3 => (2, 1),
        4 => (2, 2),
        5 => (3, 1),
        6 => (3, 2),
        7 => (4, 1),
        8 => (4, 2),
        9 => (4, 3),
        10 => (5, 1),
        11 => (5, 2),
        12 => (6, 1),
        13 => (6, 2),
        14 => (6, 3),
        15 => (7, 1),
        16 => (7, 2),
    )
    @test @expected expected_patch_and_local_element_ids k ->
        Geometry.get_patch_and_local_element_id(geometry, k)
    expected_global_element_ids = Dict{Tuple{Int, Int}, Int}(
        (1, 1) => 1,
        (1, 2) => 2,
        (2, 1) => 3,
        (2, 2) => 4,
        (3, 1) => 5,
        (3, 2) => 6,
        (4, 1) => 7,
        (4, 2) => 8,
        (4, 3) => 9,
        (5, 1) => 10,
        (5, 2) => 11,
        (6, 1) => 12,
        (6, 2) => 13,
        (6, 3) => 14,
        (7, 1) => 15,
        (7, 2) => 16,
    )
    @test @expected expected_global_element_ids k ->
        Geometry.get_global_element_id(geometry, k...)

    # The elements of the parent geometry that every skeleton element lies on, and the
    # information of the parent patches (patch, local edge, rotation, orientation).
    expected_parent_elements = Dict{Int, Tuple{Vector{Int}, Matrix{Int}}}(
        1 => ([1], [1; 3; 0; 1;;]),
        2 => ([2], [1; 3; 0; 1;;]),
        3 => ([1], [1; 1; 0; 1;;]),
        4 => ([3], [1; 1; 0; 1;;]),
        5 => ([2, 5], [1 2; 2 1; 0 0; 1 1]),
        6 => ([4, 8], [1 2; 2 1; 0 0; 1 1]),
        7 => ([5], [2; 3; 0; 1;;]),
        8 => ([6], [2; 3; 0; 1;;]),
        9 => ([7], [2; 3; 0; 1;;]),
        10 => ([3], [1; 4; 0; 1;;]),
        11 => ([4], [1; 4; 0; 1;;]),
        12 => ([8], [2; 4; 0; 1;;]),
        13 => ([9], [2; 4; 0; 1;;]),
        14 => ([10], [2; 4; 0; 1;;]),
        15 => ([7], [2; 2; 0; 1;;]),
        16 => ([10], [2; 2; 0; 1;;]),
    )
    @test @expected expected_parent_elements k -> Geometry.get_parent_elements(geometry, k)

    xi = Points.TensorProductPoints((LinRange(0.0, 1.0, 3),))
    evaluations = Dict{Int, Matrix{Float64}}(
        1 => [0.0 0.0; 0.25 0.0; 0.5 0.0],
        2 => [0.5 0.0; 0.75 0.0; 1.0 0.0],
        3 => [0.0 0.0; 0.0 0.25; 0.0 0.5],
        4 => [0.0 0.5; 0.0 0.75; 0.0 1.0],
        5 => [1.0 0.0; 1.0 0.25; 1.0 0.5],
        6 => [1.0 0.5; 1.0 0.75; 1.0 1.0],
        7 => [1.0 0.0; 1.25 0.0; 1.5 0.0],
        8 => [1.5 0.0; 1.75 0.0; 2.0 0.0],
        9 => [2.0 0.0; 2.25 0.0; 2.5 0.0],
        10 => [0.0 1.0; 0.25 1.0; 0.5 1.0],
        11 => [0.5 1.0; 0.75 1.0; 1.0 1.0],
        12 => [1.0 1.0; 1.25 1.0; 1.5 1.0],
        13 => [1.5 1.0; 1.75 1.0; 2.0 1.0],
        14 => [2.0 1.0; 2.25 1.0; 2.5 1.0],
        15 => [2.5 0.0; 2.5 0.25; 2.5 0.5],
        16 => [2.5 0.5; 2.5 0.75; 2.5 1.0],
    )
    @test @expected evaluations k -> Geometry.evaluate(geometry, k, xi) op=approx_array
    jacobians = Dict{Int, Vector{SMatrix{2, 1, Float64, 2}}}(
        1 => [
            SMatrix{2, 1, Float64, 2}(0.5, 0.0),
            SMatrix{2, 1, Float64, 2}(0.5, 0.0),
            SMatrix{2, 1, Float64, 2}(0.5, 0.0),
        ],
        2 => [
            SMatrix{2, 1, Float64, 2}(0.5, 0.0),
            SMatrix{2, 1, Float64, 2}(0.5, 0.0),
            SMatrix{2, 1, Float64, 2}(0.5, 0.0),
        ],
        3 => [
            SMatrix{2, 1, Float64, 2}(0.0, 0.5),
            SMatrix{2, 1, Float64, 2}(0.0, 0.5),
            SMatrix{2, 1, Float64, 2}(0.0, 0.5),
        ],
        4 => [
            SMatrix{2, 1, Float64, 2}(0.0, 0.5),
            SMatrix{2, 1, Float64, 2}(0.0, 0.5),
            SMatrix{2, 1, Float64, 2}(0.0, 0.5),
        ],
        5 => [
            SMatrix{2, 1, Float64, 2}(0.0, 0.5),
            SMatrix{2, 1, Float64, 2}(0.0, 0.5),
            SMatrix{2, 1, Float64, 2}(0.0, 0.5),
        ],
        6 => [
            SMatrix{2, 1, Float64, 2}(0.0, 0.5),
            SMatrix{2, 1, Float64, 2}(0.0, 0.5),
            SMatrix{2, 1, Float64, 2}(0.0, 0.5),
        ],
        7 => [
            SMatrix{2, 1, Float64, 2}(0.5, 0.0),
            SMatrix{2, 1, Float64, 2}(0.5, 0.0),
            SMatrix{2, 1, Float64, 2}(0.5, 0.0),
        ],
        8 => [
            SMatrix{2, 1, Float64, 2}(0.5, 0.0),
            SMatrix{2, 1, Float64, 2}(0.5, 0.0),
            SMatrix{2, 1, Float64, 2}(0.5, 0.0),
        ],
        9 => [
            SMatrix{2, 1, Float64, 2}(0.5, 0.0),
            SMatrix{2, 1, Float64, 2}(0.5, 0.0),
            SMatrix{2, 1, Float64, 2}(0.5, 0.0),
        ],
        10 => [
            SMatrix{2, 1, Float64, 2}(0.5, 0.0),
            SMatrix{2, 1, Float64, 2}(0.5, 0.0),
            SMatrix{2, 1, Float64, 2}(0.5, 0.0),
        ],
        11 => [
            SMatrix{2, 1, Float64, 2}(0.5, 0.0),
            SMatrix{2, 1, Float64, 2}(0.5, 0.0),
            SMatrix{2, 1, Float64, 2}(0.5, 0.0),
        ],
        12 => [
            SMatrix{2, 1, Float64, 2}(0.5, 0.0),
            SMatrix{2, 1, Float64, 2}(0.5, 0.0),
            SMatrix{2, 1, Float64, 2}(0.5, 0.0),
        ],
        13 => [
            SMatrix{2, 1, Float64, 2}(0.5, 0.0),
            SMatrix{2, 1, Float64, 2}(0.5, 0.0),
            SMatrix{2, 1, Float64, 2}(0.5, 0.0),
        ],
        14 => [
            SMatrix{2, 1, Float64, 2}(0.5, 0.0),
            SMatrix{2, 1, Float64, 2}(0.5, 0.0),
            SMatrix{2, 1, Float64, 2}(0.5, 0.0),
        ],
        15 => [
            SMatrix{2, 1, Float64, 2}(0.0, 0.5),
            SMatrix{2, 1, Float64, 2}(0.0, 0.5),
            SMatrix{2, 1, Float64, 2}(0.0, 0.5),
        ],
        16 => [
            SMatrix{2, 1, Float64, 2}(0.0, 0.5),
            SMatrix{2, 1, Float64, 2}(0.0, 0.5),
            SMatrix{2, 1, Float64, 2}(0.0, 0.5),
        ],
    )
    @test @expected jacobians k -> Geometry.jacobian(geometry, k, xi) op=approx_array
    # The skeleton of a Cartesian geometry is made of straight edges: the Hessians vanish.
    expected_hessian_norms = Dict(
        1 => 0.0,
        2 => 0.0,
        3 => 0.0,
        4 => 0.0,
        5 => 0.0,
        6 => 0.0,
        7 => 0.0,
        8 => 0.0,
        9 => 0.0,
        10 => 0.0,
        11 => 0.0,
        12 => 0.0,
        13 => 0.0,
        14 => 0.0,
        15 => 0.0,
        16 => 0.0,
    )
    @test @expected expected_hessian_norms k -> sum(
        hessian -> sum(component -> sum(abs, component), hessian),
        Geometry.hessian(geometry, k, xi),
    )
end

@testset "2D parent: shared edge with opposite directions" verbose = true begin
    # The shared edge is the bottom edge of the first patch (3 elements) and the left edge of
    # the second patch (3 elements). The first patch traverses it from vertex 1 to vertex 2 and
    # the second patch from vertex 2 to vertex 1, so the elements are matched in reverse order.
    topology = Topology.MeshTopology(((1, 2, 3, 4), (2, 5, 6, 1)), Topology.QUAD)
    parent = Geometry.CartesianGeometry(
        (
            (LinRange(0.0, 1.0, 4), LinRange(0.0, 1.0, 3)),
            (LinRange(0.0, 1.0, 3), LinRange(0.0, 1.0, 4)),
        ),
        topology,
    )
    geometry = Geometry.SkeletonGeometry(parent)

    @test Geometry.get_num_patches(geometry) == 7
    @test Geometry.get_num_elements(geometry) == 17
    @test Geometry.get_num_elements_per_patch(geometry) == (3, 2, 2, 2, 2, 3, 3)

    expected_parent_elements = Dict{Int, Tuple{Vector{Int}, Matrix{Int}}}(
        1 => ([3, 7], [1 2; 3 1; 0 0; -1 1]),
        2 => ([2, 9], [1 2; 3 1; 0 0; -1 1]),
        3 => ([1, 11], [1 2; 3 1; 0 0; -1 1]),
        4 => ([1], [1; 1; 0; 1;;]),
        5 => ([4], [1; 1; 0; 1;;]),
        6 => ([11], [2; 4; 0; 1;;]),
        7 => ([12], [2; 4; 0; 1;;]),
        8 => ([3], [1; 2; 0; 1;;]),
        9 => ([6], [1; 2; 0; 1;;]),
        10 => ([7], [2; 3; 0; 1;;]),
        11 => ([8], [2; 3; 0; 1;;]),
        12 => ([4], [1; 4; 0; 1;;]),
        13 => ([5], [1; 4; 0; 1;;]),
        14 => ([6], [1; 4; 0; 1;;]),
        15 => ([8], [2; 2; 0; 1;;]),
        16 => ([10], [2; 2; 0; 1;;]),
        17 => ([12], [2; 2; 0; 1;;]),
    )
    @test @expected expected_parent_elements k -> Geometry.get_parent_elements(geometry, k)

    # The skeleton patch of the shared edge is parametrized in the direction of the first
    # parent patch, which has orientation -1: it runs from right to left along the bottom of
    # the first patch, so the Jacobian of its elements is negative.
    xi = Points.TensorProductPoints((LinRange(0.0, 1.0, 3),))
    evaluations = Dict{Int, Matrix{Float64}}(
        1 => [1.0 0.0; 0.8333333333333333 0.0; 0.6666666666666666 0.0],
        2 => [0.6666666666666666 0.0; 0.5 0.0; 0.3333333333333333 0.0],
        3 => [0.3333333333333333 0.0; 0.16666666666666666 0.0; 0.0 0.0],
        4 => [0.0 0.0; 0.0 0.25; 0.0 0.5],
        5 => [0.0 0.5; 0.0 0.75; 0.0 1.0],
        6 => [0.0 1.0; 0.25 1.0; 0.5 1.0],
        7 => [0.5 1.0; 0.75 1.0; 1.0 1.0],
        8 => [1.0 0.0; 1.0 0.25; 1.0 0.5],
        9 => [1.0 0.5; 1.0 0.75; 1.0 1.0],
        10 => [0.0 0.0; 0.25 0.0; 0.5 0.0],
        11 => [0.5 0.0; 0.75 0.0; 1.0 0.0],
        12 => [0.0 1.0; 0.16666666666666666 1.0; 0.3333333333333333 1.0],
        13 => [0.3333333333333333 1.0; 0.5 1.0; 0.6666666666666666 1.0],
        14 => [0.6666666666666666 1.0; 0.8333333333333333 1.0; 1.0 1.0],
        15 => [1.0 0.0; 1.0 0.16666666666666666; 1.0 0.3333333333333333],
        16 => [1.0 0.3333333333333333; 1.0 0.5; 1.0 0.6666666666666666],
        17 => [1.0 0.6666666666666666; 1.0 0.8333333333333333; 1.0 1.0],
    )
    @test @expected evaluations k -> Geometry.evaluate(geometry, k, xi) op=approx_array
    jacobians = Dict{Int, Vector{SMatrix{2, 1, Float64, 2}}}(
        1 => [
            SMatrix{2, 1, Float64, 2}(-0.33333333333333337, 0.0),
            SMatrix{2, 1, Float64, 2}(-0.33333333333333337, 0.0),
            SMatrix{2, 1, Float64, 2}(-0.33333333333333337, 0.0),
        ],
        2 => [
            SMatrix{2, 1, Float64, 2}(-0.3333333333333333, 0.0),
            SMatrix{2, 1, Float64, 2}(-0.3333333333333333, 0.0),
            SMatrix{2, 1, Float64, 2}(-0.3333333333333333, 0.0),
        ],
        3 => [
            SMatrix{2, 1, Float64, 2}(-0.3333333333333333, 0.0),
            SMatrix{2, 1, Float64, 2}(-0.3333333333333333, 0.0),
            SMatrix{2, 1, Float64, 2}(-0.3333333333333333, 0.0),
        ],
        4 => [
            SMatrix{2, 1, Float64, 2}(0.0, 0.5),
            SMatrix{2, 1, Float64, 2}(0.0, 0.5),
            SMatrix{2, 1, Float64, 2}(0.0, 0.5),
        ],
        5 => [
            SMatrix{2, 1, Float64, 2}(0.0, 0.5),
            SMatrix{2, 1, Float64, 2}(0.0, 0.5),
            SMatrix{2, 1, Float64, 2}(0.0, 0.5),
        ],
        6 => [
            SMatrix{2, 1, Float64, 2}(0.5, 0.0),
            SMatrix{2, 1, Float64, 2}(0.5, 0.0),
            SMatrix{2, 1, Float64, 2}(0.5, 0.0),
        ],
        7 => [
            SMatrix{2, 1, Float64, 2}(0.5, 0.0),
            SMatrix{2, 1, Float64, 2}(0.5, 0.0),
            SMatrix{2, 1, Float64, 2}(0.5, 0.0),
        ],
        8 => [
            SMatrix{2, 1, Float64, 2}(0.0, 0.5),
            SMatrix{2, 1, Float64, 2}(0.0, 0.5),
            SMatrix{2, 1, Float64, 2}(0.0, 0.5),
        ],
        9 => [
            SMatrix{2, 1, Float64, 2}(0.0, 0.5),
            SMatrix{2, 1, Float64, 2}(0.0, 0.5),
            SMatrix{2, 1, Float64, 2}(0.0, 0.5),
        ],
        10 => [
            SMatrix{2, 1, Float64, 2}(0.5, 0.0),
            SMatrix{2, 1, Float64, 2}(0.5, 0.0),
            SMatrix{2, 1, Float64, 2}(0.5, 0.0),
        ],
        11 => [
            SMatrix{2, 1, Float64, 2}(0.5, 0.0),
            SMatrix{2, 1, Float64, 2}(0.5, 0.0),
            SMatrix{2, 1, Float64, 2}(0.5, 0.0),
        ],
        12 => [
            SMatrix{2, 1, Float64, 2}(0.3333333333333333, 0.0),
            SMatrix{2, 1, Float64, 2}(0.3333333333333333, 0.0),
            SMatrix{2, 1, Float64, 2}(0.3333333333333333, 0.0),
        ],
        13 => [
            SMatrix{2, 1, Float64, 2}(0.3333333333333333, 0.0),
            SMatrix{2, 1, Float64, 2}(0.3333333333333333, 0.0),
            SMatrix{2, 1, Float64, 2}(0.3333333333333333, 0.0),
        ],
        14 => [
            SMatrix{2, 1, Float64, 2}(0.33333333333333337, 0.0),
            SMatrix{2, 1, Float64, 2}(0.33333333333333337, 0.0),
            SMatrix{2, 1, Float64, 2}(0.33333333333333337, 0.0),
        ],
        15 => [
            SMatrix{2, 1, Float64, 2}(0.0, 0.3333333333333333),
            SMatrix{2, 1, Float64, 2}(0.0, 0.3333333333333333),
            SMatrix{2, 1, Float64, 2}(0.0, 0.3333333333333333),
        ],
        16 => [
            SMatrix{2, 1, Float64, 2}(0.0, 0.3333333333333333),
            SMatrix{2, 1, Float64, 2}(0.0, 0.3333333333333333),
            SMatrix{2, 1, Float64, 2}(0.0, 0.3333333333333333),
        ],
        17 => [
            SMatrix{2, 1, Float64, 2}(0.0, 0.33333333333333337),
            SMatrix{2, 1, Float64, 2}(0.0, 0.33333333333333337),
            SMatrix{2, 1, Float64, 2}(0.0, 0.33333333333333337),
        ],
    )
    @test @expected jacobians k -> Geometry.jacobian(geometry, k, xi) op=approx_array
    expected_hessian_norms = Dict(
        1 => 0.0,
        2 => 0.0,
        3 => 0.0,
        4 => 0.0,
        5 => 0.0,
        6 => 0.0,
        7 => 0.0,
        8 => 0.0,
        9 => 0.0,
        10 => 0.0,
        11 => 0.0,
        12 => 0.0,
        13 => 0.0,
        14 => 0.0,
        15 => 0.0,
        16 => 0.0,
        17 => 0.0,
    )
    @test @expected expected_hessian_norms k -> sum(
        hessian -> sum(component -> sum(abs, component), hessian),
        Geometry.hessian(geometry, k, xi),
    )
end

@testset "3D parent: 2 x 2 x 1 Cartesian patches" verbose = true begin
    # Four boxes of different sizes with a single element each. Their faces are the patches of
    # the skeleton. Different faces are defined with different rotations and orientations
    # relative to their parent patch.
    parent = Geometry.CartesianGeometry(
        (
            (LinRange(0.0, 1.0, 2), LinRange(0.0, 1.5, 2), LinRange(0.0, 2.0, 2)),
            (LinRange(1.0, 3.0, 2), LinRange(0.0, 1.5, 2), LinRange(0.0, 2.0, 2)),
            (LinRange(0.0, 1.0, 2), LinRange(1.5, 2.5, 2), LinRange(0.0, 2.0, 2)),
            (LinRange(1.0, 3.0, 2), LinRange(1.5, 2.5, 2), LinRange(0.0, 2.0, 2)),
        ),
        Topology.MeshTopology(
            (
                (1, 2, 5, 4, 10, 11, 14, 13),
                (2, 3, 6, 5, 11, 12, 15, 14),
                (4, 5, 8, 7, 13, 14, 17, 16),
                (5, 6, 9, 8, 14, 15, 18, 17),
            ),
            Topology.HEX,
        ),
    )
    geometry = Geometry.SkeletonGeometry(parent)

    @test Geometry.get_manifold_dim(geometry) == 2
    @test Geometry.get_image_dim(geometry) == 3
    @test Geometry.get_num_patches(geometry) == 20
    @test Geometry.get_num_elements(geometry) == 20
    @test Geometry.get_num_elements_per_patch(geometry) ==
        (1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1)

    # The (rotation, orientation) with which every skeleton patch is defined relative to the
    # parent patch used for its evaluation. Both orientations occur, so the evaluation, the
    # Jacobian and the Hessian below cover both.
    reference_rotation_orientation = Dict{Int, Tuple{Int, Int}}(
        1 => (2, 1),
        2 => (2, 1),
        3 => (2, 1),
        4 => (2, 1),
        5 => (2, 1),
        6 => (2, -1),
        7 => (2, 1),
        8 => (2, 1),
        9 => (2, -1),
        10 => (2, 1),
        11 => (2, 1),
        12 => (2, -1),
        13 => (2, -1),
        14 => (2, 1),
        15 => (2, 1),
        16 => (2, 1),
        17 => (2, 1),
        18 => (2, 1),
        19 => (2, 1),
        20 => (2, 1),
    )
    @test @expected reference_rotation_orientation k ->
        Tuple(Topology.get_patch_parents(Geometry.get_topology(geometry), k)[3:4, 1])

    xi = Points.TensorProductPoints(([0.0, 1.0], [0.0, 1.0]))
    evaluations = Dict{Int, Matrix{Float64}}(
        1 => [1.0 1.5 0.0; 0.0 1.5 0.0; 1.0 0.0 0.0; 0.0 0.0 0.0],
        2 => [1.0 0.0 2.0; 0.0 0.0 2.0; 1.0 0.0 0.0; 0.0 0.0 0.0],
        3 => [0.0 1.5 2.0; 0.0 0.0 2.0; 0.0 1.5 0.0; 0.0 0.0 0.0],
        4 => [3.0 1.5 0.0; 1.0 1.5 0.0; 3.0 0.0 0.0; 1.0 0.0 0.0],
        5 => [3.0 0.0 2.0; 1.0 0.0 2.0; 3.0 0.0 0.0; 1.0 0.0 0.0],
        6 => [1.0 1.5 2.0; 1.0 1.5 0.0; 1.0 0.0 2.0; 1.0 0.0 0.0],
        7 => [3.0 1.5 2.0; 3.0 0.0 2.0; 3.0 1.5 0.0; 3.0 0.0 0.0],
        8 => [1.0 2.5 0.0; 0.0 2.5 0.0; 1.0 1.5 0.0; 0.0 1.5 0.0],
        9 => [1.0 1.5 2.0; 1.0 1.5 0.0; 0.0 1.5 2.0; 0.0 1.5 0.0],
        10 => [0.0 2.5 2.0; 0.0 1.5 2.0; 0.0 2.5 0.0; 0.0 1.5 0.0],
        11 => [3.0 2.5 0.0; 1.0 2.5 0.0; 3.0 1.5 0.0; 1.0 1.5 0.0],
        12 => [3.0 1.5 2.0; 3.0 1.5 0.0; 1.0 1.5 2.0; 1.0 1.5 0.0],
        13 => [1.0 2.5 2.0; 1.0 2.5 0.0; 1.0 1.5 2.0; 1.0 1.5 0.0],
        14 => [3.0 2.5 2.0; 3.0 1.5 2.0; 3.0 2.5 0.0; 3.0 1.5 0.0],
        15 => [1.0 2.5 2.0; 0.0 2.5 2.0; 1.0 2.5 0.0; 0.0 2.5 0.0],
        16 => [3.0 2.5 2.0; 1.0 2.5 2.0; 3.0 2.5 0.0; 1.0 2.5 0.0],
        17 => [1.0 1.5 2.0; 0.0 1.5 2.0; 1.0 0.0 2.0; 0.0 0.0 2.0],
        18 => [3.0 1.5 2.0; 1.0 1.5 2.0; 3.0 0.0 2.0; 1.0 0.0 2.0],
        19 => [1.0 2.5 2.0; 0.0 2.5 2.0; 1.0 1.5 2.0; 0.0 1.5 2.0],
        20 => [3.0 2.5 2.0; 1.0 2.5 2.0; 3.0 1.5 2.0; 1.0 1.5 2.0],
    )
    @test @expected evaluations k -> Geometry.evaluate(geometry, k, xi) op=approx_array
    jacobians = Dict{Int, Vector{SMatrix{3, 2, Float64, 6}}}(
        1 => [
            SMatrix{3, 2, Float64, 6}(-1.0, 0.0, 0.0, 0.0, -1.5, 0.0),
            SMatrix{3, 2, Float64, 6}(-1.0, 0.0, 0.0, 0.0, -1.5, 0.0),
            SMatrix{3, 2, Float64, 6}(-1.0, 0.0, 0.0, 0.0, -1.5, 0.0),
            SMatrix{3, 2, Float64, 6}(-1.0, 0.0, 0.0, 0.0, -1.5, 0.0),
        ],
        2 => [
            SMatrix{3, 2, Float64, 6}(-1.0, 0.0, 0.0, 0.0, 0.0, -2.0),
            SMatrix{3, 2, Float64, 6}(-1.0, 0.0, 0.0, 0.0, 0.0, -2.0),
            SMatrix{3, 2, Float64, 6}(-1.0, 0.0, 0.0, 0.0, 0.0, -2.0),
            SMatrix{3, 2, Float64, 6}(-1.0, 0.0, 0.0, 0.0, 0.0, -2.0),
        ],
        3 => [
            SMatrix{3, 2, Float64, 6}(0.0, -1.5, 0.0, 0.0, 0.0, -2.0),
            SMatrix{3, 2, Float64, 6}(0.0, -1.5, 0.0, 0.0, 0.0, -2.0),
            SMatrix{3, 2, Float64, 6}(0.0, -1.5, 0.0, 0.0, 0.0, -2.0),
            SMatrix{3, 2, Float64, 6}(0.0, -1.5, 0.0, 0.0, 0.0, -2.0),
        ],
        4 => [
            SMatrix{3, 2, Float64, 6}(-2.0, 0.0, 0.0, 0.0, -1.5, 0.0),
            SMatrix{3, 2, Float64, 6}(-2.0, 0.0, 0.0, 0.0, -1.5, 0.0),
            SMatrix{3, 2, Float64, 6}(-2.0, 0.0, 0.0, 0.0, -1.5, 0.0),
            SMatrix{3, 2, Float64, 6}(-2.0, 0.0, 0.0, 0.0, -1.5, 0.0),
        ],
        5 => [
            SMatrix{3, 2, Float64, 6}(-2.0, 0.0, 0.0, 0.0, 0.0, -2.0),
            SMatrix{3, 2, Float64, 6}(-2.0, 0.0, 0.0, 0.0, 0.0, -2.0),
            SMatrix{3, 2, Float64, 6}(-2.0, 0.0, 0.0, 0.0, 0.0, -2.0),
            SMatrix{3, 2, Float64, 6}(-2.0, 0.0, 0.0, 0.0, 0.0, -2.0),
        ],
        6 => [
            SMatrix{3, 2, Float64, 6}(0.0, 0.0, -2.0, 0.0, -1.5, 0.0),
            SMatrix{3, 2, Float64, 6}(0.0, 0.0, -2.0, 0.0, -1.5, 0.0),
            SMatrix{3, 2, Float64, 6}(0.0, 0.0, -2.0, 0.0, -1.5, 0.0),
            SMatrix{3, 2, Float64, 6}(0.0, 0.0, -2.0, 0.0, -1.5, 0.0),
        ],
        7 => [
            SMatrix{3, 2, Float64, 6}(0.0, -1.5, 0.0, 0.0, 0.0, -2.0),
            SMatrix{3, 2, Float64, 6}(0.0, -1.5, 0.0, 0.0, 0.0, -2.0),
            SMatrix{3, 2, Float64, 6}(0.0, -1.5, 0.0, 0.0, 0.0, -2.0),
            SMatrix{3, 2, Float64, 6}(0.0, -1.5, 0.0, 0.0, 0.0, -2.0),
        ],
        8 => [
            SMatrix{3, 2, Float64, 6}(-1.0, 0.0, 0.0, 0.0, -1.0, 0.0),
            SMatrix{3, 2, Float64, 6}(-1.0, 0.0, 0.0, 0.0, -1.0, 0.0),
            SMatrix{3, 2, Float64, 6}(-1.0, 0.0, 0.0, 0.0, -1.0, 0.0),
            SMatrix{3, 2, Float64, 6}(-1.0, 0.0, 0.0, 0.0, -1.0, 0.0),
        ],
        9 => [
            SMatrix{3, 2, Float64, 6}(0.0, 0.0, -2.0, -1.0, 0.0, 0.0),
            SMatrix{3, 2, Float64, 6}(0.0, 0.0, -2.0, -1.0, 0.0, 0.0),
            SMatrix{3, 2, Float64, 6}(0.0, 0.0, -2.0, -1.0, 0.0, 0.0),
            SMatrix{3, 2, Float64, 6}(0.0, 0.0, -2.0, -1.0, 0.0, 0.0),
        ],
        10 => [
            SMatrix{3, 2, Float64, 6}(0.0, -1.0, 0.0, 0.0, 0.0, -2.0),
            SMatrix{3, 2, Float64, 6}(0.0, -1.0, 0.0, 0.0, 0.0, -2.0),
            SMatrix{3, 2, Float64, 6}(0.0, -1.0, 0.0, 0.0, 0.0, -2.0),
            SMatrix{3, 2, Float64, 6}(0.0, -1.0, 0.0, 0.0, 0.0, -2.0),
        ],
        11 => [
            SMatrix{3, 2, Float64, 6}(-2.0, 0.0, 0.0, 0.0, -1.0, 0.0),
            SMatrix{3, 2, Float64, 6}(-2.0, 0.0, 0.0, 0.0, -1.0, 0.0),
            SMatrix{3, 2, Float64, 6}(-2.0, 0.0, 0.0, 0.0, -1.0, 0.0),
            SMatrix{3, 2, Float64, 6}(-2.0, 0.0, 0.0, 0.0, -1.0, 0.0),
        ],
        12 => [
            SMatrix{3, 2, Float64, 6}(0.0, 0.0, -2.0, -2.0, 0.0, 0.0),
            SMatrix{3, 2, Float64, 6}(0.0, 0.0, -2.0, -2.0, 0.0, 0.0),
            SMatrix{3, 2, Float64, 6}(0.0, 0.0, -2.0, -2.0, 0.0, 0.0),
            SMatrix{3, 2, Float64, 6}(0.0, 0.0, -2.0, -2.0, 0.0, 0.0),
        ],
        13 => [
            SMatrix{3, 2, Float64, 6}(0.0, 0.0, -2.0, 0.0, -1.0, 0.0),
            SMatrix{3, 2, Float64, 6}(0.0, 0.0, -2.0, 0.0, -1.0, 0.0),
            SMatrix{3, 2, Float64, 6}(0.0, 0.0, -2.0, 0.0, -1.0, 0.0),
            SMatrix{3, 2, Float64, 6}(0.0, 0.0, -2.0, 0.0, -1.0, 0.0),
        ],
        14 => [
            SMatrix{3, 2, Float64, 6}(0.0, -1.0, 0.0, 0.0, 0.0, -2.0),
            SMatrix{3, 2, Float64, 6}(0.0, -1.0, 0.0, 0.0, 0.0, -2.0),
            SMatrix{3, 2, Float64, 6}(0.0, -1.0, 0.0, 0.0, 0.0, -2.0),
            SMatrix{3, 2, Float64, 6}(0.0, -1.0, 0.0, 0.0, 0.0, -2.0),
        ],
        15 => [
            SMatrix{3, 2, Float64, 6}(-1.0, 0.0, 0.0, 0.0, 0.0, -2.0),
            SMatrix{3, 2, Float64, 6}(-1.0, 0.0, 0.0, 0.0, 0.0, -2.0),
            SMatrix{3, 2, Float64, 6}(-1.0, 0.0, 0.0, 0.0, 0.0, -2.0),
            SMatrix{3, 2, Float64, 6}(-1.0, 0.0, 0.0, 0.0, 0.0, -2.0),
        ],
        16 => [
            SMatrix{3, 2, Float64, 6}(-2.0, 0.0, 0.0, 0.0, 0.0, -2.0),
            SMatrix{3, 2, Float64, 6}(-2.0, 0.0, 0.0, 0.0, 0.0, -2.0),
            SMatrix{3, 2, Float64, 6}(-2.0, 0.0, 0.0, 0.0, 0.0, -2.0),
            SMatrix{3, 2, Float64, 6}(-2.0, 0.0, 0.0, 0.0, 0.0, -2.0),
        ],
        17 => [
            SMatrix{3, 2, Float64, 6}(-1.0, 0.0, 0.0, 0.0, -1.5, 0.0),
            SMatrix{3, 2, Float64, 6}(-1.0, 0.0, 0.0, 0.0, -1.5, 0.0),
            SMatrix{3, 2, Float64, 6}(-1.0, 0.0, 0.0, 0.0, -1.5, 0.0),
            SMatrix{3, 2, Float64, 6}(-1.0, 0.0, 0.0, 0.0, -1.5, 0.0),
        ],
        18 => [
            SMatrix{3, 2, Float64, 6}(-2.0, 0.0, 0.0, 0.0, -1.5, 0.0),
            SMatrix{3, 2, Float64, 6}(-2.0, 0.0, 0.0, 0.0, -1.5, 0.0),
            SMatrix{3, 2, Float64, 6}(-2.0, 0.0, 0.0, 0.0, -1.5, 0.0),
            SMatrix{3, 2, Float64, 6}(-2.0, 0.0, 0.0, 0.0, -1.5, 0.0),
        ],
        19 => [
            SMatrix{3, 2, Float64, 6}(-1.0, 0.0, 0.0, 0.0, -1.0, 0.0),
            SMatrix{3, 2, Float64, 6}(-1.0, 0.0, 0.0, 0.0, -1.0, 0.0),
            SMatrix{3, 2, Float64, 6}(-1.0, 0.0, 0.0, 0.0, -1.0, 0.0),
            SMatrix{3, 2, Float64, 6}(-1.0, 0.0, 0.0, 0.0, -1.0, 0.0),
        ],
        20 => [
            SMatrix{3, 2, Float64, 6}(-2.0, 0.0, 0.0, 0.0, -1.0, 0.0),
            SMatrix{3, 2, Float64, 6}(-2.0, 0.0, 0.0, 0.0, -1.0, 0.0),
            SMatrix{3, 2, Float64, 6}(-2.0, 0.0, 0.0, 0.0, -1.0, 0.0),
            SMatrix{3, 2, Float64, 6}(-2.0, 0.0, 0.0, 0.0, -1.0, 0.0),
        ],
    )
    @test @expected jacobians k -> Geometry.jacobian(geometry, k, xi) op=approx_array
    # The faces of boxes are flat: the Hessians vanish.
    expected_hessian_norms = Dict(
        1 => 0.0,
        2 => 0.0,
        3 => 0.0,
        4 => 0.0,
        5 => 0.0,
        6 => 0.0,
        7 => 0.0,
        8 => 0.0,
        9 => 0.0,
        10 => 0.0,
        11 => 0.0,
        12 => 0.0,
        13 => 0.0,
        14 => 0.0,
        15 => 0.0,
        16 => 0.0,
        17 => 0.0,
        18 => 0.0,
        19 => 0.0,
        20 => 0.0,
    )
    @test @expected expected_hessian_norms k -> sum(
        hessian -> sum(component -> sum(abs, component), hessian),
        Geometry.hessian(geometry, k, xi),
    )
end

@testset "3D parent: curved (mapped) geometry" verbose = true begin
    # A nonlinear map of the unit cube, applied on every patch of a 2 x 2 x 1 grid of patches
    # with 2 x 2 x 2 elements each. The Hessians of the components of the map differ, and the
    # Hessian of a face mixes the second derivatives of the parent differently per face.
    volume(x) = SVector(
        x[1] + 0.5 * x[2] * x[3],
        x[2] + x[3]^2 + 0.2 * x[1]^2,
        x[3] * (1.0 + x[1]) + 0.1 * x[2]^2,
    )
    dvolume(x) = SMatrix{3, 3}(
        1.0,
        0.4 * x[1],
        x[3],
        0.5 * x[3],
        1.0,
        0.2 * x[2],
        0.5 * x[2],
        2.0 * x[3],
        1.0 + x[1],
    )
    ddvolume(x) = (
        SMatrix{3, 3}(0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.5, 0.0),
        SMatrix{3, 3}(0.4, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0),
        SMatrix{3, 3}(0.0, 0.0, 1.0, 0.0, 0.2, 0.0, 1.0, 0.0, 0.0),
    )
    mapping = Geometry.Mapping((3, 3), volume, dvolume, ddvolume)
    bases = ntuple(
        _ -> Geometry.CartesianGeometry((
            LinRange(0.0, 1.0, 3), LinRange(0.0, 1.0, 3), LinRange(0.0, 1.0, 2)
        )),
        4,
    )
    parent = Geometry.MappedGeometry(
        bases,
        mapping,
        Topology.MeshTopology(
            (
                (1, 2, 5, 4, 10, 11, 14, 13),
                (2, 3, 6, 5, 11, 12, 15, 14),
                (4, 5, 8, 7, 13, 14, 17, 16),
                (5, 6, 9, 8, 14, 15, 18, 17),
            ),
            Topology.HEX,
        ),
    )
    geometry = Geometry.SkeletonGeometry(parent)

    @test Geometry.get_num_patches(geometry) == 20
    @test Geometry.get_num_elements(geometry) == 56

    xi = Points.TensorProductPoints(([0.2, 0.7], [0.1, 0.6, 0.9]))
    evaluations = Dict{Int, Matrix{Float64}}(
        1 => [
            0.4 0.48200000000000004 0.020250000000000004;
            0.15000000000000002 0.4545 0.020250000000000004;
            0.4 0.232 0.004000000000000001;
            0.15000000000000002 0.20450000000000002 0.004000000000000001;
            0.4 0.08199999999999999 0.0002499999999999999;
            0.15000000000000002 0.05449999999999999 0.0002499999999999999
        ],
        2 => [
            0.9 0.6120000000000001 0.020250000000000004;
            0.65 0.5345 0.020250000000000004;
            0.9 0.36200000000000004 0.004000000000000001;
            0.65 0.28450000000000003 0.004000000000000001;
            0.9 0.21200000000000002 0.0002499999999999999;
            0.65 0.1345 0.0002499999999999999
        ],
        3 => [
            0.4 0.982 0.09025;
            0.15000000000000002 0.9544999999999999 0.09025;
            0.4 0.732 0.048999999999999995;
            0.15000000000000002 0.7044999999999999 0.048999999999999995;
            0.4 0.5820000000000001 0.030250000000000006;
            0.15000000000000002 0.5545 0.030250000000000006
        ],
        7 => [
            0.18000000000000002 1.21 0.916;
            0.06750000000000002 0.9600000000000001 0.90225;
            0.08000000000000002 0.56 0.41600000000000004;
            0.030000000000000006 0.31000000000000005 0.40225;
            0.019999999999999997 0.41000000000000003 0.11599999999999998;
            0.0075 0.16000000000000003 0.10224999999999998
        ],
        15 => [
            1.18 1.29 1.6202500000000002;
            1.0675000000000001 0.74 0.6202500000000001;
            1.08 1.04 1.604;
            1.03 0.49000000000000005 0.6040000000000001;
            1.02 0.8900000000000001 1.6002500000000002;
            1.0075 0.34 0.6002500000000001
        ],
        22 => [
            0.9 1.112 0.09025;
            0.65 1.0345 0.09025;
            0.9 0.862 0.048999999999999995;
            0.65 0.7845 0.048999999999999995;
            0.9 0.7120000000000001 0.030250000000000006;
            0.65 0.6345000000000001 0.030250000000000006
        ],
        31 => [
            0.8500000000000001 1.6805 1.26;
            0.6000000000000001 1.1305 0.535;
            0.6000000000000001 1.6480000000000001 1.06;
            0.35000000000000003 1.098 0.4600000000000001;
            0.45 1.6405 0.9400000000000001;
            0.2 1.0905 0.41500000000000004
        ],
        40 => [
            1.35 1.972 1.81;
            1.1 1.8945 1.585;
            1.1 1.322 0.86;
            0.8500000000000001 1.2445000000000002 0.76;
            0.95 1.1720000000000002 0.2899999999999999;
            0.7 1.0945 0.26499999999999996
        ],
        56 => [
            1.375 2.112 1.9902499999999999;
            1.125 2.0345 1.7402499999999999;
            1.25 1.862 1.9489999999999998;
            1.0 1.7845 1.6989999999999998;
            1.175 1.7120000000000002 1.93025;
            0.925 1.6345 1.68025
        ],
    )
    @test @expected evaluations k -> Geometry.evaluate(geometry, k, xi) op=approx_array
    jacobians = Dict{Int, Vector{SMatrix{3, 2, Float64, 6}}}(
        1 => [
            SMatrix{3, 2, Float64, 6}(
                -0.5, -0.08000000000000002, 0.0, 0.0, -0.5, -0.045000000000000005
            ),
            SMatrix{3, 2, Float64, 6}(
                -0.5, -0.030000000000000006, 0.0, 0.0, -0.5, -0.045000000000000005
            ),
            SMatrix{3, 2, Float64, 6}(
                -0.5, -0.08000000000000002, 0.0, 0.0, -0.5, -0.020000000000000004
            ),
            SMatrix{3, 2, Float64, 6}(
                -0.5, -0.030000000000000006, 0.0, 0.0, -0.5, -0.020000000000000004
            ),
            SMatrix{3, 2, Float64, 6}(
                -0.5, -0.08000000000000002, 0.0, 0.0, -0.5, -0.004999999999999999
            ),
            SMatrix{3, 2, Float64, 6}(
                -0.5, -0.030000000000000006, 0.0, 0.0, -0.5, -0.004999999999999999
            ),
        ],
        2 => [
            SMatrix{3, 2, Float64, 6}(
                -0.5, -0.18000000000000002, 0.0, 0.0, -0.5, -0.045000000000000005
            ),
            SMatrix{3, 2, Float64, 6}(-0.5, -0.13, 0.0, 0.0, -0.5, -0.045000000000000005),
            SMatrix{3, 2, Float64, 6}(
                -0.5, -0.18000000000000002, 0.0, 0.0, -0.5, -0.020000000000000004
            ),
            SMatrix{3, 2, Float64, 6}(-0.5, -0.13, 0.0, 0.0, -0.5, -0.020000000000000004),
            SMatrix{3, 2, Float64, 6}(
                -0.5, -0.18000000000000002, 0.0, 0.0, -0.5, -0.004999999999999999
            ),
            SMatrix{3, 2, Float64, 6}(-0.5, -0.13, 0.0, 0.0, -0.5, -0.004999999999999999),
        ],
        3 => [
            SMatrix{3, 2, Float64, 6}(-0.5, -0.08000000000000002, 0.0, 0.0, -0.5, -0.095),
            SMatrix{3, 2, Float64, 6}(-0.5, -0.030000000000000006, 0.0, 0.0, -0.5, -0.095),
            SMatrix{3, 2, Float64, 6}(
                -0.5, -0.08000000000000002, 0.0, 0.0, -0.5, -0.06999999999999999
            ),
            SMatrix{3, 2, Float64, 6}(
                -0.5, -0.030000000000000006, 0.0, 0.0, -0.5, -0.06999999999999999
            ),
            SMatrix{3, 2, Float64, 6}(
                -0.5, -0.08000000000000002, 0.0, 0.0, -0.5, -0.05500000000000001
            ),
            SMatrix{3, 2, Float64, 6}(
                -0.5, -0.030000000000000006, 0.0, 0.0, -0.5, -0.05500000000000001
            ),
        ],
        7 => [
            SMatrix{3, 2, Float64, 6}(-0.225, -0.5, -0.04000000000000001, -0.2, -1.8, -1.0),
            SMatrix{3, 2, Float64, 6}(
                -0.225, -0.5, -0.015000000000000003, -0.07500000000000001, -1.8, -1.0
            ),
            SMatrix{3, 2, Float64, 6}(-0.1, -0.5, -0.04000000000000001, -0.2, -0.8, -1.0),
            SMatrix{3, 2, Float64, 6}(
                -0.1, -0.5, -0.015000000000000003, -0.07500000000000001, -0.8, -1.0
            ),
            SMatrix{3, 2, Float64, 6}(
                -0.024999999999999994,
                -0.5,
                -0.04000000000000001,
                -0.2,
                -0.19999999999999996,
                -1.0,
            ),
            SMatrix{3, 2, Float64, 6}(
                -0.024999999999999994,
                -0.5,
                -0.015000000000000003,
                -0.07500000000000001,
                -0.19999999999999996,
                -1.0,
            ),
        ],
        15 => [
            SMatrix{3, 2, Float64, 6}(
                -0.225, -1.6, -2.0, -0.2, -0.5, -0.045000000000000005
            ),
            SMatrix{3, 2, Float64, 6}(
                -0.225,
                -0.6000000000000001,
                -2.0,
                -0.07500000000000001,
                -0.5,
                -0.045000000000000005,
            ),
            SMatrix{3, 2, Float64, 6}(-0.1, -1.6, -2.0, -0.2, -0.5, -0.020000000000000004),
            SMatrix{3, 2, Float64, 6}(
                -0.1,
                -0.6000000000000001,
                -2.0,
                -0.07500000000000001,
                -0.5,
                -0.020000000000000004,
            ),
            SMatrix{3, 2, Float64, 6}(
                -0.024999999999999994, -1.6, -2.0, -0.2, -0.5, -0.004999999999999999
            ),
            SMatrix{3, 2, Float64, 6}(
                -0.024999999999999994,
                -0.6000000000000001,
                -2.0,
                -0.07500000000000001,
                -0.5,
                -0.004999999999999999,
            ),
        ],
        22 => [
            SMatrix{3, 2, Float64, 6}(-0.5, -0.18000000000000002, 0.0, 0.0, -0.5, -0.095),
            SMatrix{3, 2, Float64, 6}(-0.5, -0.13, 0.0, 0.0, -0.5, -0.095),
            SMatrix{3, 2, Float64, 6}(
                -0.5, -0.18000000000000002, 0.0, 0.0, -0.5, -0.06999999999999999
            ),
            SMatrix{3, 2, Float64, 6}(-0.5, -0.13, 0.0, 0.0, -0.5, -0.06999999999999999),
            SMatrix{3, 2, Float64, 6}(
                -0.5, -0.18000000000000002, 0.0, 0.0, -0.5, -0.05500000000000001
            ),
            SMatrix{3, 2, Float64, 6}(-0.5, -0.13, 0.0, 0.0, -0.5, -0.05500000000000001),
        ],
        31 => [
            SMatrix{3, 2, Float64, 6}(-0.5, -1.6, -1.45, -0.5, -0.09000000000000001, -0.4),
            SMatrix{3, 2, Float64, 6}(
                -0.5,
                -0.6000000000000001,
                -1.45,
                -0.5,
                -0.09000000000000001,
                -0.15000000000000002,
            ),
            SMatrix{3, 2, Float64, 6}(-0.5, -1.6, -1.2, -0.5, -0.04000000000000001, -0.4),
            SMatrix{3, 2, Float64, 6}(
                -0.5,
                -0.6000000000000001,
                -1.2,
                -0.5,
                -0.04000000000000001,
                -0.15000000000000002,
            ),
            SMatrix{3, 2, Float64, 6}(-0.5, -1.6, -1.05, -0.5, -0.009999999999999998, -0.4),
            SMatrix{3, 2, Float64, 6}(
                -0.5,
                -0.6000000000000001,
                -1.05,
                -0.5,
                -0.009999999999999998,
                -0.15000000000000002,
            ),
        ],
        40 => [
            SMatrix{3, 2, Float64, 6}(-0.5, -0.18000000000000002, -0.45, -0.5, -1.8, -1.9),
            SMatrix{3, 2, Float64, 6}(-0.5, -0.13, -0.45, -0.5, -1.8, -1.65),
            SMatrix{3, 2, Float64, 6}(-0.5, -0.18000000000000002, -0.2, -0.5, -0.8, -1.9),
            SMatrix{3, 2, Float64, 6}(-0.5, -0.13, -0.2, -0.5, -0.8, -1.65),
            SMatrix{3, 2, Float64, 6}(
                -0.5,
                -0.18000000000000002,
                -0.04999999999999999,
                -0.5,
                -0.19999999999999996,
                -1.9,
            ),
            SMatrix{3, 2, Float64, 6}(
                -0.5, -0.13, -0.04999999999999999, -0.5, -0.19999999999999996, -1.65
            ),
        ],
        56 => [
            SMatrix{3, 2, Float64, 6}(
                -0.5, -0.18000000000000002, -0.5, -0.25, -0.5, -0.095
            ),
            SMatrix{3, 2, Float64, 6}(-0.5, -0.13, -0.5, -0.25, -0.5, -0.095),
            SMatrix{3, 2, Float64, 6}(
                -0.5, -0.18000000000000002, -0.5, -0.25, -0.5, -0.06999999999999999
            ),
            SMatrix{3, 2, Float64, 6}(-0.5, -0.13, -0.5, -0.25, -0.5, -0.06999999999999999),
            SMatrix{3, 2, Float64, 6}(
                -0.5, -0.18000000000000002, -0.5, -0.25, -0.5, -0.05500000000000001
            ),
            SMatrix{3, 2, Float64, 6}(-0.5, -0.13, -0.5, -0.25, -0.5, -0.05500000000000001),
        ],
    )
    @test @expected jacobians k -> Geometry.jacobian(geometry, k, xi) op=approx_array
    hessians = Dict{Int, Vector{NTuple{3, SMatrix{2, 2, Float64, 4}}}}(
        1 => [
            (
                SMatrix{2, 2, Float64, 4}(0.0, 0.0, 0.0, 0.0),
                SMatrix{2, 2, Float64, 4}(0.1, 0.0, 0.0, 0.0),
                SMatrix{2, 2, Float64, 4}(0.0, 0.0, 0.0, 0.05),
            ),
            (
                SMatrix{2, 2, Float64, 4}(0.0, 0.0, 0.0, 0.0),
                SMatrix{2, 2, Float64, 4}(0.1, 0.0, 0.0, 0.0),
                SMatrix{2, 2, Float64, 4}(0.0, 0.0, 0.0, 0.05),
            ),
            (
                SMatrix{2, 2, Float64, 4}(0.0, 0.0, 0.0, 0.0),
                SMatrix{2, 2, Float64, 4}(0.1, 0.0, 0.0, 0.0),
                SMatrix{2, 2, Float64, 4}(0.0, 0.0, 0.0, 0.05),
            ),
            (
                SMatrix{2, 2, Float64, 4}(0.0, 0.0, 0.0, 0.0),
                SMatrix{2, 2, Float64, 4}(0.1, 0.0, 0.0, 0.0),
                SMatrix{2, 2, Float64, 4}(0.0, 0.0, 0.0, 0.05),
            ),
            (
                SMatrix{2, 2, Float64, 4}(0.0, 0.0, 0.0, 0.0),
                SMatrix{2, 2, Float64, 4}(0.1, 0.0, 0.0, 0.0),
                SMatrix{2, 2, Float64, 4}(0.0, 0.0, 0.0, 0.05),
            ),
            (
                SMatrix{2, 2, Float64, 4}(0.0, 0.0, 0.0, 0.0),
                SMatrix{2, 2, Float64, 4}(0.1, 0.0, 0.0, 0.0),
                SMatrix{2, 2, Float64, 4}(0.0, 0.0, 0.0, 0.05),
            ),
        ],
        2 => [
            (
                SMatrix{2, 2, Float64, 4}(0.0, 0.0, 0.0, 0.0),
                SMatrix{2, 2, Float64, 4}(0.1, 0.0, 0.0, 0.0),
                SMatrix{2, 2, Float64, 4}(0.0, 0.0, 0.0, 0.05),
            ),
            (
                SMatrix{2, 2, Float64, 4}(0.0, 0.0, 0.0, 0.0),
                SMatrix{2, 2, Float64, 4}(0.1, 0.0, 0.0, 0.0),
                SMatrix{2, 2, Float64, 4}(0.0, 0.0, 0.0, 0.05),
            ),
            (
                SMatrix{2, 2, Float64, 4}(0.0, 0.0, 0.0, 0.0),
                SMatrix{2, 2, Float64, 4}(0.1, 0.0, 0.0, 0.0),
                SMatrix{2, 2, Float64, 4}(0.0, 0.0, 0.0, 0.05),
            ),
            (
                SMatrix{2, 2, Float64, 4}(0.0, 0.0, 0.0, 0.0),
                SMatrix{2, 2, Float64, 4}(0.1, 0.0, 0.0, 0.0),
                SMatrix{2, 2, Float64, 4}(0.0, 0.0, 0.0, 0.05),
            ),
            (
                SMatrix{2, 2, Float64, 4}(0.0, 0.0, 0.0, 0.0),
                SMatrix{2, 2, Float64, 4}(0.1, 0.0, 0.0, 0.0),
                SMatrix{2, 2, Float64, 4}(0.0, 0.0, 0.0, 0.05),
            ),
            (
                SMatrix{2, 2, Float64, 4}(0.0, 0.0, 0.0, 0.0),
                SMatrix{2, 2, Float64, 4}(0.1, 0.0, 0.0, 0.0),
                SMatrix{2, 2, Float64, 4}(0.0, 0.0, 0.0, 0.05),
            ),
        ],
        3 => [
            (
                SMatrix{2, 2, Float64, 4}(0.0, 0.0, 0.0, 0.0),
                SMatrix{2, 2, Float64, 4}(0.1, 0.0, 0.0, 0.0),
                SMatrix{2, 2, Float64, 4}(0.0, 0.0, 0.0, 0.05),
            ),
            (
                SMatrix{2, 2, Float64, 4}(0.0, 0.0, 0.0, 0.0),
                SMatrix{2, 2, Float64, 4}(0.1, 0.0, 0.0, 0.0),
                SMatrix{2, 2, Float64, 4}(0.0, 0.0, 0.0, 0.05),
            ),
            (
                SMatrix{2, 2, Float64, 4}(0.0, 0.0, 0.0, 0.0),
                SMatrix{2, 2, Float64, 4}(0.1, 0.0, 0.0, 0.0),
                SMatrix{2, 2, Float64, 4}(0.0, 0.0, 0.0, 0.05),
            ),
            (
                SMatrix{2, 2, Float64, 4}(0.0, 0.0, 0.0, 0.0),
                SMatrix{2, 2, Float64, 4}(0.1, 0.0, 0.0, 0.0),
                SMatrix{2, 2, Float64, 4}(0.0, 0.0, 0.0, 0.05),
            ),
            (
                SMatrix{2, 2, Float64, 4}(0.0, 0.0, 0.0, 0.0),
                SMatrix{2, 2, Float64, 4}(0.1, 0.0, 0.0, 0.0),
                SMatrix{2, 2, Float64, 4}(0.0, 0.0, 0.0, 0.05),
            ),
            (
                SMatrix{2, 2, Float64, 4}(0.0, 0.0, 0.0, 0.0),
                SMatrix{2, 2, Float64, 4}(0.1, 0.0, 0.0, 0.0),
                SMatrix{2, 2, Float64, 4}(0.0, 0.0, 0.0, 0.05),
            ),
        ],
        7 => [
            (
                SMatrix{2, 2, Float64, 4}(0.0, 0.25, 0.25, 0.0),
                SMatrix{2, 2, Float64, 4}(0.0, 0.0, 0.0, 2.0),
                SMatrix{2, 2, Float64, 4}(0.05, 0.0, 0.0, 0.0),
            ),
            (
                SMatrix{2, 2, Float64, 4}(0.0, 0.25, 0.25, 0.0),
                SMatrix{2, 2, Float64, 4}(0.0, 0.0, 0.0, 2.0),
                SMatrix{2, 2, Float64, 4}(0.05, 0.0, 0.0, 0.0),
            ),
            (
                SMatrix{2, 2, Float64, 4}(0.0, 0.25, 0.25, 0.0),
                SMatrix{2, 2, Float64, 4}(0.0, 0.0, 0.0, 2.0),
                SMatrix{2, 2, Float64, 4}(0.05, 0.0, 0.0, 0.0),
            ),
            (
                SMatrix{2, 2, Float64, 4}(0.0, 0.25, 0.25, 0.0),
                SMatrix{2, 2, Float64, 4}(0.0, 0.0, 0.0, 2.0),
                SMatrix{2, 2, Float64, 4}(0.05, 0.0, 0.0, 0.0),
            ),
            (
                SMatrix{2, 2, Float64, 4}(0.0, 0.25, 0.25, 0.0),
                SMatrix{2, 2, Float64, 4}(0.0, 0.0, 0.0, 2.0),
                SMatrix{2, 2, Float64, 4}(0.05, 0.0, 0.0, 0.0),
            ),
            (
                SMatrix{2, 2, Float64, 4}(0.0, 0.25, 0.25, 0.0),
                SMatrix{2, 2, Float64, 4}(0.0, 0.0, 0.0, 2.0),
                SMatrix{2, 2, Float64, 4}(0.05, 0.0, 0.0, 0.0),
            ),
        ],
        15 => [
            (
                SMatrix{2, 2, Float64, 4}(0.0, 0.25, 0.25, 0.0),
                SMatrix{2, 2, Float64, 4}(2.0, 0.0, 0.0, 0.0),
                SMatrix{2, 2, Float64, 4}(0.0, 0.0, 0.0, 0.05),
            ),
            (
                SMatrix{2, 2, Float64, 4}(0.0, 0.25, 0.25, 0.0),
                SMatrix{2, 2, Float64, 4}(2.0, 0.0, 0.0, 0.0),
                SMatrix{2, 2, Float64, 4}(0.0, 0.0, 0.0, 0.05),
            ),
            (
                SMatrix{2, 2, Float64, 4}(0.0, 0.25, 0.25, 0.0),
                SMatrix{2, 2, Float64, 4}(2.0, 0.0, 0.0, 0.0),
                SMatrix{2, 2, Float64, 4}(0.0, 0.0, 0.0, 0.05),
            ),
            (
                SMatrix{2, 2, Float64, 4}(0.0, 0.25, 0.25, 0.0),
                SMatrix{2, 2, Float64, 4}(2.0, 0.0, 0.0, 0.0),
                SMatrix{2, 2, Float64, 4}(0.0, 0.0, 0.0, 0.05),
            ),
            (
                SMatrix{2, 2, Float64, 4}(0.0, 0.25, 0.25, 0.0),
                SMatrix{2, 2, Float64, 4}(2.0, 0.0, 0.0, 0.0),
                SMatrix{2, 2, Float64, 4}(0.0, 0.0, 0.0, 0.05),
            ),
            (
                SMatrix{2, 2, Float64, 4}(0.0, 0.25, 0.25, 0.0),
                SMatrix{2, 2, Float64, 4}(2.0, 0.0, 0.0, 0.0),
                SMatrix{2, 2, Float64, 4}(0.0, 0.0, 0.0, 0.05),
            ),
        ],
        22 => [
            (
                SMatrix{2, 2, Float64, 4}(0.0, 0.0, 0.0, 0.0),
                SMatrix{2, 2, Float64, 4}(0.1, 0.0, 0.0, 0.0),
                SMatrix{2, 2, Float64, 4}(0.0, 0.0, 0.0, 0.05),
            ),
            (
                SMatrix{2, 2, Float64, 4}(0.0, 0.0, 0.0, 0.0),
                SMatrix{2, 2, Float64, 4}(0.1, 0.0, 0.0, 0.0),
                SMatrix{2, 2, Float64, 4}(0.0, 0.0, 0.0, 0.05),
            ),
            (
                SMatrix{2, 2, Float64, 4}(0.0, 0.0, 0.0, 0.0),
                SMatrix{2, 2, Float64, 4}(0.1, 0.0, 0.0, 0.0),
                SMatrix{2, 2, Float64, 4}(0.0, 0.0, 0.0, 0.05),
            ),
            (
                SMatrix{2, 2, Float64, 4}(0.0, 0.0, 0.0, 0.0),
                SMatrix{2, 2, Float64, 4}(0.1, 0.0, 0.0, 0.0),
                SMatrix{2, 2, Float64, 4}(0.0, 0.0, 0.0, 0.05),
            ),
            (
                SMatrix{2, 2, Float64, 4}(0.0, 0.0, 0.0, 0.0),
                SMatrix{2, 2, Float64, 4}(0.1, 0.0, 0.0, 0.0),
                SMatrix{2, 2, Float64, 4}(0.0, 0.0, 0.0, 0.05),
            ),
            (
                SMatrix{2, 2, Float64, 4}(0.0, 0.0, 0.0, 0.0),
                SMatrix{2, 2, Float64, 4}(0.1, 0.0, 0.0, 0.0),
                SMatrix{2, 2, Float64, 4}(0.0, 0.0, 0.0, 0.05),
            ),
        ],
        31 => [
            (
                SMatrix{2, 2, Float64, 4}(0.0, 0.0, 0.0, 0.0),
                SMatrix{2, 2, Float64, 4}(2.0, 0.0, 0.0, 0.1),
                SMatrix{2, 2, Float64, 4}(0.0, 0.5, 0.5, 0.0),
            ),
            (
                SMatrix{2, 2, Float64, 4}(0.0, 0.0, 0.0, 0.0),
                SMatrix{2, 2, Float64, 4}(2.0, 0.0, 0.0, 0.1),
                SMatrix{2, 2, Float64, 4}(0.0, 0.5, 0.5, 0.0),
            ),
            (
                SMatrix{2, 2, Float64, 4}(0.0, 0.0, 0.0, 0.0),
                SMatrix{2, 2, Float64, 4}(2.0, 0.0, 0.0, 0.1),
                SMatrix{2, 2, Float64, 4}(0.0, 0.5, 0.5, 0.0),
            ),
            (
                SMatrix{2, 2, Float64, 4}(0.0, 0.0, 0.0, 0.0),
                SMatrix{2, 2, Float64, 4}(2.0, 0.0, 0.0, 0.1),
                SMatrix{2, 2, Float64, 4}(0.0, 0.5, 0.5, 0.0),
            ),
            (
                SMatrix{2, 2, Float64, 4}(0.0, 0.0, 0.0, 0.0),
                SMatrix{2, 2, Float64, 4}(2.0, 0.0, 0.0, 0.1),
                SMatrix{2, 2, Float64, 4}(0.0, 0.5, 0.5, 0.0),
            ),
            (
                SMatrix{2, 2, Float64, 4}(0.0, 0.0, 0.0, 0.0),
                SMatrix{2, 2, Float64, 4}(2.0, 0.0, 0.0, 0.1),
                SMatrix{2, 2, Float64, 4}(0.0, 0.5, 0.5, 0.0),
            ),
        ],
        40 => [
            (
                SMatrix{2, 2, Float64, 4}(0.0, 0.0, 0.0, 0.0),
                SMatrix{2, 2, Float64, 4}(0.1, 0.0, 0.0, 2.0),
                SMatrix{2, 2, Float64, 4}(0.0, 0.5, 0.5, 0.0),
            ),
            (
                SMatrix{2, 2, Float64, 4}(0.0, 0.0, 0.0, 0.0),
                SMatrix{2, 2, Float64, 4}(0.1, 0.0, 0.0, 2.0),
                SMatrix{2, 2, Float64, 4}(0.0, 0.5, 0.5, 0.0),
            ),
            (
                SMatrix{2, 2, Float64, 4}(0.0, 0.0, 0.0, 0.0),
                SMatrix{2, 2, Float64, 4}(0.1, 0.0, 0.0, 2.0),
                SMatrix{2, 2, Float64, 4}(0.0, 0.5, 0.5, 0.0),
            ),
            (
                SMatrix{2, 2, Float64, 4}(0.0, 0.0, 0.0, 0.0),
                SMatrix{2, 2, Float64, 4}(0.1, 0.0, 0.0, 2.0),
                SMatrix{2, 2, Float64, 4}(0.0, 0.5, 0.5, 0.0),
            ),
            (
                SMatrix{2, 2, Float64, 4}(0.0, 0.0, 0.0, 0.0),
                SMatrix{2, 2, Float64, 4}(0.1, 0.0, 0.0, 2.0),
                SMatrix{2, 2, Float64, 4}(0.0, 0.5, 0.5, 0.0),
            ),
            (
                SMatrix{2, 2, Float64, 4}(0.0, 0.0, 0.0, 0.0),
                SMatrix{2, 2, Float64, 4}(0.1, 0.0, 0.0, 2.0),
                SMatrix{2, 2, Float64, 4}(0.0, 0.5, 0.5, 0.0),
            ),
        ],
        56 => [
            (
                SMatrix{2, 2, Float64, 4}(0.0, 0.0, 0.0, 0.0),
                SMatrix{2, 2, Float64, 4}(0.1, 0.0, 0.0, 0.0),
                SMatrix{2, 2, Float64, 4}(0.0, 0.0, 0.0, 0.05),
            ),
            (
                SMatrix{2, 2, Float64, 4}(0.0, 0.0, 0.0, 0.0),
                SMatrix{2, 2, Float64, 4}(0.1, 0.0, 0.0, 0.0),
                SMatrix{2, 2, Float64, 4}(0.0, 0.0, 0.0, 0.05),
            ),
            (
                SMatrix{2, 2, Float64, 4}(0.0, 0.0, 0.0, 0.0),
                SMatrix{2, 2, Float64, 4}(0.1, 0.0, 0.0, 0.0),
                SMatrix{2, 2, Float64, 4}(0.0, 0.0, 0.0, 0.05),
            ),
            (
                SMatrix{2, 2, Float64, 4}(0.0, 0.0, 0.0, 0.0),
                SMatrix{2, 2, Float64, 4}(0.1, 0.0, 0.0, 0.0),
                SMatrix{2, 2, Float64, 4}(0.0, 0.0, 0.0, 0.05),
            ),
            (
                SMatrix{2, 2, Float64, 4}(0.0, 0.0, 0.0, 0.0),
                SMatrix{2, 2, Float64, 4}(0.1, 0.0, 0.0, 0.0),
                SMatrix{2, 2, Float64, 4}(0.0, 0.0, 0.0, 0.05),
            ),
            (
                SMatrix{2, 2, Float64, 4}(0.0, 0.0, 0.0, 0.0),
                SMatrix{2, 2, Float64, 4}(0.1, 0.0, 0.0, 0.0),
                SMatrix{2, 2, Float64, 4}(0.0, 0.0, 0.0, 0.05),
            ),
        ],
    )
    @test @expected hessians k -> Geometry.hessian(geometry, k, xi) op=approx_hessian

    # On every element, the Jacobian is the derivative of the evaluation and the Hessian is
    # the derivative of the Jacobian, up to the error of the finite differences.
    expected_finite_differences = Dict(element_id => true for element_id in 1:56)
    @test @expected expected_finite_differences k ->
        matches_finite_differences(geometry, k, [(0.2, 0.3), (0.7, 0.9)])
end

@testset "2D parent: curved (mapped) geometry" verbose = true begin
    # The map Φ(x) = (x₁ + x₁x₂ / 2, x₂ + x₁²) has non-zero second derivatives, so the edges
    # that follow the first coordinate have a non-zero Hessian.
    map(x) = SVector(x[1] + 0.5 * x[1] * x[2], x[2] + x[1]^2)
    dmap(x) = SMatrix{2, 2}(1.0 + 0.5 * x[2], 2.0 * x[1], 0.5 * x[1], 1.0)
    ddmap(x) = (SMatrix{2, 2}(0.0, 0.5, 0.5, 0.0), SMatrix{2, 2}(2.0, 0.0, 0.0, 0.0))
    mapping = Geometry.Mapping((2, 2), map, dmap, ddmap)
    bases = ntuple(
        _ -> Geometry.CartesianGeometry((LinRange(0.0, 1.0, 3), LinRange(0.0, 1.0, 3))), 2
    )
    parent = Geometry.MappedGeometry(
        bases, mapping, Topology.MeshTopology(((1, 2, 3, 4), (2, 5, 6, 3)), Topology.QUAD)
    )
    geometry = Geometry.SkeletonGeometry(parent)

    @test Geometry.get_num_patches(geometry) == 7
    @test Geometry.get_num_elements(geometry) == 14

    xi = Points.TensorProductPoints(([0.0, 0.25, 1.0],))
    evaluations = Dict{Int, Matrix{Float64}}(
        1 => [0.0 0.0; 0.125 0.015625; 0.5 0.25],
        2 => [0.5 0.25; 0.625 0.390625; 1.0 1.0],
        3 => [0.0 0.0; 0.0 0.125; 0.0 0.5],
        4 => [0.0 0.5; 0.0 0.625; 0.0 1.0],
        5 => [1.0 1.0; 1.0625 1.125; 1.25 1.5],
        6 => [1.25 1.5; 1.3125 1.625; 1.5 2.0],
        7 => [0.0 0.0; 0.125 0.015625; 0.5 0.25],
        8 => [0.5 0.25; 0.625 0.390625; 1.0 1.0],
        9 => [0.0 1.0; 0.1875 1.015625; 0.75 1.25],
        10 => [0.75 1.25; 0.9375 1.390625; 1.5 2.0],
        11 => [0.0 1.0; 0.1875 1.015625; 0.75 1.25],
        12 => [0.75 1.25; 0.9375 1.390625; 1.5 2.0],
        13 => [1.0 1.0; 1.0625 1.125; 1.25 1.5],
        14 => [1.25 1.5; 1.3125 1.625; 1.5 2.0],
    )
    @test @expected evaluations k -> Geometry.evaluate(geometry, k, xi) op=approx_array
    jacobians = Dict{Int, Vector{SMatrix{2, 1, Float64, 2}}}(
        1 => [
            SMatrix{2, 1, Float64, 2}(0.5, 0.0),
            SMatrix{2, 1, Float64, 2}(0.5, 0.125),
            SMatrix{2, 1, Float64, 2}(0.5, 0.5),
        ],
        2 => [
            SMatrix{2, 1, Float64, 2}(0.5, 0.5),
            SMatrix{2, 1, Float64, 2}(0.5, 0.625),
            SMatrix{2, 1, Float64, 2}(0.5, 1.0),
        ],
        3 => [
            SMatrix{2, 1, Float64, 2}(0.0, 0.5),
            SMatrix{2, 1, Float64, 2}(0.0, 0.5),
            SMatrix{2, 1, Float64, 2}(0.0, 0.5),
        ],
        4 => [
            SMatrix{2, 1, Float64, 2}(0.0, 0.5),
            SMatrix{2, 1, Float64, 2}(0.0, 0.5),
            SMatrix{2, 1, Float64, 2}(0.0, 0.5),
        ],
        5 => [
            SMatrix{2, 1, Float64, 2}(0.25, 0.5),
            SMatrix{2, 1, Float64, 2}(0.25, 0.5),
            SMatrix{2, 1, Float64, 2}(0.25, 0.5),
        ],
        6 => [
            SMatrix{2, 1, Float64, 2}(0.25, 0.5),
            SMatrix{2, 1, Float64, 2}(0.25, 0.5),
            SMatrix{2, 1, Float64, 2}(0.25, 0.5),
        ],
        7 => [
            SMatrix{2, 1, Float64, 2}(0.5, 0.0),
            SMatrix{2, 1, Float64, 2}(0.5, 0.125),
            SMatrix{2, 1, Float64, 2}(0.5, 0.5),
        ],
        8 => [
            SMatrix{2, 1, Float64, 2}(0.5, 0.5),
            SMatrix{2, 1, Float64, 2}(0.5, 0.625),
            SMatrix{2, 1, Float64, 2}(0.5, 1.0),
        ],
        9 => [
            SMatrix{2, 1, Float64, 2}(0.75, 0.0),
            SMatrix{2, 1, Float64, 2}(0.75, 0.125),
            SMatrix{2, 1, Float64, 2}(0.75, 0.5),
        ],
        10 => [
            SMatrix{2, 1, Float64, 2}(0.75, 0.5),
            SMatrix{2, 1, Float64, 2}(0.75, 0.625),
            SMatrix{2, 1, Float64, 2}(0.75, 1.0),
        ],
        11 => [
            SMatrix{2, 1, Float64, 2}(0.75, 0.0),
            SMatrix{2, 1, Float64, 2}(0.75, 0.125),
            SMatrix{2, 1, Float64, 2}(0.75, 0.5),
        ],
        12 => [
            SMatrix{2, 1, Float64, 2}(0.75, 0.5),
            SMatrix{2, 1, Float64, 2}(0.75, 0.625),
            SMatrix{2, 1, Float64, 2}(0.75, 1.0),
        ],
        13 => [
            SMatrix{2, 1, Float64, 2}(0.25, 0.5),
            SMatrix{2, 1, Float64, 2}(0.25, 0.5),
            SMatrix{2, 1, Float64, 2}(0.25, 0.5),
        ],
        14 => [
            SMatrix{2, 1, Float64, 2}(0.25, 0.5),
            SMatrix{2, 1, Float64, 2}(0.25, 0.5),
            SMatrix{2, 1, Float64, 2}(0.25, 0.5),
        ],
    )
    @test @expected jacobians k -> Geometry.jacobian(geometry, k, xi) op=approx_array
    hessians = Dict{Int, Vector{NTuple{2, SMatrix{1, 1, Float64, 1}}}}(
        1 => [
            (SMatrix{1, 1, Float64, 1}(0.0), SMatrix{1, 1, Float64, 1}(0.5)),
            (SMatrix{1, 1, Float64, 1}(0.0), SMatrix{1, 1, Float64, 1}(0.5)),
            (SMatrix{1, 1, Float64, 1}(0.0), SMatrix{1, 1, Float64, 1}(0.5)),
        ],
        2 => [
            (SMatrix{1, 1, Float64, 1}(0.0), SMatrix{1, 1, Float64, 1}(0.5)),
            (SMatrix{1, 1, Float64, 1}(0.0), SMatrix{1, 1, Float64, 1}(0.5)),
            (SMatrix{1, 1, Float64, 1}(0.0), SMatrix{1, 1, Float64, 1}(0.5)),
        ],
        3 => [
            (SMatrix{1, 1, Float64, 1}(0.0), SMatrix{1, 1, Float64, 1}(0.0)),
            (SMatrix{1, 1, Float64, 1}(0.0), SMatrix{1, 1, Float64, 1}(0.0)),
            (SMatrix{1, 1, Float64, 1}(0.0), SMatrix{1, 1, Float64, 1}(0.0)),
        ],
        4 => [
            (SMatrix{1, 1, Float64, 1}(0.0), SMatrix{1, 1, Float64, 1}(0.0)),
            (SMatrix{1, 1, Float64, 1}(0.0), SMatrix{1, 1, Float64, 1}(0.0)),
            (SMatrix{1, 1, Float64, 1}(0.0), SMatrix{1, 1, Float64, 1}(0.0)),
        ],
        5 => [
            (SMatrix{1, 1, Float64, 1}(0.0), SMatrix{1, 1, Float64, 1}(0.0)),
            (SMatrix{1, 1, Float64, 1}(0.0), SMatrix{1, 1, Float64, 1}(0.0)),
            (SMatrix{1, 1, Float64, 1}(0.0), SMatrix{1, 1, Float64, 1}(0.0)),
        ],
        6 => [
            (SMatrix{1, 1, Float64, 1}(0.0), SMatrix{1, 1, Float64, 1}(0.0)),
            (SMatrix{1, 1, Float64, 1}(0.0), SMatrix{1, 1, Float64, 1}(0.0)),
            (SMatrix{1, 1, Float64, 1}(0.0), SMatrix{1, 1, Float64, 1}(0.0)),
        ],
        7 => [
            (SMatrix{1, 1, Float64, 1}(0.0), SMatrix{1, 1, Float64, 1}(0.5)),
            (SMatrix{1, 1, Float64, 1}(0.0), SMatrix{1, 1, Float64, 1}(0.5)),
            (SMatrix{1, 1, Float64, 1}(0.0), SMatrix{1, 1, Float64, 1}(0.5)),
        ],
        8 => [
            (SMatrix{1, 1, Float64, 1}(0.0), SMatrix{1, 1, Float64, 1}(0.5)),
            (SMatrix{1, 1, Float64, 1}(0.0), SMatrix{1, 1, Float64, 1}(0.5)),
            (SMatrix{1, 1, Float64, 1}(0.0), SMatrix{1, 1, Float64, 1}(0.5)),
        ],
        9 => [
            (SMatrix{1, 1, Float64, 1}(0.0), SMatrix{1, 1, Float64, 1}(0.5)),
            (SMatrix{1, 1, Float64, 1}(0.0), SMatrix{1, 1, Float64, 1}(0.5)),
            (SMatrix{1, 1, Float64, 1}(0.0), SMatrix{1, 1, Float64, 1}(0.5)),
        ],
        10 => [
            (SMatrix{1, 1, Float64, 1}(0.0), SMatrix{1, 1, Float64, 1}(0.5)),
            (SMatrix{1, 1, Float64, 1}(0.0), SMatrix{1, 1, Float64, 1}(0.5)),
            (SMatrix{1, 1, Float64, 1}(0.0), SMatrix{1, 1, Float64, 1}(0.5)),
        ],
        11 => [
            (SMatrix{1, 1, Float64, 1}(0.0), SMatrix{1, 1, Float64, 1}(0.5)),
            (SMatrix{1, 1, Float64, 1}(0.0), SMatrix{1, 1, Float64, 1}(0.5)),
            (SMatrix{1, 1, Float64, 1}(0.0), SMatrix{1, 1, Float64, 1}(0.5)),
        ],
        12 => [
            (SMatrix{1, 1, Float64, 1}(0.0), SMatrix{1, 1, Float64, 1}(0.5)),
            (SMatrix{1, 1, Float64, 1}(0.0), SMatrix{1, 1, Float64, 1}(0.5)),
            (SMatrix{1, 1, Float64, 1}(0.0), SMatrix{1, 1, Float64, 1}(0.5)),
        ],
        13 => [
            (SMatrix{1, 1, Float64, 1}(0.0), SMatrix{1, 1, Float64, 1}(0.0)),
            (SMatrix{1, 1, Float64, 1}(0.0), SMatrix{1, 1, Float64, 1}(0.0)),
            (SMatrix{1, 1, Float64, 1}(0.0), SMatrix{1, 1, Float64, 1}(0.0)),
        ],
        14 => [
            (SMatrix{1, 1, Float64, 1}(0.0), SMatrix{1, 1, Float64, 1}(0.0)),
            (SMatrix{1, 1, Float64, 1}(0.0), SMatrix{1, 1, Float64, 1}(0.0)),
            (SMatrix{1, 1, Float64, 1}(0.0), SMatrix{1, 1, Float64, 1}(0.0)),
        ],
    )
    @test @expected hessians k -> Geometry.hessian(geometry, k, xi) op=approx_hessian

    expected_finite_differences = Dict(element_id => true for element_id in 1:14)
    @test @expected expected_finite_differences k ->
        matches_finite_differences(geometry, k, [(0.2,), (0.7,)])
end

@testset "points that are not tensor-product points" begin
    # The evaluation, Jacobian and Hessian map the points of the skeleton element to points in
    # the parent element. This is only implemented for tensor-product points.
    parent = Geometry.CartesianGeometry((LinRange(0.0, 1.0, 3), LinRange(0.0, 1.0, 3)))
    skeleton = Geometry.SkeletonGeometry(parent)
    xi = Points.PointSet([0.0, 0.5, 1.0])

    @test_throws MethodError Geometry.evaluate(skeleton, 1, xi)
    @test_throws MethodError Geometry.jacobian(skeleton, 1, xi)
    @test_throws MethodError Geometry.hessian(skeleton, 1, xi)
end

############################################################################################
#                                  Unsupported skeletons                                   #
############################################################################################
@testset "skeleton of a 1D geometry" begin
    # The skeleton of a 1D mesh would be a set of points, which is not a geometry.
    parent = Geometry.CartesianGeometry((LinRange(0.0, 1.0, 3),))
    @test_throws ArgumentError Geometry.SkeletonGeometry(parent)
end

end
