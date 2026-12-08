module TensorProductGeometryTests
# suggestion: missing tests for `iteration_order`, for Jacobians of mixed Int/Float factors,
# and for multi-patch factors (`get_lin_num_elements` vs `get_factor_element_ids`).

using Mantis

using StaticArrays
using Test

include("../TestHelpers.jl")

# Comparisons up to rounding. These are functions, instead of anonymous functions at every
# call of `@expected`, so that they are compiled once for every type of argument.
approx_nested(a, b) =
    all(all.(map((u, v) -> isapprox.(u, v; atol=1e-14, rtol=1e-14), a, b)))
approx_factors(a, b) =
    all(map((u, v) -> all(isapprox.(u, v; atol=1e-14, rtol=1e-14)), a, b))

const S22 = SMatrix{2, 2, Float64, 4}(0.0, 0.0, 0.0, 0.0)
const S33 = SMatrix{3, 3, Float64, 9}(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

# Comparison of arrays (of arrays) and of vectors of tuples of matrices up to rounding.
approx_array(a, b) = all(isapprox.(a, b; atol=1e-14, rtol=1e-14))
function approx_hessian(a, b)
    return length(a) == length(b) &&
           all(all(isapprox.(pa, pb; atol=1e-14, rtol=1e-14)) for (pa, pb) in zip(a, b))
end

"""
    interface_elements(geometry, patch_id, local_id, object_dim)

Return the elements on the local object `local_id` of dimension `object_dim` of `patch_id`,
and those on the same object seen from its first neighbouring patch, re-ordered with the
rotation and orientation that the topology reports.
"""
function interface_elements(geometry, patch_id, local_id, object_dim)
    topology = Geometry.get_topology(geometry)
    neighbours = Topology.compute_neighbours(topology, patch_id, local_id, object_dim)
    neighbour_id, neighbour_local_id, rotation, orientation = neighbours[:, 1]
    own = Geometry.get_elements(geometry, patch_id, local_id, object_dim)
    other = Geometry.get_elements(
        geometry, neighbour_id, neighbour_local_id, object_dim, rotation, orientation
    )
    return own, other
end

############################################################################################
#                                   Construction errors                                    #
############################################################################################
@testset "construction errors" begin
    square = Geometry.create_cartesian_box((0.0, 0.0), (1.0, 1.0), (3, 2))
    # Topologies, and hence tensor-product geometries, are at most three-dimensional.
    @test_throws ArgumentError Geometry.TensorProductGeometry((square, square))
    @test_throws ArgumentError Geometry.TensorProductGeometry((
        square, Geometry.create_cartesian_box((0.0, 0.0), (1.0, 1.0), (2, 2))
    ))
end

############################################################################################
#                                            1D                                            #
############################################################################################
@testset "1D" begin
    @testset "single patch, single element" begin
        cg = Geometry.CartesianGeometry(([-1, 1],))
        geometry = Geometry.TensorProductGeometry((cg,))

        @test Geometry.get_manifold_dim(geometry) == 1
        @test Geometry.get_image_dim(geometry) == 1
        @test Geometry.get_num_patches(geometry) == 1
        @test eltype(geometry) == Int
        @test Geometry.get_num_elements(geometry) == 1
        @test Geometry.get_num_elements_per_patch(geometry) == (1,)
        @test TensorProducts.get_num_objects(geometry) == 1

        # Factor information.
        @test Geometry.get_num_geometries(geometry) == 1
        @test all(map(===, Geometry.get_factor_geometries(geometry), (cg,)))
        @test Geometry.get_factor_manifold_dims(geometry) == (1,)
        @test Geometry.get_factor_image_dims(geometry) == (1,)
        @test Geometry.get_factor_num_patches(geometry) == (1,)
        @test Geometry.get_factor_manifold_indices(geometry) == ((1,),)
        @test Geometry.get_factor_image_indices(geometry) == ((1,),)
        @test Geometry.get_factor_num_elements(geometry) == (1,)
        @test Geometry.get_cart_num_elements(geometry) == CartesianIndices((1,))
        @test Geometry.get_lin_num_elements(geometry) == LinearIndices((1,))
        @test Geometry.get_tensor_product(geometry) isa TensorProducts.TensorProduct

        # Topology.
        @test Geometry.get_topology(geometry) === Topology.SINGLE_PATCH_TOPOLOGY_1D

        expected_num_elements = Dict{Int, Int}(1 => 1)
        @test @expected expected_num_elements k -> Geometry.get_num_elements(geometry, k)
        expected_factor_num_elements_per_patch = Dict{Int, NTuple{1, Int}}(1 => (1,))
        @test @expected expected_factor_num_elements_per_patch k ->
            Geometry.get_factor_num_elements(geometry, k)

        expected_patch_ids = Dict{Int, Int}(1 => 1)
        @test @expected expected_patch_ids k -> Geometry.get_patch_id(geometry, k)
        expected_patch_and_local_element_ids = Dict{Int, Tuple{Int, Int}}(1 => (1, 1))
        @test @expected expected_patch_and_local_element_ids k ->
            Geometry.get_patch_and_local_element_id(geometry, k)
        expected_global_element_ids = Dict{Tuple{Int, Int}, Int}((1, 1) => 1)
        @test @expected expected_global_element_ids k ->
            Geometry.get_global_element_id(geometry, k...)
        expected_factor_element_ids = Dict{Int, Tuple{NTuple{1, Int}, Int}}(1 => ((1,), 1))
        @test @expected expected_factor_element_ids k ->
            Geometry.get_factor_element_ids(geometry, k)

        expected_element_lengths = Dict{Int, NTuple{1, Float64}}(1 => (2.0,))
        @test @expected expected_element_lengths k ->
            Geometry.get_element_lengths(geometry, k) op=approx_array
        expected_element_measures = Dict{Int, Float64}(1 => 2.0)
        @test @expected expected_element_measures k ->
            Geometry.get_element_measure(geometry, k) op=approx_array
        expected_element_vertices = Dict{Int, NTuple{1, NTuple{2, Float64}}}(
            1 => ((-1.0, 1.0),)
        )
        @test @expected expected_element_vertices k ->
            Geometry.get_element_vertices(geometry, k) op=approx_nested
        expected_factor_element_lengths = Dict{Int, Tuple}(1 => ((2,),))
        @test @expected expected_factor_element_lengths k ->
            Geometry.get_factor_element_lengths(geometry, k) op=approx_factors

        xi = Points.TensorProductPoints((LinRange(0.0, 1.0, 3),))
        evaluations = Dict{Int, Matrix{Float64}}(1 => [-1.0; 0.0; 1.0;;])
        @test @expected evaluations k -> Geometry.evaluate(geometry, k, xi) op=approx_array
        jacobians = Dict{Int, Vector{SMatrix{1, 1, Float64, 1}}}(
            1 => [
                SMatrix{1, 1, Float64, 1}(2.0),
                SMatrix{1, 1, Float64, 1}(2.0),
                SMatrix{1, 1, Float64, 1}(2.0),
            ],
        )
        @test @expected jacobians k -> Geometry.jacobian(geometry, k, xi) op=approx_array
        hessians = Dict{Int, Vector{NTuple{1, SMatrix{1, 1, Float64, 1}}}}(
            1 => [
                (SMatrix{1, 1, Float64, 1}(0.0),),
                (SMatrix{1, 1, Float64, 1}(0.0),),
                (SMatrix{1, 1, Float64, 1}(0.0),),
            ],
        )
        @test @expected hessians k -> Geometry.hessian(geometry, k, xi) op=approx_hessian

        # Factor evaluations and Jacobians on the factor points of element 1.
        expected_factor_evaluations = ([-1.0; 0.0; 1.0;;],)
        @test all(
            map(
                approx_array,
                Geometry.get_factor_evaluations(geometry, 1, xi),
                expected_factor_evaluations,
            ),
        )
        expected_factor_jacobians = ([
            SMatrix{1, 1, Float64, 1}(2),
            SMatrix{1, 1, Float64, 1}(2),
            SMatrix{1, 1, Float64, 1}(2),
        ],)
        @test all(
            map(
                approx_array,
                Geometry.get_factor_jacobians(geometry, 1, xi),
                expected_factor_jacobians,
            ),
        )
        @test all(
            map(
                ==,
                Geometry.get_factor_evaluation_points(geometry, xi),
                (Points.TensorProductPoints((LinRange(0.0, 1.0, 3),)),),
            ),
        )

        expected_elements = Dict{NTuple{3, Int}, Vector{Int}}(
            (1, 1, 0) => [1], (1, 2, 0) => [1], (1, 1, 1) => [1]
        )
        @test @expected expected_elements k -> Geometry.get_elements(geometry, k...)
        expected_object_factor_num_elements = Dict{NTuple{3, Int}, NTuple{1, Int}}(
            (1, 1, 0) => (0,), (1, 2, 0) => (0,), (1, 1, 1) => (1,)
        )
        @test @expected expected_object_factor_num_elements k ->
            Geometry.get_factor_num_elements(geometry, k...)
    end

    @testset "single patch, Int and Float64 factors" begin
        # The element type of the product is the promotion of those of its factors, and it
        # is the default type of vertex coordinates.
        cg_int = Geometry.CartesianGeometry(([0, 1],))
        cg_float = Geometry.CartesianGeometry(([2.0, 3.0],))
        geometry = Geometry.TensorProductGeometry((cg_int, cg_float))

        @test eltype(cg_int) == Int
        @test eltype(cg_float) == Float64
        @test eltype(geometry) == Float64
        @test eltype(Geometry.TensorProductGeometry((cg_int, cg_int))) == Int
        @test eltype(Geometry.TensorProductGeometry((cg_float, cg_int))) == Float64

        @test Geometry.get_vertex_coordinates(geometry, 1) ==
            ((0.0, 2.0), (1.0, 2.0), (1.0, 3.0), (0.0, 3.0))
        expected_edge_coordinates = Dict(
            1 => ((0.0, 2.0), (0.0, 3.0)),
            2 => ((1.0, 2.0), (1.0, 3.0)),
            3 => ((0.0, 2.0), (1.0, 2.0)),
            4 => ((0.0, 3.0), (1.0, 3.0)),
        )
        @test @expected expected_edge_coordinates k ->
            Geometry.get_edge_coordinates(geometry, 1, k)
    end
end

############################################################################################
#                                            2D                                            #
############################################################################################
@testset "2D" begin
    @testset "two lines" begin
        line_1 = Geometry.create_cartesian_box((0.0,), (1.0,), (10,))
        line_2 = Geometry.create_cartesian_box((2.0,), (1.0,), (10,))
        geometry = Geometry.TensorProductGeometry((line_1, line_2))

        @test Geometry.get_manifold_dim(geometry) == 2
        @test Geometry.get_image_dim(geometry) == 2
        @test Geometry.get_num_patches(geometry) == 1
        @test eltype(geometry) == Float64
        @test Geometry.get_num_elements(geometry) == 100
        @test Geometry.get_num_elements_per_patch(geometry) == (100,)
        @test TensorProducts.get_num_objects(geometry) == 100

        # Factor information.
        @test Geometry.get_num_geometries(geometry) == 2
        @test all(map(===, Geometry.get_factor_geometries(geometry), (line_1, line_2)))
        @test Geometry.get_factor_manifold_dims(geometry) == (1, 1)
        @test Geometry.get_factor_image_dims(geometry) == (1, 1)
        @test Geometry.get_factor_num_patches(geometry) == (1, 1)
        @test Geometry.get_factor_manifold_indices(geometry) == ((1,), (2,))
        @test Geometry.get_factor_image_indices(geometry) == ((1,), (2,))
        @test Geometry.get_factor_num_elements(geometry) == (10, 10)
        @test Geometry.get_cart_num_elements(geometry) == CartesianIndices((10, 10))
        @test Geometry.get_lin_num_elements(geometry) == LinearIndices((10, 10))
        @test Geometry.get_tensor_product(geometry) isa TensorProducts.TensorProduct

        # Topology.
        @test Geometry.get_topology(geometry) === Topology.SINGLE_PATCH_TOPOLOGY_2D

        expected_num_elements = Dict{Int, Int}(1 => 100)
        @test @expected expected_num_elements k -> Geometry.get_num_elements(geometry, k)
        expected_factor_num_elements_per_patch = Dict{Int, NTuple{2, Int}}(1 => (10, 10))
        @test @expected expected_factor_num_elements_per_patch k ->
            Geometry.get_factor_num_elements(geometry, k)

        expected_patch_ids = Dict{Int, Int}(1 => 1, 10 => 1, 11 => 1, 100 => 1)
        @test @expected expected_patch_ids k -> Geometry.get_patch_id(geometry, k)
        expected_patch_and_local_element_ids = Dict{Int, Tuple{Int, Int}}(
            1 => (1, 1), 10 => (1, 10), 11 => (1, 11), 100 => (1, 100)
        )
        @test @expected expected_patch_and_local_element_ids k ->
            Geometry.get_patch_and_local_element_id(geometry, k)
        expected_global_element_ids = Dict{Tuple{Int, Int}, Int}(
            (1, 1) => 1, (1, 10) => 10, (1, 11) => 11, (1, 100) => 100
        )
        @test @expected expected_global_element_ids k ->
            Geometry.get_global_element_id(geometry, k...)
        expected_factor_element_ids = Dict{Int, Tuple{NTuple{2, Int}, Int}}(
            1 => ((1, 1), 1), 10 => ((10, 1), 1), 11 => ((1, 2), 1), 100 => ((10, 10), 1)
        )
        @test @expected expected_factor_element_ids k ->
            Geometry.get_factor_element_ids(geometry, k)

        expected_element_lengths = Dict{Int, NTuple{2, Float64}}(
            1 => (0.1, 0.1), 10 => (0.1, 0.1), 11 => (0.1, 0.1), 100 => (0.1, 0.1)
        )
        @test @expected expected_element_lengths k ->
            Geometry.get_element_lengths(geometry, k) op=approx_array
        expected_element_measures = Dict{Int, Float64}(
            1 => 0.01, 10 => 0.01, 11 => 0.01, 100 => 0.01
        )
        @test @expected expected_element_measures k ->
            Geometry.get_element_measure(geometry, k) op=approx_array
        expected_element_vertices = Dict{Int, NTuple{2, NTuple{2, Float64}}}(
            1 => ((0.0, 0.1), (2.0, 2.1)),
            10 => ((0.9, 1.0), (2.0, 2.1)),
            11 => ((0.0, 0.1), (2.1, 2.2)),
            100 => ((0.9, 1.0), (2.9, 3.0)),
        )
        @test @expected expected_element_vertices k ->
            Geometry.get_element_vertices(geometry, k) op=approx_nested
        expected_factor_element_lengths = Dict{Int, Tuple}(
            1 => ((0.1,), (0.1,)),
            10 => ((0.1,), (0.1,)),
            11 => ((0.1,), (0.1,)),
            100 => ((0.1,), (0.1,)),
        )
        @test @expected expected_factor_element_lengths k ->
            Geometry.get_factor_element_lengths(geometry, k) op=approx_factors

        xi = Points.TensorProductPoints((LinRange(0.0, 1.0, 3), LinRange(0.0, 1.0, 2)))
        evaluations = Dict{Int, Matrix{Float64}}(
            1 => [0.0 2.0; 0.05 2.0; 0.1 2.0; 0.0 2.1; 0.05 2.1; 0.1 2.1],
            10 => [0.9 2.0; 0.95 2.0; 1.0 2.0; 0.9 2.1; 0.95 2.1; 1.0 2.1],
            11 => [0.0 2.1; 0.05 2.1; 0.1 2.1; 0.0 2.2; 0.05 2.2; 0.1 2.2],
            100 => [
                0.9 2.9;
                0.95 2.9;
                1.0 2.9;
                0.9 3.0;
                0.95 3.0;
                1.0 3.0
            ],
        )
        @test @expected evaluations k -> Geometry.evaluate(geometry, k, xi) op=approx_array
        jacobians = Dict{Int, Vector{SMatrix{2, 2, Float64, 4}}}(
            1 => [
                SMatrix{2, 2, Float64, 4}(0.1, 0.0, 0.0, 0.1),
                SMatrix{2, 2, Float64, 4}(0.1, 0.0, 0.0, 0.1),
                SMatrix{2, 2, Float64, 4}(0.1, 0.0, 0.0, 0.1),
                SMatrix{2, 2, Float64, 4}(0.1, 0.0, 0.0, 0.1),
                SMatrix{2, 2, Float64, 4}(0.1, 0.0, 0.0, 0.1),
                SMatrix{2, 2, Float64, 4}(0.1, 0.0, 0.0, 0.1),
            ],
            10 => [
                SMatrix{2, 2, Float64, 4}(0.1, 0.0, 0.0, 0.1),
                SMatrix{2, 2, Float64, 4}(0.1, 0.0, 0.0, 0.1),
                SMatrix{2, 2, Float64, 4}(0.1, 0.0, 0.0, 0.1),
                SMatrix{2, 2, Float64, 4}(0.1, 0.0, 0.0, 0.1),
                SMatrix{2, 2, Float64, 4}(0.1, 0.0, 0.0, 0.1),
                SMatrix{2, 2, Float64, 4}(0.1, 0.0, 0.0, 0.1),
            ],
            11 => [
                SMatrix{2, 2, Float64, 4}(0.1, 0.0, 0.0, 0.1),
                SMatrix{2, 2, Float64, 4}(0.1, 0.0, 0.0, 0.1),
                SMatrix{2, 2, Float64, 4}(0.1, 0.0, 0.0, 0.1),
                SMatrix{2, 2, Float64, 4}(0.1, 0.0, 0.0, 0.1),
                SMatrix{2, 2, Float64, 4}(0.1, 0.0, 0.0, 0.1),
                SMatrix{2, 2, Float64, 4}(0.1, 0.0, 0.0, 0.1),
            ],
            100 => [
                SMatrix{2, 2, Float64, 4}(0.1, 0.0, 0.0, 0.1),
                SMatrix{2, 2, Float64, 4}(0.1, 0.0, 0.0, 0.1),
                SMatrix{2, 2, Float64, 4}(0.1, 0.0, 0.0, 0.1),
                SMatrix{2, 2, Float64, 4}(0.1, 0.0, 0.0, 0.1),
                SMatrix{2, 2, Float64, 4}(0.1, 0.0, 0.0, 0.1),
                SMatrix{2, 2, Float64, 4}(0.1, 0.0, 0.0, 0.1),
            ],
        )
        @test @expected jacobians k -> Geometry.jacobian(geometry, k, xi) op=approx_array
        hessians = Dict{Int, Vector{NTuple{2, SMatrix{2, 2, Float64, 4}}}}(
            1 => [(S22, S22), (S22, S22), (S22, S22), (S22, S22), (S22, S22), (S22, S22)],
            10 => [(S22, S22), (S22, S22), (S22, S22), (S22, S22), (S22, S22), (S22, S22)],
            11 => [(S22, S22), (S22, S22), (S22, S22), (S22, S22), (S22, S22), (S22, S22)],
            100 => [(S22, S22), (S22, S22), (S22, S22), (S22, S22), (S22, S22), (S22, S22)],
        )
        @test @expected hessians k -> Geometry.hessian(geometry, k, xi) op=approx_hessian

        # Factor evaluations and Jacobians on the factor points of element 1.
        expected_factor_evaluations = ([0.0; 0.05; 0.1;;], [2.0; 2.1;;])
        @test all(
            map(
                approx_array,
                Geometry.get_factor_evaluations(geometry, 1, xi),
                expected_factor_evaluations,
            ),
        )
        expected_factor_jacobians = (
            [
                SMatrix{1, 1, Float64, 1}(0.1),
                SMatrix{1, 1, Float64, 1}(0.1),
                SMatrix{1, 1, Float64, 1}(0.1),
            ],
            [
                SMatrix{1, 1, Float64, 1}(0.10000000000000009),
                SMatrix{1, 1, Float64, 1}(0.10000000000000009),
            ],
        )
        @test all(
            map(
                approx_array,
                Geometry.get_factor_jacobians(geometry, 1, xi),
                expected_factor_jacobians,
            ),
        )
        @test all(
            map(
                ==,
                Geometry.get_factor_evaluation_points(geometry, xi),
                (
                    Points.TensorProductPoints((LinRange(0.0, 1.0, 3),)),
                    Points.TensorProductPoints((LinRange(0.0, 1.0, 2),)),
                ),
            ),
        )

        expected_elements = Dict{NTuple{3, Int}, Vector{Int}}(
            (1, 1, 0) => [1],
            (1, 2, 0) => [10],
            (1, 3, 0) => [100],
            (1, 4, 0) => [91],
            (1, 1, 1) => [1, 11, 21, 31, 41, 51, 61, 71, 81, 91],
            (1, 2, 1) => [10, 20, 30, 40, 50, 60, 70, 80, 90, 100],
            (1, 3, 1) => [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
            (1, 4, 1) => [91, 92, 93, 94, 95, 96, 97, 98, 99, 100],
            (1, 1, 2) => [
                1,
                2,
                3,
                4,
                5,
                6,
                7,
                8,
                9,
                10,
                11,
                12,
                13,
                14,
                15,
                16,
                17,
                18,
                19,
                20,
                21,
                22,
                23,
                24,
                25,
                26,
                27,
                28,
                29,
                30,
                31,
                32,
                33,
                34,
                35,
                36,
                37,
                38,
                39,
                40,
                41,
                42,
                43,
                44,
                45,
                46,
                47,
                48,
                49,
                50,
                51,
                52,
                53,
                54,
                55,
                56,
                57,
                58,
                59,
                60,
                61,
                62,
                63,
                64,
                65,
                66,
                67,
                68,
                69,
                70,
                71,
                72,
                73,
                74,
                75,
                76,
                77,
                78,
                79,
                80,
                81,
                82,
                83,
                84,
                85,
                86,
                87,
                88,
                89,
                90,
                91,
                92,
                93,
                94,
                95,
                96,
                97,
                98,
                99,
                100,
            ],
        )
        @test @expected expected_elements k -> Geometry.get_elements(geometry, k...)
        expected_object_factor_num_elements = Dict{NTuple{3, Int}, NTuple{2, Int}}(
            (1, 1, 0) => (0, 0),
            (1, 2, 0) => (0, 0),
            (1, 3, 0) => (0, 0),
            (1, 4, 0) => (0, 0),
            (1, 1, 1) => (0, 10),
            (1, 2, 1) => (0, 10),
            (1, 3, 1) => (10, 0),
            (1, 4, 1) => (10, 0),
            (1, 1, 2) => (10, 10),
        )
        @test @expected expected_object_factor_num_elements k ->
            Geometry.get_factor_num_elements(geometry, k...)

        # Converting to a Cartesian geometry keeps the topology and element numbering.
        cartesian = convert(Geometry.CartesianGeometry, geometry)
        @test Geometry.get_topology(cartesian) === Geometry.get_topology(geometry)
        @test Geometry.get_num_elements_per_patch(cartesian) == (100,)
        expected_cartesian_breakpoints = Dict{Int, Any}(
            1 => (
                [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
                [2.0, 2.1, 2.2, 2.3, 2.4, 2.5, 2.6, 2.7, 2.8, 2.9, 3.0],
            ),
        )
        @test @expected expected_cartesian_breakpoints k ->
            Geometry.get_breakpoints(cartesian, k) op=approx_array
    end

    @testset "cylinder: circle and line" begin
        # A unit circle (a periodic quadratic generalized trigonometric B-spline curve with 4
        # elements), extruded along z through 10 elements. The geometry is a cylinder.
        num_θ_elements = 4
        circle_space = FunctionSpaces.GTBSplineSpace(
            (
                FunctionSpaces.BSplineSpace(
                    Geometry.CartesianGeometry(
                        collect(LinRange(0.0, num_θ_elements, num_θ_elements + 1))
                    ),
                    FunctionSpaces.GeneralizedTrigonometric(2, 2.0 * pi / num_θ_elements),
                    [-1, 1, 1, 1, -1],
                ),
            ),
            [1],
        )
        circle = FunctionSpaces.FEGeometry(
            circle_space, [+1.0 -1.0; +1.0 +1.0; -1.0 +1.0; -1.0 -1.0]
        )
        axis = Geometry.create_cartesian_box((0.0,), (1.0,), (10,))
        geometry = Geometry.TensorProductGeometry((circle, axis))

        @test Geometry.get_manifold_dim(geometry) == 2
        @test Geometry.get_image_dim(geometry) == 3
        @test Geometry.get_num_patches(geometry) == 1
        @test Geometry.get_num_elements(geometry) == 40
        @test Geometry.get_num_elements_per_patch(geometry) == (40,)
        @test TensorProducts.get_num_objects(geometry) == 40

        # Factor information.
        @test Geometry.get_num_geometries(geometry) == 2
        @test all(map(===, Geometry.get_factor_geometries(geometry), (circle, axis)))
        @test Geometry.get_factor_manifold_dims(geometry) == (1, 1)
        @test Geometry.get_factor_image_dims(geometry) == (2, 1)
        @test Geometry.get_factor_num_patches(geometry) == (1, 1)
        @test Geometry.get_factor_manifold_indices(geometry) == ((1,), (2,))
        @test Geometry.get_factor_image_indices(geometry) == ((1, 2), (3,))
        @test Geometry.get_factor_num_elements(geometry) == (4, 10)
        @test Geometry.get_cart_num_elements(geometry) == CartesianIndices((4, 10))
        @test Geometry.get_lin_num_elements(geometry) == LinearIndices((4, 10))
        @test Geometry.get_tensor_product(geometry) isa TensorProducts.TensorProduct

        # Topology.
        @test Geometry.get_topology(geometry) === Topology.SINGLE_PATCH_TOPOLOGY_2D

        expected_num_elements = Dict{Int, Int}(1 => 40)
        @test @expected expected_num_elements k -> Geometry.get_num_elements(geometry, k)
        expected_factor_num_elements_per_patch = Dict{Int, NTuple{2, Int}}(1 => (4, 10))
        @test @expected expected_factor_num_elements_per_patch k ->
            Geometry.get_factor_num_elements(geometry, k)

        expected_patch_ids = Dict{Int, Int}(1 => 1, 2 => 1, 3 => 1, 4 => 1, 5 => 1, 40 => 1)
        @test @expected expected_patch_ids k -> Geometry.get_patch_id(geometry, k)
        expected_patch_and_local_element_ids = Dict{Int, Tuple{Int, Int}}(
            1 => (1, 1), 2 => (1, 2), 3 => (1, 3), 4 => (1, 4), 5 => (1, 5), 40 => (1, 40)
        )
        @test @expected expected_patch_and_local_element_ids k ->
            Geometry.get_patch_and_local_element_id(geometry, k)
        expected_global_element_ids = Dict{Tuple{Int, Int}, Int}(
            (1, 1) => 1, (1, 2) => 2, (1, 3) => 3, (1, 4) => 4, (1, 5) => 5, (1, 40) => 40
        )
        @test @expected expected_global_element_ids k ->
            Geometry.get_global_element_id(geometry, k...)
        expected_factor_element_ids = Dict{Int, Tuple{NTuple{2, Int}, Int}}(
            1 => ((1, 1), 1),
            2 => ((2, 1), 1),
            3 => ((3, 1), 1),
            4 => ((4, 1), 1),
            5 => ((1, 2), 1),
            40 => ((4, 10), 1),
        )
        @test @expected expected_factor_element_ids k ->
            Geometry.get_factor_element_ids(geometry, k)

        expected_element_lengths = Dict{Int, NTuple{2, Float64}}(
            1 => (1.0, 0.1),
            2 => (1.0, 0.1),
            3 => (1.0, 0.1),
            4 => (1.0, 0.1),
            5 => (1.0, 0.1),
            40 => (1.0, 0.09999999999999998),
        )
        @test @expected expected_element_lengths k ->
            Geometry.get_element_lengths(geometry, k) op=approx_array
        expected_element_measures = Dict{Int, Float64}(
            1 => 0.1, 2 => 0.1, 3 => 0.1, 4 => 0.1, 5 => 0.1, 40 => 0.09999999999999998
        )
        @test @expected expected_element_measures k ->
            Geometry.get_element_measure(geometry, k) op=approx_array
        expected_element_vertices = Dict{Int, NTuple{2, NTuple{2, Float64}}}(
            1 => ((0.0, 1.0), (0.0, 0.1)),
            2 => ((1.0, 2.0), (0.0, 0.1)),
            3 => ((2.0, 3.0), (0.0, 0.1)),
            4 => ((3.0, 4.0), (0.0, 0.1)),
            5 => ((0.0, 1.0), (0.1, 0.2)),
            40 => ((3.0, 4.0), (0.9, 1.0)),
        )
        @test @expected expected_element_vertices k ->
            Geometry.get_element_vertices(geometry, k) op=approx_nested
        expected_factor_element_lengths = Dict{Int, Tuple}(
            1 => ((1.0,), (0.1,)),
            2 => ((1.0,), (0.1,)),
            3 => ((1.0,), (0.1,)),
            4 => ((1.0,), (0.1,)),
            5 => ((1.0,), (0.1,)),
            40 => ((1.0,), (0.09999999999999998,)),
        )
        @test @expected expected_factor_element_lengths k ->
            Geometry.get_factor_element_lengths(geometry, k) op=approx_factors

        xi = Points.TensorProductPoints((LinRange(0.0, 1.0, 3), LinRange(0.0, 1.0, 2)))
        evaluations = Dict{Int, Matrix{Float64}}(
            1 => [
                1.0 5.551115123125783e-17 0.0;
                0.7071067811865474 0.7071067811865476 0.0;
                -5.551115123125783e-17 1.0 0.0;
                1.0 5.551115123125783e-17 0.1;
                0.7071067811865474 0.7071067811865476 0.1;
                -5.551115123125783e-17 1.0 0.1
            ],
            2 => [
                -5.551115123125783e-17 1.0 0.0;
                -0.7071067811865476 0.7071067811865474 0.0;
                -1.0 -5.551115123125783e-17 0.0;
                -5.551115123125783e-17 1.0 0.1;
                -0.7071067811865476 0.7071067811865474 0.1;
                -1.0 -5.551115123125783e-17 0.1
            ],
            3 => [
                -1.0 -5.551115123125783e-17 0.0;
                -0.7071067811865474 -0.7071067811865476 0.0;
                5.551115123125783e-17 -1.0 0.0;
                -1.0 -5.551115123125783e-17 0.1;
                -0.7071067811865474 -0.7071067811865476 0.1;
                5.551115123125783e-17 -1.0 0.1
            ],
            4 => [
                5.551115123125783e-17 -1.0 0.0;
                0.7071067811865476 -0.7071067811865474 0.0;
                1.0 5.551115123125783e-17 0.0;
                5.551115123125783e-17 -1.0 0.1;
                0.7071067811865476 -0.7071067811865474 0.1;
                1.0 5.551115123125783e-17 0.1
            ],
            5 => [
                1.0 5.551115123125783e-17 0.1;
                0.7071067811865474 0.7071067811865476 0.1;
                -5.551115123125783e-17 1.0 0.1;
                1.0 5.551115123125783e-17 0.2;
                0.7071067811865474 0.7071067811865476 0.2;
                -5.551115123125783e-17 1.0 0.2
            ],
            40 => [
                5.551115123125783e-17 -1.0 0.9;
                0.7071067811865476 -0.7071067811865474 0.9;
                1.0 5.551115123125783e-17 0.9;
                5.551115123125783e-17 -1.0 1.0;
                0.7071067811865476 -0.7071067811865474 1.0;
                1.0 5.551115123125783e-17 1.0
            ],
        )
        @test @expected evaluations k -> Geometry.evaluate(geometry, k, xi) op=approx_array
        jacobians = Dict{Int, Vector{SMatrix{3, 2, Float64, 6}}}(
            1 => [
                SMatrix{3, 2, Float64, 6}(
                    1.1102230246251565e-16, 1.5707963267948961, 0.0, 0.0, 0.0, 0.1
                ),
                SMatrix{3, 2, Float64, 6}(
                    -1.110720734539592, 1.110720734539591, 0.0, 0.0, 0.0, 0.1
                ),
                SMatrix{3, 2, Float64, 6}(
                    -1.5707963267948966, 1.1102230246251565e-16, 0.0, 0.0, 0.0, 0.1
                ),
                SMatrix{3, 2, Float64, 6}(
                    1.1102230246251565e-16, 1.5707963267948961, 0.0, 0.0, 0.0, 0.1
                ),
                SMatrix{3, 2, Float64, 6}(
                    -1.110720734539592, 1.110720734539591, 0.0, 0.0, 0.0, 0.1
                ),
                SMatrix{3, 2, Float64, 6}(
                    -1.5707963267948966, 1.1102230246251565e-16, 0.0, 0.0, 0.0, 0.1
                ),
            ],
            2 => [
                SMatrix{3, 2, Float64, 6}(
                    -1.5707963267948961, 1.1102230246251565e-16, 0.0, 0.0, 0.0, 0.1
                ),
                SMatrix{3, 2, Float64, 6}(
                    -1.110720734539591, -1.110720734539592, 0.0, 0.0, 0.0, 0.1
                ),
                SMatrix{3, 2, Float64, 6}(
                    -1.1102230246251565e-16, -1.5707963267948966, 0.0, 0.0, 0.0, 0.1
                ),
                SMatrix{3, 2, Float64, 6}(
                    -1.5707963267948961, 1.1102230246251565e-16, 0.0, 0.0, 0.0, 0.1
                ),
                SMatrix{3, 2, Float64, 6}(
                    -1.110720734539591, -1.110720734539592, 0.0, 0.0, 0.0, 0.1
                ),
                SMatrix{3, 2, Float64, 6}(
                    -1.1102230246251565e-16, -1.5707963267948966, 0.0, 0.0, 0.0, 0.1
                ),
            ],
            3 => [
                SMatrix{3, 2, Float64, 6}(
                    -1.1102230246251565e-16, -1.5707963267948961, 0.0, 0.0, 0.0, 0.1
                ),
                SMatrix{3, 2, Float64, 6}(
                    1.110720734539592, -1.110720734539591, 0.0, 0.0, 0.0, 0.1
                ),
                SMatrix{3, 2, Float64, 6}(
                    1.5707963267948966, -1.1102230246251565e-16, 0.0, 0.0, 0.0, 0.1
                ),
                SMatrix{3, 2, Float64, 6}(
                    -1.1102230246251565e-16, -1.5707963267948961, 0.0, 0.0, 0.0, 0.1
                ),
                SMatrix{3, 2, Float64, 6}(
                    1.110720734539592, -1.110720734539591, 0.0, 0.0, 0.0, 0.1
                ),
                SMatrix{3, 2, Float64, 6}(
                    1.5707963267948966, -1.1102230246251565e-16, 0.0, 0.0, 0.0, 0.1
                ),
            ],
            4 => [
                SMatrix{3, 2, Float64, 6}(
                    1.5707963267948961, -1.1102230246251565e-16, 0.0, 0.0, 0.0, 0.1
                ),
                SMatrix{3, 2, Float64, 6}(
                    1.110720734539591, 1.110720734539592, 0.0, 0.0, 0.0, 0.1
                ),
                SMatrix{3, 2, Float64, 6}(
                    1.1102230246251565e-16, 1.5707963267948966, 0.0, 0.0, 0.0, 0.1
                ),
                SMatrix{3, 2, Float64, 6}(
                    1.5707963267948961, -1.1102230246251565e-16, 0.0, 0.0, 0.0, 0.1
                ),
                SMatrix{3, 2, Float64, 6}(
                    1.110720734539591, 1.110720734539592, 0.0, 0.0, 0.0, 0.1
                ),
                SMatrix{3, 2, Float64, 6}(
                    1.1102230246251565e-16, 1.5707963267948966, 0.0, 0.0, 0.0, 0.1
                ),
            ],
            5 => [
                SMatrix{3, 2, Float64, 6}(
                    1.1102230246251565e-16, 1.5707963267948961, 0.0, 0.0, 0.0, 0.1
                ),
                SMatrix{3, 2, Float64, 6}(
                    -1.110720734539592, 1.110720734539591, 0.0, 0.0, 0.0, 0.1
                ),
                SMatrix{3, 2, Float64, 6}(
                    -1.5707963267948966, 1.1102230246251565e-16, 0.0, 0.0, 0.0, 0.1
                ),
                SMatrix{3, 2, Float64, 6}(
                    1.1102230246251565e-16, 1.5707963267948961, 0.0, 0.0, 0.0, 0.1
                ),
                SMatrix{3, 2, Float64, 6}(
                    -1.110720734539592, 1.110720734539591, 0.0, 0.0, 0.0, 0.1
                ),
                SMatrix{3, 2, Float64, 6}(
                    -1.5707963267948966, 1.1102230246251565e-16, 0.0, 0.0, 0.0, 0.1
                ),
            ],
            40 => [
                SMatrix{3, 2, Float64, 6}(
                    1.5707963267948961,
                    -1.1102230246251565e-16,
                    0.0,
                    0.0,
                    0.0,
                    0.09999999999999998,
                ),
                SMatrix{3, 2, Float64, 6}(
                    1.110720734539591,
                    1.110720734539592,
                    0.0,
                    0.0,
                    0.0,
                    0.09999999999999998,
                ),
                SMatrix{3, 2, Float64, 6}(
                    1.1102230246251565e-16,
                    1.5707963267948966,
                    0.0,
                    0.0,
                    0.0,
                    0.09999999999999998,
                ),
                SMatrix{3, 2, Float64, 6}(
                    1.5707963267948961,
                    -1.1102230246251565e-16,
                    0.0,
                    0.0,
                    0.0,
                    0.09999999999999998,
                ),
                SMatrix{3, 2, Float64, 6}(
                    1.110720734539591,
                    1.110720734539592,
                    0.0,
                    0.0,
                    0.0,
                    0.09999999999999998,
                ),
                SMatrix{3, 2, Float64, 6}(
                    1.1102230246251565e-16,
                    1.5707963267948966,
                    0.0,
                    0.0,
                    0.0,
                    0.09999999999999998,
                ),
            ],
        )
        @test @expected jacobians k -> Geometry.jacobian(geometry, k, xi) op=approx_array

        # Unstructured points: the evaluations pair up the coordinates of the factors.
        xi_set = Points.PointSet([0.0, 1.0, 0.5], [0.0, 0.0, 1.0])
        set_evaluations = Dict{Int, Matrix{Float64}}(
            1 => [
                1.0 5.551115123125783e-17 0.0;
                -5.551115123125783e-17 1.0 0.0;
                0.7071067811865474 0.7071067811865476 0.1
            ],
            2 => [
                -5.551115123125783e-17 1.0 0.0;
                -1.0 -5.551115123125783e-17 0.0;
                -0.7071067811865476 0.7071067811865474 0.1
            ],
            3 => [
                -1.0 -5.551115123125783e-17 0.0;
                5.551115123125783e-17 -1.0 0.0;
                -0.7071067811865474 -0.7071067811865476 0.1
            ],
            4 => [
                5.551115123125783e-17 -1.0 0.0;
                1.0 5.551115123125783e-17 0.0;
                0.7071067811865476 -0.7071067811865474 0.1
            ],
            5 => [
                1.0 5.551115123125783e-17 0.1;
                -5.551115123125783e-17 1.0 0.1;
                0.7071067811865474 0.7071067811865476 0.2
            ],
            40 => [
                5.551115123125783e-17 -1.0 0.9;
                1.0 5.551115123125783e-17 0.9;
                0.7071067811865476 -0.7071067811865474 1.0
            ],
        )
        @test @expected set_evaluations k -> Geometry.evaluate(geometry, k, xi_set) op=approx_array
        # issue(non-blocking): these reference Jacobians are the same at every point (ξ = 0,
        # 1 and 0.5), which encodes the `PointSet` Jacobian bug in
        # `TensorProductGeometry.jacobian`.
        set_jacobians = Dict{Int, Vector{SMatrix{3, 2, Float64, 6}}}(
            1 => [
                SMatrix{3, 2, Float64, 6}(
                    1.1102230246251565e-16, 1.5707963267948961, 0.0, 0.0, 0.0, 0.1
                ),
                SMatrix{3, 2, Float64, 6}(
                    1.1102230246251565e-16, 1.5707963267948961, 0.0, 0.0, 0.0, 0.1
                ),
                SMatrix{3, 2, Float64, 6}(
                    1.1102230246251565e-16, 1.5707963267948961, 0.0, 0.0, 0.0, 0.1
                ),
            ],
            2 => [
                SMatrix{3, 2, Float64, 6}(
                    -1.5707963267948961, 1.1102230246251565e-16, 0.0, 0.0, 0.0, 0.1
                ),
                SMatrix{3, 2, Float64, 6}(
                    -1.5707963267948961, 1.1102230246251565e-16, 0.0, 0.0, 0.0, 0.1
                ),
                SMatrix{3, 2, Float64, 6}(
                    -1.5707963267948961, 1.1102230246251565e-16, 0.0, 0.0, 0.0, 0.1
                ),
            ],
            3 => [
                SMatrix{3, 2, Float64, 6}(
                    -1.1102230246251565e-16, -1.5707963267948961, 0.0, 0.0, 0.0, 0.1
                ),
                SMatrix{3, 2, Float64, 6}(
                    -1.1102230246251565e-16, -1.5707963267948961, 0.0, 0.0, 0.0, 0.1
                ),
                SMatrix{3, 2, Float64, 6}(
                    -1.1102230246251565e-16, -1.5707963267948961, 0.0, 0.0, 0.0, 0.1
                ),
            ],
            4 => [
                SMatrix{3, 2, Float64, 6}(
                    1.5707963267948961, -1.1102230246251565e-16, 0.0, 0.0, 0.0, 0.1
                ),
                SMatrix{3, 2, Float64, 6}(
                    1.5707963267948961, -1.1102230246251565e-16, 0.0, 0.0, 0.0, 0.1
                ),
                SMatrix{3, 2, Float64, 6}(
                    1.5707963267948961, -1.1102230246251565e-16, 0.0, 0.0, 0.0, 0.1
                ),
            ],
            5 => [
                SMatrix{3, 2, Float64, 6}(
                    1.1102230246251565e-16, 1.5707963267948961, 0.0, 0.0, 0.0, 0.1
                ),
                SMatrix{3, 2, Float64, 6}(
                    1.1102230246251565e-16, 1.5707963267948961, 0.0, 0.0, 0.0, 0.1
                ),
                SMatrix{3, 2, Float64, 6}(
                    1.1102230246251565e-16, 1.5707963267948961, 0.0, 0.0, 0.0, 0.1
                ),
            ],
            40 => [
                SMatrix{3, 2, Float64, 6}(
                    1.5707963267948961,
                    -1.1102230246251565e-16,
                    0.0,
                    0.0,
                    0.0,
                    0.09999999999999998,
                ),
                SMatrix{3, 2, Float64, 6}(
                    1.5707963267948961,
                    -1.1102230246251565e-16,
                    0.0,
                    0.0,
                    0.0,
                    0.09999999999999998,
                ),
                SMatrix{3, 2, Float64, 6}(
                    1.5707963267948961,
                    -1.1102230246251565e-16,
                    0.0,
                    0.0,
                    0.0,
                    0.09999999999999998,
                ),
            ],
        )
        @test @expected set_jacobians k -> Geometry.jacobian(geometry, k, xi_set) op=approx_array

        # Factor evaluations and Jacobians on the factor points of element 1.
        expected_factor_evaluations = (
            [
                1.0 5.551115123125783e-17;
                0.7071067811865474 0.7071067811865476;
                -5.551115123125783e-17 1.0
            ],
            [0.0; 0.1;;],
        )
        @test all(
            map(
                approx_array,
                Geometry.get_factor_evaluations(geometry, 1, xi),
                expected_factor_evaluations,
            ),
        )
        expected_factor_jacobians = (
            [
                SMatrix{2, 1, Float64, 2}(1.1102230246251565e-16, 1.5707963267948961),
                SMatrix{2, 1, Float64, 2}(-1.110720734539592, 1.110720734539591),
                SMatrix{2, 1, Float64, 2}(-1.5707963267948966, 1.1102230246251565e-16),
            ],
            [SMatrix{1, 1, Float64, 1}(0.1), SMatrix{1, 1, Float64, 1}(0.1)],
        )
        @test all(
            map(
                approx_array,
                Geometry.get_factor_jacobians(geometry, 1, xi),
                expected_factor_jacobians,
            ),
        )
        @test all(
            map(
                ==,
                Geometry.get_factor_evaluation_points(geometry, xi),
                (
                    Points.TensorProductPoints((LinRange(0.0, 1.0, 3),)),
                    Points.TensorProductPoints((LinRange(0.0, 1.0, 2),)),
                ),
            ),
        )

        expected_elements = Dict{NTuple{3, Int}, Vector{Int}}(
            (1, 1, 0) => [1],
            (1, 2, 0) => [4],
            (1, 3, 0) => [40],
            (1, 4, 0) => [37],
            (1, 1, 1) => [1, 5, 9, 13, 17, 21, 25, 29, 33, 37],
            (1, 2, 1) => [4, 8, 12, 16, 20, 24, 28, 32, 36, 40],
            (1, 3, 1) => [1, 2, 3, 4],
            (1, 4, 1) => [37, 38, 39, 40],
            (1, 1, 2) => [
                1,
                2,
                3,
                4,
                5,
                6,
                7,
                8,
                9,
                10,
                11,
                12,
                13,
                14,
                15,
                16,
                17,
                18,
                19,
                20,
                21,
                22,
                23,
                24,
                25,
                26,
                27,
                28,
                29,
                30,
                31,
                32,
                33,
                34,
                35,
                36,
                37,
                38,
                39,
                40,
            ],
        )
        @test @expected expected_elements k -> Geometry.get_elements(geometry, k...)
        expected_object_factor_num_elements = Dict{NTuple{3, Int}, NTuple{2, Int}}(
            (1, 1, 0) => (0, 0),
            (1, 2, 0) => (0, 0),
            (1, 3, 0) => (0, 0),
            (1, 4, 0) => (0, 0),
            (1, 1, 1) => (0, 10),
            (1, 2, 1) => (0, 10),
            (1, 3, 1) => (4, 0),
            (1, 4, 1) => (4, 0),
            (1, 1, 2) => (4, 10),
        )
        @test @expected expected_object_factor_num_elements k ->
            Geometry.get_factor_num_elements(geometry, k...)
        # The points of the cylinder lie on the unit circle.
        @test @expected Dict(
            1 => true, 2 => true, 3 => true, 4 => true, 5 => true, 40 => true
        ) k -> all(
            isapprox.(
                hypot.(eachcol(Geometry.evaluate(geometry, k, xi))[1:2]...),
                1.0,
                atol=1e-14,
            ),
        )

        # The Jacobian at points on the first and last row of elements. The first column is
        # the derivative along the circle and the second the derivative along the axis, which
        # is the length of an axis element (0.1).
        expected_point_jacobians = Dict{Tuple{Int, Float64}, SMatrix{3, 2, Float64, 6}}(
            (1, 0.0) => SMatrix{3, 2, Float64, 6}(0.0, 0.5 * π, 0.0, 0.0, 0.0, 0.1),
            (1, 1.0) => SMatrix{3, 2, Float64, 6}(-0.5 * π, 0.0, 0.0, 0.0, 0.0, 0.1),
            (2, 1.0) => SMatrix{3, 2, Float64, 6}(0.0, -0.5 * π, 0.0, 0.0, 0.0, 0.1),
            (3, 1.0) => SMatrix{3, 2, Float64, 6}(0.5 * π, 0.0, 0.0, 0.0, 0.0, 0.1),
            (4, 1.0) => SMatrix{3, 2, Float64, 6}(0.0, 0.5 * π, 0.0, 0.0, 0.0, 0.1),
            (37, 0.0) => SMatrix{3, 2, Float64, 6}(0.0, 0.5 * π, 0.0, 0.0, 0.0, 0.1),
            (40, 1.0) => SMatrix{3, 2, Float64, 6}(0.0, 0.5 * π, 0.0, 0.0, 0.0, 0.1),
        )
        @test @expected expected_point_jacobians k ->
            Geometry.jacobian(geometry, k[1], Points.TensorProductPoints(([k[2]], [0.0])))[1] op=approx_array
    end

    @testset "chain of two lines and a line" begin
        two_patch_line = Geometry.CartesianGeometry(
            ((collect(0.0:0.5:1.0),), (collect(1.0:0.25:2.0),)),
            Topology.MeshTopology(((1, 2), (2, 3)), Topology.LINE),
        )
        line = Geometry.create_cartesian_box((0.0,), (1.0,), (4,))
        geometry = Geometry.TensorProductGeometry((two_patch_line, line))

        @test Geometry.get_manifold_dim(geometry) == 2
        @test Geometry.get_image_dim(geometry) == 2
        @test Geometry.get_num_patches(geometry) == 2
        @test Geometry.get_num_elements(geometry) == 24
        @test Geometry.get_num_elements_per_patch(geometry) == (8, 16)
        @test TensorProducts.get_num_objects(geometry) == 24

        # Factor information.
        @test Geometry.get_num_geometries(geometry) == 2
        @test all(
            map(===, Geometry.get_factor_geometries(geometry), (two_patch_line, line))
        )
        @test Geometry.get_factor_manifold_dims(geometry) == (1, 1)
        @test Geometry.get_factor_image_dims(geometry) == (1, 1)
        @test Geometry.get_factor_num_patches(geometry) == (2, 1)
        @test Geometry.get_factor_manifold_indices(geometry) == ((1,), (2,))
        @test Geometry.get_factor_image_indices(geometry) == ((1,), (2,))
        @test Geometry.get_factor_num_elements(geometry) == (6, 4)
        @test Geometry.get_cart_num_elements(geometry) == CartesianIndices((6, 4))
        @test Geometry.get_lin_num_elements(geometry) == LinearIndices((6, 4))
        @test Geometry.get_tensor_product(geometry) isa TensorProducts.TensorProduct

        # Topology.
        @test Geometry.get_topology(geometry) == Topology.tensor_product_topology(
            Geometry.get_topology(two_patch_line), Geometry.get_topology(line)
        )
        @test Topology.get_num_patches(Geometry.get_topology(geometry)) == 2
        @test size(Geometry.get_topology(geometry)) == [6, 7, 2]

        expected_num_elements = Dict{Int, Int}(1 => 8, 2 => 16)
        @test @expected expected_num_elements k -> Geometry.get_num_elements(geometry, k)
        expected_factor_num_elements_per_patch = Dict{Int, NTuple{2, Int}}(
            1 => (2, 4), 2 => (4, 4)
        )
        @test @expected expected_factor_num_elements_per_patch k ->
            Geometry.get_factor_num_elements(geometry, k)

        expected_patch_ids = Dict{Int, Int}(1 => 1, 8 => 1, 9 => 2, 24 => 2)
        @test @expected expected_patch_ids k -> Geometry.get_patch_id(geometry, k)
        expected_patch_and_local_element_ids = Dict{Int, Tuple{Int, Int}}(
            1 => (1, 1), 8 => (1, 8), 9 => (2, 1), 24 => (2, 16)
        )
        @test @expected expected_patch_and_local_element_ids k ->
            Geometry.get_patch_and_local_element_id(geometry, k)
        expected_global_element_ids = Dict{Tuple{Int, Int}, Int}(
            (1, 1) => 1, (1, 8) => 8, (2, 1) => 9, (2, 16) => 24
        )
        @test @expected expected_global_element_ids k ->
            Geometry.get_global_element_id(geometry, k...)

        expected_element_lengths = Dict{Int, NTuple{2, Float64}}(
            1 => (0.5, 0.25), 8 => (0.5, 0.25), 9 => (0.25, 0.25), 24 => (0.25, 0.25)
        )
        @test @expected expected_element_lengths k ->
            Geometry.get_element_lengths(geometry, k) op=approx_array
        expected_element_measures = Dict{Int, Float64}(
            1 => 0.125, 8 => 0.125, 9 => 0.0625, 24 => 0.0625
        )
        @test @expected expected_element_measures k ->
            Geometry.get_element_measure(geometry, k) op=approx_array
        expected_element_vertices = Dict{Int, NTuple{2, NTuple{2, Float64}}}(
            1 => ((0.0, 0.5), (0.0, 0.25)),
            8 => ((0.5, 1.0), (0.75, 1.0)),
            9 => ((1.0, 1.25), (0.0, 0.25)),
            24 => ((1.75, 2.0), (0.75, 1.0)),
        )
        @test @expected expected_element_vertices k ->
            Geometry.get_element_vertices(geometry, k) op=approx_nested

        xi = Points.TensorProductPoints((LinRange(0.0, 1.0, 3), LinRange(0.0, 1.0, 2)))
        evaluations = Dict{Int, Matrix{Float64}}(
            1 => [0.0 0.0; 0.25 0.0; 0.5 0.0; 0.0 0.25; 0.25 0.25; 0.5 0.25],
            8 => [0.5 0.75; 0.75 0.75; 1.0 0.75; 0.5 1.0; 0.75 1.0; 1.0 1.0],
            9 => [1.0 0.0; 1.125 0.0; 1.25 0.0; 1.0 0.25; 1.125 0.25; 1.25 0.25],
            24 => [1.75 0.75; 1.875 0.75; 2.0 0.75; 1.75 1.0; 1.875 1.0; 2.0 1.0],
        )
        @test @expected evaluations k -> Geometry.evaluate(geometry, k, xi) op=approx_array
        jacobians = Dict{Int, Vector{SMatrix{2, 2, Float64, 4}}}(
            1 => [
                SMatrix{2, 2, Float64, 4}(0.5, 0.0, 0.0, 0.25),
                SMatrix{2, 2, Float64, 4}(0.5, 0.0, 0.0, 0.25),
                SMatrix{2, 2, Float64, 4}(0.5, 0.0, 0.0, 0.25),
                SMatrix{2, 2, Float64, 4}(0.5, 0.0, 0.0, 0.25),
                SMatrix{2, 2, Float64, 4}(0.5, 0.0, 0.0, 0.25),
                SMatrix{2, 2, Float64, 4}(0.5, 0.0, 0.0, 0.25),
            ],
            8 => [
                SMatrix{2, 2, Float64, 4}(0.5, 0.0, 0.0, 0.25),
                SMatrix{2, 2, Float64, 4}(0.5, 0.0, 0.0, 0.25),
                SMatrix{2, 2, Float64, 4}(0.5, 0.0, 0.0, 0.25),
                SMatrix{2, 2, Float64, 4}(0.5, 0.0, 0.0, 0.25),
                SMatrix{2, 2, Float64, 4}(0.5, 0.0, 0.0, 0.25),
                SMatrix{2, 2, Float64, 4}(0.5, 0.0, 0.0, 0.25),
            ],
            9 => [
                SMatrix{2, 2, Float64, 4}(0.25, 0.0, 0.0, 0.25),
                SMatrix{2, 2, Float64, 4}(0.25, 0.0, 0.0, 0.25),
                SMatrix{2, 2, Float64, 4}(0.25, 0.0, 0.0, 0.25),
                SMatrix{2, 2, Float64, 4}(0.25, 0.0, 0.0, 0.25),
                SMatrix{2, 2, Float64, 4}(0.25, 0.0, 0.0, 0.25),
                SMatrix{2, 2, Float64, 4}(0.25, 0.0, 0.0, 0.25),
            ],
            24 => [
                SMatrix{2, 2, Float64, 4}(0.25, 0.0, 0.0, 0.25),
                SMatrix{2, 2, Float64, 4}(0.25, 0.0, 0.0, 0.25),
                SMatrix{2, 2, Float64, 4}(0.25, 0.0, 0.0, 0.25),
                SMatrix{2, 2, Float64, 4}(0.25, 0.0, 0.0, 0.25),
                SMatrix{2, 2, Float64, 4}(0.25, 0.0, 0.0, 0.25),
                SMatrix{2, 2, Float64, 4}(0.25, 0.0, 0.0, 0.25),
            ],
        )
        @test @expected jacobians k -> Geometry.jacobian(geometry, k, xi) op=approx_array
        hessians = Dict{Int, Vector{NTuple{2, SMatrix{2, 2, Float64, 4}}}}(
            1 => [(S22, S22), (S22, S22), (S22, S22), (S22, S22), (S22, S22), (S22, S22)],
            8 => [(S22, S22), (S22, S22), (S22, S22), (S22, S22), (S22, S22), (S22, S22)],
            9 => [(S22, S22), (S22, S22), (S22, S22), (S22, S22), (S22, S22), (S22, S22)],
            24 => [(S22, S22), (S22, S22), (S22, S22), (S22, S22), (S22, S22), (S22, S22)],
        )
        @test @expected hessians k -> Geometry.hessian(geometry, k, xi) op=approx_hessian

        # Factor evaluations and Jacobians on the factor points of element 1.
        expected_factor_evaluations = ([0.0; 0.25; 0.5;;], [0.0; 0.25;;])
        @test all(
            map(
                approx_array,
                Geometry.get_factor_evaluations(geometry, 1, xi),
                expected_factor_evaluations,
            ),
        )
        expected_factor_jacobians = (
            [
                SMatrix{1, 1, Float64, 1}(0.5),
                SMatrix{1, 1, Float64, 1}(0.5),
                SMatrix{1, 1, Float64, 1}(0.5),
            ],
            [SMatrix{1, 1, Float64, 1}(0.25), SMatrix{1, 1, Float64, 1}(0.25)],
        )
        @test all(
            map(
                approx_array,
                Geometry.get_factor_jacobians(geometry, 1, xi),
                expected_factor_jacobians,
            ),
        )
        @test all(
            map(
                ==,
                Geometry.get_factor_evaluation_points(geometry, xi),
                (
                    Points.TensorProductPoints((LinRange(0.0, 1.0, 3),)),
                    Points.TensorProductPoints((LinRange(0.0, 1.0, 2),)),
                ),
            ),
        )

        expected_elements = Dict{NTuple{3, Int}, Vector{Int}}(
            (1, 1, 0) => [1],
            (1, 2, 0) => [2],
            (1, 3, 0) => [8],
            (1, 4, 0) => [7],
            (1, 1, 1) => [1, 3, 5, 7],
            (1, 2, 1) => [2, 4, 6, 8],
            (1, 3, 1) => [1, 2],
            (1, 4, 1) => [7, 8],
            (1, 1, 2) => [1, 2, 3, 4, 5, 6, 7, 8],
            (2, 1, 0) => [9],
            (2, 2, 0) => [12],
            (2, 3, 0) => [24],
            (2, 4, 0) => [21],
            (2, 1, 1) => [9, 13, 17, 21],
            (2, 2, 1) => [12, 16, 20, 24],
            (2, 3, 1) => [9, 10, 11, 12],
            (2, 4, 1) => [21, 22, 23, 24],
            (2, 1, 2) => [9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24],
        )
        @test @expected expected_elements k -> Geometry.get_elements(geometry, k...)
        expected_object_factor_num_elements = Dict{NTuple{3, Int}, NTuple{2, Int}}(
            (1, 1, 0) => (0, 0),
            (1, 2, 0) => (0, 0),
            (1, 3, 0) => (0, 0),
            (1, 4, 0) => (0, 0),
            (1, 1, 1) => (0, 4),
            (1, 2, 1) => (0, 4),
            (1, 3, 1) => (2, 0),
            (1, 4, 1) => (2, 0),
            (1, 1, 2) => (2, 4),
            (2, 1, 0) => (0, 0),
            (2, 2, 0) => (0, 0),
            (2, 3, 0) => (0, 0),
            (2, 4, 0) => (0, 0),
            (2, 1, 1) => (0, 4),
            (2, 2, 1) => (0, 4),
            (2, 3, 1) => (4, 0),
            (2, 4, 1) => (4, 0),
            (2, 1, 2) => (4, 4),
        )
        @test @expected expected_object_factor_num_elements k ->
            Geometry.get_factor_num_elements(geometry, k...)

        # Converting to a Cartesian geometry keeps the topology and element numbering.
        cartesian = convert(Geometry.CartesianGeometry, geometry)
        @test Geometry.get_topology(cartesian) === Geometry.get_topology(geometry)
        @test Geometry.get_num_elements_per_patch(cartesian) == (8, 16)
        expected_cartesian_breakpoints = Dict{Int, Any}(
            1 => ([0.0, 0.5, 1.0], [0.0, 0.25, 0.5, 0.75, 1.0]),
            2 => ([1.0, 1.25, 1.5, 1.75, 2.0], [0.0, 0.25, 0.5, 0.75, 1.0]),
        )
        @test @expected expected_cartesian_breakpoints k ->
            Geometry.get_breakpoints(cartesian, k)

        # The elements on both sides of an interface, with the second set ordered by the
        # reported rotation and orientation, are the same elements of the mesh.
        expected_interface_elements = Dict{NTuple{3, Int}, Tuple{Vector{Int}, Vector{Int}}}(
            (1, 2, 1) => ([2, 4, 6, 8], [9, 13, 17, 21])
        )
        @test @expected expected_interface_elements k -> interface_elements(geometry, k...)
        @test @expected expected_interface_elements k -> interface_elements(cartesian, k...)
    end

    @testset "line and a chain of two lines" begin
        two_patch_line = Geometry.CartesianGeometry(
            ((collect(0.0:0.5:1.0),), (collect(1.0:0.25:2.0),)),
            Topology.MeshTopology(((1, 2), (2, 3)), Topology.LINE),
        )
        line = Geometry.create_cartesian_box((0.0,), (1.0,), (4,))
        geometry = Geometry.TensorProductGeometry((line, two_patch_line))

        @test Geometry.get_manifold_dim(geometry) == 2
        @test Geometry.get_image_dim(geometry) == 2
        @test Geometry.get_num_patches(geometry) == 2
        @test Geometry.get_num_elements(geometry) == 24
        @test Geometry.get_num_elements_per_patch(geometry) == (8, 16)
        @test TensorProducts.get_num_objects(geometry) == 24

        # Factor information.
        @test Geometry.get_num_geometries(geometry) == 2
        @test all(
            map(===, Geometry.get_factor_geometries(geometry), (line, two_patch_line))
        )
        @test Geometry.get_factor_manifold_dims(geometry) == (1, 1)
        @test Geometry.get_factor_image_dims(geometry) == (1, 1)
        @test Geometry.get_factor_num_patches(geometry) == (1, 2)
        @test Geometry.get_factor_manifold_indices(geometry) == ((1,), (2,))
        @test Geometry.get_factor_image_indices(geometry) == ((1,), (2,))
        @test Geometry.get_factor_num_elements(geometry) == (4, 6)
        @test Geometry.get_cart_num_elements(geometry) == CartesianIndices((4, 6))
        @test Geometry.get_lin_num_elements(geometry) == LinearIndices((4, 6))
        @test Geometry.get_tensor_product(geometry) isa TensorProducts.TensorProduct

        # Topology.
        @test Geometry.get_topology(geometry) == Topology.tensor_product_topology(
            Geometry.get_topology(line), Geometry.get_topology(two_patch_line)
        )
        @test Topology.get_num_patches(Geometry.get_topology(geometry)) == 2
        @test size(Geometry.get_topology(geometry)) == [6, 7, 2]

        expected_num_elements = Dict{Int, Int}(1 => 8, 2 => 16)
        @test @expected expected_num_elements k -> Geometry.get_num_elements(geometry, k)
        expected_factor_num_elements_per_patch = Dict{Int, NTuple{2, Int}}(
            1 => (4, 2), 2 => (4, 4)
        )
        @test @expected expected_factor_num_elements_per_patch k ->
            Geometry.get_factor_num_elements(geometry, k)

        expected_patch_ids = Dict{Int, Int}(1 => 1, 8 => 1, 9 => 2, 24 => 2)
        @test @expected expected_patch_ids k -> Geometry.get_patch_id(geometry, k)
        expected_patch_and_local_element_ids = Dict{Int, Tuple{Int, Int}}(
            1 => (1, 1), 8 => (1, 8), 9 => (2, 1), 24 => (2, 16)
        )
        @test @expected expected_patch_and_local_element_ids k ->
            Geometry.get_patch_and_local_element_id(geometry, k)
        expected_global_element_ids = Dict{Tuple{Int, Int}, Int}(
            (1, 1) => 1, (1, 8) => 8, (2, 1) => 9, (2, 16) => 24
        )
        @test @expected expected_global_element_ids k ->
            Geometry.get_global_element_id(geometry, k...)

        expected_element_lengths = Dict{Int, NTuple{2, Float64}}(
            1 => (0.25, 0.5), 8 => (0.25, 0.5), 9 => (0.25, 0.25), 24 => (0.25, 0.25)
        )
        @test @expected expected_element_lengths k ->
            Geometry.get_element_lengths(geometry, k) op=approx_array
        expected_element_measures = Dict{Int, Float64}(
            1 => 0.125, 8 => 0.125, 9 => 0.0625, 24 => 0.0625
        )
        @test @expected expected_element_measures k ->
            Geometry.get_element_measure(geometry, k) op=approx_array
        expected_element_vertices = Dict{Int, NTuple{2, NTuple{2, Float64}}}(
            1 => ((0.0, 0.25), (0.0, 0.5)),
            8 => ((0.75, 1.0), (0.5, 1.0)),
            9 => ((0.0, 0.25), (1.0, 1.25)),
            24 => ((0.75, 1.0), (1.75, 2.0)),
        )
        @test @expected expected_element_vertices k ->
            Geometry.get_element_vertices(geometry, k) op=approx_nested

        xi = Points.TensorProductPoints((LinRange(0.0, 1.0, 3), LinRange(0.0, 1.0, 2)))
        evaluations = Dict{Int, Matrix{Float64}}(
            1 => [0.0 0.0; 0.125 0.0; 0.25 0.0; 0.0 0.5; 0.125 0.5; 0.25 0.5],
            8 => [0.75 0.5; 0.875 0.5; 1.0 0.5; 0.75 1.0; 0.875 1.0; 1.0 1.0],
            9 => [0.0 1.0; 0.125 1.0; 0.25 1.0; 0.0 1.25; 0.125 1.25; 0.25 1.25],
            24 => [0.75 1.75; 0.875 1.75; 1.0 1.75; 0.75 2.0; 0.875 2.0; 1.0 2.0],
        )
        @test @expected evaluations k -> Geometry.evaluate(geometry, k, xi) op=approx_array
        jacobians = Dict{Int, Vector{SMatrix{2, 2, Float64, 4}}}(
            1 => [
                SMatrix{2, 2, Float64, 4}(0.25, 0.0, 0.0, 0.5),
                SMatrix{2, 2, Float64, 4}(0.25, 0.0, 0.0, 0.5),
                SMatrix{2, 2, Float64, 4}(0.25, 0.0, 0.0, 0.5),
                SMatrix{2, 2, Float64, 4}(0.25, 0.0, 0.0, 0.5),
                SMatrix{2, 2, Float64, 4}(0.25, 0.0, 0.0, 0.5),
                SMatrix{2, 2, Float64, 4}(0.25, 0.0, 0.0, 0.5),
            ],
            8 => [
                SMatrix{2, 2, Float64, 4}(0.25, 0.0, 0.0, 0.5),
                SMatrix{2, 2, Float64, 4}(0.25, 0.0, 0.0, 0.5),
                SMatrix{2, 2, Float64, 4}(0.25, 0.0, 0.0, 0.5),
                SMatrix{2, 2, Float64, 4}(0.25, 0.0, 0.0, 0.5),
                SMatrix{2, 2, Float64, 4}(0.25, 0.0, 0.0, 0.5),
                SMatrix{2, 2, Float64, 4}(0.25, 0.0, 0.0, 0.5),
            ],
            9 => [
                SMatrix{2, 2, Float64, 4}(0.25, 0.0, 0.0, 0.25),
                SMatrix{2, 2, Float64, 4}(0.25, 0.0, 0.0, 0.25),
                SMatrix{2, 2, Float64, 4}(0.25, 0.0, 0.0, 0.25),
                SMatrix{2, 2, Float64, 4}(0.25, 0.0, 0.0, 0.25),
                SMatrix{2, 2, Float64, 4}(0.25, 0.0, 0.0, 0.25),
                SMatrix{2, 2, Float64, 4}(0.25, 0.0, 0.0, 0.25),
            ],
            24 => [
                SMatrix{2, 2, Float64, 4}(0.25, 0.0, 0.0, 0.25),
                SMatrix{2, 2, Float64, 4}(0.25, 0.0, 0.0, 0.25),
                SMatrix{2, 2, Float64, 4}(0.25, 0.0, 0.0, 0.25),
                SMatrix{2, 2, Float64, 4}(0.25, 0.0, 0.0, 0.25),
                SMatrix{2, 2, Float64, 4}(0.25, 0.0, 0.0, 0.25),
                SMatrix{2, 2, Float64, 4}(0.25, 0.0, 0.0, 0.25),
            ],
        )
        @test @expected jacobians k -> Geometry.jacobian(geometry, k, xi) op=approx_array
        hessians = Dict{Int, Vector{NTuple{2, SMatrix{2, 2, Float64, 4}}}}(
            1 => [(S22, S22), (S22, S22), (S22, S22), (S22, S22), (S22, S22), (S22, S22)],
            8 => [(S22, S22), (S22, S22), (S22, S22), (S22, S22), (S22, S22), (S22, S22)],
            9 => [(S22, S22), (S22, S22), (S22, S22), (S22, S22), (S22, S22), (S22, S22)],
            24 => [(S22, S22), (S22, S22), (S22, S22), (S22, S22), (S22, S22), (S22, S22)],
        )
        @test @expected hessians k -> Geometry.hessian(geometry, k, xi) op=approx_hessian

        # Factor evaluations and Jacobians on the factor points of element 1.
        expected_factor_evaluations = ([0.0; 0.125; 0.25;;], [0.0; 0.5;;])
        @test all(
            map(
                approx_array,
                Geometry.get_factor_evaluations(geometry, 1, xi),
                expected_factor_evaluations,
            ),
        )
        expected_factor_jacobians = (
            [
                SMatrix{1, 1, Float64, 1}(0.25),
                SMatrix{1, 1, Float64, 1}(0.25),
                SMatrix{1, 1, Float64, 1}(0.25),
            ],
            [SMatrix{1, 1, Float64, 1}(0.5), SMatrix{1, 1, Float64, 1}(0.5)],
        )
        @test all(
            map(
                approx_array,
                Geometry.get_factor_jacobians(geometry, 1, xi),
                expected_factor_jacobians,
            ),
        )
        @test all(
            map(
                ==,
                Geometry.get_factor_evaluation_points(geometry, xi),
                (
                    Points.TensorProductPoints((LinRange(0.0, 1.0, 3),)),
                    Points.TensorProductPoints((LinRange(0.0, 1.0, 2),)),
                ),
            ),
        )

        expected_elements = Dict{NTuple{3, Int}, Vector{Int}}(
            (1, 1, 0) => [1],
            (1, 2, 0) => [4],
            (1, 3, 0) => [8],
            (1, 4, 0) => [5],
            (1, 1, 1) => [1, 5],
            (1, 2, 1) => [4, 8],
            (1, 3, 1) => [1, 2, 3, 4],
            (1, 4, 1) => [5, 6, 7, 8],
            (1, 1, 2) => [1, 2, 3, 4, 5, 6, 7, 8],
            (2, 1, 0) => [9],
            (2, 2, 0) => [12],
            (2, 3, 0) => [24],
            (2, 4, 0) => [21],
            (2, 1, 1) => [9, 13, 17, 21],
            (2, 2, 1) => [12, 16, 20, 24],
            (2, 3, 1) => [9, 10, 11, 12],
            (2, 4, 1) => [21, 22, 23, 24],
            (2, 1, 2) => [9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24],
        )
        @test @expected expected_elements k -> Geometry.get_elements(geometry, k...)
        expected_object_factor_num_elements = Dict{NTuple{3, Int}, NTuple{2, Int}}(
            (1, 1, 0) => (0, 0),
            (1, 2, 0) => (0, 0),
            (1, 3, 0) => (0, 0),
            (1, 4, 0) => (0, 0),
            (1, 1, 1) => (0, 2),
            (1, 2, 1) => (0, 2),
            (1, 3, 1) => (4, 0),
            (1, 4, 1) => (4, 0),
            (1, 1, 2) => (4, 2),
            (2, 1, 0) => (0, 0),
            (2, 2, 0) => (0, 0),
            (2, 3, 0) => (0, 0),
            (2, 4, 0) => (0, 0),
            (2, 1, 1) => (0, 4),
            (2, 2, 1) => (0, 4),
            (2, 3, 1) => (4, 0),
            (2, 4, 1) => (4, 0),
            (2, 1, 2) => (4, 4),
        )
        @test @expected expected_object_factor_num_elements k ->
            Geometry.get_factor_num_elements(geometry, k...)

        # Converting to a Cartesian geometry keeps the topology and element numbering.
        cartesian = convert(Geometry.CartesianGeometry, geometry)
        @test Geometry.get_topology(cartesian) === Geometry.get_topology(geometry)
        @test Geometry.get_num_elements_per_patch(cartesian) == (8, 16)
        expected_cartesian_breakpoints = Dict{Int, Any}(
            1 => ([0.0, 0.25, 0.5, 0.75, 1.0], [0.0, 0.5, 1.0]),
            2 => ([0.0, 0.25, 0.5, 0.75, 1.0], [1.0, 1.25, 1.5, 1.75, 2.0]),
        )
        @test @expected expected_cartesian_breakpoints k ->
            Geometry.get_breakpoints(cartesian, k)

        # The elements on both sides of an interface, with the second set ordered by the
        # reported rotation and orientation, are the same elements of the mesh.
        expected_interface_elements = Dict{NTuple{3, Int}, Tuple{Vector{Int}, Vector{Int}}}(
            (1, 4, 1) => ([5, 6, 7, 8], [9, 10, 11, 12])
        )
        @test @expected expected_interface_elements k -> interface_elements(geometry, k...)
        @test @expected expected_interface_elements k -> interface_elements(cartesian, k...)
    end
end

############################################################################################
#                                            3D                                            #
############################################################################################
@testset "3D" begin
    @testset "single patch: square and line" begin
        square = Geometry.create_cartesian_box((0.0, 0.0), (1.0, 1.0), (3, 2))
        line = Geometry.create_cartesian_box((0.0,), (1.0,), (4,))
        geometry = Geometry.TensorProductGeometry((square, line))

        @test Geometry.get_manifold_dim(geometry) == 3
        @test Geometry.get_image_dim(geometry) == 3
        @test Geometry.get_num_patches(geometry) == 1
        @test Geometry.get_num_elements(geometry) == 24
        @test Geometry.get_num_elements_per_patch(geometry) == (24,)
        @test TensorProducts.get_num_objects(geometry) == 24

        # Factor information.
        @test Geometry.get_num_geometries(geometry) == 2
        @test all(map(===, Geometry.get_factor_geometries(geometry), (square, line)))
        @test Geometry.get_factor_manifold_dims(geometry) == (2, 1)
        @test Geometry.get_factor_image_dims(geometry) == (2, 1)
        @test Geometry.get_factor_num_patches(geometry) == (1, 1)
        @test Geometry.get_factor_manifold_indices(geometry) == ((1, 2), (3,))
        @test Geometry.get_factor_image_indices(geometry) == ((1, 2), (3,))
        @test Geometry.get_factor_num_elements(geometry) == (6, 4)
        @test Geometry.get_cart_num_elements(geometry) == CartesianIndices((6, 4))
        @test Geometry.get_lin_num_elements(geometry) == LinearIndices((6, 4))
        @test Geometry.get_tensor_product(geometry) isa TensorProducts.TensorProduct

        # Topology.
        @test Geometry.get_topology(geometry) === Topology.SINGLE_PATCH_TOPOLOGY_3D

        expected_num_elements = Dict{Int, Int}(1 => 24)
        @test @expected expected_num_elements k -> Geometry.get_num_elements(geometry, k)
        expected_factor_num_elements_per_patch = Dict{Int, NTuple{3, Int}}(1 => (3, 2, 4))
        @test @expected expected_factor_num_elements_per_patch k ->
            Geometry.get_factor_num_elements(geometry, k)

        expected_patch_ids = Dict{Int, Int}(1 => 1, 3 => 1, 4 => 1, 6 => 1, 7 => 1, 24 => 1)
        @test @expected expected_patch_ids k -> Geometry.get_patch_id(geometry, k)
        expected_patch_and_local_element_ids = Dict{Int, Tuple{Int, Int}}(
            1 => (1, 1), 3 => (1, 3), 4 => (1, 4), 6 => (1, 6), 7 => (1, 7), 24 => (1, 24)
        )
        @test @expected expected_patch_and_local_element_ids k ->
            Geometry.get_patch_and_local_element_id(geometry, k)
        expected_global_element_ids = Dict{Tuple{Int, Int}, Int}(
            (1, 1) => 1, (1, 3) => 3, (1, 4) => 4, (1, 6) => 6, (1, 7) => 7, (1, 24) => 24
        )
        @test @expected expected_global_element_ids k ->
            Geometry.get_global_element_id(geometry, k...)
        expected_factor_element_ids = Dict{Int, Tuple{NTuple{2, Int}, Int}}(
            1 => ((1, 1), 1),
            3 => ((3, 1), 1),
            4 => ((4, 1), 1),
            6 => ((6, 1), 1),
            7 => ((1, 2), 1),
            24 => ((6, 4), 1),
        )
        @test @expected expected_factor_element_ids k ->
            Geometry.get_factor_element_ids(geometry, k)

        expected_element_lengths = Dict{Int, NTuple{3, Float64}}(
            1 => (0.3333333333333333, 0.5, 0.25),
            3 => (0.33333333333333337, 0.5, 0.25),
            4 => (0.3333333333333333, 0.5, 0.25),
            6 => (0.33333333333333337, 0.5, 0.25),
            7 => (0.3333333333333333, 0.5, 0.25),
            24 => (0.33333333333333337, 0.5, 0.25),
        )
        @test @expected expected_element_lengths k ->
            Geometry.get_element_lengths(geometry, k) op=approx_array
        expected_element_measures = Dict{Int, Float64}(
            1 => 0.041666666666666664,
            3 => 0.04166666666666667,
            4 => 0.041666666666666664,
            6 => 0.04166666666666667,
            7 => 0.041666666666666664,
            24 => 0.04166666666666667,
        )
        @test @expected expected_element_measures k ->
            Geometry.get_element_measure(geometry, k) op=approx_array
        expected_element_vertices = Dict{Int, NTuple{3, NTuple{2, Float64}}}(
            1 => ((0.0, 0.3333333333333333), (0.0, 0.5), (0.0, 0.25)),
            3 => ((0.6666666666666666, 1.0), (0.0, 0.5), (0.0, 0.25)),
            4 => ((0.0, 0.3333333333333333), (0.5, 1.0), (0.0, 0.25)),
            6 => ((0.6666666666666666, 1.0), (0.5, 1.0), (0.0, 0.25)),
            7 => ((0.0, 0.3333333333333333), (0.0, 0.5), (0.25, 0.5)),
            24 => ((0.6666666666666666, 1.0), (0.5, 1.0), (0.75, 1.0)),
        )
        @test @expected expected_element_vertices k ->
            Geometry.get_element_vertices(geometry, k) op=approx_nested
        expected_factor_element_lengths = Dict{Int, Tuple}(
            1 => ((0.3333333333333333, 0.5), (0.25,)),
            3 => ((0.33333333333333337, 0.5), (0.25,)),
            4 => ((0.3333333333333333, 0.5), (0.25,)),
            6 => ((0.33333333333333337, 0.5), (0.25,)),
            7 => ((0.3333333333333333, 0.5), (0.25,)),
            24 => ((0.33333333333333337, 0.5), (0.25,)),
        )
        @test @expected expected_factor_element_lengths k ->
            Geometry.get_factor_element_lengths(geometry, k) op=approx_factors

        xi = Points.TensorProductPoints((
            LinRange(0.0, 1.0, 3), LinRange(0.0, 1.0, 2), LinRange(0.0, 1.0, 2)
        ))
        evaluations = Dict{Int, Matrix{Float64}}(
            1 => [
                0.0 0.0 0.0;
                0.16666666666666666 0.0 0.0;
                0.3333333333333333 0.0 0.0;
                0.0 0.5 0.0;
                0.16666666666666666 0.5 0.0;
                0.3333333333333333 0.5 0.0;
                0.0 0.0 0.25;
                0.16666666666666666 0.0 0.25;
                0.3333333333333333 0.0 0.25;
                0.0 0.5 0.25;
                0.16666666666666666 0.5 0.25;
                0.3333333333333333 0.5 0.25
            ],
            3 => [
                0.6666666666666666 0.0 0.0;
                0.8333333333333333 0.0 0.0;
                1.0 0.0 0.0;
                0.6666666666666666 0.5 0.0;
                0.8333333333333333 0.5 0.0;
                1.0 0.5 0.0;
                0.6666666666666666 0.0 0.25;
                0.8333333333333333 0.0 0.25;
                1.0 0.0 0.25;
                0.6666666666666666 0.5 0.25;
                0.8333333333333333 0.5 0.25;
                1.0 0.5 0.25
            ],
            4 => [
                0.0 0.5 0.0;
                0.16666666666666666 0.5 0.0;
                0.3333333333333333 0.5 0.0;
                0.0 1.0 0.0;
                0.16666666666666666 1.0 0.0;
                0.3333333333333333 1.0 0.0;
                0.0 0.5 0.25;
                0.16666666666666666 0.5 0.25;
                0.3333333333333333 0.5 0.25;
                0.0 1.0 0.25;
                0.16666666666666666 1.0 0.25;
                0.3333333333333333 1.0 0.25
            ],
            6 => [
                0.6666666666666666 0.5 0.0;
                0.8333333333333333 0.5 0.0;
                1.0 0.5 0.0;
                0.6666666666666666 1.0 0.0;
                0.8333333333333333 1.0 0.0;
                1.0 1.0 0.0;
                0.6666666666666666 0.5 0.25;
                0.8333333333333333 0.5 0.25;
                1.0 0.5 0.25;
                0.6666666666666666 1.0 0.25;
                0.8333333333333333 1.0 0.25;
                1.0 1.0 0.25
            ],
            7 => [
                0.0 0.0 0.25;
                0.16666666666666666 0.0 0.25;
                0.3333333333333333 0.0 0.25;
                0.0 0.5 0.25;
                0.16666666666666666 0.5 0.25;
                0.3333333333333333 0.5 0.25;
                0.0 0.0 0.5;
                0.16666666666666666 0.0 0.5;
                0.3333333333333333 0.0 0.5;
                0.0 0.5 0.5;
                0.16666666666666666 0.5 0.5;
                0.3333333333333333 0.5 0.5
            ],
            24 => [
                0.6666666666666666 0.5 0.75;
                0.8333333333333333 0.5 0.75;
                1.0 0.5 0.75;
                0.6666666666666666 1.0 0.75;
                0.8333333333333333 1.0 0.75;
                1.0 1.0 0.75;
                0.6666666666666666 0.5 1.0;
                0.8333333333333333 0.5 1.0;
                1.0 0.5 1.0;
                0.6666666666666666 1.0 1.0;
                0.8333333333333333 1.0 1.0;
                1.0 1.0 1.0
            ],
        )
        @test @expected evaluations k -> Geometry.evaluate(geometry, k, xi) op=approx_array
        jacobians = Dict{Int, Vector{SMatrix{3, 3, Float64, 9}}}(
            1 => [
                SMatrix{3, 3, Float64, 9}(
                    0.3333333333333333, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.25
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.3333333333333333, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.25
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.3333333333333333, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.25
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.3333333333333333, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.25
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.3333333333333333, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.25
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.3333333333333333, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.25
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.3333333333333333, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.25
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.3333333333333333, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.25
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.3333333333333333, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.25
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.3333333333333333, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.25
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.3333333333333333, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.25
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.3333333333333333, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.25
                ),
            ],
            3 => [
                SMatrix{3, 3, Float64, 9}(
                    0.33333333333333337, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.25
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.33333333333333337, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.25
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.33333333333333337, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.25
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.33333333333333337, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.25
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.33333333333333337, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.25
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.33333333333333337, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.25
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.33333333333333337, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.25
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.33333333333333337, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.25
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.33333333333333337, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.25
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.33333333333333337, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.25
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.33333333333333337, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.25
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.33333333333333337, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.25
                ),
            ],
            4 => [
                SMatrix{3, 3, Float64, 9}(
                    0.3333333333333333, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.25
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.3333333333333333, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.25
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.3333333333333333, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.25
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.3333333333333333, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.25
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.3333333333333333, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.25
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.3333333333333333, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.25
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.3333333333333333, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.25
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.3333333333333333, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.25
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.3333333333333333, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.25
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.3333333333333333, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.25
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.3333333333333333, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.25
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.3333333333333333, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.25
                ),
            ],
            6 => [
                SMatrix{3, 3, Float64, 9}(
                    0.33333333333333337, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.25
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.33333333333333337, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.25
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.33333333333333337, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.25
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.33333333333333337, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.25
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.33333333333333337, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.25
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.33333333333333337, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.25
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.33333333333333337, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.25
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.33333333333333337, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.25
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.33333333333333337, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.25
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.33333333333333337, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.25
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.33333333333333337, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.25
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.33333333333333337, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.25
                ),
            ],
            7 => [
                SMatrix{3, 3, Float64, 9}(
                    0.3333333333333333, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.25
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.3333333333333333, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.25
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.3333333333333333, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.25
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.3333333333333333, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.25
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.3333333333333333, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.25
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.3333333333333333, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.25
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.3333333333333333, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.25
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.3333333333333333, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.25
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.3333333333333333, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.25
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.3333333333333333, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.25
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.3333333333333333, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.25
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.3333333333333333, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.25
                ),
            ],
            24 => [
                SMatrix{3, 3, Float64, 9}(
                    0.33333333333333337, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.25
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.33333333333333337, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.25
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.33333333333333337, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.25
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.33333333333333337, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.25
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.33333333333333337, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.25
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.33333333333333337, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.25
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.33333333333333337, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.25
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.33333333333333337, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.25
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.33333333333333337, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.25
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.33333333333333337, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.25
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.33333333333333337, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.25
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.33333333333333337, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.25
                ),
            ],
        )
        @test @expected jacobians k -> Geometry.jacobian(geometry, k, xi) op=approx_array
        hessians = Dict{Int, Vector{NTuple{3, SMatrix{3, 3, Float64, 9}}}}(
            1 => [
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
            ],
            3 => [
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
            ],
            4 => [
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
            ],
            6 => [
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
            ],
            7 => [
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
            ],
            24 => [
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
            ],
        )
        @test @expected hessians k -> Geometry.hessian(geometry, k, xi) op=approx_hessian

        # Factor evaluations and Jacobians on the factor points of element 1.
        expected_factor_evaluations = (
            [
                0.0 0.0;
                0.16666666666666666 0.0;
                0.3333333333333333 0.0;
                0.0 0.5;
                0.16666666666666666 0.5;
                0.3333333333333333 0.5
            ],
            [0.0; 0.25;;],
        )
        @test all(
            map(
                approx_array,
                Geometry.get_factor_evaluations(geometry, 1, xi),
                expected_factor_evaluations,
            ),
        )
        expected_factor_jacobians = (
            [
                SMatrix{2, 2, Float64, 4}(0.3333333333333333, 0.0, 0.0, 0.5),
                SMatrix{2, 2, Float64, 4}(0.3333333333333333, 0.0, 0.0, 0.5),
                SMatrix{2, 2, Float64, 4}(0.3333333333333333, 0.0, 0.0, 0.5),
                SMatrix{2, 2, Float64, 4}(0.3333333333333333, 0.0, 0.0, 0.5),
                SMatrix{2, 2, Float64, 4}(0.3333333333333333, 0.0, 0.0, 0.5),
                SMatrix{2, 2, Float64, 4}(0.3333333333333333, 0.0, 0.0, 0.5),
            ],
            [SMatrix{1, 1, Float64, 1}(0.25), SMatrix{1, 1, Float64, 1}(0.25)],
        )
        @test all(
            map(
                approx_array,
                Geometry.get_factor_jacobians(geometry, 1, xi),
                expected_factor_jacobians,
            ),
        )
        @test all(
            map(
                ==,
                Geometry.get_factor_evaluation_points(geometry, xi),
                (
                    Points.TensorProductPoints((
                        LinRange(0.0, 1.0, 3), LinRange(0.0, 1.0, 2)
                    )),
                    Points.TensorProductPoints((LinRange(0.0, 1.0, 2),)),
                ),
            ),
        )

        expected_elements = Dict{NTuple{3, Int}, Vector{Int}}(
            (1, 1, 0) => [1],
            (1, 2, 0) => [3],
            (1, 3, 0) => [6],
            (1, 4, 0) => [4],
            (1, 5, 0) => [19],
            (1, 6, 0) => [21],
            (1, 7, 0) => [24],
            (1, 8, 0) => [22],
            (1, 1, 1) => [22, 23, 24],
            (1, 2, 1) => [19, 20, 21],
            (1, 3, 1) => [1, 2, 3],
            (1, 4, 1) => [4, 5, 6],
            (1, 5, 1) => [21, 24],
            (1, 6, 1) => [19, 22],
            (1, 7, 1) => [1, 4],
            (1, 8, 1) => [3, 6],
            (1, 9, 1) => [6, 12, 18, 24],
            (1, 10, 1) => [4, 10, 16, 22],
            (1, 11, 1) => [1, 7, 13, 19],
            (1, 12, 1) => [3, 9, 15, 21],
            (1, 1, 2) => [1, 4, 7, 10, 13, 16, 19, 22],
            (1, 2, 2) => [3, 6, 9, 12, 15, 18, 21, 24],
            (1, 3, 2) => [1, 2, 3, 7, 8, 9, 13, 14, 15, 19, 20, 21],
            (1, 4, 2) => [4, 5, 6, 10, 11, 12, 16, 17, 18, 22, 23, 24],
            (1, 5, 2) => [1, 2, 3, 4, 5, 6],
            (1, 6, 2) => [19, 20, 21, 22, 23, 24],
            (1, 1, 3) => [
                1,
                2,
                3,
                4,
                5,
                6,
                7,
                8,
                9,
                10,
                11,
                12,
                13,
                14,
                15,
                16,
                17,
                18,
                19,
                20,
                21,
                22,
                23,
                24,
            ],
        )
        @test @expected expected_elements k -> Geometry.get_elements(geometry, k...)
        expected_object_factor_num_elements = Dict{NTuple{3, Int}, NTuple{3, Int}}(
            (1, 1, 0) => (0, 0, 0),
            (1, 2, 0) => (0, 0, 0),
            (1, 3, 0) => (0, 0, 0),
            (1, 4, 0) => (0, 0, 0),
            (1, 5, 0) => (0, 0, 0),
            (1, 6, 0) => (0, 0, 0),
            (1, 7, 0) => (0, 0, 0),
            (1, 8, 0) => (0, 0, 0),
            (1, 1, 1) => (3, 0, 0),
            (1, 2, 1) => (3, 0, 0),
            (1, 3, 1) => (3, 0, 0),
            (1, 4, 1) => (3, 0, 0),
            (1, 5, 1) => (0, 2, 0),
            (1, 6, 1) => (0, 2, 0),
            (1, 7, 1) => (0, 2, 0),
            (1, 8, 1) => (0, 2, 0),
            (1, 9, 1) => (0, 0, 4),
            (1, 10, 1) => (0, 0, 4),
            (1, 11, 1) => (0, 0, 4),
            (1, 12, 1) => (0, 0, 4),
            (1, 1, 2) => (0, 2, 4),
            (1, 2, 2) => (0, 2, 4),
            (1, 3, 2) => (3, 0, 4),
            (1, 4, 2) => (3, 0, 4),
            (1, 5, 2) => (3, 2, 0),
            (1, 6, 2) => (3, 2, 0),
            (1, 1, 3) => (3, 2, 4),
        )
        @test @expected expected_object_factor_num_elements k ->
            Geometry.get_factor_num_elements(geometry, k...)

        # Converting to a Cartesian geometry keeps the topology and element numbering.
        cartesian = convert(Geometry.CartesianGeometry, geometry)
        @test Geometry.get_topology(cartesian) === Geometry.get_topology(geometry)
        @test Geometry.get_num_elements_per_patch(cartesian) == (24,)
        expected_cartesian_breakpoints = Dict{Int, Any}(
            1 => (
                [0.0, 0.3333333333333333, 0.6666666666666666, 1.0],
                [0.0, 0.5, 1.0],
                [0.0, 0.25, 0.5, 0.75, 1.0],
            ),
        )
        @test @expected expected_cartesian_breakpoints k ->
            Geometry.get_breakpoints(cartesian, k)
    end

    @testset "2D (2 patches) and 1D (3 patches)" begin
        cg1d = Geometry.CartesianGeometry(
            ((LinRange(0.0, 1.0, 2),), (LinRange(1.0, 2.0, 3),), (LinRange(2.0, 3.0, 4),)),
            # A chain of three line patches: [0, 1], [1, 2] and [2, 3].
            Topology.MeshTopology(((1, 2), (2, 3), (3, 4)), Topology.LINE),
        )
        cg2d = Geometry.CartesianGeometry(
            (
                (LinRange(0.0, 1.0, 4), LinRange(0.0, 1.0, 5)),
                (LinRange(1.0, 2.0, 6), LinRange(0.0, 1.0, 7)),
            ),
            # The patches meet along x = 1, so they share vertices 2 and 3.
            Topology.MeshTopology(((1, 2, 3, 4), (2, 5, 6, 3)), Topology.QUAD),
        )
        geometry = Geometry.TensorProductGeometry((cg2d, cg1d))

        @test Geometry.get_manifold_dim(geometry) == 3
        @test Geometry.get_image_dim(geometry) == 3
        @test Geometry.get_num_patches(geometry) == 6
        @test Geometry.get_num_elements(geometry) == 252
        @test Geometry.get_num_elements_per_patch(geometry) == (12, 30, 24, 60, 36, 90)
        @test TensorProducts.get_num_objects(geometry) == 252

        # Factor information.
        @test Geometry.get_num_geometries(geometry) == 2
        @test all(map(===, Geometry.get_factor_geometries(geometry), (cg2d, cg1d)))
        @test Geometry.get_factor_manifold_dims(geometry) == (2, 1)
        @test Geometry.get_factor_image_dims(geometry) == (2, 1)
        @test Geometry.get_factor_num_patches(geometry) == (2, 3)
        @test Geometry.get_factor_manifold_indices(geometry) == ((1, 2), (3,))
        @test Geometry.get_factor_image_indices(geometry) == ((1, 2), (3,))
        @test Geometry.get_factor_num_elements(geometry) == (42, 6)
        @test Geometry.get_cart_num_elements(geometry) == CartesianIndices((42, 6))
        @test Geometry.get_lin_num_elements(geometry) == LinearIndices((42, 6))
        @test Geometry.get_tensor_product(geometry) isa TensorProducts.TensorProduct

        # Topology.
        @test Geometry.get_topology(geometry) == Topology.tensor_product_topology(
            Geometry.get_topology(cg2d), Geometry.get_topology(cg1d)
        )
        @test Topology.get_num_patches(Geometry.get_topology(geometry)) == 6
        @test size(Geometry.get_topology(geometry)) == [24, 46, 29, 6]

        expected_num_elements = Dict{Int, Int}(
            1 => 12, 2 => 30, 3 => 24, 4 => 60, 5 => 36, 6 => 90
        )
        @test @expected expected_num_elements k -> Geometry.get_num_elements(geometry, k)
        expected_factor_num_elements_per_patch = Dict{Int, NTuple{3, Int}}(
            1 => (3, 4, 1),
            2 => (5, 6, 1),
            3 => (3, 4, 2),
            4 => (5, 6, 2),
            5 => (3, 4, 3),
            6 => (5, 6, 3),
        )
        @test @expected expected_factor_num_elements_per_patch k ->
            Geometry.get_factor_num_elements(geometry, k)

        expected_patch_ids = Dict{Int, Int}(
            1 => 1, 12 => 1, 13 => 2, 42 => 2, 43 => 3, 162 => 5, 252 => 6
        )
        @test @expected expected_patch_ids k -> Geometry.get_patch_id(geometry, k)
        expected_patch_and_local_element_ids = Dict{Int, Tuple{Int, Int}}(
            1 => (1, 1),
            12 => (1, 12),
            13 => (2, 1),
            42 => (2, 30),
            43 => (3, 1),
            162 => (5, 36),
            252 => (6, 90),
        )
        @test @expected expected_patch_and_local_element_ids k ->
            Geometry.get_patch_and_local_element_id(geometry, k)
        expected_global_element_ids = Dict{Tuple{Int, Int}, Int}(
            (1, 1) => 1,
            (1, 12) => 12,
            (2, 1) => 13,
            (2, 30) => 42,
            (3, 1) => 43,
            (5, 36) => 162,
            (6, 90) => 252,
        )
        @test @expected expected_global_element_ids k ->
            Geometry.get_global_element_id(geometry, k...)

        expected_element_lengths = Dict{Int, NTuple{3, Float64}}(
            1 => (0.3333333333333333, 0.25, 1.0),
            12 => (0.33333333333333337, 0.25, 1.0),
            13 => (0.20000000000000018, 0.16666666666666666, 1.0),
            42 => (0.19999999999999996, 0.16666666666666663, 1.0),
            43 => (0.3333333333333333, 0.25, 0.5),
            162 => (0.33333333333333337, 0.25, 0.33333333333333304),
            252 => (0.19999999999999996, 0.16666666666666663, 0.33333333333333304),
        )
        @test @expected expected_element_lengths k ->
            Geometry.get_element_lengths(geometry, k) op=approx_array
        expected_element_measures = Dict{Int, Float64}(
            1 => 0.08333333333333333,
            12 => 0.08333333333333334,
            13 => 0.03333333333333336,
            42 => 0.03333333333333332,
            43 => 0.041666666666666664,
            162 => 0.027777777777777755,
            252 => 0.011111111111111096,
        )
        @test @expected expected_element_measures k ->
            Geometry.get_element_measure(geometry, k) op=approx_array
        expected_element_vertices = Dict{Int, NTuple{3, NTuple{2, Float64}}}(
            1 => ((0.0, 0.3333333333333333), (0.0, 0.25), (0.0, 1.0)),
            12 => ((0.6666666666666666, 1.0), (0.75, 1.0), (0.0, 1.0)),
            13 => ((1.0, 1.2000000000000002), (0.0, 0.16666666666666666), (0.0, 1.0)),
            42 => ((1.8, 2.0), (0.8333333333333334, 1.0), (0.0, 1.0)),
            43 => ((0.0, 0.3333333333333333), (0.0, 0.25), (1.0, 1.5)),
            162 => ((0.6666666666666666, 1.0), (0.75, 1.0), (2.666666666666667, 3.0)),
            252 => ((1.8, 2.0), (0.8333333333333334, 1.0), (2.666666666666667, 3.0)),
        )
        @test @expected expected_element_vertices k ->
            Geometry.get_element_vertices(geometry, k) op=approx_nested

        xi = Points.TensorProductPoints((
            LinRange(0.0, 1.0, 3), LinRange(0.0, 1.0, 2), LinRange(0.0, 1.0, 2)
        ))
        evaluations = Dict{Int, Matrix{Float64}}(
            1 => [
                0.0 0.0 0.0;
                0.16666666666666666 0.0 0.0;
                0.3333333333333333 0.0 0.0;
                0.0 0.25 0.0;
                0.16666666666666666 0.25 0.0;
                0.3333333333333333 0.25 0.0;
                0.0 0.0 1.0;
                0.16666666666666666 0.0 1.0;
                0.3333333333333333 0.0 1.0;
                0.0 0.25 1.0;
                0.16666666666666666 0.25 1.0;
                0.3333333333333333 0.25 1.0
            ],
            12 => [
                0.6666666666666666 0.75 0.0;
                0.8333333333333333 0.75 0.0;
                1.0 0.75 0.0;
                0.6666666666666666 1.0 0.0;
                0.8333333333333333 1.0 0.0;
                1.0 1.0 0.0;
                0.6666666666666666 0.75 1.0;
                0.8333333333333333 0.75 1.0;
                1.0 0.75 1.0;
                0.6666666666666666 1.0 1.0;
                0.8333333333333333 1.0 1.0;
                1.0 1.0 1.0
            ],
            13 => [
                1.0 0.0 0.0;
                1.1 0.0 0.0;
                1.2000000000000002 0.0 0.0;
                1.0 0.16666666666666666 0.0;
                1.1 0.16666666666666666 0.0;
                1.2000000000000002 0.16666666666666666 0.0;
                1.0 0.0 1.0;
                1.1 0.0 1.0;
                1.2000000000000002 0.0 1.0;
                1.0 0.16666666666666666 1.0;
                1.1 0.16666666666666666 1.0;
                1.2000000000000002 0.16666666666666666 1.0
            ],
            42 => [
                1.8 0.8333333333333334 0.0;
                1.9 0.8333333333333334 0.0;
                2.0 0.8333333333333334 0.0;
                1.8 1.0 0.0;
                1.9 1.0 0.0;
                2.0 1.0 0.0;
                1.8 0.8333333333333334 1.0;
                1.9 0.8333333333333334 1.0;
                2.0 0.8333333333333334 1.0;
                1.8 1.0 1.0;
                1.9 1.0 1.0;
                2.0 1.0 1.0
            ],
            43 => [
                0.0 0.0 1.0;
                0.16666666666666666 0.0 1.0;
                0.3333333333333333 0.0 1.0;
                0.0 0.25 1.0;
                0.16666666666666666 0.25 1.0;
                0.3333333333333333 0.25 1.0;
                0.0 0.0 1.5;
                0.16666666666666666 0.0 1.5;
                0.3333333333333333 0.0 1.5;
                0.0 0.25 1.5;
                0.16666666666666666 0.25 1.5;
                0.3333333333333333 0.25 1.5
            ],
            162 => [
                0.6666666666666666 0.75 2.666666666666667;
                0.8333333333333333 0.75 2.666666666666667;
                1.0 0.75 2.666666666666667;
                0.6666666666666666 1.0 2.666666666666667;
                0.8333333333333333 1.0 2.666666666666667;
                1.0 1.0 2.666666666666667;
                0.6666666666666666 0.75 3.0;
                0.8333333333333333 0.75 3.0;
                1.0 0.75 3.0;
                0.6666666666666666 1.0 3.0;
                0.8333333333333333 1.0 3.0;
                1.0 1.0 3.0
            ],
            252 => [
                1.8 0.8333333333333334 2.666666666666667;
                1.9 0.8333333333333334 2.666666666666667;
                2.0 0.8333333333333334 2.666666666666667;
                1.8 1.0 2.666666666666667;
                1.9 1.0 2.666666666666667;
                2.0 1.0 2.666666666666667;
                1.8 0.8333333333333334 3.0;
                1.9 0.8333333333333334 3.0;
                2.0 0.8333333333333334 3.0;
                1.8 1.0 3.0;
                1.9 1.0 3.0;
                2.0 1.0 3.0
            ],
        )
        @test @expected evaluations k -> Geometry.evaluate(geometry, k, xi) op=approx_array
        jacobians = Dict{Int, Vector{SMatrix{3, 3, Float64, 9}}}(
            1 => [
                SMatrix{3, 3, Float64, 9}(
                    0.3333333333333333, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0, 0.0, 1.0
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.3333333333333333, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0, 0.0, 1.0
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.3333333333333333, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0, 0.0, 1.0
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.3333333333333333, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0, 0.0, 1.0
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.3333333333333333, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0, 0.0, 1.0
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.3333333333333333, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0, 0.0, 1.0
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.3333333333333333, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0, 0.0, 1.0
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.3333333333333333, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0, 0.0, 1.0
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.3333333333333333, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0, 0.0, 1.0
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.3333333333333333, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0, 0.0, 1.0
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.3333333333333333, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0, 0.0, 1.0
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.3333333333333333, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0, 0.0, 1.0
                ),
            ],
            12 => [
                SMatrix{3, 3, Float64, 9}(
                    0.33333333333333337, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0, 0.0, 1.0
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.33333333333333337, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0, 0.0, 1.0
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.33333333333333337, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0, 0.0, 1.0
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.33333333333333337, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0, 0.0, 1.0
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.33333333333333337, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0, 0.0, 1.0
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.33333333333333337, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0, 0.0, 1.0
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.33333333333333337, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0, 0.0, 1.0
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.33333333333333337, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0, 0.0, 1.0
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.33333333333333337, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0, 0.0, 1.0
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.33333333333333337, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0, 0.0, 1.0
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.33333333333333337, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0, 0.0, 1.0
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.33333333333333337, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0, 0.0, 1.0
                ),
            ],
            13 => [
                SMatrix{3, 3, Float64, 9}(
                    0.20000000000000018,
                    0.0,
                    0.0,
                    0.0,
                    0.16666666666666666,
                    0.0,
                    0.0,
                    0.0,
                    1.0,
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.20000000000000018,
                    0.0,
                    0.0,
                    0.0,
                    0.16666666666666666,
                    0.0,
                    0.0,
                    0.0,
                    1.0,
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.20000000000000018,
                    0.0,
                    0.0,
                    0.0,
                    0.16666666666666666,
                    0.0,
                    0.0,
                    0.0,
                    1.0,
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.20000000000000018,
                    0.0,
                    0.0,
                    0.0,
                    0.16666666666666666,
                    0.0,
                    0.0,
                    0.0,
                    1.0,
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.20000000000000018,
                    0.0,
                    0.0,
                    0.0,
                    0.16666666666666666,
                    0.0,
                    0.0,
                    0.0,
                    1.0,
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.20000000000000018,
                    0.0,
                    0.0,
                    0.0,
                    0.16666666666666666,
                    0.0,
                    0.0,
                    0.0,
                    1.0,
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.20000000000000018,
                    0.0,
                    0.0,
                    0.0,
                    0.16666666666666666,
                    0.0,
                    0.0,
                    0.0,
                    1.0,
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.20000000000000018,
                    0.0,
                    0.0,
                    0.0,
                    0.16666666666666666,
                    0.0,
                    0.0,
                    0.0,
                    1.0,
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.20000000000000018,
                    0.0,
                    0.0,
                    0.0,
                    0.16666666666666666,
                    0.0,
                    0.0,
                    0.0,
                    1.0,
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.20000000000000018,
                    0.0,
                    0.0,
                    0.0,
                    0.16666666666666666,
                    0.0,
                    0.0,
                    0.0,
                    1.0,
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.20000000000000018,
                    0.0,
                    0.0,
                    0.0,
                    0.16666666666666666,
                    0.0,
                    0.0,
                    0.0,
                    1.0,
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.20000000000000018,
                    0.0,
                    0.0,
                    0.0,
                    0.16666666666666666,
                    0.0,
                    0.0,
                    0.0,
                    1.0,
                ),
            ],
            42 => [
                SMatrix{3, 3, Float64, 9}(
                    0.19999999999999996,
                    0.0,
                    0.0,
                    0.0,
                    0.16666666666666663,
                    0.0,
                    0.0,
                    0.0,
                    1.0,
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.19999999999999996,
                    0.0,
                    0.0,
                    0.0,
                    0.16666666666666663,
                    0.0,
                    0.0,
                    0.0,
                    1.0,
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.19999999999999996,
                    0.0,
                    0.0,
                    0.0,
                    0.16666666666666663,
                    0.0,
                    0.0,
                    0.0,
                    1.0,
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.19999999999999996,
                    0.0,
                    0.0,
                    0.0,
                    0.16666666666666663,
                    0.0,
                    0.0,
                    0.0,
                    1.0,
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.19999999999999996,
                    0.0,
                    0.0,
                    0.0,
                    0.16666666666666663,
                    0.0,
                    0.0,
                    0.0,
                    1.0,
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.19999999999999996,
                    0.0,
                    0.0,
                    0.0,
                    0.16666666666666663,
                    0.0,
                    0.0,
                    0.0,
                    1.0,
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.19999999999999996,
                    0.0,
                    0.0,
                    0.0,
                    0.16666666666666663,
                    0.0,
                    0.0,
                    0.0,
                    1.0,
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.19999999999999996,
                    0.0,
                    0.0,
                    0.0,
                    0.16666666666666663,
                    0.0,
                    0.0,
                    0.0,
                    1.0,
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.19999999999999996,
                    0.0,
                    0.0,
                    0.0,
                    0.16666666666666663,
                    0.0,
                    0.0,
                    0.0,
                    1.0,
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.19999999999999996,
                    0.0,
                    0.0,
                    0.0,
                    0.16666666666666663,
                    0.0,
                    0.0,
                    0.0,
                    1.0,
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.19999999999999996,
                    0.0,
                    0.0,
                    0.0,
                    0.16666666666666663,
                    0.0,
                    0.0,
                    0.0,
                    1.0,
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.19999999999999996,
                    0.0,
                    0.0,
                    0.0,
                    0.16666666666666663,
                    0.0,
                    0.0,
                    0.0,
                    1.0,
                ),
            ],
            43 => [
                SMatrix{3, 3, Float64, 9}(
                    0.3333333333333333, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0, 0.0, 0.5
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.3333333333333333, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0, 0.0, 0.5
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.3333333333333333, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0, 0.0, 0.5
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.3333333333333333, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0, 0.0, 0.5
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.3333333333333333, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0, 0.0, 0.5
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.3333333333333333, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0, 0.0, 0.5
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.3333333333333333, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0, 0.0, 0.5
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.3333333333333333, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0, 0.0, 0.5
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.3333333333333333, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0, 0.0, 0.5
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.3333333333333333, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0, 0.0, 0.5
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.3333333333333333, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0, 0.0, 0.5
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.3333333333333333, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0, 0.0, 0.5
                ),
            ],
            162 => [
                SMatrix{3, 3, Float64, 9}(
                    0.33333333333333337,
                    0.0,
                    0.0,
                    0.0,
                    0.25,
                    0.0,
                    0.0,
                    0.0,
                    0.33333333333333304,
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.33333333333333337,
                    0.0,
                    0.0,
                    0.0,
                    0.25,
                    0.0,
                    0.0,
                    0.0,
                    0.33333333333333304,
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.33333333333333337,
                    0.0,
                    0.0,
                    0.0,
                    0.25,
                    0.0,
                    0.0,
                    0.0,
                    0.33333333333333304,
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.33333333333333337,
                    0.0,
                    0.0,
                    0.0,
                    0.25,
                    0.0,
                    0.0,
                    0.0,
                    0.33333333333333304,
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.33333333333333337,
                    0.0,
                    0.0,
                    0.0,
                    0.25,
                    0.0,
                    0.0,
                    0.0,
                    0.33333333333333304,
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.33333333333333337,
                    0.0,
                    0.0,
                    0.0,
                    0.25,
                    0.0,
                    0.0,
                    0.0,
                    0.33333333333333304,
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.33333333333333337,
                    0.0,
                    0.0,
                    0.0,
                    0.25,
                    0.0,
                    0.0,
                    0.0,
                    0.33333333333333304,
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.33333333333333337,
                    0.0,
                    0.0,
                    0.0,
                    0.25,
                    0.0,
                    0.0,
                    0.0,
                    0.33333333333333304,
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.33333333333333337,
                    0.0,
                    0.0,
                    0.0,
                    0.25,
                    0.0,
                    0.0,
                    0.0,
                    0.33333333333333304,
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.33333333333333337,
                    0.0,
                    0.0,
                    0.0,
                    0.25,
                    0.0,
                    0.0,
                    0.0,
                    0.33333333333333304,
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.33333333333333337,
                    0.0,
                    0.0,
                    0.0,
                    0.25,
                    0.0,
                    0.0,
                    0.0,
                    0.33333333333333304,
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.33333333333333337,
                    0.0,
                    0.0,
                    0.0,
                    0.25,
                    0.0,
                    0.0,
                    0.0,
                    0.33333333333333304,
                ),
            ],
            252 => [
                SMatrix{3, 3, Float64, 9}(
                    0.19999999999999996,
                    0.0,
                    0.0,
                    0.0,
                    0.16666666666666663,
                    0.0,
                    0.0,
                    0.0,
                    0.33333333333333304,
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.19999999999999996,
                    0.0,
                    0.0,
                    0.0,
                    0.16666666666666663,
                    0.0,
                    0.0,
                    0.0,
                    0.33333333333333304,
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.19999999999999996,
                    0.0,
                    0.0,
                    0.0,
                    0.16666666666666663,
                    0.0,
                    0.0,
                    0.0,
                    0.33333333333333304,
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.19999999999999996,
                    0.0,
                    0.0,
                    0.0,
                    0.16666666666666663,
                    0.0,
                    0.0,
                    0.0,
                    0.33333333333333304,
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.19999999999999996,
                    0.0,
                    0.0,
                    0.0,
                    0.16666666666666663,
                    0.0,
                    0.0,
                    0.0,
                    0.33333333333333304,
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.19999999999999996,
                    0.0,
                    0.0,
                    0.0,
                    0.16666666666666663,
                    0.0,
                    0.0,
                    0.0,
                    0.33333333333333304,
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.19999999999999996,
                    0.0,
                    0.0,
                    0.0,
                    0.16666666666666663,
                    0.0,
                    0.0,
                    0.0,
                    0.33333333333333304,
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.19999999999999996,
                    0.0,
                    0.0,
                    0.0,
                    0.16666666666666663,
                    0.0,
                    0.0,
                    0.0,
                    0.33333333333333304,
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.19999999999999996,
                    0.0,
                    0.0,
                    0.0,
                    0.16666666666666663,
                    0.0,
                    0.0,
                    0.0,
                    0.33333333333333304,
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.19999999999999996,
                    0.0,
                    0.0,
                    0.0,
                    0.16666666666666663,
                    0.0,
                    0.0,
                    0.0,
                    0.33333333333333304,
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.19999999999999996,
                    0.0,
                    0.0,
                    0.0,
                    0.16666666666666663,
                    0.0,
                    0.0,
                    0.0,
                    0.33333333333333304,
                ),
                SMatrix{3, 3, Float64, 9}(
                    0.19999999999999996,
                    0.0,
                    0.0,
                    0.0,
                    0.16666666666666663,
                    0.0,
                    0.0,
                    0.0,
                    0.33333333333333304,
                ),
            ],
        )
        @test @expected jacobians k -> Geometry.jacobian(geometry, k, xi) op=approx_array
        hessians = Dict{Int, Vector{NTuple{3, SMatrix{3, 3, Float64, 9}}}}(
            1 => [
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
            ],
            12 => [
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
            ],
            13 => [
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
            ],
            42 => [
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
            ],
            43 => [
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
            ],
            162 => [
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
            ],
            252 => [
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
            ],
        )
        @test @expected hessians k -> Geometry.hessian(geometry, k, xi) op=approx_hessian

        # Factor evaluations and Jacobians on the factor points of element 1.
        expected_factor_evaluations = (
            [
                0.0 0.0;
                0.16666666666666666 0.0;
                0.3333333333333333 0.0;
                0.0 0.25;
                0.16666666666666666 0.25;
                0.3333333333333333 0.25
            ],
            [0.0; 1.0;;],
        )
        @test all(
            map(
                approx_array,
                Geometry.get_factor_evaluations(geometry, 1, xi),
                expected_factor_evaluations,
            ),
        )
        expected_factor_jacobians = (
            [
                SMatrix{2, 2, Float64, 4}(0.3333333333333333, 0.0, 0.0, 0.25),
                SMatrix{2, 2, Float64, 4}(0.3333333333333333, 0.0, 0.0, 0.25),
                SMatrix{2, 2, Float64, 4}(0.3333333333333333, 0.0, 0.0, 0.25),
                SMatrix{2, 2, Float64, 4}(0.3333333333333333, 0.0, 0.0, 0.25),
                SMatrix{2, 2, Float64, 4}(0.3333333333333333, 0.0, 0.0, 0.25),
                SMatrix{2, 2, Float64, 4}(0.3333333333333333, 0.0, 0.0, 0.25),
            ],
            [SMatrix{1, 1, Float64, 1}(1.0), SMatrix{1, 1, Float64, 1}(1.0)],
        )
        @test all(
            map(
                approx_array,
                Geometry.get_factor_jacobians(geometry, 1, xi),
                expected_factor_jacobians,
            ),
        )
        @test all(
            map(
                ==,
                Geometry.get_factor_evaluation_points(geometry, xi),
                (
                    Points.TensorProductPoints((
                        LinRange(0.0, 1.0, 3), LinRange(0.0, 1.0, 2)
                    )),
                    Points.TensorProductPoints((LinRange(0.0, 1.0, 2),)),
                ),
            ),
        )

        expected_elements = Dict{NTuple{3, Int}, Vector{Int}}(
            (1, 1, 0) => [1],
            (1, 2, 0) => [3],
            (1, 3, 0) => [12],
            (1, 4, 0) => [10],
            (1, 5, 0) => [1],
            (1, 6, 0) => [3],
            (1, 7, 0) => [12],
            (1, 8, 0) => [10],
            (1, 1, 1) => [10, 11, 12],
            (1, 2, 1) => [1, 2, 3],
            (1, 3, 1) => [1, 2, 3],
            (1, 4, 1) => [10, 11, 12],
            (1, 5, 1) => [3, 6, 9, 12],
            (1, 6, 1) => [1, 4, 7, 10],
            (1, 7, 1) => [1, 4, 7, 10],
            (1, 8, 1) => [3, 6, 9, 12],
            (1, 9, 1) => [12],
            (1, 10, 1) => [10],
            (1, 11, 1) => [1],
            (1, 12, 1) => [3],
            (1, 1, 2) => [1, 4, 7, 10],
            (1, 2, 2) => [3, 6, 9, 12],
            (1, 3, 2) => [1, 2, 3],
            (1, 4, 2) => [10, 11, 12],
            (1, 5, 2) => [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
            (1, 6, 2) => [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
            (1, 1, 3) => [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
            (2, 1, 0) => [13],
            (2, 2, 0) => [17],
            (2, 3, 0) => [42],
            (2, 4, 0) => [38],
            (2, 5, 0) => [13],
            (2, 6, 0) => [17],
            (2, 7, 0) => [42],
            (2, 8, 0) => [38],
            (2, 1, 1) => [38, 39, 40, 41, 42],
            (2, 2, 1) => [13, 14, 15, 16, 17],
            (2, 3, 1) => [13, 14, 15, 16, 17],
            (2, 4, 1) => [38, 39, 40, 41, 42],
            (2, 5, 1) => [17, 22, 27, 32, 37, 42],
            (2, 6, 1) => [13, 18, 23, 28, 33, 38],
            (2, 7, 1) => [13, 18, 23, 28, 33, 38],
            (2, 8, 1) => [17, 22, 27, 32, 37, 42],
            (2, 9, 1) => [42],
            (2, 10, 1) => [38],
            (2, 11, 1) => [13],
            (2, 12, 1) => [17],
            (2, 1, 2) => [13, 18, 23, 28, 33, 38],
            (2, 2, 2) => [17, 22, 27, 32, 37, 42],
            (2, 3, 2) => [13, 14, 15, 16, 17],
            (2, 4, 2) => [38, 39, 40, 41, 42],
            (2, 5, 2) => [
                13,
                14,
                15,
                16,
                17,
                18,
                19,
                20,
                21,
                22,
                23,
                24,
                25,
                26,
                27,
                28,
                29,
                30,
                31,
                32,
                33,
                34,
                35,
                36,
                37,
                38,
                39,
                40,
                41,
                42,
            ],
            (2, 6, 2) => [
                13,
                14,
                15,
                16,
                17,
                18,
                19,
                20,
                21,
                22,
                23,
                24,
                25,
                26,
                27,
                28,
                29,
                30,
                31,
                32,
                33,
                34,
                35,
                36,
                37,
                38,
                39,
                40,
                41,
                42,
            ],
            (2, 1, 3) => [
                13,
                14,
                15,
                16,
                17,
                18,
                19,
                20,
                21,
                22,
                23,
                24,
                25,
                26,
                27,
                28,
                29,
                30,
                31,
                32,
                33,
                34,
                35,
                36,
                37,
                38,
                39,
                40,
                41,
                42,
            ],
            (6, 1, 0) => [163],
            (6, 2, 0) => [167],
            (6, 3, 0) => [192],
            (6, 4, 0) => [188],
            (6, 5, 0) => [223],
            (6, 6, 0) => [227],
            (6, 7, 0) => [252],
            (6, 8, 0) => [248],
            (6, 1, 1) => [248, 249, 250, 251, 252],
            (6, 2, 1) => [223, 224, 225, 226, 227],
            (6, 3, 1) => [163, 164, 165, 166, 167],
            (6, 4, 1) => [188, 189, 190, 191, 192],
            (6, 5, 1) => [227, 232, 237, 242, 247, 252],
            (6, 6, 1) => [223, 228, 233, 238, 243, 248],
            (6, 7, 1) => [163, 168, 173, 178, 183, 188],
            (6, 8, 1) => [167, 172, 177, 182, 187, 192],
            (6, 9, 1) => [192, 222, 252],
            (6, 10, 1) => [188, 218, 248],
            (6, 11, 1) => [163, 193, 223],
            (6, 12, 1) => [167, 197, 227],
            (6, 1, 2) => [
                163,
                168,
                173,
                178,
                183,
                188,
                193,
                198,
                203,
                208,
                213,
                218,
                223,
                228,
                233,
                238,
                243,
                248,
            ],
            (6, 2, 2) => [
                167,
                172,
                177,
                182,
                187,
                192,
                197,
                202,
                207,
                212,
                217,
                222,
                227,
                232,
                237,
                242,
                247,
                252,
            ],
            (6, 3, 2) =>
                [163, 164, 165, 166, 167, 193, 194, 195, 196, 197, 223, 224, 225, 226, 227],
            (6, 4, 2) =>
                [188, 189, 190, 191, 192, 218, 219, 220, 221, 222, 248, 249, 250, 251, 252],
            (6, 5, 2) => [
                163,
                164,
                165,
                166,
                167,
                168,
                169,
                170,
                171,
                172,
                173,
                174,
                175,
                176,
                177,
                178,
                179,
                180,
                181,
                182,
                183,
                184,
                185,
                186,
                187,
                188,
                189,
                190,
                191,
                192,
            ],
            (6, 6, 2) => [
                223,
                224,
                225,
                226,
                227,
                228,
                229,
                230,
                231,
                232,
                233,
                234,
                235,
                236,
                237,
                238,
                239,
                240,
                241,
                242,
                243,
                244,
                245,
                246,
                247,
                248,
                249,
                250,
                251,
                252,
            ],
            (6, 1, 3) => [
                163,
                164,
                165,
                166,
                167,
                168,
                169,
                170,
                171,
                172,
                173,
                174,
                175,
                176,
                177,
                178,
                179,
                180,
                181,
                182,
                183,
                184,
                185,
                186,
                187,
                188,
                189,
                190,
                191,
                192,
                193,
                194,
                195,
                196,
                197,
                198,
                199,
                200,
                201,
                202,
                203,
                204,
                205,
                206,
                207,
                208,
                209,
                210,
                211,
                212,
                213,
                214,
                215,
                216,
                217,
                218,
                219,
                220,
                221,
                222,
                223,
                224,
                225,
                226,
                227,
                228,
                229,
                230,
                231,
                232,
                233,
                234,
                235,
                236,
                237,
                238,
                239,
                240,
                241,
                242,
                243,
                244,
                245,
                246,
                247,
                248,
                249,
                250,
                251,
                252,
            ],
        )
        @test @expected expected_elements k -> Geometry.get_elements(geometry, k...)
        expected_object_factor_num_elements = Dict{NTuple{3, Int}, NTuple{3, Int}}(
            (1, 1, 0) => (0, 0, 0),
            (1, 2, 0) => (0, 0, 0),
            (1, 3, 0) => (0, 0, 0),
            (1, 4, 0) => (0, 0, 0),
            (1, 5, 0) => (0, 0, 0),
            (1, 6, 0) => (0, 0, 0),
            (1, 7, 0) => (0, 0, 0),
            (1, 8, 0) => (0, 0, 0),
            (1, 1, 1) => (3, 0, 0),
            (1, 2, 1) => (3, 0, 0),
            (1, 3, 1) => (3, 0, 0),
            (1, 4, 1) => (3, 0, 0),
            (1, 5, 1) => (0, 4, 0),
            (1, 6, 1) => (0, 4, 0),
            (1, 7, 1) => (0, 4, 0),
            (1, 8, 1) => (0, 4, 0),
            (1, 9, 1) => (0, 0, 1),
            (1, 10, 1) => (0, 0, 1),
            (1, 11, 1) => (0, 0, 1),
            (1, 12, 1) => (0, 0, 1),
            (1, 1, 2) => (0, 4, 1),
            (1, 2, 2) => (0, 4, 1),
            (1, 3, 2) => (3, 0, 1),
            (1, 4, 2) => (3, 0, 1),
            (1, 5, 2) => (3, 4, 0),
            (1, 6, 2) => (3, 4, 0),
            (1, 1, 3) => (3, 4, 1),
            (2, 1, 0) => (0, 0, 0),
            (2, 2, 0) => (0, 0, 0),
            (2, 3, 0) => (0, 0, 0),
            (2, 4, 0) => (0, 0, 0),
            (2, 5, 0) => (0, 0, 0),
            (2, 6, 0) => (0, 0, 0),
            (2, 7, 0) => (0, 0, 0),
            (2, 8, 0) => (0, 0, 0),
            (2, 1, 1) => (5, 0, 0),
            (2, 2, 1) => (5, 0, 0),
            (2, 3, 1) => (5, 0, 0),
            (2, 4, 1) => (5, 0, 0),
            (2, 5, 1) => (0, 6, 0),
            (2, 6, 1) => (0, 6, 0),
            (2, 7, 1) => (0, 6, 0),
            (2, 8, 1) => (0, 6, 0),
            (2, 9, 1) => (0, 0, 1),
            (2, 10, 1) => (0, 0, 1),
            (2, 11, 1) => (0, 0, 1),
            (2, 12, 1) => (0, 0, 1),
            (2, 1, 2) => (0, 6, 1),
            (2, 2, 2) => (0, 6, 1),
            (2, 3, 2) => (5, 0, 1),
            (2, 4, 2) => (5, 0, 1),
            (2, 5, 2) => (5, 6, 0),
            (2, 6, 2) => (5, 6, 0),
            (2, 1, 3) => (5, 6, 1),
            (6, 1, 0) => (0, 0, 0),
            (6, 2, 0) => (0, 0, 0),
            (6, 3, 0) => (0, 0, 0),
            (6, 4, 0) => (0, 0, 0),
            (6, 5, 0) => (0, 0, 0),
            (6, 6, 0) => (0, 0, 0),
            (6, 7, 0) => (0, 0, 0),
            (6, 8, 0) => (0, 0, 0),
            (6, 1, 1) => (5, 0, 0),
            (6, 2, 1) => (5, 0, 0),
            (6, 3, 1) => (5, 0, 0),
            (6, 4, 1) => (5, 0, 0),
            (6, 5, 1) => (0, 6, 0),
            (6, 6, 1) => (0, 6, 0),
            (6, 7, 1) => (0, 6, 0),
            (6, 8, 1) => (0, 6, 0),
            (6, 9, 1) => (0, 0, 3),
            (6, 10, 1) => (0, 0, 3),
            (6, 11, 1) => (0, 0, 3),
            (6, 12, 1) => (0, 0, 3),
            (6, 1, 2) => (0, 6, 3),
            (6, 2, 2) => (0, 6, 3),
            (6, 3, 2) => (5, 0, 3),
            (6, 4, 2) => (5, 0, 3),
            (6, 5, 2) => (5, 6, 0),
            (6, 6, 2) => (5, 6, 0),
            (6, 1, 3) => (5, 6, 3),
        )
        @test @expected expected_object_factor_num_elements k ->
            Geometry.get_factor_num_elements(geometry, k...)

        # Converting to a Cartesian geometry keeps the topology and element numbering.
        cartesian = convert(Geometry.CartesianGeometry, geometry)
        @test Geometry.get_topology(cartesian) === Geometry.get_topology(geometry)
        @test Geometry.get_num_elements_per_patch(cartesian) == (12, 30, 24, 60, 36, 90)
        expected_cartesian_breakpoints = Dict{Int, Any}(
            1 => ([0.0, 1 / 3, 2 / 3, 1.0], [0.0, 0.25, 0.5, 0.75, 1.0], [0.0, 1.0]),
            2 => (
                [1.0, 1.2, 1.4, 1.6, 1.8, 2.0],
                [0.0, 1 / 6, 1 / 3, 0.5, 2 / 3, 5 / 6, 1.0],
                [0.0, 1.0],
            ),
            3 => ([0.0, 1 / 3, 2 / 3, 1.0], [0.0, 0.25, 0.5, 0.75, 1.0], [1.0, 1.5, 2.0]),
            4 => (
                [1.0, 1.2, 1.4, 1.6, 1.8, 2.0],
                [0.0, 1 / 6, 1 / 3, 0.5, 2 / 3, 5 / 6, 1.0],
                [1.0, 1.5, 2.0],
            ),
            5 => (
                [0.0, 1 / 3, 2 / 3, 1.0],
                [0.0, 0.25, 0.5, 0.75, 1.0],
                [2.0, 7 / 3, 8 / 3, 3.0],
            ),
            6 => (
                [1.0, 1.2, 1.4, 1.6, 1.8, 2.0],
                [0.0, 1 / 6, 1 / 3, 0.5, 2 / 3, 5 / 6, 1.0],
                [2.0, 7 / 3, 8 / 3, 3.0],
            ),
        )
        @test @expected expected_cartesian_breakpoints k ->
            Geometry.get_breakpoints(cartesian, k) op=approx_array
    end

    @testset "three chains of two lines" begin
        two_patch_line = Geometry.CartesianGeometry(
            ((collect(0.0:0.5:1.0),), (collect(1.0:0.25:2.0),)),
            Topology.MeshTopology(((1, 2), (2, 3)), Topology.LINE),
        )
        geometry = Geometry.TensorProductGeometry((
            two_patch_line, two_patch_line, two_patch_line
        ))

        @test Geometry.get_manifold_dim(geometry) == 3
        @test Geometry.get_image_dim(geometry) == 3
        @test Geometry.get_num_patches(geometry) == 8
        @test Geometry.get_num_elements(geometry) == 216
        @test Geometry.get_num_elements_per_patch(geometry) ==
            (8, 16, 16, 32, 16, 32, 32, 64)
        @test TensorProducts.get_num_objects(geometry) == 216

        # Factor information.
        @test Geometry.get_num_geometries(geometry) == 3
        @test all(
            map(
                ===,
                Geometry.get_factor_geometries(geometry),
                (two_patch_line, two_patch_line, two_patch_line),
            ),
        )
        @test Geometry.get_factor_manifold_dims(geometry) == (1, 1, 1)
        @test Geometry.get_factor_image_dims(geometry) == (1, 1, 1)
        @test Geometry.get_factor_num_patches(geometry) == (2, 2, 2)
        @test Geometry.get_factor_manifold_indices(geometry) == ((1,), (2,), (3,))
        @test Geometry.get_factor_image_indices(geometry) == ((1,), (2,), (3,))
        @test Geometry.get_factor_num_elements(geometry) == (6, 6, 6)
        @test Geometry.get_cart_num_elements(geometry) == CartesianIndices((6, 6, 6))
        @test Geometry.get_lin_num_elements(geometry) == LinearIndices((6, 6, 6))
        @test Geometry.get_tensor_product(geometry) isa TensorProducts.TensorProduct

        # Topology.
        @test Geometry.get_topology(geometry) == Topology.tensor_product_topology(
            ntuple(_ -> Geometry.get_topology(two_patch_line), 3)
        )
        @test Topology.get_num_patches(Geometry.get_topology(geometry)) == 8
        @test size(Geometry.get_topology(geometry)) == [27, 54, 36, 8]

        expected_num_elements = Dict{Int, Int}(
            1 => 8, 2 => 16, 3 => 16, 4 => 32, 5 => 16, 6 => 32, 7 => 32, 8 => 64
        )
        @test @expected expected_num_elements k -> Geometry.get_num_elements(geometry, k)
        expected_factor_num_elements_per_patch = Dict{Int, NTuple{3, Int}}(
            1 => (2, 2, 2),
            2 => (4, 2, 2),
            3 => (2, 4, 2),
            4 => (4, 4, 2),
            5 => (2, 2, 4),
            6 => (4, 2, 4),
            7 => (2, 4, 4),
            8 => (4, 4, 4),
        )
        @test @expected expected_factor_num_elements_per_patch k ->
            Geometry.get_factor_num_elements(geometry, k)

        expected_patch_ids = Dict{Int, Int}(1 => 1, 8 => 1, 9 => 2, 100 => 6, 216 => 8)
        @test @expected expected_patch_ids k -> Geometry.get_patch_id(geometry, k)
        expected_patch_and_local_element_ids = Dict{Int, Tuple{Int, Int}}(
            1 => (1, 1), 8 => (1, 8), 9 => (2, 1), 100 => (6, 12), 216 => (8, 64)
        )
        @test @expected expected_patch_and_local_element_ids k ->
            Geometry.get_patch_and_local_element_id(geometry, k)
        expected_global_element_ids = Dict{Tuple{Int, Int}, Int}(
            (1, 1) => 1, (1, 8) => 8, (2, 1) => 9, (6, 12) => 100, (8, 64) => 216
        )
        @test @expected expected_global_element_ids k ->
            Geometry.get_global_element_id(geometry, k...)

        expected_element_lengths = Dict{Int, NTuple{3, Float64}}(
            1 => (0.5, 0.5, 0.5),
            8 => (0.5, 0.5, 0.5),
            9 => (0.25, 0.5, 0.5),
            100 => (0.25, 0.5, 0.25),
            216 => (0.25, 0.25, 0.25),
        )
        @test @expected expected_element_lengths k ->
            Geometry.get_element_lengths(geometry, k) op=approx_array
        expected_element_measures = Dict{Int, Float64}(
            1 => 0.125, 8 => 0.125, 9 => 0.0625, 100 => 0.03125, 216 => 0.015625
        )
        @test @expected expected_element_measures k ->
            Geometry.get_element_measure(geometry, k) op=approx_array
        expected_element_vertices = Dict{Int, NTuple{3, NTuple{2, Float64}}}(
            1 => ((0.0, 0.5), (0.0, 0.5), (0.0, 0.5)),
            8 => ((0.5, 1.0), (0.5, 1.0), (0.5, 1.0)),
            9 => ((1.0, 1.25), (0.0, 0.5), (0.0, 0.5)),
            100 => ((1.75, 2.0), (0.0, 0.5), (1.25, 1.5)),
            216 => ((1.75, 2.0), (1.75, 2.0), (1.75, 2.0)),
        )
        @test @expected expected_element_vertices k ->
            Geometry.get_element_vertices(geometry, k) op=approx_nested

        xi = Points.TensorProductPoints((
            LinRange(0.0, 1.0, 3), LinRange(0.0, 1.0, 2), LinRange(0.0, 1.0, 2)
        ))
        evaluations = Dict{Int, Matrix{Float64}}(
            1 => [
                0.0 0.0 0.0;
                0.25 0.0 0.0;
                0.5 0.0 0.0;
                0.0 0.5 0.0;
                0.25 0.5 0.0;
                0.5 0.5 0.0;
                0.0 0.0 0.5;
                0.25 0.0 0.5;
                0.5 0.0 0.5;
                0.0 0.5 0.5;
                0.25 0.5 0.5;
                0.5 0.5 0.5
            ],
            8 => [
                0.5 0.5 0.5;
                0.75 0.5 0.5;
                1.0 0.5 0.5;
                0.5 1.0 0.5;
                0.75 1.0 0.5;
                1.0 1.0 0.5;
                0.5 0.5 1.0;
                0.75 0.5 1.0;
                1.0 0.5 1.0;
                0.5 1.0 1.0;
                0.75 1.0 1.0;
                1.0 1.0 1.0
            ],
            9 => [
                1.0 0.0 0.0;
                1.125 0.0 0.0;
                1.25 0.0 0.0;
                1.0 0.5 0.0;
                1.125 0.5 0.0;
                1.25 0.5 0.0;
                1.0 0.0 0.5;
                1.125 0.0 0.5;
                1.25 0.0 0.5;
                1.0 0.5 0.5;
                1.125 0.5 0.5;
                1.25 0.5 0.5
            ],
            100 => [
                1.75 0.0 1.25;
                1.875 0.0 1.25;
                2.0 0.0 1.25;
                1.75 0.5 1.25;
                1.875 0.5 1.25;
                2.0 0.5 1.25;
                1.75 0.0 1.5;
                1.875 0.0 1.5;
                2.0 0.0 1.5;
                1.75 0.5 1.5;
                1.875 0.5 1.5;
                2.0 0.5 1.5
            ],
            216 => [
                1.75 1.75 1.75;
                1.875 1.75 1.75;
                2.0 1.75 1.75;
                1.75 2.0 1.75;
                1.875 2.0 1.75;
                2.0 2.0 1.75;
                1.75 1.75 2.0;
                1.875 1.75 2.0;
                2.0 1.75 2.0;
                1.75 2.0 2.0;
                1.875 2.0 2.0;
                2.0 2.0 2.0
            ],
        )
        @test @expected evaluations k -> Geometry.evaluate(geometry, k, xi) op=approx_array
        jacobians = Dict{Int, Vector{SMatrix{3, 3, Float64, 9}}}(
            1 => [
                SMatrix{3, 3, Float64, 9}(0.5, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.5),
                SMatrix{3, 3, Float64, 9}(0.5, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.5),
                SMatrix{3, 3, Float64, 9}(0.5, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.5),
                SMatrix{3, 3, Float64, 9}(0.5, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.5),
                SMatrix{3, 3, Float64, 9}(0.5, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.5),
                SMatrix{3, 3, Float64, 9}(0.5, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.5),
                SMatrix{3, 3, Float64, 9}(0.5, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.5),
                SMatrix{3, 3, Float64, 9}(0.5, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.5),
                SMatrix{3, 3, Float64, 9}(0.5, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.5),
                SMatrix{3, 3, Float64, 9}(0.5, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.5),
                SMatrix{3, 3, Float64, 9}(0.5, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.5),
                SMatrix{3, 3, Float64, 9}(0.5, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.5),
            ],
            8 => [
                SMatrix{3, 3, Float64, 9}(0.5, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.5),
                SMatrix{3, 3, Float64, 9}(0.5, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.5),
                SMatrix{3, 3, Float64, 9}(0.5, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.5),
                SMatrix{3, 3, Float64, 9}(0.5, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.5),
                SMatrix{3, 3, Float64, 9}(0.5, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.5),
                SMatrix{3, 3, Float64, 9}(0.5, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.5),
                SMatrix{3, 3, Float64, 9}(0.5, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.5),
                SMatrix{3, 3, Float64, 9}(0.5, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.5),
                SMatrix{3, 3, Float64, 9}(0.5, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.5),
                SMatrix{3, 3, Float64, 9}(0.5, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.5),
                SMatrix{3, 3, Float64, 9}(0.5, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.5),
                SMatrix{3, 3, Float64, 9}(0.5, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.5),
            ],
            9 => [
                SMatrix{3, 3, Float64, 9}(0.25, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.5),
                SMatrix{3, 3, Float64, 9}(0.25, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.5),
                SMatrix{3, 3, Float64, 9}(0.25, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.5),
                SMatrix{3, 3, Float64, 9}(0.25, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.5),
                SMatrix{3, 3, Float64, 9}(0.25, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.5),
                SMatrix{3, 3, Float64, 9}(0.25, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.5),
                SMatrix{3, 3, Float64, 9}(0.25, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.5),
                SMatrix{3, 3, Float64, 9}(0.25, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.5),
                SMatrix{3, 3, Float64, 9}(0.25, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.5),
                SMatrix{3, 3, Float64, 9}(0.25, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.5),
                SMatrix{3, 3, Float64, 9}(0.25, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.5),
                SMatrix{3, 3, Float64, 9}(0.25, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.5),
            ],
            100 => [
                SMatrix{3, 3, Float64, 9}(0.25, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.25),
                SMatrix{3, 3, Float64, 9}(0.25, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.25),
                SMatrix{3, 3, Float64, 9}(0.25, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.25),
                SMatrix{3, 3, Float64, 9}(0.25, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.25),
                SMatrix{3, 3, Float64, 9}(0.25, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.25),
                SMatrix{3, 3, Float64, 9}(0.25, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.25),
                SMatrix{3, 3, Float64, 9}(0.25, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.25),
                SMatrix{3, 3, Float64, 9}(0.25, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.25),
                SMatrix{3, 3, Float64, 9}(0.25, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.25),
                SMatrix{3, 3, Float64, 9}(0.25, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.25),
                SMatrix{3, 3, Float64, 9}(0.25, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.25),
                SMatrix{3, 3, Float64, 9}(0.25, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.25),
            ],
            216 => [
                SMatrix{3, 3, Float64, 9}(0.25, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0, 0.0, 0.25),
                SMatrix{3, 3, Float64, 9}(0.25, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0, 0.0, 0.25),
                SMatrix{3, 3, Float64, 9}(0.25, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0, 0.0, 0.25),
                SMatrix{3, 3, Float64, 9}(0.25, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0, 0.0, 0.25),
                SMatrix{3, 3, Float64, 9}(0.25, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0, 0.0, 0.25),
                SMatrix{3, 3, Float64, 9}(0.25, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0, 0.0, 0.25),
                SMatrix{3, 3, Float64, 9}(0.25, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0, 0.0, 0.25),
                SMatrix{3, 3, Float64, 9}(0.25, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0, 0.0, 0.25),
                SMatrix{3, 3, Float64, 9}(0.25, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0, 0.0, 0.25),
                SMatrix{3, 3, Float64, 9}(0.25, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0, 0.0, 0.25),
                SMatrix{3, 3, Float64, 9}(0.25, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0, 0.0, 0.25),
                SMatrix{3, 3, Float64, 9}(0.25, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0, 0.0, 0.25),
            ],
        )
        @test @expected jacobians k -> Geometry.jacobian(geometry, k, xi) op=approx_array
        hessians = Dict{Int, Vector{NTuple{3, SMatrix{3, 3, Float64, 9}}}}(
            1 => [
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
            ],
            8 => [
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
            ],
            9 => [
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
            ],
            100 => [
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
            ],
            216 => [
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
                (S33, S33, S33),
            ],
        )
        @test @expected hessians k -> Geometry.hessian(geometry, k, xi) op=approx_hessian

        # Factor evaluations and Jacobians on the factor points of element 1.
        expected_factor_evaluations = ([0.0; 0.25; 0.5;;], [0.0; 0.5;;], [0.0; 0.5;;])
        @test all(
            map(
                approx_array,
                Geometry.get_factor_evaluations(geometry, 1, xi),
                expected_factor_evaluations,
            ),
        )
        expected_factor_jacobians = (
            [
                SMatrix{1, 1, Float64, 1}(0.5),
                SMatrix{1, 1, Float64, 1}(0.5),
                SMatrix{1, 1, Float64, 1}(0.5),
            ],
            [SMatrix{1, 1, Float64, 1}(0.5), SMatrix{1, 1, Float64, 1}(0.5)],
            [SMatrix{1, 1, Float64, 1}(0.5), SMatrix{1, 1, Float64, 1}(0.5)],
        )
        @test all(
            map(
                approx_array,
                Geometry.get_factor_jacobians(geometry, 1, xi),
                expected_factor_jacobians,
            ),
        )
        @test all(
            map(
                ==,
                Geometry.get_factor_evaluation_points(geometry, xi),
                (
                    Points.TensorProductPoints((LinRange(0.0, 1.0, 3),)),
                    Points.TensorProductPoints((LinRange(0.0, 1.0, 2),)),
                    Points.TensorProductPoints((LinRange(0.0, 1.0, 2),)),
                ),
            ),
        )

        expected_elements = Dict{NTuple{3, Int}, Vector{Int}}(
            (1, 1, 0) => [1],
            (1, 2, 0) => [2],
            (1, 3, 0) => [4],
            (1, 4, 0) => [3],
            (1, 5, 0) => [5],
            (1, 6, 0) => [6],
            (1, 7, 0) => [8],
            (1, 8, 0) => [7],
            (1, 1, 1) => [7, 8],
            (1, 2, 1) => [5, 6],
            (1, 3, 1) => [1, 2],
            (1, 4, 1) => [3, 4],
            (1, 5, 1) => [6, 8],
            (1, 6, 1) => [5, 7],
            (1, 7, 1) => [1, 3],
            (1, 8, 1) => [2, 4],
            (1, 9, 1) => [4, 8],
            (1, 10, 1) => [3, 7],
            (1, 11, 1) => [1, 5],
            (1, 12, 1) => [2, 6],
            (1, 1, 2) => [1, 3, 5, 7],
            (1, 2, 2) => [2, 4, 6, 8],
            (1, 3, 2) => [1, 2, 5, 6],
            (1, 4, 2) => [3, 4, 7, 8],
            (1, 5, 2) => [1, 2, 3, 4],
            (1, 6, 2) => [5, 6, 7, 8],
            (1, 1, 3) => [1, 2, 3, 4, 5, 6, 7, 8],
            (8, 1, 0) => [153],
            (8, 2, 0) => [156],
            (8, 3, 0) => [168],
            (8, 4, 0) => [165],
            (8, 5, 0) => [201],
            (8, 6, 0) => [204],
            (8, 7, 0) => [216],
            (8, 8, 0) => [213],
            (8, 1, 1) => [213, 214, 215, 216],
            (8, 2, 1) => [201, 202, 203, 204],
            (8, 3, 1) => [153, 154, 155, 156],
            (8, 4, 1) => [165, 166, 167, 168],
            (8, 5, 1) => [204, 208, 212, 216],
            (8, 6, 1) => [201, 205, 209, 213],
            (8, 7, 1) => [153, 157, 161, 165],
            (8, 8, 1) => [156, 160, 164, 168],
            (8, 9, 1) => [168, 184, 200, 216],
            (8, 10, 1) => [165, 181, 197, 213],
            (8, 11, 1) => [153, 169, 185, 201],
            (8, 12, 1) => [156, 172, 188, 204],
            (8, 1, 2) => [
                153,
                157,
                161,
                165,
                169,
                173,
                177,
                181,
                185,
                189,
                193,
                197,
                201,
                205,
                209,
                213,
            ],
            (8, 2, 2) => [
                156,
                160,
                164,
                168,
                172,
                176,
                180,
                184,
                188,
                192,
                196,
                200,
                204,
                208,
                212,
                216,
            ],
            (8, 3, 2) => [
                153,
                154,
                155,
                156,
                169,
                170,
                171,
                172,
                185,
                186,
                187,
                188,
                201,
                202,
                203,
                204,
            ],
            (8, 4, 2) => [
                165,
                166,
                167,
                168,
                181,
                182,
                183,
                184,
                197,
                198,
                199,
                200,
                213,
                214,
                215,
                216,
            ],
            (8, 5, 2) => [
                153,
                154,
                155,
                156,
                157,
                158,
                159,
                160,
                161,
                162,
                163,
                164,
                165,
                166,
                167,
                168,
            ],
            (8, 6, 2) => [
                201,
                202,
                203,
                204,
                205,
                206,
                207,
                208,
                209,
                210,
                211,
                212,
                213,
                214,
                215,
                216,
            ],
            (8, 1, 3) => [
                153,
                154,
                155,
                156,
                157,
                158,
                159,
                160,
                161,
                162,
                163,
                164,
                165,
                166,
                167,
                168,
                169,
                170,
                171,
                172,
                173,
                174,
                175,
                176,
                177,
                178,
                179,
                180,
                181,
                182,
                183,
                184,
                185,
                186,
                187,
                188,
                189,
                190,
                191,
                192,
                193,
                194,
                195,
                196,
                197,
                198,
                199,
                200,
                201,
                202,
                203,
                204,
                205,
                206,
                207,
                208,
                209,
                210,
                211,
                212,
                213,
                214,
                215,
                216,
            ],
        )
        @test @expected expected_elements k -> Geometry.get_elements(geometry, k...)
        expected_object_factor_num_elements = Dict{NTuple{3, Int}, NTuple{3, Int}}(
            (1, 1, 0) => (0, 0, 0),
            (1, 2, 0) => (0, 0, 0),
            (1, 3, 0) => (0, 0, 0),
            (1, 4, 0) => (0, 0, 0),
            (1, 5, 0) => (0, 0, 0),
            (1, 6, 0) => (0, 0, 0),
            (1, 7, 0) => (0, 0, 0),
            (1, 8, 0) => (0, 0, 0),
            (1, 1, 1) => (2, 0, 0),
            (1, 2, 1) => (2, 0, 0),
            (1, 3, 1) => (2, 0, 0),
            (1, 4, 1) => (2, 0, 0),
            (1, 5, 1) => (0, 2, 0),
            (1, 6, 1) => (0, 2, 0),
            (1, 7, 1) => (0, 2, 0),
            (1, 8, 1) => (0, 2, 0),
            (1, 9, 1) => (0, 0, 2),
            (1, 10, 1) => (0, 0, 2),
            (1, 11, 1) => (0, 0, 2),
            (1, 12, 1) => (0, 0, 2),
            (1, 1, 2) => (0, 2, 2),
            (1, 2, 2) => (0, 2, 2),
            (1, 3, 2) => (2, 0, 2),
            (1, 4, 2) => (2, 0, 2),
            (1, 5, 2) => (2, 2, 0),
            (1, 6, 2) => (2, 2, 0),
            (1, 1, 3) => (2, 2, 2),
            (8, 1, 0) => (0, 0, 0),
            (8, 2, 0) => (0, 0, 0),
            (8, 3, 0) => (0, 0, 0),
            (8, 4, 0) => (0, 0, 0),
            (8, 5, 0) => (0, 0, 0),
            (8, 6, 0) => (0, 0, 0),
            (8, 7, 0) => (0, 0, 0),
            (8, 8, 0) => (0, 0, 0),
            (8, 1, 1) => (4, 0, 0),
            (8, 2, 1) => (4, 0, 0),
            (8, 3, 1) => (4, 0, 0),
            (8, 4, 1) => (4, 0, 0),
            (8, 5, 1) => (0, 4, 0),
            (8, 6, 1) => (0, 4, 0),
            (8, 7, 1) => (0, 4, 0),
            (8, 8, 1) => (0, 4, 0),
            (8, 9, 1) => (0, 0, 4),
            (8, 10, 1) => (0, 0, 4),
            (8, 11, 1) => (0, 0, 4),
            (8, 12, 1) => (0, 0, 4),
            (8, 1, 2) => (0, 4, 4),
            (8, 2, 2) => (0, 4, 4),
            (8, 3, 2) => (4, 0, 4),
            (8, 4, 2) => (4, 0, 4),
            (8, 5, 2) => (4, 4, 0),
            (8, 6, 2) => (4, 4, 0),
            (8, 1, 3) => (4, 4, 4),
        )
        @test @expected expected_object_factor_num_elements k ->
            Geometry.get_factor_num_elements(geometry, k...)

        # Converting to a Cartesian geometry keeps the topology and element numbering.
        cartesian = convert(Geometry.CartesianGeometry, geometry)
        @test Geometry.get_topology(cartesian) === Geometry.get_topology(geometry)
        @test Geometry.get_num_elements_per_patch(cartesian) ==
            (8, 16, 16, 32, 16, 32, 32, 64)
        expected_cartesian_breakpoints = Dict{Int, Any}(
            1 => ([0.0, 0.5, 1.0], [0.0, 0.5, 1.0], [0.0, 0.5, 1.0]),
            2 => ([1.0, 1.25, 1.5, 1.75, 2.0], [0.0, 0.5, 1.0], [0.0, 0.5, 1.0]),
            3 => ([0.0, 0.5, 1.0], [1.0, 1.25, 1.5, 1.75, 2.0], [0.0, 0.5, 1.0]),
            4 =>
                ([1.0, 1.25, 1.5, 1.75, 2.0], [1.0, 1.25, 1.5, 1.75, 2.0], [0.0, 0.5, 1.0]),
            5 => ([0.0, 0.5, 1.0], [0.0, 0.5, 1.0], [1.0, 1.25, 1.5, 1.75, 2.0]),
            6 =>
                ([1.0, 1.25, 1.5, 1.75, 2.0], [0.0, 0.5, 1.0], [1.0, 1.25, 1.5, 1.75, 2.0]),
            7 =>
                ([0.0, 0.5, 1.0], [1.0, 1.25, 1.5, 1.75, 2.0], [1.0, 1.25, 1.5, 1.75, 2.0]),
            8 => (
                [1.0, 1.25, 1.5, 1.75, 2.0],
                [1.0, 1.25, 1.5, 1.75, 2.0],
                [1.0, 1.25, 1.5, 1.75, 2.0],
            ),
        )
        @test @expected expected_cartesian_breakpoints k ->
            Geometry.get_breakpoints(cartesian, k)

        # The elements on both sides of an interface, with the second set ordered by the
        # reported rotation and orientation, are the same elements of the mesh.
        expected_interface_elements = Dict{NTuple{3, Int}, Tuple{Vector{Int}, Vector{Int}}}(
            (1, 2, 2) => ([2, 4, 6, 8], [9, 17, 13, 21]),
            (1, 4, 2) => ([3, 4, 7, 8], [25, 33, 26, 34]),
            (1, 6, 2) => ([5, 6, 7, 8], [73, 75, 74, 76]),
            (2, 4, 2) =>
                ([13, 14, 15, 16, 21, 22, 23, 24], [41, 57, 42, 58, 43, 59, 44, 60]),
            (2, 6, 2) =>
                ([17, 18, 19, 20, 21, 22, 23, 24], [89, 93, 90, 94, 91, 95, 92, 96]),
            (3, 2, 2) =>
                ([26, 28, 30, 32, 34, 36, 38, 40], [41, 57, 45, 61, 49, 65, 53, 69]),
            (3, 6, 2) => (
                [33, 34, 35, 36, 37, 38, 39, 40],
                [121, 123, 125, 127, 122, 124, 126, 128],
            ),
            (4, 6, 2) => (
                [57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72],
                [
                    153,
                    157,
                    161,
                    165,
                    154,
                    158,
                    162,
                    166,
                    155,
                    159,
                    163,
                    167,
                    156,
                    160,
                    164,
                    168,
                ],
            ),
            (5, 2, 2) =>
                ([74, 76, 78, 80, 82, 84, 86, 88], [89, 97, 105, 113, 93, 101, 109, 117]),
            (5, 4, 2) => (
                [75, 76, 79, 80, 83, 84, 87, 88],
                [121, 129, 137, 145, 122, 130, 138, 146],
            ),
            (6, 4, 2) => (
                [
                    93,
                    94,
                    95,
                    96,
                    101,
                    102,
                    103,
                    104,
                    109,
                    110,
                    111,
                    112,
                    117,
                    118,
                    119,
                    120,
                ],
                [
                    153,
                    169,
                    185,
                    201,
                    154,
                    170,
                    186,
                    202,
                    155,
                    171,
                    187,
                    203,
                    156,
                    172,
                    188,
                    204,
                ],
            ),
            (7, 2, 2) => (
                [
                    122,
                    124,
                    126,
                    128,
                    130,
                    132,
                    134,
                    136,
                    138,
                    140,
                    142,
                    144,
                    146,
                    148,
                    150,
                    152,
                ],
                [
                    153,
                    169,
                    185,
                    201,
                    157,
                    173,
                    189,
                    205,
                    161,
                    177,
                    193,
                    209,
                    165,
                    181,
                    197,
                    213,
                ],
            ),
        )
        @test @expected expected_interface_elements k -> interface_elements(geometry, k...)
        @test @expected expected_interface_elements k -> interface_elements(cartesian, k...)
    end
end

end
