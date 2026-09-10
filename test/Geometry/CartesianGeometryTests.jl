module CartesianGeometryTests

using Mantis

using Test

include("../TestHelpers.jl")

# Comparisons up to rounding. These are functions, instead of anonymous functions at every
# call of `@expected`, so that they are compiled once for every type of argument.
approx_scalar(a, b) = isapprox(a, b; atol=1e-14, rtol=1e-14)
approx_all(a, b) = all(isapprox.(a, b; atol=1e-14, rtol=1e-14))
approx_nested(a, b) =
    all(all.(map((u, v) -> isapprox.(u, v; atol=1e-14, rtol=1e-14), a, b)))
function approx_flat(a, b)
    return all(
        isapprox.(
            collect(Iterators.flatten(Iterators.flatten(a))),
            collect(Iterators.flatten(Iterators.flatten(b)));
            atol=1e-14,
            rtol=1e-14,
        ),
    )
end

"""
    get_canonical_point_list(topology, local_object_id, geometric_dim, points_per_dim)

Return the canonical points of a topological object as a vector of tuples.
"""
function get_canonical_point_list(topology, local_object_id, geometric_dim, points_per_dim)
    points = Points.get_canonical_points(
        topology, local_object_id, geometric_dim, points_per_dim
    )
    return [points[i] for i in 1:Points.get_num_points(points)]
end

############################################################################################
#                                   Construction errors                                    #
############################################################################################
@testset "construction errors" begin
    # Breakpoints have to be unique.
    @test_throws ArgumentError Geometry.CartesianGeometry([0.0, 1.0, 1.0])
    # Breakpoints have to be strictly increasing.
    @test_throws ArgumentError Geometry.CartesianGeometry([0.0, 1.0, -1.0])
    @test_throws ArgumentError Geometry.CartesianGeometry((
        [0.0, 1.0, 2.0], [0.0, -1.0, 2.0]
    ))
    # Cartesian geometries above 3D are not representable, since Topology defines no patch of
    # dimension 4 or higher.
    @test_throws ArgumentError Geometry.CartesianGeometry((
        LinRange(0.5, 2.5, 5),
        LinRange(-0.75, 0.75, 3),
        LinRange(1.5, 2.5, 4),
        LinRange(10.5, 20.5, 6),
    ))
end

############################################################################################
#                                            1D                                            #
############################################################################################
@testset "1D" verbose = true begin
    @testset "single patch, single element" verbose = true begin
        geometry = Geometry.CartesianGeometry([-1, 1])

        @test Geometry.get_manifold_dim(geometry) == 1
        @test Geometry.get_image_dim(geometry) == 1
        @test Geometry.get_num_patches(geometry) == 1
        @test eltype(geometry) == Int64
        @test Geometry.get_num_elements(geometry) == 1
        @test Geometry.get_num_elements_per_patch(geometry) == (1,)
        @test TensorProducts.get_num_objects(geometry) == 1
        @test Geometry.get_factor_manifold_indices(geometry) == ((1,),)
        xi = Points.TensorProductPoints((LinRange(0.0, 1.0, 3),))
        @test Geometry.get_factor_evaluation_points(geometry, xi) ==
            (Points.TensorProductPoints((LinRange(0.0, 1.0, 3),)),)

        expected_num_elements = Dict{Int, Int}(1 => 1)
        @test @expected expected_num_elements k -> Geometry.get_num_elements(geometry, k)
        expected_factor_num_elements = Dict{Int, NTuple{1, Int}}(1 => (1,))
        @test @expected expected_factor_num_elements k ->
            Geometry.get_factor_num_elements(geometry, k)
        @test collect(Geometry.get_factor_num_elements(geometry)) == [(1,)]
        expected_breakpoints = Dict{Int, NTuple{1, Vector{Int64}}}(1 => ([-1, 1],))
        @test @expected expected_breakpoints k -> Geometry.get_breakpoints(geometry, k)
        expected_cart_num_elements = Dict{
            Int, CartesianIndices{1, NTuple{1, Base.OneTo{Int}}}
        }(
            1 => CartesianIndices((1,))
        )
        @test @expected expected_cart_num_elements k ->
            Geometry.get_cart_num_elements(geometry, k)
        expected_lin_num_elements = Dict{Int, LinearIndices{1, NTuple{1, Base.OneTo{Int}}}}(
            1 => LinearIndices((1,))
        )
        @test @expected expected_lin_num_elements k ->
            Geometry.get_lin_num_elements(geometry, k)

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

        expected_element_measures = Dict{Int, Float64}(1 => 2.0)
        @test @expected expected_element_measures k ->
            Geometry.get_element_measure(geometry, k) op=approx_scalar
        expected_element_lengths = Dict{Int, NTuple{1, Float64}}(1 => (2.0,))
        @test @expected expected_element_lengths k ->
            Geometry.get_element_lengths(geometry, k) op=approx_all
        expected_element_vertices = Dict{Int, NTuple{1, NTuple{2, Int64}}}(1 => ((-1, 1),))
        @test @expected expected_element_vertices k ->
            Geometry.get_element_vertices(geometry, k) op=approx_nested

        evaluations = Dict{Int, Matrix{Float64}}(1 => [-1.0; 0.0; 1.0;;])
        @test @expected evaluations k -> Geometry.evaluate(geometry, k, xi) op=approx_scalar
        jacobians = Dict{Int, Vector{Matrix{Float64}}}(1 => [[2;;], [2;;], [2;;]])
        @test @expected jacobians k -> Geometry.jacobian(geometry, k, xi) op=approx_all
        # The Hessian of a Cartesian geometry vanishes.
        expected_hessian_norms = Dict(1 => 0.0)
        @test @expected expected_hessian_norms k -> sum(
            hessian -> sum(component -> sum(abs, component), hessian),
            Geometry.hessian(geometry, k, xi),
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
        expected_object_num_elements = Dict{NTuple{3, Int}, Int}(
            (1, 1, 0) => 0, (1, 2, 0) => 0, (1, 1, 1) => 1
        )
        @test @expected expected_object_num_elements k -> Geometry.get_num_elements(
            geometry, k[1]; local_object_id=k[2], geometric_dim=k[3]
        )

        expected_vertex_coordinates = Dict{Int, NTuple{2, NTuple{1, Int64}}}(
            1 => ((-1,), (1,))
        )
        @test @expected expected_vertex_coordinates k ->
            Geometry.get_vertex_coordinates(geometry, k) op=approx_nested

        expected_canonical_points = Dict{NTuple{3, Int}, Vector{NTuple{1, Float64}}}(
            (1, 0, 3) => [(0.0,)],
            (2, 0, 3) => [(1.0,)],
            (1, 1, 3) => [(0.0,), (0.5,), (1.0,)],
        )
        @test @expected expected_canonical_points k ->
            get_canonical_point_list(Geometry.get_topology(geometry), k...) op=approx_nested

        @test Geometry.get_breakpoints(geometry, 1) == ([-1, 1],)
        @test Geometry.get_breakpoints_per_dim(geometry, 1, 1) == [-1, 1]
        @test Geometry.get_breakpoint(geometry, 1, 1, 1) == -1
    end

    @testset "single patch: non-uniform elements" verbose = true begin
        geometry = Geometry.CartesianGeometry([0.0, 0.5, 2.0, 3.0, 3.5])

        @test Geometry.get_manifold_dim(geometry) == 1
        @test Geometry.get_image_dim(geometry) == 1
        @test Geometry.get_num_patches(geometry) == 1
        @test eltype(geometry) == Float64
        @test Geometry.get_num_elements(geometry) == 4
        @test Geometry.get_num_elements_per_patch(geometry) == (4,)
        @test TensorProducts.get_num_objects(geometry) == 4
        @test Geometry.get_factor_manifold_indices(geometry) == ((1,),)
        xi = Points.TensorProductPoints((LinRange(0.0, 1.0, 3),))
        @test Geometry.get_factor_evaluation_points(geometry, xi) ==
            (Points.TensorProductPoints((LinRange(0.0, 1.0, 3),)),)

        expected_num_elements = Dict{Int, Int}(1 => 4)
        @test @expected expected_num_elements k -> Geometry.get_num_elements(geometry, k)
        expected_factor_num_elements = Dict{Int, NTuple{1, Int}}(1 => (4,))
        @test @expected expected_factor_num_elements k ->
            Geometry.get_factor_num_elements(geometry, k)
        @test collect(Geometry.get_factor_num_elements(geometry)) == [(4,)]
        expected_breakpoints = Dict{Int, NTuple{1, Vector{Float64}}}(
            1 => ([0.0, 0.5, 2.0, 3.0, 3.5],)
        )
        @test @expected expected_breakpoints k -> Geometry.get_breakpoints(geometry, k)
        expected_cart_num_elements = Dict{
            Int, CartesianIndices{1, NTuple{1, Base.OneTo{Int}}}
        }(
            1 => CartesianIndices((4,))
        )
        @test @expected expected_cart_num_elements k ->
            Geometry.get_cart_num_elements(geometry, k)
        expected_lin_num_elements = Dict{Int, LinearIndices{1, NTuple{1, Base.OneTo{Int}}}}(
            1 => LinearIndices((4,))
        )
        @test @expected expected_lin_num_elements k ->
            Geometry.get_lin_num_elements(geometry, k)

        expected_patch_ids = Dict{Int, Int}(1 => 1, 2 => 1, 3 => 1, 4 => 1)
        @test @expected expected_patch_ids k -> Geometry.get_patch_id(geometry, k)
        expected_patch_and_local_element_ids = Dict{Int, Tuple{Int, Int}}(
            1 => (1, 1), 2 => (1, 2), 3 => (1, 3), 4 => (1, 4)
        )
        @test @expected expected_patch_and_local_element_ids k ->
            Geometry.get_patch_and_local_element_id(geometry, k)
        expected_global_element_ids = Dict{Tuple{Int, Int}, Int}(
            (1, 1) => 1, (1, 2) => 2, (1, 3) => 3, (1, 4) => 4
        )
        @test @expected expected_global_element_ids k ->
            Geometry.get_global_element_id(geometry, k...)
        expected_factor_element_ids = Dict{Int, Tuple{NTuple{1, Int}, Int}}(
            1 => ((1,), 1), 2 => ((2,), 1), 3 => ((3,), 1), 4 => ((4,), 1)
        )
        @test @expected expected_factor_element_ids k ->
            Geometry.get_factor_element_ids(geometry, k)

        expected_element_measures = Dict{Int, Float64}(
            1 => 0.5, 2 => 1.5, 3 => 1.0, 4 => 0.5
        )
        @test @expected expected_element_measures k ->
            Geometry.get_element_measure(geometry, k) op=approx_scalar
        expected_element_lengths = Dict{Int, NTuple{1, Float64}}(
            1 => (0.5,), 2 => (1.5,), 3 => (1.0,), 4 => (0.5,)
        )
        @test @expected expected_element_lengths k ->
            Geometry.get_element_lengths(geometry, k) op=approx_all
        expected_element_vertices = Dict{Int, NTuple{1, NTuple{2, Float64}}}(
            1 => ((0.0, 0.5),), 2 => ((0.5, 2.0),), 3 => ((2.0, 3.0),), 4 => ((3.0, 3.5),)
        )
        @test @expected expected_element_vertices k ->
            Geometry.get_element_vertices(geometry, k) op=approx_nested

        evaluations = Dict{Int, Matrix{Float64}}(
            1 => [0.0; 0.25; 0.5;;],
            2 => [0.5; 1.25; 2.0;;],
            3 => [2.0; 2.5; 3.0;;],
            4 => [3.0; 3.25; 3.5;;],
        )
        @test @expected evaluations k -> Geometry.evaluate(geometry, k, xi) op=approx_scalar
        jacobians = Dict{Int, Vector{Matrix{Float64}}}(
            1 => [[0.5;;], [0.5;;], [0.5;;]],
            2 => [[1.5;;], [1.5;;], [1.5;;]],
            3 => [[1.0;;], [1.0;;], [1.0;;]],
            4 => [[0.5;;], [0.5;;], [0.5;;]],
        )
        @test @expected jacobians k -> Geometry.jacobian(geometry, k, xi) op=approx_all
        # The Hessian of a Cartesian geometry vanishes.
        expected_hessian_norms = Dict(1 => 0.0, 2 => 0.0, 3 => 0.0, 4 => 0.0)
        @test @expected expected_hessian_norms k -> sum(
            hessian -> sum(component -> sum(abs, component), hessian),
            Geometry.hessian(geometry, k, xi),
        )

        expected_elements = Dict{NTuple{3, Int}, Vector{Int}}(
            (1, 1, 0) => [1], (1, 2, 0) => [4], (1, 1, 1) => [1, 2, 3, 4]
        )
        @test @expected expected_elements k -> Geometry.get_elements(geometry, k...)
        expected_object_factor_num_elements = Dict{NTuple{3, Int}, NTuple{1, Int}}(
            (1, 1, 0) => (0,), (1, 2, 0) => (0,), (1, 1, 1) => (4,)
        )
        @test @expected expected_object_factor_num_elements k ->
            Geometry.get_factor_num_elements(geometry, k...)
        expected_object_num_elements = Dict{NTuple{3, Int}, Int}(
            (1, 1, 0) => 0, (1, 2, 0) => 0, (1, 1, 1) => 4
        )
        @test @expected expected_object_num_elements k -> Geometry.get_num_elements(
            geometry, k[1]; local_object_id=k[2], geometric_dim=k[3]
        )

        expected_vertex_coordinates = Dict{Int, NTuple{2, NTuple{1, Float64}}}(
            1 => ((0.0,), (3.5,))
        )
        @test @expected expected_vertex_coordinates k ->
            Geometry.get_vertex_coordinates(geometry, k) op=approx_nested

        expected_canonical_points = Dict{NTuple{3, Int}, Vector{NTuple{1, Float64}}}(
            (1, 0, 3) => [(0.0,)],
            (2, 0, 3) => [(1.0,)],
            (1, 1, 3) => [(0.0,), (0.5,), (1.0,)],
        )
        @test @expected expected_canonical_points k ->
            get_canonical_point_list(Geometry.get_topology(geometry), k...) op=approx_nested

        @test Geometry.get_breakpoints(geometry, 1) == ([0.0, 0.5, 2.0, 3.0, 3.5],)
        @test Geometry.get_breakpoints_per_dim(geometry, 1, 1) == [0.0, 0.5, 2.0, 3.0, 3.5]
        @test Geometry.get_breakpoint(geometry, 1, 1, 1) == 0.0
    end

    @testset "three patches" verbose = true begin
        geometry = Geometry.CartesianGeometry(
            ((LinRange(0.0, 1.0, 3),), (LinRange(1.0, 2.0, 4),), (LinRange(2.0, 3.0, 2),)),
            Topology.MeshTopology(((1, 2), (2, 3), (3, 4)), Topology.LINE),
        )

        @test Geometry.get_manifold_dim(geometry) == 1
        @test Geometry.get_image_dim(geometry) == 1
        @test Geometry.get_num_patches(geometry) == 3
        @test eltype(geometry) == Float64
        @test Geometry.get_num_elements(geometry) == 6
        @test Geometry.get_num_elements_per_patch(geometry) == (2, 3, 1)
        @test TensorProducts.get_num_objects(geometry) == 6
        @test Geometry.get_factor_manifold_indices(geometry) == ((1,),)
        xi = Points.TensorProductPoints((LinRange(0.0, 1.0, 3),))
        @test Geometry.get_factor_evaluation_points(geometry, xi) ==
            (Points.TensorProductPoints((LinRange(0.0, 1.0, 3),)),)

        expected_num_elements = Dict{Int, Int}(1 => 2, 2 => 3, 3 => 1)
        @test @expected expected_num_elements k -> Geometry.get_num_elements(geometry, k)
        expected_factor_num_elements = Dict{Int, NTuple{1, Int}}(
            1 => (2,), 2 => (3,), 3 => (1,)
        )
        @test @expected expected_factor_num_elements k ->
            Geometry.get_factor_num_elements(geometry, k)
        @test collect(Geometry.get_factor_num_elements(geometry)) == [(2,), (3,), (1,)]
        expected_breakpoints = Dict{Int, NTuple{1, Vector{Float64}}}(
            1 => ([0.0, 0.5, 1.0],), 2 => ([1.0, 4 / 3, 5 / 3, 2.0],), 3 => ([2.0, 3.0],)
        )
        @test @expected expected_breakpoints k -> Geometry.get_breakpoints(geometry, k) op=approx_all
        expected_cart_num_elements = Dict{
            Int, CartesianIndices{1, NTuple{1, Base.OneTo{Int}}}
        }(
            1 => CartesianIndices((2,)),
            2 => CartesianIndices((3,)),
            3 => CartesianIndices((1,)),
        )
        @test @expected expected_cart_num_elements k ->
            Geometry.get_cart_num_elements(geometry, k)
        expected_lin_num_elements = Dict{Int, LinearIndices{1, NTuple{1, Base.OneTo{Int}}}}(
            1 => LinearIndices((2,)), 2 => LinearIndices((3,)), 3 => LinearIndices((1,))
        )
        @test @expected expected_lin_num_elements k ->
            Geometry.get_lin_num_elements(geometry, k)

        expected_patch_ids = Dict{Int, Int}(1 => 1, 2 => 1, 3 => 2, 4 => 2, 5 => 2, 6 => 3)
        @test @expected expected_patch_ids k -> Geometry.get_patch_id(geometry, k)
        expected_patch_and_local_element_ids = Dict{Int, Tuple{Int, Int}}(
            1 => (1, 1), 2 => (1, 2), 3 => (2, 1), 4 => (2, 2), 5 => (2, 3), 6 => (3, 1)
        )
        @test @expected expected_patch_and_local_element_ids k ->
            Geometry.get_patch_and_local_element_id(geometry, k)
        expected_global_element_ids = Dict{Tuple{Int, Int}, Int}(
            (1, 1) => 1, (1, 2) => 2, (2, 1) => 3, (2, 2) => 4, (2, 3) => 5, (3, 1) => 6
        )
        @test @expected expected_global_element_ids k ->
            Geometry.get_global_element_id(geometry, k...)
        expected_factor_element_ids = Dict{Int, Tuple{NTuple{1, Int}, Int}}(
            1 => ((1,), 1),
            2 => ((2,), 1),
            3 => ((1,), 2),
            4 => ((2,), 2),
            5 => ((3,), 2),
            6 => ((1,), 3),
        )
        @test @expected expected_factor_element_ids k ->
            Geometry.get_factor_element_ids(geometry, k)

        expected_element_measures = Dict{Int, Float64}(
            1 => 0.5,
            2 => 0.5,
            3 => 0.3333333333333335,
            4 => 0.33333333333333304,
            5 => 0.3333333333333335,
            6 => 1.0,
        )
        @test @expected expected_element_measures k ->
            Geometry.get_element_measure(geometry, k) op=approx_scalar
        expected_element_lengths = Dict{Int, NTuple{1, Float64}}(
            1 => (0.5,),
            2 => (0.5,),
            3 => (0.3333333333333335,),
            4 => (0.33333333333333304,),
            5 => (0.3333333333333335,),
            6 => (1.0,),
        )
        @test @expected expected_element_lengths k ->
            Geometry.get_element_lengths(geometry, k) op=approx_all
        expected_element_vertices = Dict{Int, NTuple{1, NTuple{2, Float64}}}(
            1 => ((0.0, 0.5),),
            2 => ((0.5, 1.0),),
            3 => ((1.0, 1.3333333333333335),),
            4 => ((1.3333333333333335, 1.6666666666666665),),
            5 => ((1.6666666666666665, 2.0),),
            6 => ((2.0, 3.0),),
        )
        @test @expected expected_element_vertices k ->
            Geometry.get_element_vertices(geometry, k) op=approx_nested

        evaluations = Dict{Int, Matrix{Float64}}(
            1 => [0.0; 0.25; 0.5;;],
            2 => [0.5; 0.75; 1.0;;],
            3 => [1.0; 1.1666666666666667; 1.3333333333333335;;],
            4 => [1.3333333333333335; 1.5; 1.6666666666666665;;],
            5 => [1.6666666666666665; 1.8333333333333333; 2.0;;],
            6 => [2.0; 2.5; 3.0;;],
        )
        @test @expected evaluations k -> Geometry.evaluate(geometry, k, xi) op=approx_scalar
        jacobians = Dict{Int, Vector{Matrix{Float64}}}(
            1 => [[0.5;;], [0.5;;], [0.5;;]],
            2 => [[0.5;;], [0.5;;], [0.5;;]],
            3 => [[0.3333333333333335;;], [0.3333333333333335;;], [0.3333333333333335;;]],
            4 =>
                [[0.33333333333333304;;], [0.33333333333333304;;], [0.33333333333333304;;]],
            5 => [[0.3333333333333335;;], [0.3333333333333335;;], [0.3333333333333335;;]],
            6 => [[1.0;;], [1.0;;], [1.0;;]],
        )
        @test @expected jacobians k -> Geometry.jacobian(geometry, k, xi) op=approx_all
        # The Hessian of a Cartesian geometry vanishes.
        expected_hessian_norms = Dict(
            1 => 0.0, 2 => 0.0, 3 => 0.0, 4 => 0.0, 5 => 0.0, 6 => 0.0
        )
        @test @expected expected_hessian_norms k -> sum(
            hessian -> sum(component -> sum(abs, component), hessian),
            Geometry.hessian(geometry, k, xi),
        )

        expected_elements = Dict{NTuple{3, Int}, Vector{Int}}(
            (1, 1, 0) => [1],
            (1, 2, 0) => [2],
            (1, 1, 1) => [1, 2],
            (2, 1, 0) => [3],
            (2, 2, 0) => [5],
            (2, 1, 1) => [3, 4, 5],
            (3, 1, 0) => [6],
            (3, 2, 0) => [6],
            (3, 1, 1) => [6],
        )
        @test @expected expected_elements k -> Geometry.get_elements(geometry, k...)
        expected_object_factor_num_elements = Dict{NTuple{3, Int}, NTuple{1, Int}}(
            (1, 1, 0) => (0,),
            (1, 2, 0) => (0,),
            (1, 1, 1) => (2,),
            (2, 1, 0) => (0,),
            (2, 2, 0) => (0,),
            (2, 1, 1) => (3,),
            (3, 1, 0) => (0,),
            (3, 2, 0) => (0,),
            (3, 1, 1) => (1,),
        )
        @test @expected expected_object_factor_num_elements k ->
            Geometry.get_factor_num_elements(geometry, k...)
        expected_object_num_elements = Dict{NTuple{3, Int}, Int}(
            (1, 1, 0) => 0,
            (1, 2, 0) => 0,
            (1, 1, 1) => 2,
            (2, 1, 0) => 0,
            (2, 2, 0) => 0,
            (2, 1, 1) => 3,
            (3, 1, 0) => 0,
            (3, 2, 0) => 0,
            (3, 1, 1) => 1,
        )
        @test @expected expected_object_num_elements k -> Geometry.get_num_elements(
            geometry, k[1]; local_object_id=k[2], geometric_dim=k[3]
        )

        expected_vertex_coordinates = Dict{Int, NTuple{2, NTuple{1, Float64}}}(
            1 => ((0.0,), (1.0,)), 2 => ((1.0,), (2.0,)), 3 => ((2.0,), (3.0,))
        )
        @test @expected expected_vertex_coordinates k ->
            Geometry.get_vertex_coordinates(geometry, k) op=approx_nested

        expected_canonical_points = Dict{NTuple{3, Int}, Vector{NTuple{1, Float64}}}(
            (1, 0, 3) => [(0.0,)],
            (2, 0, 3) => [(1.0,)],
            (1, 1, 3) => [(0.0,), (0.5,), (1.0,)],
        )
        @test @expected expected_canonical_points k ->
            get_canonical_point_list(Geometry.get_topology(geometry), k...) op=approx_nested

        @test Geometry.get_breakpoints(geometry, 1) == ([0.0, 0.5, 1.0],)
        @test Geometry.get_breakpoints_per_dim(geometry, 1, 1) == [0.0, 0.5, 1.0]
        @test Geometry.get_breakpoint(geometry, 1, 1, 1) == 0.0
    end

    @testset "100 patches" verbose = true begin
        geometry = Geometry.CartesianGeometry(
            ntuple(100) do i
                return (LinRange((i - 1) * 1.0, i * 1.0, i + 1),)
            end,
            Topology.MeshTopology(ntuple(i -> (i, i + 1), 100), Topology.LINE),
        )

        @test Geometry.get_manifold_dim(geometry) == 1
        @test Geometry.get_image_dim(geometry) == 1
        @test Geometry.get_num_patches(geometry) == 100
        @test eltype(geometry) == Float64
        @test Geometry.get_num_elements(geometry) == 5050
        @test TensorProducts.get_num_objects(geometry) == 5050
        @test Geometry.get_factor_manifold_indices(geometry) == ((1,),)
        xi = Points.TensorProductPoints((LinRange(0.0, 1.0, 3),))
        @test Geometry.get_factor_evaluation_points(geometry, xi) ==
            (Points.TensorProductPoints((LinRange(0.0, 1.0, 3),)),)

        expected_num_elements = Dict{Int, Int}(1 => 1, 2 => 2, 67 => 67, 100 => 100)
        @test @expected expected_num_elements k -> Geometry.get_num_elements(geometry, k)
        expected_factor_num_elements = Dict{Int, NTuple{1, Int}}(
            1 => (1,), 2 => (2,), 67 => (67,), 100 => (100,)
        )
        @test @expected expected_factor_num_elements k ->
            Geometry.get_factor_num_elements(geometry, k)
        expected_breakpoints = Dict{Int, NTuple{1, Vector{Float64}}}(
            1 => ([0.0, 1.0],),
            2 => ([1.0, 1.5, 2.0],),
            67 => ([
                66.0,
                66.01492537313433,
                66.02985074626866,
                66.04477611940298,
                66.05970149253731,
                66.07462686567163,
                66.08955223880596,
                66.1044776119403,
                66.11940298507463,
                66.13432835820896,
                66.1492537313433,
                66.16417910447761,
                66.17910447761194,
                66.19402985074626,
                66.2089552238806,
                66.22388059701493,
                66.23880597014926,
                66.25373134328358,
                66.26865671641791,
                66.28358208955224,
                66.29850746268657,
                66.31343283582089,
                66.32835820895522,
                66.34328358208955,
                66.35820895522389,
                66.37313432835822,
                66.38805970149254,
                66.40298507462686,
                66.41791044776119,
                66.43283582089552,
                66.44776119402985,
                66.46268656716418,
                66.4776119402985,
                66.49253731343283,
                66.50746268656717,
                66.5223880597015,
                66.53731343283582,
                66.55223880597015,
                66.56716417910448,
                66.58208955223881,
                66.59701492537314,
                66.61194029850746,
                66.62686567164178,
                66.64179104477611,
                66.65671641791045,
                66.67164179104478,
                66.68656716417911,
                66.70149253731343,
                66.71641791044776,
                66.73134328358209,
                66.74626865671641,
                66.76119402985074,
                66.77611940298507,
                66.7910447761194,
                66.80597014925374,
                66.82089552238806,
                66.83582089552239,
                66.85074626865672,
                66.86567164179104,
                66.88059701492537,
                66.8955223880597,
                66.91044776119404,
                66.92537313432835,
                66.94029850746269,
                66.95522388059702,
                66.97014925373134,
                66.98507462686567,
                67.0,
            ],),
            100 => ([
                99.0,
                99.01,
                99.02,
                99.03,
                99.04,
                99.05,
                99.06,
                99.07,
                99.08,
                99.09,
                99.10,
                99.11,
                99.12,
                99.13,
                99.14,
                99.15,
                99.16,
                99.17,
                99.18,
                99.19,
                99.2,
                99.21,
                99.22,
                99.23,
                99.24,
                99.25,
                99.26,
                99.27,
                99.28,
                99.29,
                99.3,
                99.31,
                99.32,
                99.33,
                99.34,
                99.35,
                99.36,
                99.37,
                99.38,
                99.39,
                99.4,
                99.41,
                99.42,
                99.43,
                99.44,
                99.45,
                99.46,
                99.47,
                99.48,
                99.49,
                99.5,
                99.51,
                99.52,
                99.53,
                99.54,
                99.55,
                99.56,
                99.57,
                99.58,
                99.59,
                99.6,
                99.61,
                99.62,
                99.63,
                99.64,
                99.65,
                99.66,
                99.67,
                99.68,
                99.69,
                99.7,
                99.71,
                99.72,
                99.73,
                99.74,
                99.75,
                99.76,
                99.77,
                99.78,
                99.79,
                99.8,
                99.81,
                99.82,
                99.83,
                99.84,
                99.85,
                99.86,
                99.87,
                99.88,
                99.89,
                99.9,
                99.91,
                99.92,
                99.93,
                99.94,
                99.95,
                99.96,
                99.97,
                99.98,
                99.99,
                100.0,
            ],),
        )
        @test @expected expected_breakpoints k -> Geometry.get_breakpoints(geometry, k) op=approx_all
        expected_cart_num_elements = Dict{
            Int, CartesianIndices{1, NTuple{1, Base.OneTo{Int}}}
        }(
            1 => CartesianIndices((1,)),
            2 => CartesianIndices((2,)),
            67 => CartesianIndices((67,)),
            100 => CartesianIndices((100,)),
        )
        @test @expected expected_cart_num_elements k ->
            Geometry.get_cart_num_elements(geometry, k)
        expected_lin_num_elements = Dict{Int, LinearIndices{1, NTuple{1, Base.OneTo{Int}}}}(
            1 => LinearIndices((1,)),
            2 => LinearIndices((2,)),
            67 => LinearIndices((67,)),
            100 => LinearIndices((100,)),
        )
        @test @expected expected_lin_num_elements k ->
            Geometry.get_lin_num_elements(geometry, k)

        expected_patch_ids = Dict{Int, Int}(
            1 => 1, 2 => 2, 3 => 2, 10 => 4, 12 => 5, 5050 => 100
        )
        @test @expected expected_patch_ids k -> Geometry.get_patch_id(geometry, k)
        expected_patch_and_local_element_ids = Dict{Int, Tuple{Int, Int}}(
            1 => (1, 1),
            2 => (2, 1),
            3 => (2, 2),
            10 => (4, 4),
            12 => (5, 2),
            5050 => (100, 100),
        )
        @test @expected expected_patch_and_local_element_ids k ->
            Geometry.get_patch_and_local_element_id(geometry, k)
        expected_global_element_ids = Dict{Tuple{Int, Int}, Int}(
            (1, 1) => 1,
            (2, 1) => 2,
            (2, 2) => 3,
            (4, 4) => 10,
            (5, 2) => 12,
            (100, 100) => 5050,
        )
        @test @expected expected_global_element_ids k ->
            Geometry.get_global_element_id(geometry, k...)
        expected_factor_element_ids = Dict{Int, Tuple{NTuple{1, Int}, Int}}(
            1 => ((1,), 1),
            2 => ((1,), 2),
            3 => ((2,), 2),
            10 => ((4,), 4),
            12 => ((2,), 5),
            5050 => ((100,), 100),
        )
        @test @expected expected_factor_element_ids k ->
            Geometry.get_factor_element_ids(geometry, k)

        expected_element_measures = Dict{Int, Float64}(
            1 => 1.0,
            2 => 0.5,
            3 => 0.5,
            10 => 0.25,
            12 => 0.20000000000000018,
            5050 => 0.010000000000005116,
        )
        @test @expected expected_element_measures k ->
            Geometry.get_element_measure(geometry, k) op=approx_scalar
        expected_element_lengths = Dict{Int, NTuple{1, Float64}}(
            1 => (1.0,),
            2 => (0.5,),
            3 => (0.5,),
            10 => (0.25,),
            12 => (0.20000000000000018,),
            5050 => (0.010000000000005116,),
        )
        @test @expected expected_element_lengths k ->
            Geometry.get_element_lengths(geometry, k) op=approx_all
        expected_element_vertices = Dict{Int, NTuple{1, NTuple{2, Float64}}}(
            1 => ((0.0, 1.0),),
            2 => ((1.0, 1.5),),
            3 => ((1.5, 2.0),),
            10 => ((3.75, 4.0),),
            12 => ((4.2, 4.4),),
            5050 => ((99.99, 100.0),),
        )
        @test @expected expected_element_vertices k ->
            Geometry.get_element_vertices(geometry, k) op=approx_nested

        evaluations = Dict{Int, Matrix{Float64}}(
            1 => [0.0; 0.5; 1.0;;],
            2 => [1.0; 1.25; 1.5;;],
            3 => [1.5; 1.75; 2.0;;],
            10 => [3.75; 3.875; 4.0;;],
            12 => [4.2; 4.300000000000001; 4.4;;],
            5050 => [99.99; 99.995; 100.0;;],
        )
        @test @expected evaluations k -> Geometry.evaluate(geometry, k, xi) op=approx_scalar
        jacobians = Dict{Int, Vector{Matrix{Float64}}}(
            1 => [[1.0;;], [1.0;;], [1.0;;]],
            2 => [[0.5;;], [0.5;;], [0.5;;]],
            3 => [[0.5;;], [0.5;;], [0.5;;]],
            10 => [[0.25;;], [0.25;;], [0.25;;]],
            12 =>
                [[0.20000000000000018;;], [0.20000000000000018;;], [0.20000000000000018;;]],
            5050 => [
                [0.010000000000005116;;],
                [0.010000000000005116;;],
                [0.010000000000005116;;],
            ],
        )
        @test @expected jacobians k -> Geometry.jacobian(geometry, k, xi) op=approx_all
        # The Hessian of a Cartesian geometry vanishes.
        expected_hessian_norms = Dict(
            1 => 0.0, 2 => 0.0, 3 => 0.0, 10 => 0.0, 12 => 0.0, 5050 => 0.0
        )
        @test @expected expected_hessian_norms k -> sum(
            hessian -> sum(component -> sum(abs, component), hessian),
            Geometry.hessian(geometry, k, xi),
        )

        expected_elements = Dict{NTuple{3, Int}, Vector{Int}}(
            (1, 1, 0) => [1],
            (1, 2, 0) => [1],
            (1, 1, 1) => [1],
            (2, 1, 0) => [2],
            (2, 2, 0) => [3],
            (2, 1, 1) => [2, 3],
            (67, 1, 0) => [2212],
            (67, 2, 0) => [2278],
            (67, 1, 1) => [
                2212,
                2213,
                2214,
                2215,
                2216,
                2217,
                2218,
                2219,
                2220,
                2221,
                2222,
                2223,
                2224,
                2225,
                2226,
                2227,
                2228,
                2229,
                2230,
                2231,
                2232,
                2233,
                2234,
                2235,
                2236,
                2237,
                2238,
                2239,
                2240,
                2241,
                2242,
                2243,
                2244,
                2245,
                2246,
                2247,
                2248,
                2249,
                2250,
                2251,
                2252,
                2253,
                2254,
                2255,
                2256,
                2257,
                2258,
                2259,
                2260,
                2261,
                2262,
                2263,
                2264,
                2265,
                2266,
                2267,
                2268,
                2269,
                2270,
                2271,
                2272,
                2273,
                2274,
                2275,
                2276,
                2277,
                2278,
            ],
            (100, 1, 0) => [4951],
            (100, 2, 0) => [5050],
            (100, 1, 1) => [
                4951,
                4952,
                4953,
                4954,
                4955,
                4956,
                4957,
                4958,
                4959,
                4960,
                4961,
                4962,
                4963,
                4964,
                4965,
                4966,
                4967,
                4968,
                4969,
                4970,
                4971,
                4972,
                4973,
                4974,
                4975,
                4976,
                4977,
                4978,
                4979,
                4980,
                4981,
                4982,
                4983,
                4984,
                4985,
                4986,
                4987,
                4988,
                4989,
                4990,
                4991,
                4992,
                4993,
                4994,
                4995,
                4996,
                4997,
                4998,
                4999,
                5000,
                5001,
                5002,
                5003,
                5004,
                5005,
                5006,
                5007,
                5008,
                5009,
                5010,
                5011,
                5012,
                5013,
                5014,
                5015,
                5016,
                5017,
                5018,
                5019,
                5020,
                5021,
                5022,
                5023,
                5024,
                5025,
                5026,
                5027,
                5028,
                5029,
                5030,
                5031,
                5032,
                5033,
                5034,
                5035,
                5036,
                5037,
                5038,
                5039,
                5040,
                5041,
                5042,
                5043,
                5044,
                5045,
                5046,
                5047,
                5048,
                5049,
                5050,
            ],
        )
        @test @expected expected_elements k -> Geometry.get_elements(geometry, k...)
        expected_object_factor_num_elements = Dict{NTuple{3, Int}, NTuple{1, Int}}(
            (1, 1, 0) => (0,),
            (1, 2, 0) => (0,),
            (1, 1, 1) => (1,),
            (2, 1, 0) => (0,),
            (2, 2, 0) => (0,),
            (2, 1, 1) => (2,),
            (67, 1, 0) => (0,),
            (67, 2, 0) => (0,),
            (67, 1, 1) => (67,),
            (100, 1, 0) => (0,),
            (100, 2, 0) => (0,),
            (100, 1, 1) => (100,),
        )
        @test @expected expected_object_factor_num_elements k ->
            Geometry.get_factor_num_elements(geometry, k...)
        expected_object_num_elements = Dict{NTuple{3, Int}, Int}(
            (1, 1, 0) => 0,
            (1, 2, 0) => 0,
            (1, 1, 1) => 1,
            (2, 1, 0) => 0,
            (2, 2, 0) => 0,
            (2, 1, 1) => 2,
            (67, 1, 0) => 0,
            (67, 2, 0) => 0,
            (67, 1, 1) => 67,
            (100, 1, 0) => 0,
            (100, 2, 0) => 0,
            (100, 1, 1) => 100,
        )
        @test @expected expected_object_num_elements k -> Geometry.get_num_elements(
            geometry, k[1]; local_object_id=k[2], geometric_dim=k[3]
        )

        expected_vertex_coordinates = Dict{Int, NTuple{2, NTuple{1, Float64}}}(
            1 => ((0.0,), (1.0,)),
            2 => ((1.0,), (2.0,)),
            67 => ((66.0,), (67.0,)),
            100 => ((99.0,), (100.0,)),
        )
        @test @expected expected_vertex_coordinates k ->
            Geometry.get_vertex_coordinates(geometry, k) op=approx_nested

        expected_canonical_points = Dict{NTuple{3, Int}, Vector{NTuple{1, Float64}}}(
            (1, 0, 3) => [(0.0,)],
            (2, 0, 3) => [(1.0,)],
            (1, 1, 3) => [(0.0,), (0.5,), (1.0,)],
        )
        @test @expected expected_canonical_points k ->
            get_canonical_point_list(Geometry.get_topology(geometry), k...) op=approx_nested

        @test Geometry.get_breakpoints(geometry, 1) == ([0.0, 1.0],)
        @test Geometry.get_breakpoints_per_dim(geometry, 1, 1) == [0.0, 1.0]
        @test Geometry.get_breakpoint(geometry, 1, 1, 1) == 0.0
        # Patch i has i elements.
        @test Geometry.get_num_elements_per_patch(geometry) == Tuple(1:100)
        @test @expected Dict(patch_id => patch_id for patch_id in 1:100) k ->
            Geometry.get_num_elements(geometry, k)
        @test @expected Dict(patch_id => (patch_id,) for patch_id in 1:100) k ->
            Geometry.get_factor_num_elements(geometry, k)
        # The elements are numbered consecutively over the patches, so that the first
        # element of patch i has id i (i - 1) / 2 + 1.
        @test @expected Dict(
            patch_id => patch_id * (patch_id - 1) ÷ 2 + 1 for patch_id in 1:100
        ) k -> Geometry.get_global_element_id(geometry, k, 1)
        @test @expected Dict(
            patch_id => patch_id * (patch_id + 1) ÷ 2 for patch_id in 1:100
        ) k -> Geometry.get_global_element_id(geometry, k, k)
        # The elements of patch i have length 1 / i. The breakpoints are generated by LinRange,
        # so the lengths are only accurate up to the rounding of the breakpoints.
        @test @expected Dict(
            element_id => (1.0 / patch_id,) for patch_id in 1:100 for element_id in
            (patch_id * (patch_id - 1) ÷ 2 + 1):(patch_id * (patch_id + 1) ÷ 2)
        ) k -> Geometry.get_element_lengths(geometry, k) op=(a, b) ->
            all(isapprox.(a, b, rtol=1e-10))
    end
end

############################################################################################
#                                            2D                                            #
############################################################################################
@testset "2D" verbose = true begin
    @testset "single patch: LinRange input" verbose = true begin
        geometry = Geometry.CartesianGeometry((
            LinRange(0.5, 2.5, 5), LinRange(-0.75, 0.75, 3)
        ))

        @test Geometry.get_manifold_dim(geometry) == 2
        @test Geometry.get_image_dim(geometry) == 2
        @test Geometry.get_num_patches(geometry) == 1
        @test eltype(geometry) == Float64
        @test Geometry.get_num_elements(geometry) == 8
        @test Geometry.get_num_elements_per_patch(geometry) == (8,)
        @test TensorProducts.get_num_objects(geometry) == 8
        @test Geometry.get_factor_manifold_indices(geometry) == ((1,), (2,))
        xi = Points.TensorProductPoints((LinRange(0.0, 1.0, 3), LinRange(0.0, 1.0, 2)))
        @test Geometry.get_factor_evaluation_points(geometry, xi) == (
            Points.TensorProductPoints((LinRange(0.0, 1.0, 3),)),
            Points.TensorProductPoints((LinRange(0.0, 1.0, 2),)),
        )

        expected_num_elements = Dict{Int, Int}(1 => 8)
        @test @expected expected_num_elements k -> Geometry.get_num_elements(geometry, k)
        expected_factor_num_elements = Dict{Int, NTuple{2, Int}}(1 => (4, 2))
        @test @expected expected_factor_num_elements k ->
            Geometry.get_factor_num_elements(geometry, k)
        @test collect(Geometry.get_factor_num_elements(geometry)) == [(4, 2)]
        expected_breakpoints = Dict{Int, NTuple{2, Vector{Float64}}}(
            1 => ([0.5, 1.0, 1.5, 2.0, 2.5], [-0.75, 0.0, 0.75])
        )
        @test @expected expected_breakpoints k -> Geometry.get_breakpoints(geometry, k)
        expected_cart_num_elements = Dict{
            Int, CartesianIndices{2, NTuple{2, Base.OneTo{Int}}}
        }(
            1 => CartesianIndices((4, 2))
        )
        @test @expected expected_cart_num_elements k ->
            Geometry.get_cart_num_elements(geometry, k)
        expected_lin_num_elements = Dict{Int, LinearIndices{2, NTuple{2, Base.OneTo{Int}}}}(
            1 => LinearIndices((4, 2))
        )
        @test @expected expected_lin_num_elements k ->
            Geometry.get_lin_num_elements(geometry, k)

        expected_patch_ids = Dict{Int, Int}(
            1 => 1, 2 => 1, 3 => 1, 4 => 1, 5 => 1, 6 => 1, 7 => 1, 8 => 1
        )
        @test @expected expected_patch_ids k -> Geometry.get_patch_id(geometry, k)
        expected_patch_and_local_element_ids = Dict{Int, Tuple{Int, Int}}(
            1 => (1, 1),
            2 => (1, 2),
            3 => (1, 3),
            4 => (1, 4),
            5 => (1, 5),
            6 => (1, 6),
            7 => (1, 7),
            8 => (1, 8),
        )
        @test @expected expected_patch_and_local_element_ids k ->
            Geometry.get_patch_and_local_element_id(geometry, k)
        expected_global_element_ids = Dict{Tuple{Int, Int}, Int}(
            (1, 1) => 1,
            (1, 2) => 2,
            (1, 3) => 3,
            (1, 4) => 4,
            (1, 5) => 5,
            (1, 6) => 6,
            (1, 7) => 7,
            (1, 8) => 8,
        )
        @test @expected expected_global_element_ids k ->
            Geometry.get_global_element_id(geometry, k...)
        expected_factor_element_ids = Dict{Int, Tuple{NTuple{2, Int}, Int}}(
            1 => ((1, 1), 1),
            2 => ((2, 1), 1),
            3 => ((3, 1), 1),
            4 => ((4, 1), 1),
            5 => ((1, 2), 1),
            6 => ((2, 2), 1),
            7 => ((3, 2), 1),
            8 => ((4, 2), 1),
        )
        @test @expected expected_factor_element_ids k ->
            Geometry.get_factor_element_ids(geometry, k)

        expected_element_measures = Dict{Int, Float64}(
            1 => 0.375,
            2 => 0.375,
            3 => 0.375,
            4 => 0.375,
            5 => 0.375,
            6 => 0.375,
            7 => 0.375,
            8 => 0.375,
        )
        @test @expected expected_element_measures k ->
            Geometry.get_element_measure(geometry, k) op=approx_scalar
        expected_element_lengths = Dict{Int, NTuple{2, Float64}}(
            1 => (0.5, 0.75),
            2 => (0.5, 0.75),
            3 => (0.5, 0.75),
            4 => (0.5, 0.75),
            5 => (0.5, 0.75),
            6 => (0.5, 0.75),
            7 => (0.5, 0.75),
            8 => (0.5, 0.75),
        )
        @test @expected expected_element_lengths k ->
            Geometry.get_element_lengths(geometry, k) op=approx_all
        expected_element_vertices = Dict{Int, NTuple{2, NTuple{2, Float64}}}(
            1 => ((0.5, 1.0), (-0.75, 0.0)),
            2 => ((1.0, 1.5), (-0.75, 0.0)),
            3 => ((1.5, 2.0), (-0.75, 0.0)),
            4 => ((2.0, 2.5), (-0.75, 0.0)),
            5 => ((0.5, 1.0), (0.0, 0.75)),
            6 => ((1.0, 1.5), (0.0, 0.75)),
            7 => ((1.5, 2.0), (0.0, 0.75)),
            8 => ((2.0, 2.5), (0.0, 0.75)),
        )
        @test @expected expected_element_vertices k ->
            Geometry.get_element_vertices(geometry, k) op=approx_nested

        evaluations = Dict{Int, Matrix{Float64}}(
            1 => [0.5 -0.75; 0.75 -0.75; 1.0 -0.75; 0.5 0.0; 0.75 0.0; 1.0 0.0],
            2 => [1.0 -0.75; 1.25 -0.75; 1.5 -0.75; 1.0 0.0; 1.25 0.0; 1.5 0.0],
            3 => [1.5 -0.75; 1.75 -0.75; 2.0 -0.75; 1.5 0.0; 1.75 0.0; 2.0 0.0],
            4 => [2.0 -0.75; 2.25 -0.75; 2.5 -0.75; 2.0 0.0; 2.25 0.0; 2.5 0.0],
            5 => [0.5 0.0; 0.75 0.0; 1.0 0.0; 0.5 0.75; 0.75 0.75; 1.0 0.75],
            6 => [1.0 0.0; 1.25 0.0; 1.5 0.0; 1.0 0.75; 1.25 0.75; 1.5 0.75],
            7 => [1.5 0.0; 1.75 0.0; 2.0 0.0; 1.5 0.75; 1.75 0.75; 2.0 0.75],
            8 => [2.0 0.0; 2.25 0.0; 2.5 0.0; 2.0 0.75; 2.25 0.75; 2.5 0.75],
        )
        @test @expected evaluations k -> Geometry.evaluate(geometry, k, xi) op=approx_scalar
        jacobians = Dict{Int, Vector{Matrix{Float64}}}(
            1 => [
                [0.5 0.0; 0.0 0.75],
                [0.5 0.0; 0.0 0.75],
                [0.5 0.0; 0.0 0.75],
                [0.5 0.0; 0.0 0.75],
                [0.5 0.0; 0.0 0.75],
                [0.5 0.0; 0.0 0.75],
            ],
            2 => [
                [0.5 0.0; 0.0 0.75],
                [0.5 0.0; 0.0 0.75],
                [0.5 0.0; 0.0 0.75],
                [0.5 0.0; 0.0 0.75],
                [0.5 0.0; 0.0 0.75],
                [0.5 0.0; 0.0 0.75],
            ],
            3 => [
                [0.5 0.0; 0.0 0.75],
                [0.5 0.0; 0.0 0.75],
                [0.5 0.0; 0.0 0.75],
                [0.5 0.0; 0.0 0.75],
                [0.5 0.0; 0.0 0.75],
                [0.5 0.0; 0.0 0.75],
            ],
            4 => [
                [0.5 0.0; 0.0 0.75],
                [0.5 0.0; 0.0 0.75],
                [0.5 0.0; 0.0 0.75],
                [0.5 0.0; 0.0 0.75],
                [0.5 0.0; 0.0 0.75],
                [0.5 0.0; 0.0 0.75],
            ],
            5 => [
                [0.5 0.0; 0.0 0.75],
                [0.5 0.0; 0.0 0.75],
                [0.5 0.0; 0.0 0.75],
                [0.5 0.0; 0.0 0.75],
                [0.5 0.0; 0.0 0.75],
                [0.5 0.0; 0.0 0.75],
            ],
            6 => [
                [0.5 0.0; 0.0 0.75],
                [0.5 0.0; 0.0 0.75],
                [0.5 0.0; 0.0 0.75],
                [0.5 0.0; 0.0 0.75],
                [0.5 0.0; 0.0 0.75],
                [0.5 0.0; 0.0 0.75],
            ],
            7 => [
                [0.5 0.0; 0.0 0.75],
                [0.5 0.0; 0.0 0.75],
                [0.5 0.0; 0.0 0.75],
                [0.5 0.0; 0.0 0.75],
                [0.5 0.0; 0.0 0.75],
                [0.5 0.0; 0.0 0.75],
            ],
            8 => [
                [0.5 0.0; 0.0 0.75],
                [0.5 0.0; 0.0 0.75],
                [0.5 0.0; 0.0 0.75],
                [0.5 0.0; 0.0 0.75],
                [0.5 0.0; 0.0 0.75],
                [0.5 0.0; 0.0 0.75],
            ],
        )
        @test @expected jacobians k -> Geometry.jacobian(geometry, k, xi) op=approx_all
        # The Hessian of a Cartesian geometry vanishes.
        expected_hessian_norms = Dict(
            1 => 0.0, 2 => 0.0, 3 => 0.0, 4 => 0.0, 5 => 0.0, 6 => 0.0, 7 => 0.0, 8 => 0.0
        )
        @test @expected expected_hessian_norms k -> sum(
            hessian -> sum(component -> sum(abs, component), hessian),
            Geometry.hessian(geometry, k, xi),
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
        )
        @test @expected expected_object_factor_num_elements k ->
            Geometry.get_factor_num_elements(geometry, k...)
        expected_object_num_elements = Dict{NTuple{3, Int}, Int}(
            (1, 1, 0) => 0,
            (1, 2, 0) => 0,
            (1, 3, 0) => 0,
            (1, 4, 0) => 0,
            (1, 1, 1) => 0,
            (1, 2, 1) => 0,
            (1, 3, 1) => 0,
            (1, 4, 1) => 0,
            (1, 1, 2) => 8,
        )
        @test @expected expected_object_num_elements k -> Geometry.get_num_elements(
            geometry, k[1]; local_object_id=k[2], geometric_dim=k[3]
        )

        expected_vertex_coordinates = Dict{Int, NTuple{4, NTuple{2, Float64}}}(
            1 => ((0.5, -0.75), (2.5, -0.75), (2.5, 0.75), (0.5, 0.75))
        )
        @test @expected expected_vertex_coordinates k ->
            Geometry.get_vertex_coordinates(geometry, k) op=approx_nested
        expected_edge_coordinates = Dict{Int, Any}(
            1 => (
                ((0.5, -0.75), (0.5, 0.75)),
                ((2.5, -0.75), (2.5, 0.75)),
                ((0.5, -0.75), (2.5, -0.75)),
                ((0.5, 0.75), (2.5, 0.75)),
            ),
        )
        @test @expected expected_edge_coordinates k ->
            Geometry.get_edge_coordinates(geometry, k) op=approx_flat

        expected_canonical_points = Dict{NTuple{3, Int}, Vector{NTuple{2, Float64}}}(
            (1, 0, 3) => [(0.0, 0.0)],
            (2, 0, 3) => [(1.0, 0.0)],
            (3, 0, 3) => [(1.0, 1.0)],
            (4, 0, 3) => [(0.0, 1.0)],
            (1, 1, 3) => [(0.0, 0.0), (0.0, 0.5), (0.0, 1.0)],
            (2, 1, 3) => [(1.0, 0.0), (1.0, 0.5), (1.0, 1.0)],
            (3, 1, 3) => [(0.0, 0.0), (0.5, 0.0), (1.0, 0.0)],
            (4, 1, 3) => [(0.0, 1.0), (0.5, 1.0), (1.0, 1.0)],
            (1, 2, 3) => [
                (0.0, 0.0),
                (0.5, 0.0),
                (1.0, 0.0),
                (0.0, 0.5),
                (0.5, 0.5),
                (1.0, 0.5),
                (0.0, 1.0),
                (0.5, 1.0),
                (1.0, 1.0),
            ],
        )
        @test @expected expected_canonical_points k ->
            get_canonical_point_list(Geometry.get_topology(geometry), k...) op=approx_nested

        @test Geometry.get_breakpoints(geometry, 1) ==
            ([0.5, 1.0, 1.5, 2.0, 2.5], [-0.75, 0.0, 0.75])
        @test Geometry.get_breakpoints_per_dim(geometry, 1, 1) == [0.5, 1.0, 1.5, 2.0, 2.5]
        @test Geometry.get_breakpoint(geometry, 1, 1, 1) == 0.5
    end

    # The first patch has more elements than the second.
    @testset "two patches: homogeneous input" verbose = true begin
        geometry = Geometry.CartesianGeometry(
            (
                (LinRange(-0.5, 2.5, 16), LinRange(-0.5, 2.5, 31)),
                (LinRange(2.5, 3.0, 4), LinRange(-0.5, 2.5, 9)),
            ),
            # The patches meet along x = 2.5, so they share vertices 2 and 3.
            Topology.MeshTopology(((1, 2, 3, 4), (2, 5, 6, 3)), Topology.QUAD),
        )

        @test Geometry.get_manifold_dim(geometry) == 2
        @test Geometry.get_image_dim(geometry) == 2
        @test Geometry.get_num_patches(geometry) == 2
        @test eltype(geometry) == Float64
        @test Geometry.get_num_elements(geometry) == 474
        @test Geometry.get_num_elements_per_patch(geometry) == (450, 24)
        @test TensorProducts.get_num_objects(geometry) == 474
        @test Geometry.get_factor_manifold_indices(geometry) == ((1,), (2,))
        xi = Points.TensorProductPoints((LinRange(0.0, 1.0, 3), LinRange(0.0, 1.0, 2)))
        @test Geometry.get_factor_evaluation_points(geometry, xi) == (
            Points.TensorProductPoints((LinRange(0.0, 1.0, 3),)),
            Points.TensorProductPoints((LinRange(0.0, 1.0, 2),)),
        )

        expected_num_elements = Dict{Int, Int}(1 => 450, 2 => 24)
        @test @expected expected_num_elements k -> Geometry.get_num_elements(geometry, k)
        expected_factor_num_elements = Dict{Int, NTuple{2, Int}}(1 => (15, 30), 2 => (3, 8))
        @test @expected expected_factor_num_elements k ->
            Geometry.get_factor_num_elements(geometry, k)
        @test collect(Geometry.get_factor_num_elements(geometry)) == [(15, 30), (3, 8)]
        expected_breakpoints = Dict{Int, NTuple{2, Vector{Float64}}}(
            1 => (
                [
                    -0.5,
                    -0.3,
                    -0.1,
                    0.1,
                    0.3,
                    0.5,
                    0.7,
                    0.9,
                    1.1,
                    1.3,
                    1.5,
                    1.7,
                    1.9,
                    2.1,
                    2.3,
                    2.5,
                ],
                [
                    -0.5,
                    -0.4,
                    -0.3,
                    -0.2,
                    -0.1,
                    -0.0,
                    0.1,
                    0.2,
                    0.3,
                    0.4,
                    0.5,
                    0.6,
                    0.7,
                    0.8,
                    0.9,
                    1.0,
                    1.1,
                    1.2,
                    1.3,
                    1.4,
                    1.5,
                    1.6,
                    1.7,
                    1.8,
                    1.9,
                    2.0,
                    2.1,
                    2.2,
                    2.3,
                    2.4,
                    2.5,
                ],
            ),
            2 => (
                [2.5, 8 / 3, 17 / 6, 3.0],
                [-0.5, -0.125, 0.25, 0.625, 1.0, 1.375, 1.75, 2.125, 2.5],
            ),
        )
        @test @expected expected_breakpoints k -> Geometry.get_breakpoints(geometry, k) op=approx_all
        expected_cart_num_elements = Dict{
            Int, CartesianIndices{2, NTuple{2, Base.OneTo{Int}}}
        }(
            1 => CartesianIndices((15, 30)), 2 => CartesianIndices((3, 8))
        )
        @test @expected expected_cart_num_elements k ->
            Geometry.get_cart_num_elements(geometry, k)
        expected_lin_num_elements = Dict{Int, LinearIndices{2, NTuple{2, Base.OneTo{Int}}}}(
            1 => LinearIndices((15, 30)), 2 => LinearIndices((3, 8))
        )
        @test @expected expected_lin_num_elements k ->
            Geometry.get_lin_num_elements(geometry, k)

        expected_patch_ids = Dict{Int, Int}(
            1 => 1, 2 => 1, 16 => 1, 450 => 1, 451 => 2, 452 => 2, 463 => 2, 474 => 2
        )
        @test @expected expected_patch_ids k -> Geometry.get_patch_id(geometry, k)
        expected_patch_and_local_element_ids = Dict{Int, Tuple{Int, Int}}(
            1 => (1, 1),
            2 => (1, 2),
            16 => (1, 16),
            450 => (1, 450),
            451 => (2, 1),
            452 => (2, 2),
            463 => (2, 13),
            474 => (2, 24),
        )
        @test @expected expected_patch_and_local_element_ids k ->
            Geometry.get_patch_and_local_element_id(geometry, k)
        expected_global_element_ids = Dict{Tuple{Int, Int}, Int}(
            (1, 1) => 1,
            (1, 2) => 2,
            (1, 16) => 16,
            (1, 450) => 450,
            (2, 1) => 451,
            (2, 2) => 452,
            (2, 13) => 463,
            (2, 24) => 474,
        )
        @test @expected expected_global_element_ids k ->
            Geometry.get_global_element_id(geometry, k...)
        expected_factor_element_ids = Dict{Int, Tuple{NTuple{2, Int}, Int}}(
            1 => ((1, 1), 1),
            2 => ((2, 1), 1),
            16 => ((1, 2), 1),
            450 => ((15, 30), 1),
            451 => ((1, 1), 2),
            452 => ((2, 1), 2),
            463 => ((1, 5), 2),
            474 => ((3, 8), 2),
        )
        @test @expected expected_factor_element_ids k ->
            Geometry.get_factor_element_ids(geometry, k)

        expected_element_measures = Dict{Int, Float64}(
            1 => 0.01999999999999999,
            2 => 0.019999999999999997,
            16 => 0.01999999999999999,
            450 => 0.01999999999999999,
            451 => 0.06250000000000011,
            452 => 0.062499999999999944,
            463 => 0.06250000000000011,
            474 => 0.062499999999999944,
        )
        @test @expected expected_element_measures k ->
            Geometry.get_element_measure(geometry, k) op=approx_scalar
        expected_element_lengths = Dict{Int, NTuple{2, Float64}}(
            1 => (0.19999999999999996, 0.09999999999999998),
            2 => (0.2, 0.09999999999999998),
            16 => (0.19999999999999996, 0.09999999999999998),
            450 => (0.19999999999999973, 0.10000000000000009),
            451 => (0.16666666666666696, 0.375),
            452 => (0.16666666666666652, 0.375),
            463 => (0.16666666666666696, 0.375),
            474 => (0.16666666666666652, 0.375),
        )
        @test @expected expected_element_lengths k ->
            Geometry.get_element_lengths(geometry, k) op=approx_all
        expected_element_vertices = Dict{Int, NTuple{2, NTuple{2, Float64}}}(
            1 => ((-0.5, -0.30000000000000004), (-0.5, -0.4)),
            2 => ((-0.30000000000000004, -0.10000000000000003), (-0.5, -0.4)),
            16 => ((-0.5, -0.30000000000000004), (-0.4, -0.30000000000000004)),
            450 => ((2.3000000000000003, 2.5), (2.4, 2.5)),
            451 => ((2.5, 2.666666666666667), (-0.5, -0.125)),
            452 => ((2.666666666666667, 2.8333333333333335), (-0.5, -0.125)),
            463 => ((2.5, 2.666666666666667), (1.0, 1.375)),
            474 => ((2.8333333333333335, 3.0), (2.125, 2.5)),
        )
        @test @expected expected_element_vertices k ->
            Geometry.get_element_vertices(geometry, k) op=approx_nested

        evaluations = Dict{Int, Matrix{Float64}}(
            1 => [
                -0.5 -0.5;
                -0.4 -0.5;
                -0.30000000000000004 -0.5;
                -0.5 -0.4;
                -0.4 -0.4;
                -0.30000000000000004 -0.4
            ],
            2 => [
                -0.30000000000000004 -0.5;
                -0.20000000000000004 -0.5;
                -0.10000000000000003 -0.5;
                -0.30000000000000004 -0.4;
                -0.20000000000000004 -0.4;
                -0.10000000000000003 -0.4
            ],
            16 => [
                -0.5 -0.4;
                -0.4 -0.4;
                -0.30000000000000004 -0.4;
                -0.5 -0.30000000000000004;
                -0.4 -0.30000000000000004;
                -0.30000000000000004 -0.30000000000000004
            ],
            450 => [
                2.3000000000000003 2.4;
                2.4000000000000004 2.4;
                2.5 2.4;
                2.3000000000000003 2.5;
                2.4000000000000004 2.5;
                2.5 2.5
            ],
            451 => [
                2.5 -0.5;
                2.5833333333333335 -0.5;
                2.666666666666667 -0.5;
                2.5 -0.125;
                2.5833333333333335 -0.125;
                2.666666666666667 -0.125
            ],
            452 => [
                2.666666666666667 -0.5;
                2.75 -0.5;
                2.8333333333333335 -0.5;
                2.666666666666667 -0.125;
                2.75 -0.125;
                2.8333333333333335 -0.125
            ],
            463 => [
                2.5 1.0;
                2.5833333333333335 1.0;
                2.666666666666667 1.0;
                2.5 1.375;
                2.5833333333333335 1.375;
                2.666666666666667 1.375
            ],
            474 => [
                2.8333333333333335 2.125;
                2.916666666666667 2.125;
                3.0 2.125;
                2.8333333333333335 2.5;
                2.916666666666667 2.5;
                3.0 2.5
            ],
        )
        @test @expected evaluations k -> Geometry.evaluate(geometry, k, xi) op=approx_scalar
        jacobians = Dict{Int, Vector{Matrix{Float64}}}(
            1 => [
                [0.19999999999999996 0.0; 0.0 0.09999999999999998],
                [0.19999999999999996 0.0; 0.0 0.09999999999999998],
                [0.19999999999999996 0.0; 0.0 0.09999999999999998],
                [0.19999999999999996 0.0; 0.0 0.09999999999999998],
                [0.19999999999999996 0.0; 0.0 0.09999999999999998],
                [0.19999999999999996 0.0; 0.0 0.09999999999999998],
            ],
            2 => [
                [0.2 0.0; 0.0 0.09999999999999998],
                [0.2 0.0; 0.0 0.09999999999999998],
                [0.2 0.0; 0.0 0.09999999999999998],
                [0.2 0.0; 0.0 0.09999999999999998],
                [0.2 0.0; 0.0 0.09999999999999998],
                [0.2 0.0; 0.0 0.09999999999999998],
            ],
            16 => [
                [0.19999999999999996 0.0; 0.0 0.09999999999999998],
                [0.19999999999999996 0.0; 0.0 0.09999999999999998],
                [0.19999999999999996 0.0; 0.0 0.09999999999999998],
                [0.19999999999999996 0.0; 0.0 0.09999999999999998],
                [0.19999999999999996 0.0; 0.0 0.09999999999999998],
                [0.19999999999999996 0.0; 0.0 0.09999999999999998],
            ],
            450 => [
                [0.19999999999999973 0.0; 0.0 0.10000000000000009],
                [0.19999999999999973 0.0; 0.0 0.10000000000000009],
                [0.19999999999999973 0.0; 0.0 0.10000000000000009],
                [0.19999999999999973 0.0; 0.0 0.10000000000000009],
                [0.19999999999999973 0.0; 0.0 0.10000000000000009],
                [0.19999999999999973 0.0; 0.0 0.10000000000000009],
            ],
            451 => [
                [0.16666666666666696 0.0; 0.0 0.375],
                [0.16666666666666696 0.0; 0.0 0.375],
                [0.16666666666666696 0.0; 0.0 0.375],
                [0.16666666666666696 0.0; 0.0 0.375],
                [0.16666666666666696 0.0; 0.0 0.375],
                [0.16666666666666696 0.0; 0.0 0.375],
            ],
            452 => [
                [0.16666666666666652 0.0; 0.0 0.375],
                [0.16666666666666652 0.0; 0.0 0.375],
                [0.16666666666666652 0.0; 0.0 0.375],
                [0.16666666666666652 0.0; 0.0 0.375],
                [0.16666666666666652 0.0; 0.0 0.375],
                [0.16666666666666652 0.0; 0.0 0.375],
            ],
            463 => [
                [0.16666666666666696 0.0; 0.0 0.375],
                [0.16666666666666696 0.0; 0.0 0.375],
                [0.16666666666666696 0.0; 0.0 0.375],
                [0.16666666666666696 0.0; 0.0 0.375],
                [0.16666666666666696 0.0; 0.0 0.375],
                [0.16666666666666696 0.0; 0.0 0.375],
            ],
            474 => [
                [0.16666666666666652 0.0; 0.0 0.375],
                [0.16666666666666652 0.0; 0.0 0.375],
                [0.16666666666666652 0.0; 0.0 0.375],
                [0.16666666666666652 0.0; 0.0 0.375],
                [0.16666666666666652 0.0; 0.0 0.375],
                [0.16666666666666652 0.0; 0.0 0.375],
            ],
        )
        @test @expected jacobians k -> Geometry.jacobian(geometry, k, xi) op=approx_all
        # The Hessian of a Cartesian geometry vanishes.
        expected_hessian_norms = Dict(
            1 => 0.0,
            2 => 0.0,
            16 => 0.0,
            450 => 0.0,
            451 => 0.0,
            452 => 0.0,
            463 => 0.0,
            474 => 0.0,
        )
        @test @expected expected_hessian_norms k -> sum(
            hessian -> sum(component -> sum(abs, component), hessian),
            Geometry.hessian(geometry, k, xi),
        )

        expected_elements = Dict{NTuple{3, Int}, Vector{Int}}(
            (1, 1, 0) => [1],
            (1, 2, 0) => [15],
            (1, 3, 0) => [450],
            (1, 4, 0) => [436],
            (1, 1, 1) => [
                1,
                16,
                31,
                46,
                61,
                76,
                91,
                106,
                121,
                136,
                151,
                166,
                181,
                196,
                211,
                226,
                241,
                256,
                271,
                286,
                301,
                316,
                331,
                346,
                361,
                376,
                391,
                406,
                421,
                436,
            ],
            (1, 2, 1) => [
                15,
                30,
                45,
                60,
                75,
                90,
                105,
                120,
                135,
                150,
                165,
                180,
                195,
                210,
                225,
                240,
                255,
                270,
                285,
                300,
                315,
                330,
                345,
                360,
                375,
                390,
                405,
                420,
                435,
                450,
            ],
            (1, 3, 1) => [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
            (1, 4, 1) =>
                [436, 437, 438, 439, 440, 441, 442, 443, 444, 445, 446, 447, 448, 449, 450],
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
                101,
                102,
                103,
                104,
                105,
                106,
                107,
                108,
                109,
                110,
                111,
                112,
                113,
                114,
                115,
                116,
                117,
                118,
                119,
                120,
                121,
                122,
                123,
                124,
                125,
                126,
                127,
                128,
                129,
                130,
                131,
                132,
                133,
                134,
                135,
                136,
                137,
                138,
                139,
                140,
                141,
                142,
                143,
                144,
                145,
                146,
                147,
                148,
                149,
                150,
                151,
                152,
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
                253,
                254,
                255,
                256,
                257,
                258,
                259,
                260,
                261,
                262,
                263,
                264,
                265,
                266,
                267,
                268,
                269,
                270,
                271,
                272,
                273,
                274,
                275,
                276,
                277,
                278,
                279,
                280,
                281,
                282,
                283,
                284,
                285,
                286,
                287,
                288,
                289,
                290,
                291,
                292,
                293,
                294,
                295,
                296,
                297,
                298,
                299,
                300,
                301,
                302,
                303,
                304,
                305,
                306,
                307,
                308,
                309,
                310,
                311,
                312,
                313,
                314,
                315,
                316,
                317,
                318,
                319,
                320,
                321,
                322,
                323,
                324,
                325,
                326,
                327,
                328,
                329,
                330,
                331,
                332,
                333,
                334,
                335,
                336,
                337,
                338,
                339,
                340,
                341,
                342,
                343,
                344,
                345,
                346,
                347,
                348,
                349,
                350,
                351,
                352,
                353,
                354,
                355,
                356,
                357,
                358,
                359,
                360,
                361,
                362,
                363,
                364,
                365,
                366,
                367,
                368,
                369,
                370,
                371,
                372,
                373,
                374,
                375,
                376,
                377,
                378,
                379,
                380,
                381,
                382,
                383,
                384,
                385,
                386,
                387,
                388,
                389,
                390,
                391,
                392,
                393,
                394,
                395,
                396,
                397,
                398,
                399,
                400,
                401,
                402,
                403,
                404,
                405,
                406,
                407,
                408,
                409,
                410,
                411,
                412,
                413,
                414,
                415,
                416,
                417,
                418,
                419,
                420,
                421,
                422,
                423,
                424,
                425,
                426,
                427,
                428,
                429,
                430,
                431,
                432,
                433,
                434,
                435,
                436,
                437,
                438,
                439,
                440,
                441,
                442,
                443,
                444,
                445,
                446,
                447,
                448,
                449,
                450,
            ],
            (2, 1, 0) => [451],
            (2, 2, 0) => [453],
            (2, 3, 0) => [474],
            (2, 4, 0) => [472],
            (2, 1, 1) => [451, 454, 457, 460, 463, 466, 469, 472],
            (2, 2, 1) => [453, 456, 459, 462, 465, 468, 471, 474],
            (2, 3, 1) => [451, 452, 453],
            (2, 4, 1) => [472, 473, 474],
            (2, 1, 2) => [
                451,
                452,
                453,
                454,
                455,
                456,
                457,
                458,
                459,
                460,
                461,
                462,
                463,
                464,
                465,
                466,
                467,
                468,
                469,
                470,
                471,
                472,
                473,
                474,
            ],
        )
        @test @expected expected_elements k -> Geometry.get_elements(geometry, k...)
        expected_object_factor_num_elements = Dict{NTuple{3, Int}, NTuple{2, Int}}(
            (1, 1, 0) => (0, 0),
            (1, 2, 0) => (0, 0),
            (1, 3, 0) => (0, 0),
            (1, 4, 0) => (0, 0),
            (1, 1, 1) => (0, 30),
            (1, 2, 1) => (0, 30),
            (1, 3, 1) => (15, 0),
            (1, 4, 1) => (15, 0),
            (1, 1, 2) => (15, 30),
            (2, 1, 0) => (0, 0),
            (2, 2, 0) => (0, 0),
            (2, 3, 0) => (0, 0),
            (2, 4, 0) => (0, 0),
            (2, 1, 1) => (0, 8),
            (2, 2, 1) => (0, 8),
            (2, 3, 1) => (3, 0),
            (2, 4, 1) => (3, 0),
            (2, 1, 2) => (3, 8),
        )
        @test @expected expected_object_factor_num_elements k ->
            Geometry.get_factor_num_elements(geometry, k...)
        expected_object_num_elements = Dict{NTuple{3, Int}, Int}(
            (1, 1, 0) => 0,
            (1, 2, 0) => 0,
            (1, 3, 0) => 0,
            (1, 4, 0) => 0,
            (1, 1, 1) => 0,
            (1, 2, 1) => 0,
            (1, 3, 1) => 0,
            (1, 4, 1) => 0,
            (1, 1, 2) => 450,
            (2, 1, 0) => 0,
            (2, 2, 0) => 0,
            (2, 3, 0) => 0,
            (2, 4, 0) => 0,
            (2, 1, 1) => 0,
            (2, 2, 1) => 0,
            (2, 3, 1) => 0,
            (2, 4, 1) => 0,
            (2, 1, 2) => 24,
        )
        @test @expected expected_object_num_elements k -> Geometry.get_num_elements(
            geometry, k[1]; local_object_id=k[2], geometric_dim=k[3]
        )

        expected_vertex_coordinates = Dict{Int, NTuple{4, NTuple{2, Float64}}}(
            1 => ((-0.5, -0.5), (2.5, -0.5), (2.5, 2.5), (-0.5, 2.5)),
            2 => ((2.5, -0.5), (3.0, -0.5), (3.0, 2.5), (2.5, 2.5)),
        )
        @test @expected expected_vertex_coordinates k ->
            Geometry.get_vertex_coordinates(geometry, k) op=approx_nested
        expected_edge_coordinates = Dict{Int, Any}(
            1 => (
                ((-0.5, -0.5), (-0.5, 2.5)),
                ((2.5, -0.5), (2.5, 2.5)),
                ((-0.5, -0.5), (2.5, -0.5)),
                ((-0.5, 2.5), (2.5, 2.5)),
            ),
            2 => (
                ((2.5, -0.5), (2.5, 2.5)),
                ((3.0, -0.5), (3.0, 2.5)),
                ((2.5, -0.5), (3.0, -0.5)),
                ((2.5, 2.5), (3.0, 2.5)),
            ),
        )
        @test @expected expected_edge_coordinates k ->
            Geometry.get_edge_coordinates(geometry, k) op=approx_flat

        expected_canonical_points = Dict{NTuple{3, Int}, Vector{NTuple{2, Float64}}}(
            (1, 0, 3) => [(0.0, 0.0)],
            (2, 0, 3) => [(1.0, 0.0)],
            (3, 0, 3) => [(1.0, 1.0)],
            (4, 0, 3) => [(0.0, 1.0)],
            (1, 1, 3) => [(0.0, 0.0), (0.0, 0.5), (0.0, 1.0)],
            (2, 1, 3) => [(1.0, 0.0), (1.0, 0.5), (1.0, 1.0)],
            (3, 1, 3) => [(0.0, 0.0), (0.5, 0.0), (1.0, 0.0)],
            (4, 1, 3) => [(0.0, 1.0), (0.5, 1.0), (1.0, 1.0)],
            (1, 2, 3) => [
                (0.0, 0.0),
                (0.5, 0.0),
                (1.0, 0.0),
                (0.0, 0.5),
                (0.5, 0.5),
                (1.0, 0.5),
                (0.0, 1.0),
                (0.5, 1.0),
                (1.0, 1.0),
            ],
        )
        @test @expected expected_canonical_points k ->
            get_canonical_point_list(Geometry.get_topology(geometry), k...) op=approx_nested

        @test all(
            isapprox.(
                Geometry.get_breakpoints(geometry, 1),
                (
                    [
                        -0.5,
                        -0.30000000000000004,
                        -0.10000000000000003,
                        0.09999999999999998,
                        0.29999999999999993,
                        0.4999999999999999,
                        0.7,
                        0.9000000000000001,
                        1.0999999999999999,
                        1.3,
                        1.4999999999999998,
                        1.7,
                        1.9,
                        2.1000000000000005,
                        2.3000000000000003,
                        2.5,
                    ],
                    [
                        -0.5,
                        -0.4,
                        -0.30000000000000004,
                        -0.2,
                        -0.10000000000000003,
                        -5.551115123125783e-17,
                        0.09999999999999998,
                        0.20000000000000007,
                        0.29999999999999993,
                        0.4,
                        0.4999999999999999,
                        0.6,
                        0.7,
                        0.8000000000000002,
                        0.9000000000000001,
                        1.0,
                        1.0999999999999999,
                        1.1999999999999997,
                        1.3,
                        1.4,
                        1.4999999999999998,
                        1.6,
                        1.7,
                        1.8,
                        1.9,
                        2.0,
                        2.1000000000000005,
                        2.2,
                        2.3000000000000003,
                        2.4,
                        2.5,
                    ],
                ),
                rtol=1e-14,
            ),
        )
        @test all(
            isapprox.(
                Geometry.get_breakpoints_per_dim(geometry, 1, 1),
                [
                    -0.5,
                    -0.3,
                    -0.1,
                    0.1,
                    0.3,
                    0.5,
                    0.7,
                    0.9,
                    1.1,
                    1.3,
                    1.5,
                    1.7,
                    1.9,
                    2.1,
                    2.3,
                    2.5,
                ],
                rtol=1e-14,
            ),
        )
        @test Geometry.get_breakpoint(geometry, 1, 1, 1) == -0.5
    end

    @testset "two patches: heterogeneous input" verbose = true begin
        geometry = Geometry.CartesianGeometry(
            (
                (LinRange(0.5, 2.5, 5), [-0.75, 0.1, 0.75]),
                (LinRange(0.0, 1.0, 4), LinRange(0.0, 1.0, 6)),
            ),
            # These patches share no boundary, so they share no vertices either.
            Topology.MeshTopology(((1, 2, 3, 4), (5, 6, 7, 8)), Topology.QUAD),
        )

        @test Geometry.get_manifold_dim(geometry) == 2
        @test Geometry.get_image_dim(geometry) == 2
        @test Geometry.get_num_patches(geometry) == 2
        @test eltype(geometry) == Float64
        @test Geometry.get_num_elements(geometry) == 23
        @test Geometry.get_num_elements_per_patch(geometry) == (8, 15)
        @test TensorProducts.get_num_objects(geometry) == 23
        @test Geometry.get_factor_manifold_indices(geometry) == ((1,), (2,))
        xi = Points.TensorProductPoints((LinRange(0.0, 1.0, 3), LinRange(0.0, 1.0, 2)))
        @test Geometry.get_factor_evaluation_points(geometry, xi) == (
            Points.TensorProductPoints((LinRange(0.0, 1.0, 3),)),
            Points.TensorProductPoints((LinRange(0.0, 1.0, 2),)),
        )

        expected_num_elements = Dict{Int, Int}(1 => 8, 2 => 15)
        @test @expected expected_num_elements k -> Geometry.get_num_elements(geometry, k)
        expected_factor_num_elements = Dict{Int, NTuple{2, Int}}(1 => (4, 2), 2 => (3, 5))
        @test @expected expected_factor_num_elements k ->
            Geometry.get_factor_num_elements(geometry, k)
        @test collect(Geometry.get_factor_num_elements(geometry)) == [(4, 2), (3, 5)]
        expected_breakpoints = Dict{Int, NTuple{2, Vector{Float64}}}(
            1 => ([0.5, 1.0, 1.5, 2.0, 2.5], [-0.75, 0.1, 0.75]),
            2 => (
                [0.0, 0.3333333333333333, 0.6666666666666666, 1.0],
                [0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
            ),
        )
        @test @expected expected_breakpoints k -> Geometry.get_breakpoints(geometry, k)
        expected_cart_num_elements = Dict{
            Int, CartesianIndices{2, NTuple{2, Base.OneTo{Int}}}
        }(
            1 => CartesianIndices((4, 2)), 2 => CartesianIndices((3, 5))
        )
        @test @expected expected_cart_num_elements k ->
            Geometry.get_cart_num_elements(geometry, k)
        expected_lin_num_elements = Dict{Int, LinearIndices{2, NTuple{2, Base.OneTo{Int}}}}(
            1 => LinearIndices((4, 2)), 2 => LinearIndices((3, 5))
        )
        @test @expected expected_lin_num_elements k ->
            Geometry.get_lin_num_elements(geometry, k)

        expected_patch_ids = Dict{Int, Int}(
            1 => 1,
            2 => 1,
            3 => 1,
            4 => 1,
            5 => 1,
            6 => 1,
            7 => 1,
            8 => 1,
            9 => 2,
            10 => 2,
            11 => 2,
            12 => 2,
            13 => 2,
            14 => 2,
            15 => 2,
            16 => 2,
            17 => 2,
            18 => 2,
            19 => 2,
            20 => 2,
            21 => 2,
            22 => 2,
            23 => 2,
        )
        @test @expected expected_patch_ids k -> Geometry.get_patch_id(geometry, k)
        expected_patch_and_local_element_ids = Dict{Int, Tuple{Int, Int}}(
            1 => (1, 1),
            2 => (1, 2),
            3 => (1, 3),
            4 => (1, 4),
            5 => (1, 5),
            6 => (1, 6),
            7 => (1, 7),
            8 => (1, 8),
            9 => (2, 1),
            10 => (2, 2),
            11 => (2, 3),
            12 => (2, 4),
            13 => (2, 5),
            14 => (2, 6),
            15 => (2, 7),
            16 => (2, 8),
            17 => (2, 9),
            18 => (2, 10),
            19 => (2, 11),
            20 => (2, 12),
            21 => (2, 13),
            22 => (2, 14),
            23 => (2, 15),
        )
        @test @expected expected_patch_and_local_element_ids k ->
            Geometry.get_patch_and_local_element_id(geometry, k)
        expected_global_element_ids = Dict{Tuple{Int, Int}, Int}(
            (1, 1) => 1,
            (1, 2) => 2,
            (1, 3) => 3,
            (1, 4) => 4,
            (1, 5) => 5,
            (1, 6) => 6,
            (1, 7) => 7,
            (1, 8) => 8,
            (2, 1) => 9,
            (2, 2) => 10,
            (2, 3) => 11,
            (2, 4) => 12,
            (2, 5) => 13,
            (2, 6) => 14,
            (2, 7) => 15,
            (2, 8) => 16,
            (2, 9) => 17,
            (2, 10) => 18,
            (2, 11) => 19,
            (2, 12) => 20,
            (2, 13) => 21,
            (2, 14) => 22,
            (2, 15) => 23,
        )
        @test @expected expected_global_element_ids k ->
            Geometry.get_global_element_id(geometry, k...)
        expected_factor_element_ids = Dict{Int, Tuple{NTuple{2, Int}, Int}}(
            1 => ((1, 1), 1),
            2 => ((2, 1), 1),
            3 => ((3, 1), 1),
            4 => ((4, 1), 1),
            5 => ((1, 2), 1),
            6 => ((2, 2), 1),
            7 => ((3, 2), 1),
            8 => ((4, 2), 1),
            9 => ((1, 1), 2),
            10 => ((2, 1), 2),
            11 => ((3, 1), 2),
            12 => ((1, 2), 2),
            13 => ((2, 2), 2),
            14 => ((3, 2), 2),
            15 => ((1, 3), 2),
            16 => ((2, 3), 2),
            17 => ((3, 3), 2),
            18 => ((1, 4), 2),
            19 => ((2, 4), 2),
            20 => ((3, 4), 2),
            21 => ((1, 5), 2),
            22 => ((2, 5), 2),
            23 => ((3, 5), 2),
        )
        @test @expected expected_factor_element_ids k ->
            Geometry.get_factor_element_ids(geometry, k)

        expected_element_measures = Dict{Int, Float64}(
            1 => 0.425,
            2 => 0.425,
            3 => 0.425,
            4 => 0.425,
            5 => 0.325,
            6 => 0.325,
            7 => 0.325,
            8 => 0.325,
            9 => 0.06666666666666667,
            10 => 0.06666666666666667,
            11 => 0.06666666666666668,
            12 => 0.06666666666666667,
            13 => 0.06666666666666667,
            14 => 0.06666666666666668,
            15 => 0.06666666666666665,
            16 => 0.06666666666666665,
            17 => 0.06666666666666667,
            18 => 0.06666666666666668,
            19 => 0.06666666666666668,
            20 => 0.0666666666666667,
            21 => 0.06666666666666665,
            22 => 0.06666666666666665,
            23 => 0.06666666666666667,
        )
        @test @expected expected_element_measures k ->
            Geometry.get_element_measure(geometry, k) op=approx_scalar
        expected_element_lengths = Dict{Int, NTuple{2, Float64}}(
            1 => (0.5, 0.85),
            2 => (0.5, 0.85),
            3 => (0.5, 0.85),
            4 => (0.5, 0.85),
            5 => (0.5, 0.65),
            6 => (0.5, 0.65),
            7 => (0.5, 0.65),
            8 => (0.5, 0.65),
            9 => (0.3333333333333333, 0.2),
            10 => (0.3333333333333333, 0.2),
            11 => (0.33333333333333337, 0.2),
            12 => (0.3333333333333333, 0.2),
            13 => (0.3333333333333333, 0.2),
            14 => (0.33333333333333337, 0.2),
            15 => (0.3333333333333333, 0.19999999999999996),
            16 => (0.3333333333333333, 0.19999999999999996),
            17 => (0.33333333333333337, 0.19999999999999996),
            18 => (0.3333333333333333, 0.20000000000000007),
            19 => (0.3333333333333333, 0.20000000000000007),
            20 => (0.33333333333333337, 0.20000000000000007),
            21 => (0.3333333333333333, 0.19999999999999996),
            22 => (0.3333333333333333, 0.19999999999999996),
            23 => (0.33333333333333337, 0.19999999999999996),
        )
        @test @expected expected_element_lengths k ->
            Geometry.get_element_lengths(geometry, k) op=approx_all
        expected_element_vertices = Dict{Int, NTuple{2, NTuple{2, Float64}}}(
            1 => ((0.5, 1.0), (-0.75, 0.1)),
            2 => ((1.0, 1.5), (-0.75, 0.1)),
            3 => ((1.5, 2.0), (-0.75, 0.1)),
            4 => ((2.0, 2.5), (-0.75, 0.1)),
            5 => ((0.5, 1.0), (0.1, 0.75)),
            6 => ((1.0, 1.5), (0.1, 0.75)),
            7 => ((1.5, 2.0), (0.1, 0.75)),
            8 => ((2.0, 2.5), (0.1, 0.75)),
            9 => ((0.0, 0.3333333333333333), (0.0, 0.2)),
            10 => ((0.3333333333333333, 0.6666666666666666), (0.0, 0.2)),
            11 => ((0.6666666666666666, 1.0), (0.0, 0.2)),
            12 => ((0.0, 0.3333333333333333), (0.2, 0.4)),
            13 => ((0.3333333333333333, 0.6666666666666666), (0.2, 0.4)),
            14 => ((0.6666666666666666, 1.0), (0.2, 0.4)),
            15 => ((0.0, 0.3333333333333333), (0.4, 0.6)),
            16 => ((0.3333333333333333, 0.6666666666666666), (0.4, 0.6)),
            17 => ((0.6666666666666666, 1.0), (0.4, 0.6)),
            18 => ((0.0, 0.3333333333333333), (0.6, 0.8)),
            19 => ((0.3333333333333333, 0.6666666666666666), (0.6, 0.8)),
            20 => ((0.6666666666666666, 1.0), (0.6, 0.8)),
            21 => ((0.0, 0.3333333333333333), (0.8, 1.0)),
            22 => ((0.3333333333333333, 0.6666666666666666), (0.8, 1.0)),
            23 => ((0.6666666666666666, 1.0), (0.8, 1.0)),
        )
        @test @expected expected_element_vertices k ->
            Geometry.get_element_vertices(geometry, k) op=approx_nested

        evaluations = Dict{Int, Matrix{Float64}}(
            1 => [
                0.5 -0.75;
                0.75 -0.75;
                1.0 -0.75;
                0.5 0.09999999999999998;
                0.75 0.09999999999999998;
                1.0 0.09999999999999998
            ],
            2 => [
                1.0 -0.75;
                1.25 -0.75;
                1.5 -0.75;
                1.0 0.09999999999999998;
                1.25 0.09999999999999998;
                1.5 0.09999999999999998
            ],
            3 => [
                1.5 -0.75;
                1.75 -0.75;
                2.0 -0.75;
                1.5 0.09999999999999998;
                1.75 0.09999999999999998;
                2.0 0.09999999999999998
            ],
            4 => [
                2.0 -0.75;
                2.25 -0.75;
                2.5 -0.75;
                2.0 0.09999999999999998;
                2.25 0.09999999999999998;
                2.5 0.09999999999999998
            ],
            5 => [0.5 0.1; 0.75 0.1; 1.0 0.1; 0.5 0.75; 0.75 0.75; 1.0 0.75],
            6 => [1.0 0.1; 1.25 0.1; 1.5 0.1; 1.0 0.75; 1.25 0.75; 1.5 0.75],
            7 => [1.5 0.1; 1.75 0.1; 2.0 0.1; 1.5 0.75; 1.75 0.75; 2.0 0.75],
            8 => [2.0 0.1; 2.25 0.1; 2.5 0.1; 2.0 0.75; 2.25 0.75; 2.5 0.75],
            9 => [
                0.0 0.0;
                0.16666666666666666 0.0;
                0.3333333333333333 0.0;
                0.0 0.2;
                0.16666666666666666 0.2;
                0.3333333333333333 0.2
            ],
            10 => [
                0.3333333333333333 0.0;
                0.5 0.0;
                0.6666666666666666 0.0;
                0.3333333333333333 0.2;
                0.5 0.2;
                0.6666666666666666 0.2
            ],
            11 => [
                0.6666666666666666 0.0;
                0.8333333333333333 0.0;
                1.0 0.0;
                0.6666666666666666 0.2;
                0.8333333333333333 0.2;
                1.0 0.2
            ],
            12 => [
                0.0 0.2;
                0.16666666666666666 0.2;
                0.3333333333333333 0.2;
                0.0 0.4;
                0.16666666666666666 0.4;
                0.3333333333333333 0.4
            ],
            13 => [
                0.3333333333333333 0.2;
                0.5 0.2;
                0.6666666666666666 0.2;
                0.3333333333333333 0.4;
                0.5 0.4;
                0.6666666666666666 0.4
            ],
            14 => [
                0.6666666666666666 0.2;
                0.8333333333333333 0.2;
                1.0 0.2;
                0.6666666666666666 0.4;
                0.8333333333333333 0.4;
                1.0 0.4
            ],
            15 => [
                0.0 0.4;
                0.16666666666666666 0.4;
                0.3333333333333333 0.4;
                0.0 0.6;
                0.16666666666666666 0.6;
                0.3333333333333333 0.6
            ],
            16 => [
                0.3333333333333333 0.4;
                0.5 0.4;
                0.6666666666666666 0.4;
                0.3333333333333333 0.6;
                0.5 0.6;
                0.6666666666666666 0.6
            ],
            17 => [
                0.6666666666666666 0.4;
                0.8333333333333333 0.4;
                1.0 0.4;
                0.6666666666666666 0.6;
                0.8333333333333333 0.6;
                1.0 0.6
            ],
            18 => [
                0.0 0.6;
                0.16666666666666666 0.6;
                0.3333333333333333 0.6;
                0.0 0.8;
                0.16666666666666666 0.8;
                0.3333333333333333 0.8
            ],
            19 => [
                0.3333333333333333 0.6;
                0.5 0.6;
                0.6666666666666666 0.6;
                0.3333333333333333 0.8;
                0.5 0.8;
                0.6666666666666666 0.8
            ],
            20 => [
                0.6666666666666666 0.6;
                0.8333333333333333 0.6;
                1.0 0.6;
                0.6666666666666666 0.8;
                0.8333333333333333 0.8;
                1.0 0.8
            ],
            21 => [
                0.0 0.8;
                0.16666666666666666 0.8;
                0.3333333333333333 0.8;
                0.0 1.0;
                0.16666666666666666 1.0;
                0.3333333333333333 1.0
            ],
            22 => [
                0.3333333333333333 0.8;
                0.5 0.8;
                0.6666666666666666 0.8;
                0.3333333333333333 1.0;
                0.5 1.0;
                0.6666666666666666 1.0
            ],
            23 => [
                0.6666666666666666 0.8;
                0.8333333333333333 0.8;
                1.0 0.8;
                0.6666666666666666 1.0;
                0.8333333333333333 1.0;
                1.0 1.0
            ],
        )
        @test @expected evaluations k -> Geometry.evaluate(geometry, k, xi) op=approx_scalar
        jacobians = Dict{Int, Vector{Matrix{Float64}}}(
            1 => [
                [0.5 0.0; 0.0 0.85],
                [0.5 0.0; 0.0 0.85],
                [0.5 0.0; 0.0 0.85],
                [0.5 0.0; 0.0 0.85],
                [0.5 0.0; 0.0 0.85],
                [0.5 0.0; 0.0 0.85],
            ],
            2 => [
                [0.5 0.0; 0.0 0.85],
                [0.5 0.0; 0.0 0.85],
                [0.5 0.0; 0.0 0.85],
                [0.5 0.0; 0.0 0.85],
                [0.5 0.0; 0.0 0.85],
                [0.5 0.0; 0.0 0.85],
            ],
            3 => [
                [0.5 0.0; 0.0 0.85],
                [0.5 0.0; 0.0 0.85],
                [0.5 0.0; 0.0 0.85],
                [0.5 0.0; 0.0 0.85],
                [0.5 0.0; 0.0 0.85],
                [0.5 0.0; 0.0 0.85],
            ],
            4 => [
                [0.5 0.0; 0.0 0.85],
                [0.5 0.0; 0.0 0.85],
                [0.5 0.0; 0.0 0.85],
                [0.5 0.0; 0.0 0.85],
                [0.5 0.0; 0.0 0.85],
                [0.5 0.0; 0.0 0.85],
            ],
            5 => [
                [0.5 0.0; 0.0 0.65],
                [0.5 0.0; 0.0 0.65],
                [0.5 0.0; 0.0 0.65],
                [0.5 0.0; 0.0 0.65],
                [0.5 0.0; 0.0 0.65],
                [0.5 0.0; 0.0 0.65],
            ],
            6 => [
                [0.5 0.0; 0.0 0.65],
                [0.5 0.0; 0.0 0.65],
                [0.5 0.0; 0.0 0.65],
                [0.5 0.0; 0.0 0.65],
                [0.5 0.0; 0.0 0.65],
                [0.5 0.0; 0.0 0.65],
            ],
            7 => [
                [0.5 0.0; 0.0 0.65],
                [0.5 0.0; 0.0 0.65],
                [0.5 0.0; 0.0 0.65],
                [0.5 0.0; 0.0 0.65],
                [0.5 0.0; 0.0 0.65],
                [0.5 0.0; 0.0 0.65],
            ],
            8 => [
                [0.5 0.0; 0.0 0.65],
                [0.5 0.0; 0.0 0.65],
                [0.5 0.0; 0.0 0.65],
                [0.5 0.0; 0.0 0.65],
                [0.5 0.0; 0.0 0.65],
                [0.5 0.0; 0.0 0.65],
            ],
            9 => [
                [0.3333333333333333 0.0; 0.0 0.2],
                [0.3333333333333333 0.0; 0.0 0.2],
                [0.3333333333333333 0.0; 0.0 0.2],
                [0.3333333333333333 0.0; 0.0 0.2],
                [0.3333333333333333 0.0; 0.0 0.2],
                [0.3333333333333333 0.0; 0.0 0.2],
            ],
            10 => [
                [0.3333333333333333 0.0; 0.0 0.2],
                [0.3333333333333333 0.0; 0.0 0.2],
                [0.3333333333333333 0.0; 0.0 0.2],
                [0.3333333333333333 0.0; 0.0 0.2],
                [0.3333333333333333 0.0; 0.0 0.2],
                [0.3333333333333333 0.0; 0.0 0.2],
            ],
            11 => [
                [0.33333333333333337 0.0; 0.0 0.2],
                [0.33333333333333337 0.0; 0.0 0.2],
                [0.33333333333333337 0.0; 0.0 0.2],
                [0.33333333333333337 0.0; 0.0 0.2],
                [0.33333333333333337 0.0; 0.0 0.2],
                [0.33333333333333337 0.0; 0.0 0.2],
            ],
            12 => [
                [0.3333333333333333 0.0; 0.0 0.2],
                [0.3333333333333333 0.0; 0.0 0.2],
                [0.3333333333333333 0.0; 0.0 0.2],
                [0.3333333333333333 0.0; 0.0 0.2],
                [0.3333333333333333 0.0; 0.0 0.2],
                [0.3333333333333333 0.0; 0.0 0.2],
            ],
            13 => [
                [0.3333333333333333 0.0; 0.0 0.2],
                [0.3333333333333333 0.0; 0.0 0.2],
                [0.3333333333333333 0.0; 0.0 0.2],
                [0.3333333333333333 0.0; 0.0 0.2],
                [0.3333333333333333 0.0; 0.0 0.2],
                [0.3333333333333333 0.0; 0.0 0.2],
            ],
            14 => [
                [0.33333333333333337 0.0; 0.0 0.2],
                [0.33333333333333337 0.0; 0.0 0.2],
                [0.33333333333333337 0.0; 0.0 0.2],
                [0.33333333333333337 0.0; 0.0 0.2],
                [0.33333333333333337 0.0; 0.0 0.2],
                [0.33333333333333337 0.0; 0.0 0.2],
            ],
            15 => [
                [0.3333333333333333 0.0; 0.0 0.19999999999999996],
                [0.3333333333333333 0.0; 0.0 0.19999999999999996],
                [0.3333333333333333 0.0; 0.0 0.19999999999999996],
                [0.3333333333333333 0.0; 0.0 0.19999999999999996],
                [0.3333333333333333 0.0; 0.0 0.19999999999999996],
                [0.3333333333333333 0.0; 0.0 0.19999999999999996],
            ],
            16 => [
                [0.3333333333333333 0.0; 0.0 0.19999999999999996],
                [0.3333333333333333 0.0; 0.0 0.19999999999999996],
                [0.3333333333333333 0.0; 0.0 0.19999999999999996],
                [0.3333333333333333 0.0; 0.0 0.19999999999999996],
                [0.3333333333333333 0.0; 0.0 0.19999999999999996],
                [0.3333333333333333 0.0; 0.0 0.19999999999999996],
            ],
            17 => [
                [0.33333333333333337 0.0; 0.0 0.19999999999999996],
                [0.33333333333333337 0.0; 0.0 0.19999999999999996],
                [0.33333333333333337 0.0; 0.0 0.19999999999999996],
                [0.33333333333333337 0.0; 0.0 0.19999999999999996],
                [0.33333333333333337 0.0; 0.0 0.19999999999999996],
                [0.33333333333333337 0.0; 0.0 0.19999999999999996],
            ],
            18 => [
                [0.3333333333333333 0.0; 0.0 0.20000000000000007],
                [0.3333333333333333 0.0; 0.0 0.20000000000000007],
                [0.3333333333333333 0.0; 0.0 0.20000000000000007],
                [0.3333333333333333 0.0; 0.0 0.20000000000000007],
                [0.3333333333333333 0.0; 0.0 0.20000000000000007],
                [0.3333333333333333 0.0; 0.0 0.20000000000000007],
            ],
            19 => [
                [0.3333333333333333 0.0; 0.0 0.20000000000000007],
                [0.3333333333333333 0.0; 0.0 0.20000000000000007],
                [0.3333333333333333 0.0; 0.0 0.20000000000000007],
                [0.3333333333333333 0.0; 0.0 0.20000000000000007],
                [0.3333333333333333 0.0; 0.0 0.20000000000000007],
                [0.3333333333333333 0.0; 0.0 0.20000000000000007],
            ],
            20 => [
                [0.33333333333333337 0.0; 0.0 0.20000000000000007],
                [0.33333333333333337 0.0; 0.0 0.20000000000000007],
                [0.33333333333333337 0.0; 0.0 0.20000000000000007],
                [0.33333333333333337 0.0; 0.0 0.20000000000000007],
                [0.33333333333333337 0.0; 0.0 0.20000000000000007],
                [0.33333333333333337 0.0; 0.0 0.20000000000000007],
            ],
            21 => [
                [0.3333333333333333 0.0; 0.0 0.19999999999999996],
                [0.3333333333333333 0.0; 0.0 0.19999999999999996],
                [0.3333333333333333 0.0; 0.0 0.19999999999999996],
                [0.3333333333333333 0.0; 0.0 0.19999999999999996],
                [0.3333333333333333 0.0; 0.0 0.19999999999999996],
                [0.3333333333333333 0.0; 0.0 0.19999999999999996],
            ],
            22 => [
                [0.3333333333333333 0.0; 0.0 0.19999999999999996],
                [0.3333333333333333 0.0; 0.0 0.19999999999999996],
                [0.3333333333333333 0.0; 0.0 0.19999999999999996],
                [0.3333333333333333 0.0; 0.0 0.19999999999999996],
                [0.3333333333333333 0.0; 0.0 0.19999999999999996],
                [0.3333333333333333 0.0; 0.0 0.19999999999999996],
            ],
            23 => [
                [0.33333333333333337 0.0; 0.0 0.19999999999999996],
                [0.33333333333333337 0.0; 0.0 0.19999999999999996],
                [0.33333333333333337 0.0; 0.0 0.19999999999999996],
                [0.33333333333333337 0.0; 0.0 0.19999999999999996],
                [0.33333333333333337 0.0; 0.0 0.19999999999999996],
                [0.33333333333333337 0.0; 0.0 0.19999999999999996],
            ],
        )
        @test @expected jacobians k -> Geometry.jacobian(geometry, k, xi) op=approx_all
        # The Hessian of a Cartesian geometry vanishes.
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
            21 => 0.0,
            22 => 0.0,
            23 => 0.0,
        )
        @test @expected expected_hessian_norms k -> sum(
            hessian -> sum(component -> sum(abs, component), hessian),
            Geometry.hessian(geometry, k, xi),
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
            (2, 2, 0) => [11],
            (2, 3, 0) => [23],
            (2, 4, 0) => [21],
            (2, 1, 1) => [9, 12, 15, 18, 21],
            (2, 2, 1) => [11, 14, 17, 20, 23],
            (2, 3, 1) => [9, 10, 11],
            (2, 4, 1) => [21, 22, 23],
            (2, 1, 2) => [9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23],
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
            (2, 1, 1) => (0, 5),
            (2, 2, 1) => (0, 5),
            (2, 3, 1) => (3, 0),
            (2, 4, 1) => (3, 0),
            (2, 1, 2) => (3, 5),
        )
        @test @expected expected_object_factor_num_elements k ->
            Geometry.get_factor_num_elements(geometry, k...)
        expected_object_num_elements = Dict{NTuple{3, Int}, Int}(
            (1, 1, 0) => 0,
            (1, 2, 0) => 0,
            (1, 3, 0) => 0,
            (1, 4, 0) => 0,
            (1, 1, 1) => 0,
            (1, 2, 1) => 0,
            (1, 3, 1) => 0,
            (1, 4, 1) => 0,
            (1, 1, 2) => 8,
            (2, 1, 0) => 0,
            (2, 2, 0) => 0,
            (2, 3, 0) => 0,
            (2, 4, 0) => 0,
            (2, 1, 1) => 0,
            (2, 2, 1) => 0,
            (2, 3, 1) => 0,
            (2, 4, 1) => 0,
            (2, 1, 2) => 15,
        )
        @test @expected expected_object_num_elements k -> Geometry.get_num_elements(
            geometry, k[1]; local_object_id=k[2], geometric_dim=k[3]
        )

        expected_vertex_coordinates = Dict{Int, NTuple{4, NTuple{2, Float64}}}(
            1 => ((0.5, -0.75), (2.5, -0.75), (2.5, 0.75), (0.5, 0.75)),
            2 => ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)),
        )
        @test @expected expected_vertex_coordinates k ->
            Geometry.get_vertex_coordinates(geometry, k) op=approx_nested
        expected_edge_coordinates = Dict{Int, Any}(
            1 => (
                ((0.5, -0.75), (0.5, 0.75)),
                ((2.5, -0.75), (2.5, 0.75)),
                ((0.5, -0.75), (2.5, -0.75)),
                ((0.5, 0.75), (2.5, 0.75)),
            ),
            2 => (
                ((0.0, 0.0), (0.0, 1.0)),
                ((1.0, 0.0), (1.0, 1.0)),
                ((0.0, 0.0), (1.0, 0.0)),
                ((0.0, 1.0), (1.0, 1.0)),
            ),
        )
        @test @expected expected_edge_coordinates k ->
            Geometry.get_edge_coordinates(geometry, k) op=approx_flat

        expected_canonical_points = Dict{NTuple{3, Int}, Vector{NTuple{2, Float64}}}(
            (1, 0, 3) => [(0.0, 0.0)],
            (2, 0, 3) => [(1.0, 0.0)],
            (3, 0, 3) => [(1.0, 1.0)],
            (4, 0, 3) => [(0.0, 1.0)],
            (1, 1, 3) => [(0.0, 0.0), (0.0, 0.5), (0.0, 1.0)],
            (2, 1, 3) => [(1.0, 0.0), (1.0, 0.5), (1.0, 1.0)],
            (3, 1, 3) => [(0.0, 0.0), (0.5, 0.0), (1.0, 0.0)],
            (4, 1, 3) => [(0.0, 1.0), (0.5, 1.0), (1.0, 1.0)],
            (1, 2, 3) => [
                (0.0, 0.0),
                (0.5, 0.0),
                (1.0, 0.0),
                (0.0, 0.5),
                (0.5, 0.5),
                (1.0, 0.5),
                (0.0, 1.0),
                (0.5, 1.0),
                (1.0, 1.0),
            ],
        )
        @test @expected expected_canonical_points k ->
            get_canonical_point_list(Geometry.get_topology(geometry), k...) op=approx_nested

        @test Geometry.get_breakpoints(geometry, 1) ==
            ([0.5, 1.0, 1.5, 2.0, 2.5], [-0.75, 0.1, 0.75])
        @test Geometry.get_breakpoints_per_dim(geometry, 1, 1) == [0.5, 1.0, 1.5, 2.0, 2.5]
        @test Geometry.get_breakpoint(geometry, 1, 1, 1) == 0.5
    end

    @testset "create_cartesian_box" verbose = true begin
        geometry = Geometry.create_cartesian_box((0.0, 0.0), (1.0, 2.0), (2, 3))

        @test Geometry.get_manifold_dim(geometry) == 2
        @test Geometry.get_image_dim(geometry) == 2
        @test Geometry.get_num_patches(geometry) == 1
        @test eltype(geometry) == Float64
        @test Geometry.get_num_elements(geometry) == 6
        @test Geometry.get_num_elements_per_patch(geometry) == (6,)
        @test TensorProducts.get_num_objects(geometry) == 6
        @test Geometry.get_factor_manifold_indices(geometry) == ((1,), (2,))
        xi = Points.TensorProductPoints((LinRange(0.0, 1.0, 3), LinRange(0.0, 1.0, 2)))
        @test Geometry.get_factor_evaluation_points(geometry, xi) == (
            Points.TensorProductPoints((LinRange(0.0, 1.0, 3),)),
            Points.TensorProductPoints((LinRange(0.0, 1.0, 2),)),
        )

        expected_num_elements = Dict{Int, Int}(1 => 6)
        @test @expected expected_num_elements k -> Geometry.get_num_elements(geometry, k)
        expected_factor_num_elements = Dict{Int, NTuple{2, Int}}(1 => (2, 3))
        @test @expected expected_factor_num_elements k ->
            Geometry.get_factor_num_elements(geometry, k)
        @test collect(Geometry.get_factor_num_elements(geometry)) == [(2, 3)]
        expected_breakpoints = Dict{Int, NTuple{2, Vector{Float64}}}(
            1 => ([0.0, 0.5, 1.0], [0.0, 0.6666666666666666, 1.3333333333333333, 2.0])
        )
        @test @expected expected_breakpoints k -> Geometry.get_breakpoints(geometry, k)
        expected_cart_num_elements = Dict{
            Int, CartesianIndices{2, NTuple{2, Base.OneTo{Int}}}
        }(
            1 => CartesianIndices((2, 3))
        )
        @test @expected expected_cart_num_elements k ->
            Geometry.get_cart_num_elements(geometry, k)
        expected_lin_num_elements = Dict{Int, LinearIndices{2, NTuple{2, Base.OneTo{Int}}}}(
            1 => LinearIndices((2, 3))
        )
        @test @expected expected_lin_num_elements k ->
            Geometry.get_lin_num_elements(geometry, k)

        expected_patch_ids = Dict{Int, Int}(1 => 1, 2 => 1, 3 => 1, 4 => 1, 5 => 1, 6 => 1)
        @test @expected expected_patch_ids k -> Geometry.get_patch_id(geometry, k)
        expected_patch_and_local_element_ids = Dict{Int, Tuple{Int, Int}}(
            1 => (1, 1), 2 => (1, 2), 3 => (1, 3), 4 => (1, 4), 5 => (1, 5), 6 => (1, 6)
        )
        @test @expected expected_patch_and_local_element_ids k ->
            Geometry.get_patch_and_local_element_id(geometry, k)
        expected_global_element_ids = Dict{Tuple{Int, Int}, Int}(
            (1, 1) => 1, (1, 2) => 2, (1, 3) => 3, (1, 4) => 4, (1, 5) => 5, (1, 6) => 6
        )
        @test @expected expected_global_element_ids k ->
            Geometry.get_global_element_id(geometry, k...)
        expected_factor_element_ids = Dict{Int, Tuple{NTuple{2, Int}, Int}}(
            1 => ((1, 1), 1),
            2 => ((2, 1), 1),
            3 => ((1, 2), 1),
            4 => ((2, 2), 1),
            5 => ((1, 3), 1),
            6 => ((2, 3), 1),
        )
        @test @expected expected_factor_element_ids k ->
            Geometry.get_factor_element_ids(geometry, k)

        expected_element_measures = Dict{Int, Float64}(
            1 => 0.3333333333333333,
            2 => 0.3333333333333333,
            3 => 0.3333333333333333,
            4 => 0.3333333333333333,
            5 => 0.33333333333333337,
            6 => 0.33333333333333337,
        )
        @test @expected expected_element_measures k ->
            Geometry.get_element_measure(geometry, k) op=approx_scalar
        expected_element_lengths = Dict{Int, NTuple{2, Float64}}(
            1 => (0.5, 0.6666666666666666),
            2 => (0.5, 0.6666666666666666),
            3 => (0.5, 0.6666666666666666),
            4 => (0.5, 0.6666666666666666),
            5 => (0.5, 0.6666666666666667),
            6 => (0.5, 0.6666666666666667),
        )
        @test @expected expected_element_lengths k ->
            Geometry.get_element_lengths(geometry, k) op=approx_all
        expected_element_vertices = Dict{Int, NTuple{2, NTuple{2, Float64}}}(
            1 => ((0.0, 0.5), (0.0, 0.6666666666666666)),
            2 => ((0.5, 1.0), (0.0, 0.6666666666666666)),
            3 => ((0.0, 0.5), (0.6666666666666666, 1.3333333333333333)),
            4 => ((0.5, 1.0), (0.6666666666666666, 1.3333333333333333)),
            5 => ((0.0, 0.5), (1.3333333333333333, 2.0)),
            6 => ((0.5, 1.0), (1.3333333333333333, 2.0)),
        )
        @test @expected expected_element_vertices k ->
            Geometry.get_element_vertices(geometry, k) op=approx_nested

        evaluations = Dict{Int, Matrix{Float64}}(
            1 => [
                0.0 0.0;
                0.25 0.0;
                0.5 0.0;
                0.0 0.6666666666666666;
                0.25 0.6666666666666666;
                0.5 0.6666666666666666
            ],
            2 => [
                0.5 0.0;
                0.75 0.0;
                1.0 0.0;
                0.5 0.6666666666666666;
                0.75 0.6666666666666666;
                1.0 0.6666666666666666
            ],
            3 => [
                0.0 0.6666666666666666;
                0.25 0.6666666666666666;
                0.5 0.6666666666666666;
                0.0 1.3333333333333333;
                0.25 1.3333333333333333;
                0.5 1.3333333333333333
            ],
            4 => [
                0.5 0.6666666666666666;
                0.75 0.6666666666666666;
                1.0 0.6666666666666666;
                0.5 1.3333333333333333;
                0.75 1.3333333333333333;
                1.0 1.3333333333333333
            ],
            5 => [
                0.0 1.3333333333333333;
                0.25 1.3333333333333333;
                0.5 1.3333333333333333;
                0.0 2.0;
                0.25 2.0;
                0.5 2.0
            ],
            6 => [
                0.5 1.3333333333333333;
                0.75 1.3333333333333333;
                1.0 1.3333333333333333;
                0.5 2.0;
                0.75 2.0;
                1.0 2.0
            ],
        )
        @test @expected evaluations k -> Geometry.evaluate(geometry, k, xi) op=approx_scalar
        jacobians = Dict{Int, Vector{Matrix{Float64}}}(
            1 => [
                [0.5 0.0; 0.0 0.6666666666666666],
                [0.5 0.0; 0.0 0.6666666666666666],
                [0.5 0.0; 0.0 0.6666666666666666],
                [0.5 0.0; 0.0 0.6666666666666666],
                [0.5 0.0; 0.0 0.6666666666666666],
                [0.5 0.0; 0.0 0.6666666666666666],
            ],
            2 => [
                [0.5 0.0; 0.0 0.6666666666666666],
                [0.5 0.0; 0.0 0.6666666666666666],
                [0.5 0.0; 0.0 0.6666666666666666],
                [0.5 0.0; 0.0 0.6666666666666666],
                [0.5 0.0; 0.0 0.6666666666666666],
                [0.5 0.0; 0.0 0.6666666666666666],
            ],
            3 => [
                [0.5 0.0; 0.0 0.6666666666666666],
                [0.5 0.0; 0.0 0.6666666666666666],
                [0.5 0.0; 0.0 0.6666666666666666],
                [0.5 0.0; 0.0 0.6666666666666666],
                [0.5 0.0; 0.0 0.6666666666666666],
                [0.5 0.0; 0.0 0.6666666666666666],
            ],
            4 => [
                [0.5 0.0; 0.0 0.6666666666666666],
                [0.5 0.0; 0.0 0.6666666666666666],
                [0.5 0.0; 0.0 0.6666666666666666],
                [0.5 0.0; 0.0 0.6666666666666666],
                [0.5 0.0; 0.0 0.6666666666666666],
                [0.5 0.0; 0.0 0.6666666666666666],
            ],
            5 => [
                [0.5 0.0; 0.0 0.6666666666666667],
                [0.5 0.0; 0.0 0.6666666666666667],
                [0.5 0.0; 0.0 0.6666666666666667],
                [0.5 0.0; 0.0 0.6666666666666667],
                [0.5 0.0; 0.0 0.6666666666666667],
                [0.5 0.0; 0.0 0.6666666666666667],
            ],
            6 => [
                [0.5 0.0; 0.0 0.6666666666666667],
                [0.5 0.0; 0.0 0.6666666666666667],
                [0.5 0.0; 0.0 0.6666666666666667],
                [0.5 0.0; 0.0 0.6666666666666667],
                [0.5 0.0; 0.0 0.6666666666666667],
                [0.5 0.0; 0.0 0.6666666666666667],
            ],
        )
        @test @expected jacobians k -> Geometry.jacobian(geometry, k, xi) op=approx_all
        # The Hessian of a Cartesian geometry vanishes.
        expected_hessian_norms = Dict(
            1 => 0.0, 2 => 0.0, 3 => 0.0, 4 => 0.0, 5 => 0.0, 6 => 0.0
        )
        @test @expected expected_hessian_norms k -> sum(
            hessian -> sum(component -> sum(abs, component), hessian),
            Geometry.hessian(geometry, k, xi),
        )

        expected_elements = Dict{NTuple{3, Int}, Vector{Int}}(
            (1, 1, 0) => [1],
            (1, 2, 0) => [2],
            (1, 3, 0) => [6],
            (1, 4, 0) => [5],
            (1, 1, 1) => [1, 3, 5],
            (1, 2, 1) => [2, 4, 6],
            (1, 3, 1) => [1, 2],
            (1, 4, 1) => [5, 6],
            (1, 1, 2) => [1, 2, 3, 4, 5, 6],
        )
        @test @expected expected_elements k -> Geometry.get_elements(geometry, k...)
        expected_object_factor_num_elements = Dict{NTuple{3, Int}, NTuple{2, Int}}(
            (1, 1, 0) => (0, 0),
            (1, 2, 0) => (0, 0),
            (1, 3, 0) => (0, 0),
            (1, 4, 0) => (0, 0),
            (1, 1, 1) => (0, 3),
            (1, 2, 1) => (0, 3),
            (1, 3, 1) => (2, 0),
            (1, 4, 1) => (2, 0),
            (1, 1, 2) => (2, 3),
        )
        @test @expected expected_object_factor_num_elements k ->
            Geometry.get_factor_num_elements(geometry, k...)
        expected_object_num_elements = Dict{NTuple{3, Int}, Int}(
            (1, 1, 0) => 0,
            (1, 2, 0) => 0,
            (1, 3, 0) => 0,
            (1, 4, 0) => 0,
            (1, 1, 1) => 0,
            (1, 2, 1) => 0,
            (1, 3, 1) => 0,
            (1, 4, 1) => 0,
            (1, 1, 2) => 6,
        )
        @test @expected expected_object_num_elements k -> Geometry.get_num_elements(
            geometry, k[1]; local_object_id=k[2], geometric_dim=k[3]
        )

        expected_vertex_coordinates = Dict{Int, NTuple{4, NTuple{2, Float64}}}(
            1 => ((0.0, 0.0), (1.0, 0.0), (1.0, 2.0), (0.0, 2.0))
        )
        @test @expected expected_vertex_coordinates k ->
            Geometry.get_vertex_coordinates(geometry, k) op=approx_nested
        expected_edge_coordinates = Dict{Int, Any}(
            1 => (
                ((0.0, 0.0), (0.0, 2.0)),
                ((1.0, 0.0), (1.0, 2.0)),
                ((0.0, 0.0), (1.0, 0.0)),
                ((0.0, 2.0), (1.0, 2.0)),
            ),
        )
        @test @expected expected_edge_coordinates k ->
            Geometry.get_edge_coordinates(geometry, k) op=approx_flat

        expected_canonical_points = Dict{NTuple{3, Int}, Vector{NTuple{2, Float64}}}(
            (1, 0, 3) => [(0.0, 0.0)],
            (2, 0, 3) => [(1.0, 0.0)],
            (3, 0, 3) => [(1.0, 1.0)],
            (4, 0, 3) => [(0.0, 1.0)],
            (1, 1, 3) => [(0.0, 0.0), (0.0, 0.5), (0.0, 1.0)],
            (2, 1, 3) => [(1.0, 0.0), (1.0, 0.5), (1.0, 1.0)],
            (3, 1, 3) => [(0.0, 0.0), (0.5, 0.0), (1.0, 0.0)],
            (4, 1, 3) => [(0.0, 1.0), (0.5, 1.0), (1.0, 1.0)],
            (1, 2, 3) => [
                (0.0, 0.0),
                (0.5, 0.0),
                (1.0, 0.0),
                (0.0, 0.5),
                (0.5, 0.5),
                (1.0, 0.5),
                (0.0, 1.0),
                (0.5, 1.0),
                (1.0, 1.0),
            ],
        )
        @test @expected expected_canonical_points k ->
            get_canonical_point_list(Geometry.get_topology(geometry), k...) op=approx_nested

        @test Geometry.get_breakpoints(geometry, 1) ==
            ([0.0, 0.5, 1.0], [0.0, 0.6666666666666666, 1.3333333333333333, 2.0])
        @test Geometry.get_breakpoints_per_dim(geometry, 1, 1) == [0.0, 0.5, 1.0]
        @test Geometry.get_breakpoint(geometry, 1, 1, 1) == 0.0
    end
end

############################################################################################
#                                            3D                                            #
############################################################################################
@testset "3D" verbose = true begin
    @testset "single patch: Vector input" verbose = true begin
        geometry = Geometry.CartesianGeometry((
            [0.0, 1.0, 2.0], [0.5, 1.5, 2.5], [-0.75, 0.0, 0.25, 0.75]
        ))

        @test Geometry.get_manifold_dim(geometry) == 3
        @test Geometry.get_image_dim(geometry) == 3
        @test Geometry.get_num_patches(geometry) == 1
        @test eltype(geometry) == Float64
        @test Geometry.get_num_elements(geometry) == 12
        @test Geometry.get_num_elements_per_patch(geometry) == (12,)
        @test TensorProducts.get_num_objects(geometry) == 12
        @test Geometry.get_factor_manifold_indices(geometry) == ((1,), (2,), (3,))
        xi = Points.TensorProductPoints((
            LinRange(0.0, 1.0, 3), LinRange(0.0, 1.0, 2), LinRange(0.0, 1.0, 2)
        ))
        @test Geometry.get_factor_evaluation_points(geometry, xi) == (
            Points.TensorProductPoints((LinRange(0.0, 1.0, 3),)),
            Points.TensorProductPoints((LinRange(0.0, 1.0, 2),)),
            Points.TensorProductPoints((LinRange(0.0, 1.0, 2),)),
        )

        expected_num_elements = Dict{Int, Int}(1 => 12)
        @test @expected expected_num_elements k -> Geometry.get_num_elements(geometry, k)
        expected_factor_num_elements = Dict{Int, NTuple{3, Int}}(1 => (2, 2, 3))
        @test @expected expected_factor_num_elements k ->
            Geometry.get_factor_num_elements(geometry, k)
        @test collect(Geometry.get_factor_num_elements(geometry)) == [(2, 2, 3)]
        expected_breakpoints = Dict{Int, NTuple{3, Vector{Float64}}}(
            1 => ([0.0, 1.0, 2.0], [0.5, 1.5, 2.5], [-0.75, 0.0, 0.25, 0.75])
        )
        @test @expected expected_breakpoints k -> Geometry.get_breakpoints(geometry, k)
        expected_cart_num_elements = Dict{
            Int, CartesianIndices{3, NTuple{3, Base.OneTo{Int}}}
        }(
            1 => CartesianIndices((2, 2, 3))
        )
        @test @expected expected_cart_num_elements k ->
            Geometry.get_cart_num_elements(geometry, k)
        expected_lin_num_elements = Dict{Int, LinearIndices{3, NTuple{3, Base.OneTo{Int}}}}(
            1 => LinearIndices((2, 2, 3))
        )
        @test @expected expected_lin_num_elements k ->
            Geometry.get_lin_num_elements(geometry, k)

        expected_patch_ids = Dict{Int, Int}(
            1 => 1,
            2 => 1,
            3 => 1,
            4 => 1,
            5 => 1,
            6 => 1,
            7 => 1,
            8 => 1,
            9 => 1,
            10 => 1,
            11 => 1,
            12 => 1,
        )
        @test @expected expected_patch_ids k -> Geometry.get_patch_id(geometry, k)
        expected_patch_and_local_element_ids = Dict{Int, Tuple{Int, Int}}(
            1 => (1, 1),
            2 => (1, 2),
            3 => (1, 3),
            4 => (1, 4),
            5 => (1, 5),
            6 => (1, 6),
            7 => (1, 7),
            8 => (1, 8),
            9 => (1, 9),
            10 => (1, 10),
            11 => (1, 11),
            12 => (1, 12),
        )
        @test @expected expected_patch_and_local_element_ids k ->
            Geometry.get_patch_and_local_element_id(geometry, k)
        expected_global_element_ids = Dict{Tuple{Int, Int}, Int}(
            (1, 1) => 1,
            (1, 2) => 2,
            (1, 3) => 3,
            (1, 4) => 4,
            (1, 5) => 5,
            (1, 6) => 6,
            (1, 7) => 7,
            (1, 8) => 8,
            (1, 9) => 9,
            (1, 10) => 10,
            (1, 11) => 11,
            (1, 12) => 12,
        )
        @test @expected expected_global_element_ids k ->
            Geometry.get_global_element_id(geometry, k...)
        expected_factor_element_ids = Dict{Int, Tuple{NTuple{3, Int}, Int}}(
            1 => ((1, 1, 1), 1),
            2 => ((2, 1, 1), 1),
            3 => ((1, 2, 1), 1),
            4 => ((2, 2, 1), 1),
            5 => ((1, 1, 2), 1),
            6 => ((2, 1, 2), 1),
            7 => ((1, 2, 2), 1),
            8 => ((2, 2, 2), 1),
            9 => ((1, 1, 3), 1),
            10 => ((2, 1, 3), 1),
            11 => ((1, 2, 3), 1),
            12 => ((2, 2, 3), 1),
        )
        @test @expected expected_factor_element_ids k ->
            Geometry.get_factor_element_ids(geometry, k)

        expected_element_measures = Dict{Int, Float64}(
            1 => 0.75,
            2 => 0.75,
            3 => 0.75,
            4 => 0.75,
            5 => 0.25,
            6 => 0.25,
            7 => 0.25,
            8 => 0.25,
            9 => 0.5,
            10 => 0.5,
            11 => 0.5,
            12 => 0.5,
        )
        @test @expected expected_element_measures k ->
            Geometry.get_element_measure(geometry, k) op=approx_scalar
        expected_element_lengths = Dict{Int, NTuple{3, Float64}}(
            1 => (1.0, 1.0, 0.75),
            2 => (1.0, 1.0, 0.75),
            3 => (1.0, 1.0, 0.75),
            4 => (1.0, 1.0, 0.75),
            5 => (1.0, 1.0, 0.25),
            6 => (1.0, 1.0, 0.25),
            7 => (1.0, 1.0, 0.25),
            8 => (1.0, 1.0, 0.25),
            9 => (1.0, 1.0, 0.5),
            10 => (1.0, 1.0, 0.5),
            11 => (1.0, 1.0, 0.5),
            12 => (1.0, 1.0, 0.5),
        )
        @test @expected expected_element_lengths k ->
            Geometry.get_element_lengths(geometry, k) op=approx_all
        expected_element_vertices = Dict{Int, NTuple{3, NTuple{2, Float64}}}(
            1 => ((0.0, 1.0), (0.5, 1.5), (-0.75, 0.0)),
            2 => ((1.0, 2.0), (0.5, 1.5), (-0.75, 0.0)),
            3 => ((0.0, 1.0), (1.5, 2.5), (-0.75, 0.0)),
            4 => ((1.0, 2.0), (1.5, 2.5), (-0.75, 0.0)),
            5 => ((0.0, 1.0), (0.5, 1.5), (0.0, 0.25)),
            6 => ((1.0, 2.0), (0.5, 1.5), (0.0, 0.25)),
            7 => ((0.0, 1.0), (1.5, 2.5), (0.0, 0.25)),
            8 => ((1.0, 2.0), (1.5, 2.5), (0.0, 0.25)),
            9 => ((0.0, 1.0), (0.5, 1.5), (0.25, 0.75)),
            10 => ((1.0, 2.0), (0.5, 1.5), (0.25, 0.75)),
            11 => ((0.0, 1.0), (1.5, 2.5), (0.25, 0.75)),
            12 => ((1.0, 2.0), (1.5, 2.5), (0.25, 0.75)),
        )
        @test @expected expected_element_vertices k ->
            Geometry.get_element_vertices(geometry, k) op=approx_nested

        evaluations = Dict{Int, Matrix{Float64}}(
            1 => [
                0.0 0.5 -0.75;
                0.5 0.5 -0.75;
                1.0 0.5 -0.75;
                0.0 1.5 -0.75;
                0.5 1.5 -0.75;
                1.0 1.5 -0.75;
                0.0 0.5 0.0;
                0.5 0.5 0.0;
                1.0 0.5 0.0;
                0.0 1.5 0.0;
                0.5 1.5 0.0;
                1.0 1.5 0.0
            ],
            2 => [
                1.0 0.5 -0.75;
                1.5 0.5 -0.75;
                2.0 0.5 -0.75;
                1.0 1.5 -0.75;
                1.5 1.5 -0.75;
                2.0 1.5 -0.75;
                1.0 0.5 0.0;
                1.5 0.5 0.0;
                2.0 0.5 0.0;
                1.0 1.5 0.0;
                1.5 1.5 0.0;
                2.0 1.5 0.0
            ],
            3 => [
                0.0 1.5 -0.75;
                0.5 1.5 -0.75;
                1.0 1.5 -0.75;
                0.0 2.5 -0.75;
                0.5 2.5 -0.75;
                1.0 2.5 -0.75;
                0.0 1.5 0.0;
                0.5 1.5 0.0;
                1.0 1.5 0.0;
                0.0 2.5 0.0;
                0.5 2.5 0.0;
                1.0 2.5 0.0
            ],
            4 => [
                1.0 1.5 -0.75;
                1.5 1.5 -0.75;
                2.0 1.5 -0.75;
                1.0 2.5 -0.75;
                1.5 2.5 -0.75;
                2.0 2.5 -0.75;
                1.0 1.5 0.0;
                1.5 1.5 0.0;
                2.0 1.5 0.0;
                1.0 2.5 0.0;
                1.5 2.5 0.0;
                2.0 2.5 0.0
            ],
            5 => [
                0.0 0.5 0.0;
                0.5 0.5 0.0;
                1.0 0.5 0.0;
                0.0 1.5 0.0;
                0.5 1.5 0.0;
                1.0 1.5 0.0;
                0.0 0.5 0.25;
                0.5 0.5 0.25;
                1.0 0.5 0.25;
                0.0 1.5 0.25;
                0.5 1.5 0.25;
                1.0 1.5 0.25
            ],
            6 => [
                1.0 0.5 0.0;
                1.5 0.5 0.0;
                2.0 0.5 0.0;
                1.0 1.5 0.0;
                1.5 1.5 0.0;
                2.0 1.5 0.0;
                1.0 0.5 0.25;
                1.5 0.5 0.25;
                2.0 0.5 0.25;
                1.0 1.5 0.25;
                1.5 1.5 0.25;
                2.0 1.5 0.25
            ],
            7 => [
                0.0 1.5 0.0;
                0.5 1.5 0.0;
                1.0 1.5 0.0;
                0.0 2.5 0.0;
                0.5 2.5 0.0;
                1.0 2.5 0.0;
                0.0 1.5 0.25;
                0.5 1.5 0.25;
                1.0 1.5 0.25;
                0.0 2.5 0.25;
                0.5 2.5 0.25;
                1.0 2.5 0.25
            ],
            8 => [
                1.0 1.5 0.0;
                1.5 1.5 0.0;
                2.0 1.5 0.0;
                1.0 2.5 0.0;
                1.5 2.5 0.0;
                2.0 2.5 0.0;
                1.0 1.5 0.25;
                1.5 1.5 0.25;
                2.0 1.5 0.25;
                1.0 2.5 0.25;
                1.5 2.5 0.25;
                2.0 2.5 0.25
            ],
            9 => [
                0.0 0.5 0.25;
                0.5 0.5 0.25;
                1.0 0.5 0.25;
                0.0 1.5 0.25;
                0.5 1.5 0.25;
                1.0 1.5 0.25;
                0.0 0.5 0.75;
                0.5 0.5 0.75;
                1.0 0.5 0.75;
                0.0 1.5 0.75;
                0.5 1.5 0.75;
                1.0 1.5 0.75
            ],
            10 => [
                1.0 0.5 0.25;
                1.5 0.5 0.25;
                2.0 0.5 0.25;
                1.0 1.5 0.25;
                1.5 1.5 0.25;
                2.0 1.5 0.25;
                1.0 0.5 0.75;
                1.5 0.5 0.75;
                2.0 0.5 0.75;
                1.0 1.5 0.75;
                1.5 1.5 0.75;
                2.0 1.5 0.75
            ],
            11 => [
                0.0 1.5 0.25;
                0.5 1.5 0.25;
                1.0 1.5 0.25;
                0.0 2.5 0.25;
                0.5 2.5 0.25;
                1.0 2.5 0.25;
                0.0 1.5 0.75;
                0.5 1.5 0.75;
                1.0 1.5 0.75;
                0.0 2.5 0.75;
                0.5 2.5 0.75;
                1.0 2.5 0.75
            ],
            12 => [
                1.0 1.5 0.25;
                1.5 1.5 0.25;
                2.0 1.5 0.25;
                1.0 2.5 0.25;
                1.5 2.5 0.25;
                2.0 2.5 0.25;
                1.0 1.5 0.75;
                1.5 1.5 0.75;
                2.0 1.5 0.75;
                1.0 2.5 0.75;
                1.5 2.5 0.75;
                2.0 2.5 0.75
            ],
        )
        @test @expected evaluations k -> Geometry.evaluate(geometry, k, xi) op=approx_scalar
        jacobians = Dict{Int, Vector{Matrix{Float64}}}(
            1 => [
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.75],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.75],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.75],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.75],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.75],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.75],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.75],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.75],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.75],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.75],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.75],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.75],
            ],
            2 => [
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.75],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.75],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.75],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.75],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.75],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.75],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.75],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.75],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.75],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.75],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.75],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.75],
            ],
            3 => [
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.75],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.75],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.75],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.75],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.75],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.75],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.75],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.75],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.75],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.75],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.75],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.75],
            ],
            4 => [
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.75],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.75],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.75],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.75],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.75],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.75],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.75],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.75],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.75],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.75],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.75],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.75],
            ],
            5 => [
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.25],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.25],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.25],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.25],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.25],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.25],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.25],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.25],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.25],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.25],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.25],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.25],
            ],
            6 => [
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.25],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.25],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.25],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.25],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.25],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.25],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.25],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.25],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.25],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.25],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.25],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.25],
            ],
            7 => [
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.25],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.25],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.25],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.25],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.25],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.25],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.25],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.25],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.25],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.25],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.25],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.25],
            ],
            8 => [
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.25],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.25],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.25],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.25],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.25],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.25],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.25],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.25],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.25],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.25],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.25],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.25],
            ],
            9 => [
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.5],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.5],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.5],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.5],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.5],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.5],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.5],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.5],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.5],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.5],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.5],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.5],
            ],
            10 => [
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.5],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.5],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.5],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.5],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.5],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.5],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.5],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.5],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.5],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.5],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.5],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.5],
            ],
            11 => [
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.5],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.5],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.5],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.5],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.5],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.5],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.5],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.5],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.5],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.5],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.5],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.5],
            ],
            12 => [
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.5],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.5],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.5],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.5],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.5],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.5],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.5],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.5],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.5],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.5],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.5],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.5],
            ],
        )
        @test @expected jacobians k -> Geometry.jacobian(geometry, k, xi) op=approx_all
        # The Hessian of a Cartesian geometry vanishes.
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
        )
        @test @expected expected_hessian_norms k -> sum(
            hessian -> sum(component -> sum(abs, component), hessian),
            Geometry.hessian(geometry, k, xi),
        )

        expected_elements = Dict{NTuple{3, Int}, Vector{Int}}(
            (1, 1, 0) => [1],
            (1, 2, 0) => [2],
            (1, 3, 0) => [4],
            (1, 4, 0) => [3],
            (1, 5, 0) => [9],
            (1, 6, 0) => [10],
            (1, 7, 0) => [12],
            (1, 8, 0) => [11],
            (1, 1, 1) => [11, 12],
            (1, 2, 1) => [9, 10],
            (1, 3, 1) => [1, 2],
            (1, 4, 1) => [3, 4],
            (1, 5, 1) => [10, 12],
            (1, 6, 1) => [9, 11],
            (1, 7, 1) => [1, 3],
            (1, 8, 1) => [2, 4],
            (1, 9, 1) => [4, 8, 12],
            (1, 10, 1) => [3, 7, 11],
            (1, 11, 1) => [1, 5, 9],
            (1, 12, 1) => [2, 6, 10],
            (1, 1, 2) => [1, 3, 5, 7, 9, 11],
            (1, 2, 2) => [2, 4, 6, 8, 10, 12],
            (1, 3, 2) => [1, 2, 5, 6, 9, 10],
            (1, 4, 2) => [3, 4, 7, 8, 11, 12],
            (1, 5, 2) => [1, 2, 3, 4],
            (1, 6, 2) => [9, 10, 11, 12],
            (1, 1, 3) => [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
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
            (1, 9, 1) => (0, 0, 3),
            (1, 10, 1) => (0, 0, 3),
            (1, 11, 1) => (0, 0, 3),
            (1, 12, 1) => (0, 0, 3),
            (1, 1, 2) => (0, 2, 3),
            (1, 2, 2) => (0, 2, 3),
            (1, 3, 2) => (2, 0, 3),
            (1, 4, 2) => (2, 0, 3),
            (1, 5, 2) => (2, 2, 0),
            (1, 6, 2) => (2, 2, 0),
            (1, 1, 3) => (2, 2, 3),
        )
        @test @expected expected_object_factor_num_elements k ->
            Geometry.get_factor_num_elements(geometry, k...)
        expected_object_num_elements = Dict{NTuple{3, Int}, Int}(
            (1, 1, 0) => 0,
            (1, 2, 0) => 0,
            (1, 3, 0) => 0,
            (1, 4, 0) => 0,
            (1, 5, 0) => 0,
            (1, 6, 0) => 0,
            (1, 7, 0) => 0,
            (1, 8, 0) => 0,
            (1, 1, 1) => 0,
            (1, 2, 1) => 0,
            (1, 3, 1) => 0,
            (1, 4, 1) => 0,
            (1, 5, 1) => 0,
            (1, 6, 1) => 0,
            (1, 7, 1) => 0,
            (1, 8, 1) => 0,
            (1, 9, 1) => 0,
            (1, 10, 1) => 0,
            (1, 11, 1) => 0,
            (1, 12, 1) => 0,
            (1, 1, 2) => 0,
            (1, 2, 2) => 0,
            (1, 3, 2) => 0,
            (1, 4, 2) => 0,
            (1, 5, 2) => 0,
            (1, 6, 2) => 0,
            (1, 1, 3) => 12,
        )
        @test @expected expected_object_num_elements k -> Geometry.get_num_elements(
            geometry, k[1]; local_object_id=k[2], geometric_dim=k[3]
        )

        expected_vertex_coordinates = Dict{Int, NTuple{8, NTuple{3, Float64}}}(
            1 => (
                (0.0, 0.5, -0.75),
                (2.0, 0.5, -0.75),
                (2.0, 2.5, -0.75),
                (0.0, 2.5, -0.75),
                (0.0, 0.5, 0.75),
                (2.0, 0.5, 0.75),
                (2.0, 2.5, 0.75),
                (0.0, 2.5, 0.75),
            ),
        )
        @test @expected expected_vertex_coordinates k ->
            Geometry.get_vertex_coordinates(geometry, k) op=approx_nested
        expected_edge_coordinates = Dict{Int, Any}(
            1 => (
                ((2.0, 2.5, 0.75), (0.0, 2.5, 0.75)),
                ((2.0, 0.5, 0.75), (0.0, 0.5, 0.75)),
                ((2.0, 0.5, -0.75), (0.0, 0.5, -0.75)),
                ((2.0, 2.5, -0.75), (0.0, 2.5, -0.75)),
                ((2.0, 2.5, 0.75), (2.0, 0.5, 0.75)),
                ((0.0, 2.5, 0.75), (0.0, 0.5, 0.75)),
                ((0.0, 2.5, -0.75), (0.0, 0.5, -0.75)),
                ((2.0, 2.5, -0.75), (2.0, 0.5, -0.75)),
                ((2.0, 2.5, 0.75), (2.0, 2.5, -0.75)),
                ((0.0, 2.5, 0.75), (0.0, 2.5, -0.75)),
                ((0.0, 0.5, 0.75), (0.0, 0.5, -0.75)),
                ((2.0, 0.5, 0.75), (2.0, 0.5, -0.75)),
            ),
        )
        @test @expected expected_edge_coordinates k ->
            Geometry.get_edge_coordinates(geometry, k) op=approx_flat

        expected_canonical_points = Dict{NTuple{3, Int}, Vector{NTuple{3, Float64}}}(
            (1, 0, 3) => [(0.0, 0.0, 0.0)],
            (2, 0, 3) => [(1.0, 0.0, 0.0)],
            (3, 0, 3) => [(1.0, 1.0, 0.0)],
            (4, 0, 3) => [(0.0, 1.0, 0.0)],
            (5, 0, 3) => [(0.0, 0.0, 1.0)],
            (6, 0, 3) => [(1.0, 0.0, 1.0)],
            (7, 0, 3) => [(1.0, 1.0, 1.0)],
            (8, 0, 3) => [(0.0, 1.0, 1.0)],
            (1, 1, 3) => [(0.0, 1.0, 1.0), (0.5, 1.0, 1.0), (1.0, 1.0, 1.0)],
            (2, 1, 3) => [(0.0, 0.0, 1.0), (0.5, 0.0, 1.0), (1.0, 0.0, 1.0)],
            (3, 1, 3) => [(0.0, 0.0, 0.0), (0.5, 0.0, 0.0), (1.0, 0.0, 0.0)],
            (4, 1, 3) => [(0.0, 1.0, 0.0), (0.5, 1.0, 0.0), (1.0, 1.0, 0.0)],
            (5, 1, 3) => [(1.0, 0.0, 1.0), (1.0, 0.5, 1.0), (1.0, 1.0, 1.0)],
            (6, 1, 3) => [(0.0, 0.0, 1.0), (0.0, 0.5, 1.0), (0.0, 1.0, 1.0)],
            (7, 1, 3) => [(0.0, 0.0, 0.0), (0.0, 0.5, 0.0), (0.0, 1.0, 0.0)],
            (8, 1, 3) => [(1.0, 0.0, 0.0), (1.0, 0.5, 0.0), (1.0, 1.0, 0.0)],
            (9, 1, 3) => [(1.0, 1.0, 0.0), (1.0, 1.0, 0.5), (1.0, 1.0, 1.0)],
            (10, 1, 3) => [(0.0, 1.0, 0.0), (0.0, 1.0, 0.5), (0.0, 1.0, 1.0)],
            (11, 1, 3) => [(0.0, 0.0, 0.0), (0.0, 0.0, 0.5), (0.0, 0.0, 1.0)],
            (12, 1, 3) => [(1.0, 0.0, 0.0), (1.0, 0.0, 0.5), (1.0, 0.0, 1.0)],
            (1, 2, 3) => [
                (0.0, 0.0, 0.0),
                (0.0, 0.5, 0.0),
                (0.0, 1.0, 0.0),
                (0.0, 0.0, 0.5),
                (0.0, 0.5, 0.5),
                (0.0, 1.0, 0.5),
                (0.0, 0.0, 1.0),
                (0.0, 0.5, 1.0),
                (0.0, 1.0, 1.0),
            ],
            (2, 2, 3) => [
                (1.0, 0.0, 0.0),
                (1.0, 0.5, 0.0),
                (1.0, 1.0, 0.0),
                (1.0, 0.0, 0.5),
                (1.0, 0.5, 0.5),
                (1.0, 1.0, 0.5),
                (1.0, 0.0, 1.0),
                (1.0, 0.5, 1.0),
                (1.0, 1.0, 1.0),
            ],
            (3, 2, 3) => [
                (0.0, 0.0, 0.0),
                (0.5, 0.0, 0.0),
                (1.0, 0.0, 0.0),
                (0.0, 0.0, 0.5),
                (0.5, 0.0, 0.5),
                (1.0, 0.0, 0.5),
                (0.0, 0.0, 1.0),
                (0.5, 0.0, 1.0),
                (1.0, 0.0, 1.0),
            ],
            (4, 2, 3) => [
                (0.0, 1.0, 0.0),
                (0.5, 1.0, 0.0),
                (1.0, 1.0, 0.0),
                (0.0, 1.0, 0.5),
                (0.5, 1.0, 0.5),
                (1.0, 1.0, 0.5),
                (0.0, 1.0, 1.0),
                (0.5, 1.0, 1.0),
                (1.0, 1.0, 1.0),
            ],
            (5, 2, 3) => [
                (0.0, 0.0, 0.0),
                (0.5, 0.0, 0.0),
                (1.0, 0.0, 0.0),
                (0.0, 0.5, 0.0),
                (0.5, 0.5, 0.0),
                (1.0, 0.5, 0.0),
                (0.0, 1.0, 0.0),
                (0.5, 1.0, 0.0),
                (1.0, 1.0, 0.0),
            ],
            (6, 2, 3) => [
                (0.0, 0.0, 1.0),
                (0.5, 0.0, 1.0),
                (1.0, 0.0, 1.0),
                (0.0, 0.5, 1.0),
                (0.5, 0.5, 1.0),
                (1.0, 0.5, 1.0),
                (0.0, 1.0, 1.0),
                (0.5, 1.0, 1.0),
                (1.0, 1.0, 1.0),
            ],
            (1, 3, 3) => [
                (0.0, 0.0, 0.0),
                (0.5, 0.0, 0.0),
                (1.0, 0.0, 0.0),
                (0.0, 0.5, 0.0),
                (0.5, 0.5, 0.0),
                (1.0, 0.5, 0.0),
                (0.0, 1.0, 0.0),
                (0.5, 1.0, 0.0),
                (1.0, 1.0, 0.0),
                (0.0, 0.0, 0.5),
                (0.5, 0.0, 0.5),
                (1.0, 0.0, 0.5),
                (0.0, 0.5, 0.5),
                (0.5, 0.5, 0.5),
                (1.0, 0.5, 0.5),
                (0.0, 1.0, 0.5),
                (0.5, 1.0, 0.5),
                (1.0, 1.0, 0.5),
                (0.0, 0.0, 1.0),
                (0.5, 0.0, 1.0),
                (1.0, 0.0, 1.0),
                (0.0, 0.5, 1.0),
                (0.5, 0.5, 1.0),
                (1.0, 0.5, 1.0),
                (0.0, 1.0, 1.0),
                (0.5, 1.0, 1.0),
                (1.0, 1.0, 1.0),
            ],
        )
        @test @expected expected_canonical_points k ->
            get_canonical_point_list(Geometry.get_topology(geometry), k...) op=approx_nested

        @test Geometry.get_breakpoints(geometry, 1) ==
            ([0.0, 1.0, 2.0], [0.5, 1.5, 2.5], [-0.75, 0.0, 0.25, 0.75])
        @test Geometry.get_breakpoints_per_dim(geometry, 1, 1) == [0.0, 1.0, 2.0]
        @test Geometry.get_breakpoint(geometry, 1, 1, 1) == 0.0
    end

    @testset "single patch: single element" verbose = true begin
        geometry = Geometry.CartesianGeometry(([-1, 1], [-1, 1], [-1, 1]))

        @test Geometry.get_manifold_dim(geometry) == 3
        @test Geometry.get_image_dim(geometry) == 3
        @test Geometry.get_num_patches(geometry) == 1
        @test eltype(geometry) == Int64
        @test Geometry.get_num_elements(geometry) == 1
        @test Geometry.get_num_elements_per_patch(geometry) == (1,)
        @test TensorProducts.get_num_objects(geometry) == 1
        @test Geometry.get_factor_manifold_indices(geometry) == ((1,), (2,), (3,))
        xi = Points.TensorProductPoints((
            LinRange(0.0, 1.0, 3), LinRange(0.0, 1.0, 2), LinRange(0.0, 1.0, 2)
        ))
        @test Geometry.get_factor_evaluation_points(geometry, xi) == (
            Points.TensorProductPoints((LinRange(0.0, 1.0, 3),)),
            Points.TensorProductPoints((LinRange(0.0, 1.0, 2),)),
            Points.TensorProductPoints((LinRange(0.0, 1.0, 2),)),
        )

        expected_num_elements = Dict{Int, Int}(1 => 1)
        @test @expected expected_num_elements k -> Geometry.get_num_elements(geometry, k)
        expected_factor_num_elements = Dict{Int, NTuple{3, Int}}(1 => (1, 1, 1))
        @test @expected expected_factor_num_elements k ->
            Geometry.get_factor_num_elements(geometry, k)
        @test collect(Geometry.get_factor_num_elements(geometry)) == [(1, 1, 1)]
        expected_breakpoints = Dict{Int, NTuple{3, Vector{Int64}}}(
            1 => ([-1, 1], [-1, 1], [-1, 1])
        )
        @test @expected expected_breakpoints k -> Geometry.get_breakpoints(geometry, k)
        expected_cart_num_elements = Dict{
            Int, CartesianIndices{3, NTuple{3, Base.OneTo{Int}}}
        }(
            1 => CartesianIndices((1, 1, 1))
        )
        @test @expected expected_cart_num_elements k ->
            Geometry.get_cart_num_elements(geometry, k)
        expected_lin_num_elements = Dict{Int, LinearIndices{3, NTuple{3, Base.OneTo{Int}}}}(
            1 => LinearIndices((1, 1, 1))
        )
        @test @expected expected_lin_num_elements k ->
            Geometry.get_lin_num_elements(geometry, k)

        expected_patch_ids = Dict{Int, Int}(1 => 1)
        @test @expected expected_patch_ids k -> Geometry.get_patch_id(geometry, k)
        expected_patch_and_local_element_ids = Dict{Int, Tuple{Int, Int}}(1 => (1, 1))
        @test @expected expected_patch_and_local_element_ids k ->
            Geometry.get_patch_and_local_element_id(geometry, k)
        expected_global_element_ids = Dict{Tuple{Int, Int}, Int}((1, 1) => 1)
        @test @expected expected_global_element_ids k ->
            Geometry.get_global_element_id(geometry, k...)
        expected_factor_element_ids = Dict{Int, Tuple{NTuple{3, Int}, Int}}(
            1 => ((1, 1, 1), 1)
        )
        @test @expected expected_factor_element_ids k ->
            Geometry.get_factor_element_ids(geometry, k)

        expected_element_measures = Dict{Int, Float64}(1 => 8.0)
        @test @expected expected_element_measures k ->
            Geometry.get_element_measure(geometry, k) op=approx_scalar
        expected_element_lengths = Dict{Int, NTuple{3, Float64}}(1 => (2.0, 2.0, 2.0))
        @test @expected expected_element_lengths k ->
            Geometry.get_element_lengths(geometry, k) op=approx_all
        expected_element_vertices = Dict{Int, NTuple{3, NTuple{2, Int64}}}(
            1 => ((-1, 1), (-1, 1), (-1, 1))
        )
        @test @expected expected_element_vertices k ->
            Geometry.get_element_vertices(geometry, k) op=approx_nested

        evaluations = Dict{Int, Matrix{Float64}}(
            1 => [
                -1.0 -1.0 -1.0;
                0.0 -1.0 -1.0;
                1.0 -1.0 -1.0;
                -1.0 1.0 -1.0;
                0.0 1.0 -1.0;
                1.0 1.0 -1.0;
                -1.0 -1.0 1.0;
                0.0 -1.0 1.0;
                1.0 -1.0 1.0;
                -1.0 1.0 1.0;
                0.0 1.0 1.0;
                1.0 1.0 1.0
            ],
        )
        @test @expected evaluations k -> Geometry.evaluate(geometry, k, xi) op=approx_scalar
        jacobians = Dict{Int, Vector{Matrix{Float64}}}(
            1 => [
                [2 0 0; 0 2 0; 0 0 2],
                [2 0 0; 0 2 0; 0 0 2],
                [2 0 0; 0 2 0; 0 0 2],
                [2 0 0; 0 2 0; 0 0 2],
                [2 0 0; 0 2 0; 0 0 2],
                [2 0 0; 0 2 0; 0 0 2],
                [2 0 0; 0 2 0; 0 0 2],
                [2 0 0; 0 2 0; 0 0 2],
                [2 0 0; 0 2 0; 0 0 2],
                [2 0 0; 0 2 0; 0 0 2],
                [2 0 0; 0 2 0; 0 0 2],
                [2 0 0; 0 2 0; 0 0 2],
            ],
        )
        @test @expected jacobians k -> Geometry.jacobian(geometry, k, xi) op=approx_all
        # The Hessian of a Cartesian geometry vanishes.
        expected_hessian_norms = Dict(1 => 0.0)
        @test @expected expected_hessian_norms k -> sum(
            hessian -> sum(component -> sum(abs, component), hessian),
            Geometry.hessian(geometry, k, xi),
        )

        expected_elements = Dict{NTuple{3, Int}, Vector{Int}}(
            (1, 1, 0) => [1],
            (1, 2, 0) => [1],
            (1, 3, 0) => [1],
            (1, 4, 0) => [1],
            (1, 5, 0) => [1],
            (1, 6, 0) => [1],
            (1, 7, 0) => [1],
            (1, 8, 0) => [1],
            (1, 1, 1) => [1],
            (1, 2, 1) => [1],
            (1, 3, 1) => [1],
            (1, 4, 1) => [1],
            (1, 5, 1) => [1],
            (1, 6, 1) => [1],
            (1, 7, 1) => [1],
            (1, 8, 1) => [1],
            (1, 9, 1) => [1],
            (1, 10, 1) => [1],
            (1, 11, 1) => [1],
            (1, 12, 1) => [1],
            (1, 1, 2) => [1],
            (1, 2, 2) => [1],
            (1, 3, 2) => [1],
            (1, 4, 2) => [1],
            (1, 5, 2) => [1],
            (1, 6, 2) => [1],
            (1, 1, 3) => [1],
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
            (1, 1, 1) => (1, 0, 0),
            (1, 2, 1) => (1, 0, 0),
            (1, 3, 1) => (1, 0, 0),
            (1, 4, 1) => (1, 0, 0),
            (1, 5, 1) => (0, 1, 0),
            (1, 6, 1) => (0, 1, 0),
            (1, 7, 1) => (0, 1, 0),
            (1, 8, 1) => (0, 1, 0),
            (1, 9, 1) => (0, 0, 1),
            (1, 10, 1) => (0, 0, 1),
            (1, 11, 1) => (0, 0, 1),
            (1, 12, 1) => (0, 0, 1),
            (1, 1, 2) => (0, 1, 1),
            (1, 2, 2) => (0, 1, 1),
            (1, 3, 2) => (1, 0, 1),
            (1, 4, 2) => (1, 0, 1),
            (1, 5, 2) => (1, 1, 0),
            (1, 6, 2) => (1, 1, 0),
            (1, 1, 3) => (1, 1, 1),
        )
        @test @expected expected_object_factor_num_elements k ->
            Geometry.get_factor_num_elements(geometry, k...)
        expected_object_num_elements = Dict{NTuple{3, Int}, Int}(
            (1, 1, 0) => 0,
            (1, 2, 0) => 0,
            (1, 3, 0) => 0,
            (1, 4, 0) => 0,
            (1, 5, 0) => 0,
            (1, 6, 0) => 0,
            (1, 7, 0) => 0,
            (1, 8, 0) => 0,
            (1, 1, 1) => 0,
            (1, 2, 1) => 0,
            (1, 3, 1) => 0,
            (1, 4, 1) => 0,
            (1, 5, 1) => 0,
            (1, 6, 1) => 0,
            (1, 7, 1) => 0,
            (1, 8, 1) => 0,
            (1, 9, 1) => 0,
            (1, 10, 1) => 0,
            (1, 11, 1) => 0,
            (1, 12, 1) => 0,
            (1, 1, 2) => 0,
            (1, 2, 2) => 0,
            (1, 3, 2) => 0,
            (1, 4, 2) => 0,
            (1, 5, 2) => 0,
            (1, 6, 2) => 0,
            (1, 1, 3) => 1,
        )
        @test @expected expected_object_num_elements k -> Geometry.get_num_elements(
            geometry, k[1]; local_object_id=k[2], geometric_dim=k[3]
        )

        expected_vertex_coordinates = Dict{Int, NTuple{8, NTuple{3, Int64}}}(
            1 => (
                (-1, -1, -1),
                (1, -1, -1),
                (1, 1, -1),
                (-1, 1, -1),
                (-1, -1, 1),
                (1, -1, 1),
                (1, 1, 1),
                (-1, 1, 1),
            ),
        )
        @test @expected expected_vertex_coordinates k ->
            Geometry.get_vertex_coordinates(geometry, k) op=approx_nested
        expected_edge_coordinates = Dict{Int, Any}(
            1 => (
                ((1, 1, 1), (-1, 1, 1)),
                ((1, -1, 1), (-1, -1, 1)),
                ((1, -1, -1), (-1, -1, -1)),
                ((1, 1, -1), (-1, 1, -1)),
                ((1, 1, 1), (1, -1, 1)),
                ((-1, 1, 1), (-1, -1, 1)),
                ((-1, 1, -1), (-1, -1, -1)),
                ((1, 1, -1), (1, -1, -1)),
                ((1, 1, 1), (1, 1, -1)),
                ((-1, 1, 1), (-1, 1, -1)),
                ((-1, -1, 1), (-1, -1, -1)),
                ((1, -1, 1), (1, -1, -1)),
            ),
        )
        @test @expected expected_edge_coordinates k ->
            Geometry.get_edge_coordinates(geometry, k) op=approx_flat

        expected_canonical_points = Dict{NTuple{3, Int}, Vector{NTuple{3, Float64}}}(
            (1, 0, 3) => [(0.0, 0.0, 0.0)],
            (2, 0, 3) => [(1.0, 0.0, 0.0)],
            (3, 0, 3) => [(1.0, 1.0, 0.0)],
            (4, 0, 3) => [(0.0, 1.0, 0.0)],
            (5, 0, 3) => [(0.0, 0.0, 1.0)],
            (6, 0, 3) => [(1.0, 0.0, 1.0)],
            (7, 0, 3) => [(1.0, 1.0, 1.0)],
            (8, 0, 3) => [(0.0, 1.0, 1.0)],
            (1, 1, 3) => [(0.0, 1.0, 1.0), (0.5, 1.0, 1.0), (1.0, 1.0, 1.0)],
            (2, 1, 3) => [(0.0, 0.0, 1.0), (0.5, 0.0, 1.0), (1.0, 0.0, 1.0)],
            (3, 1, 3) => [(0.0, 0.0, 0.0), (0.5, 0.0, 0.0), (1.0, 0.0, 0.0)],
            (4, 1, 3) => [(0.0, 1.0, 0.0), (0.5, 1.0, 0.0), (1.0, 1.0, 0.0)],
            (5, 1, 3) => [(1.0, 0.0, 1.0), (1.0, 0.5, 1.0), (1.0, 1.0, 1.0)],
            (6, 1, 3) => [(0.0, 0.0, 1.0), (0.0, 0.5, 1.0), (0.0, 1.0, 1.0)],
            (7, 1, 3) => [(0.0, 0.0, 0.0), (0.0, 0.5, 0.0), (0.0, 1.0, 0.0)],
            (8, 1, 3) => [(1.0, 0.0, 0.0), (1.0, 0.5, 0.0), (1.0, 1.0, 0.0)],
            (9, 1, 3) => [(1.0, 1.0, 0.0), (1.0, 1.0, 0.5), (1.0, 1.0, 1.0)],
            (10, 1, 3) => [(0.0, 1.0, 0.0), (0.0, 1.0, 0.5), (0.0, 1.0, 1.0)],
            (11, 1, 3) => [(0.0, 0.0, 0.0), (0.0, 0.0, 0.5), (0.0, 0.0, 1.0)],
            (12, 1, 3) => [(1.0, 0.0, 0.0), (1.0, 0.0, 0.5), (1.0, 0.0, 1.0)],
            (1, 2, 3) => [
                (0.0, 0.0, 0.0),
                (0.0, 0.5, 0.0),
                (0.0, 1.0, 0.0),
                (0.0, 0.0, 0.5),
                (0.0, 0.5, 0.5),
                (0.0, 1.0, 0.5),
                (0.0, 0.0, 1.0),
                (0.0, 0.5, 1.0),
                (0.0, 1.0, 1.0),
            ],
            (2, 2, 3) => [
                (1.0, 0.0, 0.0),
                (1.0, 0.5, 0.0),
                (1.0, 1.0, 0.0),
                (1.0, 0.0, 0.5),
                (1.0, 0.5, 0.5),
                (1.0, 1.0, 0.5),
                (1.0, 0.0, 1.0),
                (1.0, 0.5, 1.0),
                (1.0, 1.0, 1.0),
            ],
            (3, 2, 3) => [
                (0.0, 0.0, 0.0),
                (0.5, 0.0, 0.0),
                (1.0, 0.0, 0.0),
                (0.0, 0.0, 0.5),
                (0.5, 0.0, 0.5),
                (1.0, 0.0, 0.5),
                (0.0, 0.0, 1.0),
                (0.5, 0.0, 1.0),
                (1.0, 0.0, 1.0),
            ],
            (4, 2, 3) => [
                (0.0, 1.0, 0.0),
                (0.5, 1.0, 0.0),
                (1.0, 1.0, 0.0),
                (0.0, 1.0, 0.5),
                (0.5, 1.0, 0.5),
                (1.0, 1.0, 0.5),
                (0.0, 1.0, 1.0),
                (0.5, 1.0, 1.0),
                (1.0, 1.0, 1.0),
            ],
            (5, 2, 3) => [
                (0.0, 0.0, 0.0),
                (0.5, 0.0, 0.0),
                (1.0, 0.0, 0.0),
                (0.0, 0.5, 0.0),
                (0.5, 0.5, 0.0),
                (1.0, 0.5, 0.0),
                (0.0, 1.0, 0.0),
                (0.5, 1.0, 0.0),
                (1.0, 1.0, 0.0),
            ],
            (6, 2, 3) => [
                (0.0, 0.0, 1.0),
                (0.5, 0.0, 1.0),
                (1.0, 0.0, 1.0),
                (0.0, 0.5, 1.0),
                (0.5, 0.5, 1.0),
                (1.0, 0.5, 1.0),
                (0.0, 1.0, 1.0),
                (0.5, 1.0, 1.0),
                (1.0, 1.0, 1.0),
            ],
            (1, 3, 3) => [
                (0.0, 0.0, 0.0),
                (0.5, 0.0, 0.0),
                (1.0, 0.0, 0.0),
                (0.0, 0.5, 0.0),
                (0.5, 0.5, 0.0),
                (1.0, 0.5, 0.0),
                (0.0, 1.0, 0.0),
                (0.5, 1.0, 0.0),
                (1.0, 1.0, 0.0),
                (0.0, 0.0, 0.5),
                (0.5, 0.0, 0.5),
                (1.0, 0.0, 0.5),
                (0.0, 0.5, 0.5),
                (0.5, 0.5, 0.5),
                (1.0, 0.5, 0.5),
                (0.0, 1.0, 0.5),
                (0.5, 1.0, 0.5),
                (1.0, 1.0, 0.5),
                (0.0, 0.0, 1.0),
                (0.5, 0.0, 1.0),
                (1.0, 0.0, 1.0),
                (0.0, 0.5, 1.0),
                (0.5, 0.5, 1.0),
                (1.0, 0.5, 1.0),
                (0.0, 1.0, 1.0),
                (0.5, 1.0, 1.0),
                (1.0, 1.0, 1.0),
            ],
        )
        @test @expected expected_canonical_points k ->
            get_canonical_point_list(Geometry.get_topology(geometry), k...) op=approx_nested

        @test Geometry.get_breakpoints(geometry, 1) == ([-1, 1], [-1, 1], [-1, 1])
        @test Geometry.get_breakpoints_per_dim(geometry, 1, 1) == [-1, 1]
        @test Geometry.get_breakpoint(geometry, 1, 1, 1) == -1
    end

    @testset "single patch: LinRange input" verbose = true begin
        geometry = Geometry.CartesianGeometry((
            LinRange(0.5, 2.5, 4), LinRange(-0.75, 0.75, 3), LinRange(1.0, 5.0, 5)
        ))

        @test Geometry.get_manifold_dim(geometry) == 3
        @test Geometry.get_image_dim(geometry) == 3
        @test Geometry.get_num_patches(geometry) == 1
        @test eltype(geometry) == Float64
        @test Geometry.get_num_elements(geometry) == 24
        @test Geometry.get_num_elements_per_patch(geometry) == (24,)
        @test TensorProducts.get_num_objects(geometry) == 24
        @test Geometry.get_factor_manifold_indices(geometry) == ((1,), (2,), (3,))
        xi = Points.TensorProductPoints((
            LinRange(0.0, 1.0, 3), LinRange(0.0, 1.0, 2), LinRange(0.0, 1.0, 2)
        ))
        @test Geometry.get_factor_evaluation_points(geometry, xi) == (
            Points.TensorProductPoints((LinRange(0.0, 1.0, 3),)),
            Points.TensorProductPoints((LinRange(0.0, 1.0, 2),)),
            Points.TensorProductPoints((LinRange(0.0, 1.0, 2),)),
        )

        expected_num_elements = Dict{Int, Int}(1 => 24)
        @test @expected expected_num_elements k -> Geometry.get_num_elements(geometry, k)
        expected_factor_num_elements = Dict{Int, NTuple{3, Int}}(1 => (3, 2, 4))
        @test @expected expected_factor_num_elements k ->
            Geometry.get_factor_num_elements(geometry, k)
        @test collect(Geometry.get_factor_num_elements(geometry)) == [(3, 2, 4)]
        expected_breakpoints = Dict{Int, NTuple{3, Vector{Float64}}}(
            1 => (
                [0.5, 1.1666666666666665, 1.8333333333333333, 2.5],
                [-0.75, 0.0, 0.75],
                [1.0, 2.0, 3.0, 4.0, 5.0],
            ),
        )
        @test @expected expected_breakpoints k -> Geometry.get_breakpoints(geometry, k)
        expected_cart_num_elements = Dict{
            Int, CartesianIndices{3, NTuple{3, Base.OneTo{Int}}}
        }(
            1 => CartesianIndices((3, 2, 4))
        )
        @test @expected expected_cart_num_elements k ->
            Geometry.get_cart_num_elements(geometry, k)
        expected_lin_num_elements = Dict{Int, LinearIndices{3, NTuple{3, Base.OneTo{Int}}}}(
            1 => LinearIndices((3, 2, 4))
        )
        @test @expected expected_lin_num_elements k ->
            Geometry.get_lin_num_elements(geometry, k)

        expected_patch_ids = Dict{Int, Int}(
            1 => 1, 2 => 1, 3 => 1, 4 => 1, 5 => 1, 6 => 1, 12 => 1, 13 => 1, 24 => 1
        )
        @test @expected expected_patch_ids k -> Geometry.get_patch_id(geometry, k)
        expected_patch_and_local_element_ids = Dict{Int, Tuple{Int, Int}}(
            1 => (1, 1),
            2 => (1, 2),
            3 => (1, 3),
            4 => (1, 4),
            5 => (1, 5),
            6 => (1, 6),
            12 => (1, 12),
            13 => (1, 13),
            24 => (1, 24),
        )
        @test @expected expected_patch_and_local_element_ids k ->
            Geometry.get_patch_and_local_element_id(geometry, k)
        expected_global_element_ids = Dict{Tuple{Int, Int}, Int}(
            (1, 1) => 1,
            (1, 2) => 2,
            (1, 3) => 3,
            (1, 4) => 4,
            (1, 5) => 5,
            (1, 6) => 6,
            (1, 12) => 12,
            (1, 13) => 13,
            (1, 24) => 24,
        )
        @test @expected expected_global_element_ids k ->
            Geometry.get_global_element_id(geometry, k...)
        expected_factor_element_ids = Dict{Int, Tuple{NTuple{3, Int}, Int}}(
            1 => ((1, 1, 1), 1),
            2 => ((2, 1, 1), 1),
            3 => ((3, 1, 1), 1),
            4 => ((1, 2, 1), 1),
            5 => ((2, 2, 1), 1),
            6 => ((3, 2, 1), 1),
            12 => ((3, 2, 2), 1),
            13 => ((1, 1, 3), 1),
            24 => ((3, 2, 4), 1),
        )
        @test @expected expected_factor_element_ids k ->
            Geometry.get_factor_element_ids(geometry, k)

        expected_element_measures = Dict{Int, Float64}(
            1 => 0.4999999999999999,
            2 => 0.5,
            3 => 0.5,
            4 => 0.4999999999999999,
            5 => 0.5,
            6 => 0.5,
            12 => 0.5,
            13 => 0.4999999999999999,
            24 => 0.5,
        )
        @test @expected expected_element_measures k ->
            Geometry.get_element_measure(geometry, k) op=approx_scalar
        expected_element_lengths = Dict{Int, NTuple{3, Float64}}(
            1 => (0.6666666666666665, 0.75, 1.0),
            2 => (0.6666666666666667, 0.75, 1.0),
            3 => (0.6666666666666667, 0.75, 1.0),
            4 => (0.6666666666666665, 0.75, 1.0),
            5 => (0.6666666666666667, 0.75, 1.0),
            6 => (0.6666666666666667, 0.75, 1.0),
            12 => (0.6666666666666667, 0.75, 1.0),
            13 => (0.6666666666666665, 0.75, 1.0),
            24 => (0.6666666666666667, 0.75, 1.0),
        )
        @test @expected expected_element_lengths k ->
            Geometry.get_element_lengths(geometry, k) op=approx_all
        expected_element_vertices = Dict{Int, NTuple{3, NTuple{2, Float64}}}(
            1 => ((0.5, 1.1666666666666665), (-0.75, 0.0), (1.0, 2.0)),
            2 => ((1.1666666666666665, 1.8333333333333333), (-0.75, 0.0), (1.0, 2.0)),
            3 => ((1.8333333333333333, 2.5), (-0.75, 0.0), (1.0, 2.0)),
            4 => ((0.5, 1.1666666666666665), (0.0, 0.75), (1.0, 2.0)),
            5 => ((1.1666666666666665, 1.8333333333333333), (0.0, 0.75), (1.0, 2.0)),
            6 => ((1.8333333333333333, 2.5), (0.0, 0.75), (1.0, 2.0)),
            12 => ((1.8333333333333333, 2.5), (0.0, 0.75), (2.0, 3.0)),
            13 => ((0.5, 1.1666666666666665), (-0.75, 0.0), (3.0, 4.0)),
            24 => ((1.8333333333333333, 2.5), (0.0, 0.75), (4.0, 5.0)),
        )
        @test @expected expected_element_vertices k ->
            Geometry.get_element_vertices(geometry, k) op=approx_nested

        evaluations = Dict{Int, Matrix{Float64}}(
            1 => [
                0.5 -0.75 1.0;
                0.8333333333333333 -0.75 1.0;
                1.1666666666666665 -0.75 1.0;
                0.5 0.0 1.0;
                0.8333333333333333 0.0 1.0;
                1.1666666666666665 0.0 1.0;
                0.5 -0.75 2.0;
                0.8333333333333333 -0.75 2.0;
                1.1666666666666665 -0.75 2.0;
                0.5 0.0 2.0;
                0.8333333333333333 0.0 2.0;
                1.1666666666666665 0.0 2.0
            ],
            2 => [
                1.1666666666666665 -0.75 1.0;
                1.5 -0.75 1.0;
                1.8333333333333333 -0.75 1.0;
                1.1666666666666665 0.0 1.0;
                1.5 0.0 1.0;
                1.8333333333333333 0.0 1.0;
                1.1666666666666665 -0.75 2.0;
                1.5 -0.75 2.0;
                1.8333333333333333 -0.75 2.0;
                1.1666666666666665 0.0 2.0;
                1.5 0.0 2.0;
                1.8333333333333333 0.0 2.0
            ],
            3 => [
                1.8333333333333333 -0.75 1.0;
                2.1666666666666665 -0.75 1.0;
                2.5 -0.75 1.0;
                1.8333333333333333 0.0 1.0;
                2.1666666666666665 0.0 1.0;
                2.5 0.0 1.0;
                1.8333333333333333 -0.75 2.0;
                2.1666666666666665 -0.75 2.0;
                2.5 -0.75 2.0;
                1.8333333333333333 0.0 2.0;
                2.1666666666666665 0.0 2.0;
                2.5 0.0 2.0
            ],
            4 => [
                0.5 0.0 1.0;
                0.8333333333333333 0.0 1.0;
                1.1666666666666665 0.0 1.0;
                0.5 0.75 1.0;
                0.8333333333333333 0.75 1.0;
                1.1666666666666665 0.75 1.0;
                0.5 0.0 2.0;
                0.8333333333333333 0.0 2.0;
                1.1666666666666665 0.0 2.0;
                0.5 0.75 2.0;
                0.8333333333333333 0.75 2.0;
                1.1666666666666665 0.75 2.0
            ],
            5 => [
                1.1666666666666665 0.0 1.0;
                1.5 0.0 1.0;
                1.8333333333333333 0.0 1.0;
                1.1666666666666665 0.75 1.0;
                1.5 0.75 1.0;
                1.8333333333333333 0.75 1.0;
                1.1666666666666665 0.0 2.0;
                1.5 0.0 2.0;
                1.8333333333333333 0.0 2.0;
                1.1666666666666665 0.75 2.0;
                1.5 0.75 2.0;
                1.8333333333333333 0.75 2.0
            ],
            6 => [
                1.8333333333333333 0.0 1.0;
                2.1666666666666665 0.0 1.0;
                2.5 0.0 1.0;
                1.8333333333333333 0.75 1.0;
                2.1666666666666665 0.75 1.0;
                2.5 0.75 1.0;
                1.8333333333333333 0.0 2.0;
                2.1666666666666665 0.0 2.0;
                2.5 0.0 2.0;
                1.8333333333333333 0.75 2.0;
                2.1666666666666665 0.75 2.0;
                2.5 0.75 2.0
            ],
            12 => [
                1.8333333333333333 0.0 2.0;
                2.1666666666666665 0.0 2.0;
                2.5 0.0 2.0;
                1.8333333333333333 0.75 2.0;
                2.1666666666666665 0.75 2.0;
                2.5 0.75 2.0;
                1.8333333333333333 0.0 3.0;
                2.1666666666666665 0.0 3.0;
                2.5 0.0 3.0;
                1.8333333333333333 0.75 3.0;
                2.1666666666666665 0.75 3.0;
                2.5 0.75 3.0
            ],
            13 => [
                0.5 -0.75 3.0;
                0.8333333333333333 -0.75 3.0;
                1.1666666666666665 -0.75 3.0;
                0.5 0.0 3.0;
                0.8333333333333333 0.0 3.0;
                1.1666666666666665 0.0 3.0;
                0.5 -0.75 4.0;
                0.8333333333333333 -0.75 4.0;
                1.1666666666666665 -0.75 4.0;
                0.5 0.0 4.0;
                0.8333333333333333 0.0 4.0;
                1.1666666666666665 0.0 4.0
            ],
            24 => [
                1.8333333333333333 0.0 4.0;
                2.1666666666666665 0.0 4.0;
                2.5 0.0 4.0;
                1.8333333333333333 0.75 4.0;
                2.1666666666666665 0.75 4.0;
                2.5 0.75 4.0;
                1.8333333333333333 0.0 5.0;
                2.1666666666666665 0.0 5.0;
                2.5 0.0 5.0;
                1.8333333333333333 0.75 5.0;
                2.1666666666666665 0.75 5.0;
                2.5 0.75 5.0
            ],
        )
        @test @expected evaluations k -> Geometry.evaluate(geometry, k, xi) op=approx_scalar
        jacobians = Dict{Int, Vector{Matrix{Float64}}}(
            1 => [
                [0.6666666666666665 0.0 0.0; 0.0 0.75 0.0; 0.0 0.0 1.0],
                [0.6666666666666665 0.0 0.0; 0.0 0.75 0.0; 0.0 0.0 1.0],
                [0.6666666666666665 0.0 0.0; 0.0 0.75 0.0; 0.0 0.0 1.0],
                [0.6666666666666665 0.0 0.0; 0.0 0.75 0.0; 0.0 0.0 1.0],
                [0.6666666666666665 0.0 0.0; 0.0 0.75 0.0; 0.0 0.0 1.0],
                [0.6666666666666665 0.0 0.0; 0.0 0.75 0.0; 0.0 0.0 1.0],
                [0.6666666666666665 0.0 0.0; 0.0 0.75 0.0; 0.0 0.0 1.0],
                [0.6666666666666665 0.0 0.0; 0.0 0.75 0.0; 0.0 0.0 1.0],
                [0.6666666666666665 0.0 0.0; 0.0 0.75 0.0; 0.0 0.0 1.0],
                [0.6666666666666665 0.0 0.0; 0.0 0.75 0.0; 0.0 0.0 1.0],
                [0.6666666666666665 0.0 0.0; 0.0 0.75 0.0; 0.0 0.0 1.0],
                [0.6666666666666665 0.0 0.0; 0.0 0.75 0.0; 0.0 0.0 1.0],
            ],
            2 => [
                [0.6666666666666667 0.0 0.0; 0.0 0.75 0.0; 0.0 0.0 1.0],
                [0.6666666666666667 0.0 0.0; 0.0 0.75 0.0; 0.0 0.0 1.0],
                [0.6666666666666667 0.0 0.0; 0.0 0.75 0.0; 0.0 0.0 1.0],
                [0.6666666666666667 0.0 0.0; 0.0 0.75 0.0; 0.0 0.0 1.0],
                [0.6666666666666667 0.0 0.0; 0.0 0.75 0.0; 0.0 0.0 1.0],
                [0.6666666666666667 0.0 0.0; 0.0 0.75 0.0; 0.0 0.0 1.0],
                [0.6666666666666667 0.0 0.0; 0.0 0.75 0.0; 0.0 0.0 1.0],
                [0.6666666666666667 0.0 0.0; 0.0 0.75 0.0; 0.0 0.0 1.0],
                [0.6666666666666667 0.0 0.0; 0.0 0.75 0.0; 0.0 0.0 1.0],
                [0.6666666666666667 0.0 0.0; 0.0 0.75 0.0; 0.0 0.0 1.0],
                [0.6666666666666667 0.0 0.0; 0.0 0.75 0.0; 0.0 0.0 1.0],
                [0.6666666666666667 0.0 0.0; 0.0 0.75 0.0; 0.0 0.0 1.0],
            ],
            3 => [
                [0.6666666666666667 0.0 0.0; 0.0 0.75 0.0; 0.0 0.0 1.0],
                [0.6666666666666667 0.0 0.0; 0.0 0.75 0.0; 0.0 0.0 1.0],
                [0.6666666666666667 0.0 0.0; 0.0 0.75 0.0; 0.0 0.0 1.0],
                [0.6666666666666667 0.0 0.0; 0.0 0.75 0.0; 0.0 0.0 1.0],
                [0.6666666666666667 0.0 0.0; 0.0 0.75 0.0; 0.0 0.0 1.0],
                [0.6666666666666667 0.0 0.0; 0.0 0.75 0.0; 0.0 0.0 1.0],
                [0.6666666666666667 0.0 0.0; 0.0 0.75 0.0; 0.0 0.0 1.0],
                [0.6666666666666667 0.0 0.0; 0.0 0.75 0.0; 0.0 0.0 1.0],
                [0.6666666666666667 0.0 0.0; 0.0 0.75 0.0; 0.0 0.0 1.0],
                [0.6666666666666667 0.0 0.0; 0.0 0.75 0.0; 0.0 0.0 1.0],
                [0.6666666666666667 0.0 0.0; 0.0 0.75 0.0; 0.0 0.0 1.0],
                [0.6666666666666667 0.0 0.0; 0.0 0.75 0.0; 0.0 0.0 1.0],
            ],
            4 => [
                [0.6666666666666665 0.0 0.0; 0.0 0.75 0.0; 0.0 0.0 1.0],
                [0.6666666666666665 0.0 0.0; 0.0 0.75 0.0; 0.0 0.0 1.0],
                [0.6666666666666665 0.0 0.0; 0.0 0.75 0.0; 0.0 0.0 1.0],
                [0.6666666666666665 0.0 0.0; 0.0 0.75 0.0; 0.0 0.0 1.0],
                [0.6666666666666665 0.0 0.0; 0.0 0.75 0.0; 0.0 0.0 1.0],
                [0.6666666666666665 0.0 0.0; 0.0 0.75 0.0; 0.0 0.0 1.0],
                [0.6666666666666665 0.0 0.0; 0.0 0.75 0.0; 0.0 0.0 1.0],
                [0.6666666666666665 0.0 0.0; 0.0 0.75 0.0; 0.0 0.0 1.0],
                [0.6666666666666665 0.0 0.0; 0.0 0.75 0.0; 0.0 0.0 1.0],
                [0.6666666666666665 0.0 0.0; 0.0 0.75 0.0; 0.0 0.0 1.0],
                [0.6666666666666665 0.0 0.0; 0.0 0.75 0.0; 0.0 0.0 1.0],
                [0.6666666666666665 0.0 0.0; 0.0 0.75 0.0; 0.0 0.0 1.0],
            ],
            5 => [
                [0.6666666666666667 0.0 0.0; 0.0 0.75 0.0; 0.0 0.0 1.0],
                [0.6666666666666667 0.0 0.0; 0.0 0.75 0.0; 0.0 0.0 1.0],
                [0.6666666666666667 0.0 0.0; 0.0 0.75 0.0; 0.0 0.0 1.0],
                [0.6666666666666667 0.0 0.0; 0.0 0.75 0.0; 0.0 0.0 1.0],
                [0.6666666666666667 0.0 0.0; 0.0 0.75 0.0; 0.0 0.0 1.0],
                [0.6666666666666667 0.0 0.0; 0.0 0.75 0.0; 0.0 0.0 1.0],
                [0.6666666666666667 0.0 0.0; 0.0 0.75 0.0; 0.0 0.0 1.0],
                [0.6666666666666667 0.0 0.0; 0.0 0.75 0.0; 0.0 0.0 1.0],
                [0.6666666666666667 0.0 0.0; 0.0 0.75 0.0; 0.0 0.0 1.0],
                [0.6666666666666667 0.0 0.0; 0.0 0.75 0.0; 0.0 0.0 1.0],
                [0.6666666666666667 0.0 0.0; 0.0 0.75 0.0; 0.0 0.0 1.0],
                [0.6666666666666667 0.0 0.0; 0.0 0.75 0.0; 0.0 0.0 1.0],
            ],
            6 => [
                [0.6666666666666667 0.0 0.0; 0.0 0.75 0.0; 0.0 0.0 1.0],
                [0.6666666666666667 0.0 0.0; 0.0 0.75 0.0; 0.0 0.0 1.0],
                [0.6666666666666667 0.0 0.0; 0.0 0.75 0.0; 0.0 0.0 1.0],
                [0.6666666666666667 0.0 0.0; 0.0 0.75 0.0; 0.0 0.0 1.0],
                [0.6666666666666667 0.0 0.0; 0.0 0.75 0.0; 0.0 0.0 1.0],
                [0.6666666666666667 0.0 0.0; 0.0 0.75 0.0; 0.0 0.0 1.0],
                [0.6666666666666667 0.0 0.0; 0.0 0.75 0.0; 0.0 0.0 1.0],
                [0.6666666666666667 0.0 0.0; 0.0 0.75 0.0; 0.0 0.0 1.0],
                [0.6666666666666667 0.0 0.0; 0.0 0.75 0.0; 0.0 0.0 1.0],
                [0.6666666666666667 0.0 0.0; 0.0 0.75 0.0; 0.0 0.0 1.0],
                [0.6666666666666667 0.0 0.0; 0.0 0.75 0.0; 0.0 0.0 1.0],
                [0.6666666666666667 0.0 0.0; 0.0 0.75 0.0; 0.0 0.0 1.0],
            ],
            12 => [
                [0.6666666666666667 0.0 0.0; 0.0 0.75 0.0; 0.0 0.0 1.0],
                [0.6666666666666667 0.0 0.0; 0.0 0.75 0.0; 0.0 0.0 1.0],
                [0.6666666666666667 0.0 0.0; 0.0 0.75 0.0; 0.0 0.0 1.0],
                [0.6666666666666667 0.0 0.0; 0.0 0.75 0.0; 0.0 0.0 1.0],
                [0.6666666666666667 0.0 0.0; 0.0 0.75 0.0; 0.0 0.0 1.0],
                [0.6666666666666667 0.0 0.0; 0.0 0.75 0.0; 0.0 0.0 1.0],
                [0.6666666666666667 0.0 0.0; 0.0 0.75 0.0; 0.0 0.0 1.0],
                [0.6666666666666667 0.0 0.0; 0.0 0.75 0.0; 0.0 0.0 1.0],
                [0.6666666666666667 0.0 0.0; 0.0 0.75 0.0; 0.0 0.0 1.0],
                [0.6666666666666667 0.0 0.0; 0.0 0.75 0.0; 0.0 0.0 1.0],
                [0.6666666666666667 0.0 0.0; 0.0 0.75 0.0; 0.0 0.0 1.0],
                [0.6666666666666667 0.0 0.0; 0.0 0.75 0.0; 0.0 0.0 1.0],
            ],
            13 => [
                [0.6666666666666665 0.0 0.0; 0.0 0.75 0.0; 0.0 0.0 1.0],
                [0.6666666666666665 0.0 0.0; 0.0 0.75 0.0; 0.0 0.0 1.0],
                [0.6666666666666665 0.0 0.0; 0.0 0.75 0.0; 0.0 0.0 1.0],
                [0.6666666666666665 0.0 0.0; 0.0 0.75 0.0; 0.0 0.0 1.0],
                [0.6666666666666665 0.0 0.0; 0.0 0.75 0.0; 0.0 0.0 1.0],
                [0.6666666666666665 0.0 0.0; 0.0 0.75 0.0; 0.0 0.0 1.0],
                [0.6666666666666665 0.0 0.0; 0.0 0.75 0.0; 0.0 0.0 1.0],
                [0.6666666666666665 0.0 0.0; 0.0 0.75 0.0; 0.0 0.0 1.0],
                [0.6666666666666665 0.0 0.0; 0.0 0.75 0.0; 0.0 0.0 1.0],
                [0.6666666666666665 0.0 0.0; 0.0 0.75 0.0; 0.0 0.0 1.0],
                [0.6666666666666665 0.0 0.0; 0.0 0.75 0.0; 0.0 0.0 1.0],
                [0.6666666666666665 0.0 0.0; 0.0 0.75 0.0; 0.0 0.0 1.0],
            ],
            24 => [
                [0.6666666666666667 0.0 0.0; 0.0 0.75 0.0; 0.0 0.0 1.0],
                [0.6666666666666667 0.0 0.0; 0.0 0.75 0.0; 0.0 0.0 1.0],
                [0.6666666666666667 0.0 0.0; 0.0 0.75 0.0; 0.0 0.0 1.0],
                [0.6666666666666667 0.0 0.0; 0.0 0.75 0.0; 0.0 0.0 1.0],
                [0.6666666666666667 0.0 0.0; 0.0 0.75 0.0; 0.0 0.0 1.0],
                [0.6666666666666667 0.0 0.0; 0.0 0.75 0.0; 0.0 0.0 1.0],
                [0.6666666666666667 0.0 0.0; 0.0 0.75 0.0; 0.0 0.0 1.0],
                [0.6666666666666667 0.0 0.0; 0.0 0.75 0.0; 0.0 0.0 1.0],
                [0.6666666666666667 0.0 0.0; 0.0 0.75 0.0; 0.0 0.0 1.0],
                [0.6666666666666667 0.0 0.0; 0.0 0.75 0.0; 0.0 0.0 1.0],
                [0.6666666666666667 0.0 0.0; 0.0 0.75 0.0; 0.0 0.0 1.0],
                [0.6666666666666667 0.0 0.0; 0.0 0.75 0.0; 0.0 0.0 1.0],
            ],
        )
        @test @expected jacobians k -> Geometry.jacobian(geometry, k, xi) op=approx_all
        # The Hessian of a Cartesian geometry vanishes.
        expected_hessian_norms = Dict(
            1 => 0.0,
            2 => 0.0,
            3 => 0.0,
            4 => 0.0,
            5 => 0.0,
            6 => 0.0,
            12 => 0.0,
            13 => 0.0,
            24 => 0.0,
        )
        @test @expected expected_hessian_norms k -> sum(
            hessian -> sum(component -> sum(abs, component), hessian),
            Geometry.hessian(geometry, k, xi),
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
        expected_object_num_elements = Dict{NTuple{3, Int}, Int}(
            (1, 1, 0) => 0,
            (1, 2, 0) => 0,
            (1, 3, 0) => 0,
            (1, 4, 0) => 0,
            (1, 5, 0) => 0,
            (1, 6, 0) => 0,
            (1, 7, 0) => 0,
            (1, 8, 0) => 0,
            (1, 1, 1) => 0,
            (1, 2, 1) => 0,
            (1, 3, 1) => 0,
            (1, 4, 1) => 0,
            (1, 5, 1) => 0,
            (1, 6, 1) => 0,
            (1, 7, 1) => 0,
            (1, 8, 1) => 0,
            (1, 9, 1) => 0,
            (1, 10, 1) => 0,
            (1, 11, 1) => 0,
            (1, 12, 1) => 0,
            (1, 1, 2) => 0,
            (1, 2, 2) => 0,
            (1, 3, 2) => 0,
            (1, 4, 2) => 0,
            (1, 5, 2) => 0,
            (1, 6, 2) => 0,
            (1, 1, 3) => 24,
        )
        @test @expected expected_object_num_elements k -> Geometry.get_num_elements(
            geometry, k[1]; local_object_id=k[2], geometric_dim=k[3]
        )

        expected_vertex_coordinates = Dict{Int, NTuple{8, NTuple{3, Float64}}}(
            1 => (
                (0.5, -0.75, 1.0),
                (2.5, -0.75, 1.0),
                (2.5, 0.75, 1.0),
                (0.5, 0.75, 1.0),
                (0.5, -0.75, 5.0),
                (2.5, -0.75, 5.0),
                (2.5, 0.75, 5.0),
                (0.5, 0.75, 5.0),
            ),
        )
        @test @expected expected_vertex_coordinates k ->
            Geometry.get_vertex_coordinates(geometry, k) op=approx_nested
        expected_edge_coordinates = Dict{Int, Any}(
            1 => (
                ((2.5, 0.75, 5.0), (0.5, 0.75, 5.0)),
                ((2.5, -0.75, 5.0), (0.5, -0.75, 5.0)),
                ((2.5, -0.75, 1.0), (0.5, -0.75, 1.0)),
                ((2.5, 0.75, 1.0), (0.5, 0.75, 1.0)),
                ((2.5, 0.75, 5.0), (2.5, -0.75, 5.0)),
                ((0.5, 0.75, 5.0), (0.5, -0.75, 5.0)),
                ((0.5, 0.75, 1.0), (0.5, -0.75, 1.0)),
                ((2.5, 0.75, 1.0), (2.5, -0.75, 1.0)),
                ((2.5, 0.75, 5.0), (2.5, 0.75, 1.0)),
                ((0.5, 0.75, 5.0), (0.5, 0.75, 1.0)),
                ((0.5, -0.75, 5.0), (0.5, -0.75, 1.0)),
                ((2.5, -0.75, 5.0), (2.5, -0.75, 1.0)),
            ),
        )
        @test @expected expected_edge_coordinates k ->
            Geometry.get_edge_coordinates(geometry, k) op=approx_flat

        expected_canonical_points = Dict{NTuple{3, Int}, Vector{NTuple{3, Float64}}}(
            (1, 0, 3) => [(0.0, 0.0, 0.0)],
            (2, 0, 3) => [(1.0, 0.0, 0.0)],
            (3, 0, 3) => [(1.0, 1.0, 0.0)],
            (4, 0, 3) => [(0.0, 1.0, 0.0)],
            (5, 0, 3) => [(0.0, 0.0, 1.0)],
            (6, 0, 3) => [(1.0, 0.0, 1.0)],
            (7, 0, 3) => [(1.0, 1.0, 1.0)],
            (8, 0, 3) => [(0.0, 1.0, 1.0)],
            (1, 1, 3) => [(0.0, 1.0, 1.0), (0.5, 1.0, 1.0), (1.0, 1.0, 1.0)],
            (2, 1, 3) => [(0.0, 0.0, 1.0), (0.5, 0.0, 1.0), (1.0, 0.0, 1.0)],
            (3, 1, 3) => [(0.0, 0.0, 0.0), (0.5, 0.0, 0.0), (1.0, 0.0, 0.0)],
            (4, 1, 3) => [(0.0, 1.0, 0.0), (0.5, 1.0, 0.0), (1.0, 1.0, 0.0)],
            (5, 1, 3) => [(1.0, 0.0, 1.0), (1.0, 0.5, 1.0), (1.0, 1.0, 1.0)],
            (6, 1, 3) => [(0.0, 0.0, 1.0), (0.0, 0.5, 1.0), (0.0, 1.0, 1.0)],
            (7, 1, 3) => [(0.0, 0.0, 0.0), (0.0, 0.5, 0.0), (0.0, 1.0, 0.0)],
            (8, 1, 3) => [(1.0, 0.0, 0.0), (1.0, 0.5, 0.0), (1.0, 1.0, 0.0)],
            (9, 1, 3) => [(1.0, 1.0, 0.0), (1.0, 1.0, 0.5), (1.0, 1.0, 1.0)],
            (10, 1, 3) => [(0.0, 1.0, 0.0), (0.0, 1.0, 0.5), (0.0, 1.0, 1.0)],
            (11, 1, 3) => [(0.0, 0.0, 0.0), (0.0, 0.0, 0.5), (0.0, 0.0, 1.0)],
            (12, 1, 3) => [(1.0, 0.0, 0.0), (1.0, 0.0, 0.5), (1.0, 0.0, 1.0)],
            (1, 2, 3) => [
                (0.0, 0.0, 0.0),
                (0.0, 0.5, 0.0),
                (0.0, 1.0, 0.0),
                (0.0, 0.0, 0.5),
                (0.0, 0.5, 0.5),
                (0.0, 1.0, 0.5),
                (0.0, 0.0, 1.0),
                (0.0, 0.5, 1.0),
                (0.0, 1.0, 1.0),
            ],
            (2, 2, 3) => [
                (1.0, 0.0, 0.0),
                (1.0, 0.5, 0.0),
                (1.0, 1.0, 0.0),
                (1.0, 0.0, 0.5),
                (1.0, 0.5, 0.5),
                (1.0, 1.0, 0.5),
                (1.0, 0.0, 1.0),
                (1.0, 0.5, 1.0),
                (1.0, 1.0, 1.0),
            ],
            (3, 2, 3) => [
                (0.0, 0.0, 0.0),
                (0.5, 0.0, 0.0),
                (1.0, 0.0, 0.0),
                (0.0, 0.0, 0.5),
                (0.5, 0.0, 0.5),
                (1.0, 0.0, 0.5),
                (0.0, 0.0, 1.0),
                (0.5, 0.0, 1.0),
                (1.0, 0.0, 1.0),
            ],
            (4, 2, 3) => [
                (0.0, 1.0, 0.0),
                (0.5, 1.0, 0.0),
                (1.0, 1.0, 0.0),
                (0.0, 1.0, 0.5),
                (0.5, 1.0, 0.5),
                (1.0, 1.0, 0.5),
                (0.0, 1.0, 1.0),
                (0.5, 1.0, 1.0),
                (1.0, 1.0, 1.0),
            ],
            (5, 2, 3) => [
                (0.0, 0.0, 0.0),
                (0.5, 0.0, 0.0),
                (1.0, 0.0, 0.0),
                (0.0, 0.5, 0.0),
                (0.5, 0.5, 0.0),
                (1.0, 0.5, 0.0),
                (0.0, 1.0, 0.0),
                (0.5, 1.0, 0.0),
                (1.0, 1.0, 0.0),
            ],
            (6, 2, 3) => [
                (0.0, 0.0, 1.0),
                (0.5, 0.0, 1.0),
                (1.0, 0.0, 1.0),
                (0.0, 0.5, 1.0),
                (0.5, 0.5, 1.0),
                (1.0, 0.5, 1.0),
                (0.0, 1.0, 1.0),
                (0.5, 1.0, 1.0),
                (1.0, 1.0, 1.0),
            ],
            (1, 3, 3) => [
                (0.0, 0.0, 0.0),
                (0.5, 0.0, 0.0),
                (1.0, 0.0, 0.0),
                (0.0, 0.5, 0.0),
                (0.5, 0.5, 0.0),
                (1.0, 0.5, 0.0),
                (0.0, 1.0, 0.0),
                (0.5, 1.0, 0.0),
                (1.0, 1.0, 0.0),
                (0.0, 0.0, 0.5),
                (0.5, 0.0, 0.5),
                (1.0, 0.0, 0.5),
                (0.0, 0.5, 0.5),
                (0.5, 0.5, 0.5),
                (1.0, 0.5, 0.5),
                (0.0, 1.0, 0.5),
                (0.5, 1.0, 0.5),
                (1.0, 1.0, 0.5),
                (0.0, 0.0, 1.0),
                (0.5, 0.0, 1.0),
                (1.0, 0.0, 1.0),
                (0.0, 0.5, 1.0),
                (0.5, 0.5, 1.0),
                (1.0, 0.5, 1.0),
                (0.0, 1.0, 1.0),
                (0.5, 1.0, 1.0),
                (1.0, 1.0, 1.0),
            ],
        )
        @test @expected expected_canonical_points k ->
            get_canonical_point_list(Geometry.get_topology(geometry), k...) op=approx_nested

        @test Geometry.get_breakpoints(geometry, 1) == (
            [0.5, 1.1666666666666665, 1.8333333333333333, 2.5],
            [-0.75, 0.0, 0.75],
            [1.0, 2.0, 3.0, 4.0, 5.0],
        )
        @test Geometry.get_breakpoints_per_dim(geometry, 1, 1) ==
            [0.5, 1.1666666666666665, 1.8333333333333333, 2.5]
        @test Geometry.get_breakpoint(geometry, 1, 1, 1) == 0.5
    end

    # The patches have a different number of elements in every direction.
    @testset "two patches: heterogeneous input" verbose = true begin
        geometry = Geometry.CartesianGeometry(
            (
                (LinRange(0.0, 1.0, 3), LinRange(0.0, 1.0, 4), LinRange(0.0, 1.0, 3)),
                (LinRange(1.0, 2.0, 4), LinRange(0.0, 1.0, 5), LinRange(0.0, 1.0, 2)),
            ),
            # The second patch is attached to the +x face of the first patch.
            Topology.MeshTopology(
                ((1, 2, 3, 4, 5, 6, 7, 8), (2, 9, 10, 3, 6, 11, 12, 7)), Topology.HEX
            ),
        )

        @test Geometry.get_manifold_dim(geometry) == 3
        @test Geometry.get_image_dim(geometry) == 3
        @test Geometry.get_num_patches(geometry) == 2
        @test eltype(geometry) == Float64
        @test Geometry.get_num_elements(geometry) == 24
        @test Geometry.get_num_elements_per_patch(geometry) == (12, 12)
        @test TensorProducts.get_num_objects(geometry) == 24
        @test Geometry.get_factor_manifold_indices(geometry) == ((1,), (2,), (3,))
        xi = Points.TensorProductPoints((
            LinRange(0.0, 1.0, 3), LinRange(0.0, 1.0, 2), LinRange(0.0, 1.0, 2)
        ))
        @test Geometry.get_factor_evaluation_points(geometry, xi) == (
            Points.TensorProductPoints((LinRange(0.0, 1.0, 3),)),
            Points.TensorProductPoints((LinRange(0.0, 1.0, 2),)),
            Points.TensorProductPoints((LinRange(0.0, 1.0, 2),)),
        )

        expected_num_elements = Dict{Int, Int}(1 => 12, 2 => 12)
        @test @expected expected_num_elements k -> Geometry.get_num_elements(geometry, k)
        expected_factor_num_elements = Dict{Int, NTuple{3, Int}}(
            1 => (2, 3, 2), 2 => (3, 4, 1)
        )
        @test @expected expected_factor_num_elements k ->
            Geometry.get_factor_num_elements(geometry, k)
        @test collect(Geometry.get_factor_num_elements(geometry)) == [(2, 3, 2), (3, 4, 1)]
        expected_breakpoints = Dict{Int, NTuple{3, Vector{Float64}}}(
            1 => (
                [0.0, 0.5, 1.0],
                [0.0, 0.3333333333333333, 0.6666666666666666, 1.0],
                [0.0, 0.5, 1.0],
            ),
            2 => (
                [1.0, 1.3333333333333335, 1.6666666666666665, 2.0],
                [0.0, 0.25, 0.5, 0.75, 1.0],
                [0.0, 1.0],
            ),
        )
        @test @expected expected_breakpoints k -> Geometry.get_breakpoints(geometry, k) op=approx_all
        expected_cart_num_elements = Dict{
            Int, CartesianIndices{3, NTuple{3, Base.OneTo{Int}}}
        }(
            1 => CartesianIndices((2, 3, 2)), 2 => CartesianIndices((3, 4, 1))
        )
        @test @expected expected_cart_num_elements k ->
            Geometry.get_cart_num_elements(geometry, k)
        expected_lin_num_elements = Dict{Int, LinearIndices{3, NTuple{3, Base.OneTo{Int}}}}(
            1 => LinearIndices((2, 3, 2)), 2 => LinearIndices((3, 4, 1))
        )
        @test @expected expected_lin_num_elements k ->
            Geometry.get_lin_num_elements(geometry, k)

        expected_patch_ids = Dict{Int, Int}(
            1 => 1, 2 => 1, 12 => 1, 13 => 2, 14 => 2, 24 => 2
        )
        @test @expected expected_patch_ids k -> Geometry.get_patch_id(geometry, k)
        expected_patch_and_local_element_ids = Dict{Int, Tuple{Int, Int}}(
            1 => (1, 1),
            2 => (1, 2),
            12 => (1, 12),
            13 => (2, 1),
            14 => (2, 2),
            24 => (2, 12),
        )
        @test @expected expected_patch_and_local_element_ids k ->
            Geometry.get_patch_and_local_element_id(geometry, k)
        expected_global_element_ids = Dict{Tuple{Int, Int}, Int}(
            (1, 1) => 1,
            (1, 2) => 2,
            (1, 12) => 12,
            (2, 1) => 13,
            (2, 2) => 14,
            (2, 12) => 24,
        )
        @test @expected expected_global_element_ids k ->
            Geometry.get_global_element_id(geometry, k...)
        expected_factor_element_ids = Dict{Int, Tuple{NTuple{3, Int}, Int}}(
            1 => ((1, 1, 1), 1),
            2 => ((2, 1, 1), 1),
            12 => ((2, 3, 2), 1),
            13 => ((1, 1, 1), 2),
            14 => ((2, 1, 1), 2),
            24 => ((3, 4, 1), 2),
        )
        @test @expected expected_factor_element_ids k ->
            Geometry.get_factor_element_ids(geometry, k)

        expected_element_measures = Dict{Int, Float64}(
            1 => 0.08333333333333333,
            2 => 0.08333333333333333,
            12 => 0.08333333333333334,
            13 => 0.08333333333333337,
            14 => 0.08333333333333326,
            24 => 0.08333333333333337,
        )
        @test @expected expected_element_measures k ->
            Geometry.get_element_measure(geometry, k) op=approx_scalar
        expected_element_lengths = Dict{Int, NTuple{3, Float64}}(
            1 => (0.5, 0.3333333333333333, 0.5),
            2 => (0.5, 0.3333333333333333, 0.5),
            12 => (0.5, 0.33333333333333337, 0.5),
            13 => (0.3333333333333335, 0.25, 1.0),
            14 => (0.33333333333333304, 0.25, 1.0),
            24 => (0.3333333333333335, 0.25, 1.0),
        )
        @test @expected expected_element_lengths k ->
            Geometry.get_element_lengths(geometry, k) op=approx_all
        expected_element_vertices = Dict{Int, NTuple{3, NTuple{2, Float64}}}(
            1 => ((0.0, 0.5), (0.0, 0.3333333333333333), (0.0, 0.5)),
            2 => ((0.5, 1.0), (0.0, 0.3333333333333333), (0.0, 0.5)),
            12 => ((0.5, 1.0), (0.6666666666666666, 1.0), (0.5, 1.0)),
            13 => ((1.0, 1.3333333333333335), (0.0, 0.25), (0.0, 1.0)),
            14 => ((1.3333333333333335, 1.6666666666666665), (0.0, 0.25), (0.0, 1.0)),
            24 => ((1.6666666666666665, 2.0), (0.75, 1.0), (0.0, 1.0)),
        )
        @test @expected expected_element_vertices k ->
            Geometry.get_element_vertices(geometry, k) op=approx_nested

        evaluations = Dict{Int, Matrix{Float64}}(
            1 => [
                0.0 0.0 0.0;
                0.25 0.0 0.0;
                0.5 0.0 0.0;
                0.0 0.3333333333333333 0.0;
                0.25 0.3333333333333333 0.0;
                0.5 0.3333333333333333 0.0;
                0.0 0.0 0.5;
                0.25 0.0 0.5;
                0.5 0.0 0.5;
                0.0 0.3333333333333333 0.5;
                0.25 0.3333333333333333 0.5;
                0.5 0.3333333333333333 0.5
            ],
            2 => [
                0.5 0.0 0.0;
                0.75 0.0 0.0;
                1.0 0.0 0.0;
                0.5 0.3333333333333333 0.0;
                0.75 0.3333333333333333 0.0;
                1.0 0.3333333333333333 0.0;
                0.5 0.0 0.5;
                0.75 0.0 0.5;
                1.0 0.0 0.5;
                0.5 0.3333333333333333 0.5;
                0.75 0.3333333333333333 0.5;
                1.0 0.3333333333333333 0.5
            ],
            12 => [
                0.5 0.6666666666666666 0.5;
                0.75 0.6666666666666666 0.5;
                1.0 0.6666666666666666 0.5;
                0.5 1.0 0.5;
                0.75 1.0 0.5;
                1.0 1.0 0.5;
                0.5 0.6666666666666666 1.0;
                0.75 0.6666666666666666 1.0;
                1.0 0.6666666666666666 1.0;
                0.5 1.0 1.0;
                0.75 1.0 1.0;
                1.0 1.0 1.0
            ],
            13 => [
                1.0 0.0 0.0;
                1.1666666666666667 0.0 0.0;
                1.3333333333333335 0.0 0.0;
                1.0 0.25 0.0;
                1.1666666666666667 0.25 0.0;
                1.3333333333333335 0.25 0.0;
                1.0 0.0 1.0;
                1.1666666666666667 0.0 1.0;
                1.3333333333333335 0.0 1.0;
                1.0 0.25 1.0;
                1.1666666666666667 0.25 1.0;
                1.3333333333333335 0.25 1.0
            ],
            14 => [
                1.3333333333333335 0.0 0.0;
                1.5 0.0 0.0;
                1.6666666666666665 0.0 0.0;
                1.3333333333333335 0.25 0.0;
                1.5 0.25 0.0;
                1.6666666666666665 0.25 0.0;
                1.3333333333333335 0.0 1.0;
                1.5 0.0 1.0;
                1.6666666666666665 0.0 1.0;
                1.3333333333333335 0.25 1.0;
                1.5 0.25 1.0;
                1.6666666666666665 0.25 1.0
            ],
            24 => [
                1.6666666666666665 0.75 0.0;
                1.8333333333333333 0.75 0.0;
                2.0 0.75 0.0;
                1.6666666666666665 1.0 0.0;
                1.8333333333333333 1.0 0.0;
                2.0 1.0 0.0;
                1.6666666666666665 0.75 1.0;
                1.8333333333333333 0.75 1.0;
                2.0 0.75 1.0;
                1.6666666666666665 1.0 1.0;
                1.8333333333333333 1.0 1.0;
                2.0 1.0 1.0
            ],
        )
        @test @expected evaluations k -> Geometry.evaluate(geometry, k, xi) op=approx_scalar
        jacobians = Dict{Int, Vector{Matrix{Float64}}}(
            1 => [
                [0.5 0.0 0.0; 0.0 0.3333333333333333 0.0; 0.0 0.0 0.5],
                [0.5 0.0 0.0; 0.0 0.3333333333333333 0.0; 0.0 0.0 0.5],
                [0.5 0.0 0.0; 0.0 0.3333333333333333 0.0; 0.0 0.0 0.5],
                [0.5 0.0 0.0; 0.0 0.3333333333333333 0.0; 0.0 0.0 0.5],
                [0.5 0.0 0.0; 0.0 0.3333333333333333 0.0; 0.0 0.0 0.5],
                [0.5 0.0 0.0; 0.0 0.3333333333333333 0.0; 0.0 0.0 0.5],
                [0.5 0.0 0.0; 0.0 0.3333333333333333 0.0; 0.0 0.0 0.5],
                [0.5 0.0 0.0; 0.0 0.3333333333333333 0.0; 0.0 0.0 0.5],
                [0.5 0.0 0.0; 0.0 0.3333333333333333 0.0; 0.0 0.0 0.5],
                [0.5 0.0 0.0; 0.0 0.3333333333333333 0.0; 0.0 0.0 0.5],
                [0.5 0.0 0.0; 0.0 0.3333333333333333 0.0; 0.0 0.0 0.5],
                [0.5 0.0 0.0; 0.0 0.3333333333333333 0.0; 0.0 0.0 0.5],
            ],
            2 => [
                [0.5 0.0 0.0; 0.0 0.3333333333333333 0.0; 0.0 0.0 0.5],
                [0.5 0.0 0.0; 0.0 0.3333333333333333 0.0; 0.0 0.0 0.5],
                [0.5 0.0 0.0; 0.0 0.3333333333333333 0.0; 0.0 0.0 0.5],
                [0.5 0.0 0.0; 0.0 0.3333333333333333 0.0; 0.0 0.0 0.5],
                [0.5 0.0 0.0; 0.0 0.3333333333333333 0.0; 0.0 0.0 0.5],
                [0.5 0.0 0.0; 0.0 0.3333333333333333 0.0; 0.0 0.0 0.5],
                [0.5 0.0 0.0; 0.0 0.3333333333333333 0.0; 0.0 0.0 0.5],
                [0.5 0.0 0.0; 0.0 0.3333333333333333 0.0; 0.0 0.0 0.5],
                [0.5 0.0 0.0; 0.0 0.3333333333333333 0.0; 0.0 0.0 0.5],
                [0.5 0.0 0.0; 0.0 0.3333333333333333 0.0; 0.0 0.0 0.5],
                [0.5 0.0 0.0; 0.0 0.3333333333333333 0.0; 0.0 0.0 0.5],
                [0.5 0.0 0.0; 0.0 0.3333333333333333 0.0; 0.0 0.0 0.5],
            ],
            12 => [
                [0.5 0.0 0.0; 0.0 0.33333333333333337 0.0; 0.0 0.0 0.5],
                [0.5 0.0 0.0; 0.0 0.33333333333333337 0.0; 0.0 0.0 0.5],
                [0.5 0.0 0.0; 0.0 0.33333333333333337 0.0; 0.0 0.0 0.5],
                [0.5 0.0 0.0; 0.0 0.33333333333333337 0.0; 0.0 0.0 0.5],
                [0.5 0.0 0.0; 0.0 0.33333333333333337 0.0; 0.0 0.0 0.5],
                [0.5 0.0 0.0; 0.0 0.33333333333333337 0.0; 0.0 0.0 0.5],
                [0.5 0.0 0.0; 0.0 0.33333333333333337 0.0; 0.0 0.0 0.5],
                [0.5 0.0 0.0; 0.0 0.33333333333333337 0.0; 0.0 0.0 0.5],
                [0.5 0.0 0.0; 0.0 0.33333333333333337 0.0; 0.0 0.0 0.5],
                [0.5 0.0 0.0; 0.0 0.33333333333333337 0.0; 0.0 0.0 0.5],
                [0.5 0.0 0.0; 0.0 0.33333333333333337 0.0; 0.0 0.0 0.5],
                [0.5 0.0 0.0; 0.0 0.33333333333333337 0.0; 0.0 0.0 0.5],
            ],
            13 => [
                [0.3333333333333335 0.0 0.0; 0.0 0.25 0.0; 0.0 0.0 1.0],
                [0.3333333333333335 0.0 0.0; 0.0 0.25 0.0; 0.0 0.0 1.0],
                [0.3333333333333335 0.0 0.0; 0.0 0.25 0.0; 0.0 0.0 1.0],
                [0.3333333333333335 0.0 0.0; 0.0 0.25 0.0; 0.0 0.0 1.0],
                [0.3333333333333335 0.0 0.0; 0.0 0.25 0.0; 0.0 0.0 1.0],
                [0.3333333333333335 0.0 0.0; 0.0 0.25 0.0; 0.0 0.0 1.0],
                [0.3333333333333335 0.0 0.0; 0.0 0.25 0.0; 0.0 0.0 1.0],
                [0.3333333333333335 0.0 0.0; 0.0 0.25 0.0; 0.0 0.0 1.0],
                [0.3333333333333335 0.0 0.0; 0.0 0.25 0.0; 0.0 0.0 1.0],
                [0.3333333333333335 0.0 0.0; 0.0 0.25 0.0; 0.0 0.0 1.0],
                [0.3333333333333335 0.0 0.0; 0.0 0.25 0.0; 0.0 0.0 1.0],
                [0.3333333333333335 0.0 0.0; 0.0 0.25 0.0; 0.0 0.0 1.0],
            ],
            14 => [
                [0.33333333333333304 0.0 0.0; 0.0 0.25 0.0; 0.0 0.0 1.0],
                [0.33333333333333304 0.0 0.0; 0.0 0.25 0.0; 0.0 0.0 1.0],
                [0.33333333333333304 0.0 0.0; 0.0 0.25 0.0; 0.0 0.0 1.0],
                [0.33333333333333304 0.0 0.0; 0.0 0.25 0.0; 0.0 0.0 1.0],
                [0.33333333333333304 0.0 0.0; 0.0 0.25 0.0; 0.0 0.0 1.0],
                [0.33333333333333304 0.0 0.0; 0.0 0.25 0.0; 0.0 0.0 1.0],
                [0.33333333333333304 0.0 0.0; 0.0 0.25 0.0; 0.0 0.0 1.0],
                [0.33333333333333304 0.0 0.0; 0.0 0.25 0.0; 0.0 0.0 1.0],
                [0.33333333333333304 0.0 0.0; 0.0 0.25 0.0; 0.0 0.0 1.0],
                [0.33333333333333304 0.0 0.0; 0.0 0.25 0.0; 0.0 0.0 1.0],
                [0.33333333333333304 0.0 0.0; 0.0 0.25 0.0; 0.0 0.0 1.0],
                [0.33333333333333304 0.0 0.0; 0.0 0.25 0.0; 0.0 0.0 1.0],
            ],
            24 => [
                [0.3333333333333335 0.0 0.0; 0.0 0.25 0.0; 0.0 0.0 1.0],
                [0.3333333333333335 0.0 0.0; 0.0 0.25 0.0; 0.0 0.0 1.0],
                [0.3333333333333335 0.0 0.0; 0.0 0.25 0.0; 0.0 0.0 1.0],
                [0.3333333333333335 0.0 0.0; 0.0 0.25 0.0; 0.0 0.0 1.0],
                [0.3333333333333335 0.0 0.0; 0.0 0.25 0.0; 0.0 0.0 1.0],
                [0.3333333333333335 0.0 0.0; 0.0 0.25 0.0; 0.0 0.0 1.0],
                [0.3333333333333335 0.0 0.0; 0.0 0.25 0.0; 0.0 0.0 1.0],
                [0.3333333333333335 0.0 0.0; 0.0 0.25 0.0; 0.0 0.0 1.0],
                [0.3333333333333335 0.0 0.0; 0.0 0.25 0.0; 0.0 0.0 1.0],
                [0.3333333333333335 0.0 0.0; 0.0 0.25 0.0; 0.0 0.0 1.0],
                [0.3333333333333335 0.0 0.0; 0.0 0.25 0.0; 0.0 0.0 1.0],
                [0.3333333333333335 0.0 0.0; 0.0 0.25 0.0; 0.0 0.0 1.0],
            ],
        )
        @test @expected jacobians k -> Geometry.jacobian(geometry, k, xi) op=approx_all
        # The Hessian of a Cartesian geometry vanishes.
        expected_hessian_norms = Dict(
            1 => 0.0, 2 => 0.0, 12 => 0.0, 13 => 0.0, 14 => 0.0, 24 => 0.0
        )
        @test @expected expected_hessian_norms k -> sum(
            hessian -> sum(component -> sum(abs, component), hessian),
            Geometry.hessian(geometry, k, xi),
        )

        expected_elements = Dict{NTuple{3, Int}, Vector{Int}}(
            (1, 1, 0) => [1],
            (1, 2, 0) => [2],
            (1, 3, 0) => [6],
            (1, 4, 0) => [5],
            (1, 5, 0) => [7],
            (1, 6, 0) => [8],
            (1, 7, 0) => [12],
            (1, 8, 0) => [11],
            (1, 1, 1) => [11, 12],
            (1, 2, 1) => [7, 8],
            (1, 3, 1) => [1, 2],
            (1, 4, 1) => [5, 6],
            (1, 5, 1) => [8, 10, 12],
            (1, 6, 1) => [7, 9, 11],
            (1, 7, 1) => [1, 3, 5],
            (1, 8, 1) => [2, 4, 6],
            (1, 9, 1) => [6, 12],
            (1, 10, 1) => [5, 11],
            (1, 11, 1) => [1, 7],
            (1, 12, 1) => [2, 8],
            (1, 1, 2) => [1, 3, 5, 7, 9, 11],
            (1, 2, 2) => [2, 4, 6, 8, 10, 12],
            (1, 3, 2) => [1, 2, 7, 8],
            (1, 4, 2) => [5, 6, 11, 12],
            (1, 5, 2) => [1, 2, 3, 4, 5, 6],
            (1, 6, 2) => [7, 8, 9, 10, 11, 12],
            (1, 1, 3) => [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
            (2, 1, 0) => [13],
            (2, 2, 0) => [15],
            (2, 3, 0) => [24],
            (2, 4, 0) => [22],
            (2, 5, 0) => [13],
            (2, 6, 0) => [15],
            (2, 7, 0) => [24],
            (2, 8, 0) => [22],
            (2, 1, 1) => [22, 23, 24],
            (2, 2, 1) => [13, 14, 15],
            (2, 3, 1) => [13, 14, 15],
            (2, 4, 1) => [22, 23, 24],
            (2, 5, 1) => [15, 18, 21, 24],
            (2, 6, 1) => [13, 16, 19, 22],
            (2, 7, 1) => [13, 16, 19, 22],
            (2, 8, 1) => [15, 18, 21, 24],
            (2, 9, 1) => [24],
            (2, 10, 1) => [22],
            (2, 11, 1) => [13],
            (2, 12, 1) => [15],
            (2, 1, 2) => [13, 16, 19, 22],
            (2, 2, 2) => [15, 18, 21, 24],
            (2, 3, 2) => [13, 14, 15],
            (2, 4, 2) => [22, 23, 24],
            (2, 5, 2) => [13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24],
            (2, 6, 2) => [13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24],
            (2, 1, 3) => [13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24],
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
            (1, 5, 1) => (0, 3, 0),
            (1, 6, 1) => (0, 3, 0),
            (1, 7, 1) => (0, 3, 0),
            (1, 8, 1) => (0, 3, 0),
            (1, 9, 1) => (0, 0, 2),
            (1, 10, 1) => (0, 0, 2),
            (1, 11, 1) => (0, 0, 2),
            (1, 12, 1) => (0, 0, 2),
            (1, 1, 2) => (0, 3, 2),
            (1, 2, 2) => (0, 3, 2),
            (1, 3, 2) => (2, 0, 2),
            (1, 4, 2) => (2, 0, 2),
            (1, 5, 2) => (2, 3, 0),
            (1, 6, 2) => (2, 3, 0),
            (1, 1, 3) => (2, 3, 2),
            (2, 1, 0) => (0, 0, 0),
            (2, 2, 0) => (0, 0, 0),
            (2, 3, 0) => (0, 0, 0),
            (2, 4, 0) => (0, 0, 0),
            (2, 5, 0) => (0, 0, 0),
            (2, 6, 0) => (0, 0, 0),
            (2, 7, 0) => (0, 0, 0),
            (2, 8, 0) => (0, 0, 0),
            (2, 1, 1) => (3, 0, 0),
            (2, 2, 1) => (3, 0, 0),
            (2, 3, 1) => (3, 0, 0),
            (2, 4, 1) => (3, 0, 0),
            (2, 5, 1) => (0, 4, 0),
            (2, 6, 1) => (0, 4, 0),
            (2, 7, 1) => (0, 4, 0),
            (2, 8, 1) => (0, 4, 0),
            (2, 9, 1) => (0, 0, 1),
            (2, 10, 1) => (0, 0, 1),
            (2, 11, 1) => (0, 0, 1),
            (2, 12, 1) => (0, 0, 1),
            (2, 1, 2) => (0, 4, 1),
            (2, 2, 2) => (0, 4, 1),
            (2, 3, 2) => (3, 0, 1),
            (2, 4, 2) => (3, 0, 1),
            (2, 5, 2) => (3, 4, 0),
            (2, 6, 2) => (3, 4, 0),
            (2, 1, 3) => (3, 4, 1),
        )
        @test @expected expected_object_factor_num_elements k ->
            Geometry.get_factor_num_elements(geometry, k...)
        expected_object_num_elements = Dict{NTuple{3, Int}, Int}(
            (1, 1, 0) => 0,
            (1, 2, 0) => 0,
            (1, 3, 0) => 0,
            (1, 4, 0) => 0,
            (1, 5, 0) => 0,
            (1, 6, 0) => 0,
            (1, 7, 0) => 0,
            (1, 8, 0) => 0,
            (1, 1, 1) => 0,
            (1, 2, 1) => 0,
            (1, 3, 1) => 0,
            (1, 4, 1) => 0,
            (1, 5, 1) => 0,
            (1, 6, 1) => 0,
            (1, 7, 1) => 0,
            (1, 8, 1) => 0,
            (1, 9, 1) => 0,
            (1, 10, 1) => 0,
            (1, 11, 1) => 0,
            (1, 12, 1) => 0,
            (1, 1, 2) => 0,
            (1, 2, 2) => 0,
            (1, 3, 2) => 0,
            (1, 4, 2) => 0,
            (1, 5, 2) => 0,
            (1, 6, 2) => 0,
            (1, 1, 3) => 12,
            (2, 1, 0) => 0,
            (2, 2, 0) => 0,
            (2, 3, 0) => 0,
            (2, 4, 0) => 0,
            (2, 5, 0) => 0,
            (2, 6, 0) => 0,
            (2, 7, 0) => 0,
            (2, 8, 0) => 0,
            (2, 1, 1) => 0,
            (2, 2, 1) => 0,
            (2, 3, 1) => 0,
            (2, 4, 1) => 0,
            (2, 5, 1) => 0,
            (2, 6, 1) => 0,
            (2, 7, 1) => 0,
            (2, 8, 1) => 0,
            (2, 9, 1) => 0,
            (2, 10, 1) => 0,
            (2, 11, 1) => 0,
            (2, 12, 1) => 0,
            (2, 1, 2) => 0,
            (2, 2, 2) => 0,
            (2, 3, 2) => 0,
            (2, 4, 2) => 0,
            (2, 5, 2) => 0,
            (2, 6, 2) => 0,
            (2, 1, 3) => 12,
        )
        @test @expected expected_object_num_elements k -> Geometry.get_num_elements(
            geometry, k[1]; local_object_id=k[2], geometric_dim=k[3]
        )

        expected_vertex_coordinates = Dict{Int, NTuple{8, NTuple{3, Float64}}}(
            1 => (
                (0.0, 0.0, 0.0),
                (1.0, 0.0, 0.0),
                (1.0, 1.0, 0.0),
                (0.0, 1.0, 0.0),
                (0.0, 0.0, 1.0),
                (1.0, 0.0, 1.0),
                (1.0, 1.0, 1.0),
                (0.0, 1.0, 1.0),
            ),
            2 => (
                (1.0, 0.0, 0.0),
                (2.0, 0.0, 0.0),
                (2.0, 1.0, 0.0),
                (1.0, 1.0, 0.0),
                (1.0, 0.0, 1.0),
                (2.0, 0.0, 1.0),
                (2.0, 1.0, 1.0),
                (1.0, 1.0, 1.0),
            ),
        )
        @test @expected expected_vertex_coordinates k ->
            Geometry.get_vertex_coordinates(geometry, k) op=approx_nested
        expected_edge_coordinates = Dict{Int, Any}(
            1 => (
                ((1.0, 1.0, 1.0), (0.0, 1.0, 1.0)),
                ((1.0, 0.0, 1.0), (0.0, 0.0, 1.0)),
                ((1.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
                ((1.0, 1.0, 0.0), (0.0, 1.0, 0.0)),
                ((1.0, 1.0, 1.0), (1.0, 0.0, 1.0)),
                ((0.0, 1.0, 1.0), (0.0, 0.0, 1.0)),
                ((0.0, 1.0, 0.0), (0.0, 0.0, 0.0)),
                ((1.0, 1.0, 0.0), (1.0, 0.0, 0.0)),
                ((1.0, 1.0, 1.0), (1.0, 1.0, 0.0)),
                ((0.0, 1.0, 1.0), (0.0, 1.0, 0.0)),
                ((0.0, 0.0, 1.0), (0.0, 0.0, 0.0)),
                ((1.0, 0.0, 1.0), (1.0, 0.0, 0.0)),
            ),
            2 => (
                ((2.0, 1.0, 1.0), (1.0, 1.0, 1.0)),
                ((2.0, 0.0, 1.0), (1.0, 0.0, 1.0)),
                ((2.0, 0.0, 0.0), (1.0, 0.0, 0.0)),
                ((2.0, 1.0, 0.0), (1.0, 1.0, 0.0)),
                ((2.0, 1.0, 1.0), (2.0, 0.0, 1.0)),
                ((1.0, 1.0, 1.0), (1.0, 0.0, 1.0)),
                ((1.0, 1.0, 0.0), (1.0, 0.0, 0.0)),
                ((2.0, 1.0, 0.0), (2.0, 0.0, 0.0)),
                ((2.0, 1.0, 1.0), (2.0, 1.0, 0.0)),
                ((1.0, 1.0, 1.0), (1.0, 1.0, 0.0)),
                ((1.0, 0.0, 1.0), (1.0, 0.0, 0.0)),
                ((2.0, 0.0, 1.0), (2.0, 0.0, 0.0)),
            ),
        )
        @test @expected expected_edge_coordinates k ->
            Geometry.get_edge_coordinates(geometry, k) op=approx_flat

        expected_canonical_points = Dict{NTuple{3, Int}, Vector{NTuple{3, Float64}}}(
            (1, 0, 3) => [(0.0, 0.0, 0.0)],
            (2, 0, 3) => [(1.0, 0.0, 0.0)],
            (3, 0, 3) => [(1.0, 1.0, 0.0)],
            (4, 0, 3) => [(0.0, 1.0, 0.0)],
            (5, 0, 3) => [(0.0, 0.0, 1.0)],
            (6, 0, 3) => [(1.0, 0.0, 1.0)],
            (7, 0, 3) => [(1.0, 1.0, 1.0)],
            (8, 0, 3) => [(0.0, 1.0, 1.0)],
            (1, 1, 3) => [(0.0, 1.0, 1.0), (0.5, 1.0, 1.0), (1.0, 1.0, 1.0)],
            (2, 1, 3) => [(0.0, 0.0, 1.0), (0.5, 0.0, 1.0), (1.0, 0.0, 1.0)],
            (3, 1, 3) => [(0.0, 0.0, 0.0), (0.5, 0.0, 0.0), (1.0, 0.0, 0.0)],
            (4, 1, 3) => [(0.0, 1.0, 0.0), (0.5, 1.0, 0.0), (1.0, 1.0, 0.0)],
            (5, 1, 3) => [(1.0, 0.0, 1.0), (1.0, 0.5, 1.0), (1.0, 1.0, 1.0)],
            (6, 1, 3) => [(0.0, 0.0, 1.0), (0.0, 0.5, 1.0), (0.0, 1.0, 1.0)],
            (7, 1, 3) => [(0.0, 0.0, 0.0), (0.0, 0.5, 0.0), (0.0, 1.0, 0.0)],
            (8, 1, 3) => [(1.0, 0.0, 0.0), (1.0, 0.5, 0.0), (1.0, 1.0, 0.0)],
            (9, 1, 3) => [(1.0, 1.0, 0.0), (1.0, 1.0, 0.5), (1.0, 1.0, 1.0)],
            (10, 1, 3) => [(0.0, 1.0, 0.0), (0.0, 1.0, 0.5), (0.0, 1.0, 1.0)],
            (11, 1, 3) => [(0.0, 0.0, 0.0), (0.0, 0.0, 0.5), (0.0, 0.0, 1.0)],
            (12, 1, 3) => [(1.0, 0.0, 0.0), (1.0, 0.0, 0.5), (1.0, 0.0, 1.0)],
            (1, 2, 3) => [
                (0.0, 0.0, 0.0),
                (0.0, 0.5, 0.0),
                (0.0, 1.0, 0.0),
                (0.0, 0.0, 0.5),
                (0.0, 0.5, 0.5),
                (0.0, 1.0, 0.5),
                (0.0, 0.0, 1.0),
                (0.0, 0.5, 1.0),
                (0.0, 1.0, 1.0),
            ],
            (2, 2, 3) => [
                (1.0, 0.0, 0.0),
                (1.0, 0.5, 0.0),
                (1.0, 1.0, 0.0),
                (1.0, 0.0, 0.5),
                (1.0, 0.5, 0.5),
                (1.0, 1.0, 0.5),
                (1.0, 0.0, 1.0),
                (1.0, 0.5, 1.0),
                (1.0, 1.0, 1.0),
            ],
            (3, 2, 3) => [
                (0.0, 0.0, 0.0),
                (0.5, 0.0, 0.0),
                (1.0, 0.0, 0.0),
                (0.0, 0.0, 0.5),
                (0.5, 0.0, 0.5),
                (1.0, 0.0, 0.5),
                (0.0, 0.0, 1.0),
                (0.5, 0.0, 1.0),
                (1.0, 0.0, 1.0),
            ],
            (4, 2, 3) => [
                (0.0, 1.0, 0.0),
                (0.5, 1.0, 0.0),
                (1.0, 1.0, 0.0),
                (0.0, 1.0, 0.5),
                (0.5, 1.0, 0.5),
                (1.0, 1.0, 0.5),
                (0.0, 1.0, 1.0),
                (0.5, 1.0, 1.0),
                (1.0, 1.0, 1.0),
            ],
            (5, 2, 3) => [
                (0.0, 0.0, 0.0),
                (0.5, 0.0, 0.0),
                (1.0, 0.0, 0.0),
                (0.0, 0.5, 0.0),
                (0.5, 0.5, 0.0),
                (1.0, 0.5, 0.0),
                (0.0, 1.0, 0.0),
                (0.5, 1.0, 0.0),
                (1.0, 1.0, 0.0),
            ],
            (6, 2, 3) => [
                (0.0, 0.0, 1.0),
                (0.5, 0.0, 1.0),
                (1.0, 0.0, 1.0),
                (0.0, 0.5, 1.0),
                (0.5, 0.5, 1.0),
                (1.0, 0.5, 1.0),
                (0.0, 1.0, 1.0),
                (0.5, 1.0, 1.0),
                (1.0, 1.0, 1.0),
            ],
            (1, 3, 3) => [
                (0.0, 0.0, 0.0),
                (0.5, 0.0, 0.0),
                (1.0, 0.0, 0.0),
                (0.0, 0.5, 0.0),
                (0.5, 0.5, 0.0),
                (1.0, 0.5, 0.0),
                (0.0, 1.0, 0.0),
                (0.5, 1.0, 0.0),
                (1.0, 1.0, 0.0),
                (0.0, 0.0, 0.5),
                (0.5, 0.0, 0.5),
                (1.0, 0.0, 0.5),
                (0.0, 0.5, 0.5),
                (0.5, 0.5, 0.5),
                (1.0, 0.5, 0.5),
                (0.0, 1.0, 0.5),
                (0.5, 1.0, 0.5),
                (1.0, 1.0, 0.5),
                (0.0, 0.0, 1.0),
                (0.5, 0.0, 1.0),
                (1.0, 0.0, 1.0),
                (0.0, 0.5, 1.0),
                (0.5, 0.5, 1.0),
                (1.0, 0.5, 1.0),
                (0.0, 1.0, 1.0),
                (0.5, 1.0, 1.0),
                (1.0, 1.0, 1.0),
            ],
        )
        @test @expected expected_canonical_points k ->
            get_canonical_point_list(Geometry.get_topology(geometry), k...) op=approx_nested

        @test Geometry.get_breakpoints(geometry, 1) == (
            [0.0, 0.5, 1.0],
            [0.0, 0.3333333333333333, 0.6666666666666666, 1.0],
            [0.0, 0.5, 1.0],
        )
        @test Geometry.get_breakpoints_per_dim(geometry, 1, 1) == [0.0, 0.5, 1.0]
        @test Geometry.get_breakpoint(geometry, 1, 1, 1) == 0.0
    end

    @testset "two patches: disconnected" verbose = true begin
        geometry = Geometry.CartesianGeometry(
            (
                ([0.0, 1.0, 2.0], [0.0, 1.0], [0.0, 0.5, 1.0]),
                ([0.0, 2.0], [0.0, 1.0, 3.0], [0.0, 1.0]),
            ),
            # These patches share no vertices.
            Topology.MeshTopology(
                ((1, 2, 3, 4, 5, 6, 7, 8), (9, 10, 11, 12, 13, 14, 15, 16)), Topology.HEX
            ),
        )

        @test Geometry.get_manifold_dim(geometry) == 3
        @test Geometry.get_image_dim(geometry) == 3
        @test Geometry.get_num_patches(geometry) == 2
        @test eltype(geometry) == Float64
        @test Geometry.get_num_elements(geometry) == 6
        @test Geometry.get_num_elements_per_patch(geometry) == (4, 2)
        @test TensorProducts.get_num_objects(geometry) == 6
        @test Geometry.get_factor_manifold_indices(geometry) == ((1,), (2,), (3,))
        xi = Points.TensorProductPoints((
            LinRange(0.0, 1.0, 3), LinRange(0.0, 1.0, 2), LinRange(0.0, 1.0, 2)
        ))
        @test Geometry.get_factor_evaluation_points(geometry, xi) == (
            Points.TensorProductPoints((LinRange(0.0, 1.0, 3),)),
            Points.TensorProductPoints((LinRange(0.0, 1.0, 2),)),
            Points.TensorProductPoints((LinRange(0.0, 1.0, 2),)),
        )

        expected_num_elements = Dict{Int, Int}(1 => 4, 2 => 2)
        @test @expected expected_num_elements k -> Geometry.get_num_elements(geometry, k)
        expected_factor_num_elements = Dict{Int, NTuple{3, Int}}(
            1 => (2, 1, 2), 2 => (1, 2, 1)
        )
        @test @expected expected_factor_num_elements k ->
            Geometry.get_factor_num_elements(geometry, k)
        @test collect(Geometry.get_factor_num_elements(geometry)) == [(2, 1, 2), (1, 2, 1)]
        expected_breakpoints = Dict{Int, NTuple{3, Vector{Float64}}}(
            1 => ([0.0, 1.0, 2.0], [0.0, 1.0], [0.0, 0.5, 1.0]),
            2 => ([0.0, 2.0], [0.0, 1.0, 3.0], [0.0, 1.0]),
        )
        @test @expected expected_breakpoints k -> Geometry.get_breakpoints(geometry, k)
        expected_cart_num_elements = Dict{
            Int, CartesianIndices{3, NTuple{3, Base.OneTo{Int}}}
        }(
            1 => CartesianIndices((2, 1, 2)), 2 => CartesianIndices((1, 2, 1))
        )
        @test @expected expected_cart_num_elements k ->
            Geometry.get_cart_num_elements(geometry, k)
        expected_lin_num_elements = Dict{Int, LinearIndices{3, NTuple{3, Base.OneTo{Int}}}}(
            1 => LinearIndices((2, 1, 2)), 2 => LinearIndices((1, 2, 1))
        )
        @test @expected expected_lin_num_elements k ->
            Geometry.get_lin_num_elements(geometry, k)

        expected_patch_ids = Dict{Int, Int}(1 => 1, 2 => 1, 3 => 1, 4 => 1, 5 => 2, 6 => 2)
        @test @expected expected_patch_ids k -> Geometry.get_patch_id(geometry, k)
        expected_patch_and_local_element_ids = Dict{Int, Tuple{Int, Int}}(
            1 => (1, 1), 2 => (1, 2), 3 => (1, 3), 4 => (1, 4), 5 => (2, 1), 6 => (2, 2)
        )
        @test @expected expected_patch_and_local_element_ids k ->
            Geometry.get_patch_and_local_element_id(geometry, k)
        expected_global_element_ids = Dict{Tuple{Int, Int}, Int}(
            (1, 1) => 1, (1, 2) => 2, (1, 3) => 3, (1, 4) => 4, (2, 1) => 5, (2, 2) => 6
        )
        @test @expected expected_global_element_ids k ->
            Geometry.get_global_element_id(geometry, k...)
        expected_factor_element_ids = Dict{Int, Tuple{NTuple{3, Int}, Int}}(
            1 => ((1, 1, 1), 1),
            2 => ((2, 1, 1), 1),
            3 => ((1, 1, 2), 1),
            4 => ((2, 1, 2), 1),
            5 => ((1, 1, 1), 2),
            6 => ((1, 2, 1), 2),
        )
        @test @expected expected_factor_element_ids k ->
            Geometry.get_factor_element_ids(geometry, k)

        expected_element_measures = Dict{Int, Float64}(
            1 => 0.5, 2 => 0.5, 3 => 0.5, 4 => 0.5, 5 => 2.0, 6 => 4.0
        )
        @test @expected expected_element_measures k ->
            Geometry.get_element_measure(geometry, k) op=approx_scalar
        expected_element_lengths = Dict{Int, NTuple{3, Float64}}(
            1 => (1.0, 1.0, 0.5),
            2 => (1.0, 1.0, 0.5),
            3 => (1.0, 1.0, 0.5),
            4 => (1.0, 1.0, 0.5),
            5 => (2.0, 1.0, 1.0),
            6 => (2.0, 2.0, 1.0),
        )
        @test @expected expected_element_lengths k ->
            Geometry.get_element_lengths(geometry, k) op=approx_all
        expected_element_vertices = Dict{Int, NTuple{3, NTuple{2, Float64}}}(
            1 => ((0.0, 1.0), (0.0, 1.0), (0.0, 0.5)),
            2 => ((1.0, 2.0), (0.0, 1.0), (0.0, 0.5)),
            3 => ((0.0, 1.0), (0.0, 1.0), (0.5, 1.0)),
            4 => ((1.0, 2.0), (0.0, 1.0), (0.5, 1.0)),
            5 => ((0.0, 2.0), (0.0, 1.0), (0.0, 1.0)),
            6 => ((0.0, 2.0), (1.0, 3.0), (0.0, 1.0)),
        )
        @test @expected expected_element_vertices k ->
            Geometry.get_element_vertices(geometry, k) op=approx_nested

        evaluations = Dict{Int, Matrix{Float64}}(
            1 => [
                0.0 0.0 0.0;
                0.5 0.0 0.0;
                1.0 0.0 0.0;
                0.0 1.0 0.0;
                0.5 1.0 0.0;
                1.0 1.0 0.0;
                0.0 0.0 0.5;
                0.5 0.0 0.5;
                1.0 0.0 0.5;
                0.0 1.0 0.5;
                0.5 1.0 0.5;
                1.0 1.0 0.5
            ],
            2 => [
                1.0 0.0 0.0;
                1.5 0.0 0.0;
                2.0 0.0 0.0;
                1.0 1.0 0.0;
                1.5 1.0 0.0;
                2.0 1.0 0.0;
                1.0 0.0 0.5;
                1.5 0.0 0.5;
                2.0 0.0 0.5;
                1.0 1.0 0.5;
                1.5 1.0 0.5;
                2.0 1.0 0.5
            ],
            3 => [
                0.0 0.0 0.5;
                0.5 0.0 0.5;
                1.0 0.0 0.5;
                0.0 1.0 0.5;
                0.5 1.0 0.5;
                1.0 1.0 0.5;
                0.0 0.0 1.0;
                0.5 0.0 1.0;
                1.0 0.0 1.0;
                0.0 1.0 1.0;
                0.5 1.0 1.0;
                1.0 1.0 1.0
            ],
            4 => [
                1.0 0.0 0.5;
                1.5 0.0 0.5;
                2.0 0.0 0.5;
                1.0 1.0 0.5;
                1.5 1.0 0.5;
                2.0 1.0 0.5;
                1.0 0.0 1.0;
                1.5 0.0 1.0;
                2.0 0.0 1.0;
                1.0 1.0 1.0;
                1.5 1.0 1.0;
                2.0 1.0 1.0
            ],
            5 => [
                0.0 0.0 0.0;
                1.0 0.0 0.0;
                2.0 0.0 0.0;
                0.0 1.0 0.0;
                1.0 1.0 0.0;
                2.0 1.0 0.0;
                0.0 0.0 1.0;
                1.0 0.0 1.0;
                2.0 0.0 1.0;
                0.0 1.0 1.0;
                1.0 1.0 1.0;
                2.0 1.0 1.0
            ],
            6 => [
                0.0 1.0 0.0;
                1.0 1.0 0.0;
                2.0 1.0 0.0;
                0.0 3.0 0.0;
                1.0 3.0 0.0;
                2.0 3.0 0.0;
                0.0 1.0 1.0;
                1.0 1.0 1.0;
                2.0 1.0 1.0;
                0.0 3.0 1.0;
                1.0 3.0 1.0;
                2.0 3.0 1.0
            ],
        )
        @test @expected evaluations k -> Geometry.evaluate(geometry, k, xi) op=approx_scalar
        jacobians = Dict{Int, Vector{Matrix{Float64}}}(
            1 => [
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.5],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.5],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.5],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.5],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.5],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.5],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.5],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.5],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.5],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.5],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.5],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.5],
            ],
            2 => [
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.5],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.5],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.5],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.5],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.5],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.5],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.5],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.5],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.5],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.5],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.5],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.5],
            ],
            3 => [
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.5],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.5],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.5],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.5],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.5],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.5],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.5],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.5],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.5],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.5],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.5],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.5],
            ],
            4 => [
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.5],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.5],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.5],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.5],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.5],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.5],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.5],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.5],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.5],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.5],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.5],
                [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 0.5],
            ],
            5 => [
                [2.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 1.0],
                [2.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 1.0],
                [2.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 1.0],
                [2.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 1.0],
                [2.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 1.0],
                [2.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 1.0],
                [2.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 1.0],
                [2.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 1.0],
                [2.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 1.0],
                [2.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 1.0],
                [2.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 1.0],
                [2.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 1.0],
            ],
            6 => [
                [2.0 0.0 0.0; 0.0 2.0 0.0; 0.0 0.0 1.0],
                [2.0 0.0 0.0; 0.0 2.0 0.0; 0.0 0.0 1.0],
                [2.0 0.0 0.0; 0.0 2.0 0.0; 0.0 0.0 1.0],
                [2.0 0.0 0.0; 0.0 2.0 0.0; 0.0 0.0 1.0],
                [2.0 0.0 0.0; 0.0 2.0 0.0; 0.0 0.0 1.0],
                [2.0 0.0 0.0; 0.0 2.0 0.0; 0.0 0.0 1.0],
                [2.0 0.0 0.0; 0.0 2.0 0.0; 0.0 0.0 1.0],
                [2.0 0.0 0.0; 0.0 2.0 0.0; 0.0 0.0 1.0],
                [2.0 0.0 0.0; 0.0 2.0 0.0; 0.0 0.0 1.0],
                [2.0 0.0 0.0; 0.0 2.0 0.0; 0.0 0.0 1.0],
                [2.0 0.0 0.0; 0.0 2.0 0.0; 0.0 0.0 1.0],
                [2.0 0.0 0.0; 0.0 2.0 0.0; 0.0 0.0 1.0],
            ],
        )
        @test @expected jacobians k -> Geometry.jacobian(geometry, k, xi) op=approx_all
        # The Hessian of a Cartesian geometry vanishes.
        expected_hessian_norms = Dict(
            1 => 0.0, 2 => 0.0, 3 => 0.0, 4 => 0.0, 5 => 0.0, 6 => 0.0
        )
        @test @expected expected_hessian_norms k -> sum(
            hessian -> sum(component -> sum(abs, component), hessian),
            Geometry.hessian(geometry, k, xi),
        )

        expected_elements = Dict{NTuple{3, Int}, Vector{Int}}(
            (1, 1, 0) => [1],
            (1, 2, 0) => [2],
            (1, 3, 0) => [2],
            (1, 4, 0) => [1],
            (1, 5, 0) => [3],
            (1, 6, 0) => [4],
            (1, 7, 0) => [4],
            (1, 8, 0) => [3],
            (1, 1, 1) => [3, 4],
            (1, 2, 1) => [3, 4],
            (1, 3, 1) => [1, 2],
            (1, 4, 1) => [1, 2],
            (1, 5, 1) => [4],
            (1, 6, 1) => [3],
            (1, 7, 1) => [1],
            (1, 8, 1) => [2],
            (1, 9, 1) => [2, 4],
            (1, 10, 1) => [1, 3],
            (1, 11, 1) => [1, 3],
            (1, 12, 1) => [2, 4],
            (1, 1, 2) => [1, 3],
            (1, 2, 2) => [2, 4],
            (1, 3, 2) => [1, 2, 3, 4],
            (1, 4, 2) => [1, 2, 3, 4],
            (1, 5, 2) => [1, 2],
            (1, 6, 2) => [3, 4],
            (1, 1, 3) => [1, 2, 3, 4],
            (2, 1, 0) => [5],
            (2, 2, 0) => [5],
            (2, 3, 0) => [6],
            (2, 4, 0) => [6],
            (2, 5, 0) => [5],
            (2, 6, 0) => [5],
            (2, 7, 0) => [6],
            (2, 8, 0) => [6],
            (2, 1, 1) => [6],
            (2, 2, 1) => [5],
            (2, 3, 1) => [5],
            (2, 4, 1) => [6],
            (2, 5, 1) => [5, 6],
            (2, 6, 1) => [5, 6],
            (2, 7, 1) => [5, 6],
            (2, 8, 1) => [5, 6],
            (2, 9, 1) => [6],
            (2, 10, 1) => [6],
            (2, 11, 1) => [5],
            (2, 12, 1) => [5],
            (2, 1, 2) => [5, 6],
            (2, 2, 2) => [5, 6],
            (2, 3, 2) => [5],
            (2, 4, 2) => [6],
            (2, 5, 2) => [5, 6],
            (2, 6, 2) => [5, 6],
            (2, 1, 3) => [5, 6],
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
            (1, 5, 1) => (0, 1, 0),
            (1, 6, 1) => (0, 1, 0),
            (1, 7, 1) => (0, 1, 0),
            (1, 8, 1) => (0, 1, 0),
            (1, 9, 1) => (0, 0, 2),
            (1, 10, 1) => (0, 0, 2),
            (1, 11, 1) => (0, 0, 2),
            (1, 12, 1) => (0, 0, 2),
            (1, 1, 2) => (0, 1, 2),
            (1, 2, 2) => (0, 1, 2),
            (1, 3, 2) => (2, 0, 2),
            (1, 4, 2) => (2, 0, 2),
            (1, 5, 2) => (2, 1, 0),
            (1, 6, 2) => (2, 1, 0),
            (1, 1, 3) => (2, 1, 2),
            (2, 1, 0) => (0, 0, 0),
            (2, 2, 0) => (0, 0, 0),
            (2, 3, 0) => (0, 0, 0),
            (2, 4, 0) => (0, 0, 0),
            (2, 5, 0) => (0, 0, 0),
            (2, 6, 0) => (0, 0, 0),
            (2, 7, 0) => (0, 0, 0),
            (2, 8, 0) => (0, 0, 0),
            (2, 1, 1) => (1, 0, 0),
            (2, 2, 1) => (1, 0, 0),
            (2, 3, 1) => (1, 0, 0),
            (2, 4, 1) => (1, 0, 0),
            (2, 5, 1) => (0, 2, 0),
            (2, 6, 1) => (0, 2, 0),
            (2, 7, 1) => (0, 2, 0),
            (2, 8, 1) => (0, 2, 0),
            (2, 9, 1) => (0, 0, 1),
            (2, 10, 1) => (0, 0, 1),
            (2, 11, 1) => (0, 0, 1),
            (2, 12, 1) => (0, 0, 1),
            (2, 1, 2) => (0, 2, 1),
            (2, 2, 2) => (0, 2, 1),
            (2, 3, 2) => (1, 0, 1),
            (2, 4, 2) => (1, 0, 1),
            (2, 5, 2) => (1, 2, 0),
            (2, 6, 2) => (1, 2, 0),
            (2, 1, 3) => (1, 2, 1),
        )
        @test @expected expected_object_factor_num_elements k ->
            Geometry.get_factor_num_elements(geometry, k...)
        expected_object_num_elements = Dict{NTuple{3, Int}, Int}(
            (1, 1, 0) => 0,
            (1, 2, 0) => 0,
            (1, 3, 0) => 0,
            (1, 4, 0) => 0,
            (1, 5, 0) => 0,
            (1, 6, 0) => 0,
            (1, 7, 0) => 0,
            (1, 8, 0) => 0,
            (1, 1, 1) => 0,
            (1, 2, 1) => 0,
            (1, 3, 1) => 0,
            (1, 4, 1) => 0,
            (1, 5, 1) => 0,
            (1, 6, 1) => 0,
            (1, 7, 1) => 0,
            (1, 8, 1) => 0,
            (1, 9, 1) => 0,
            (1, 10, 1) => 0,
            (1, 11, 1) => 0,
            (1, 12, 1) => 0,
            (1, 1, 2) => 0,
            (1, 2, 2) => 0,
            (1, 3, 2) => 0,
            (1, 4, 2) => 0,
            (1, 5, 2) => 0,
            (1, 6, 2) => 0,
            (1, 1, 3) => 4,
            (2, 1, 0) => 0,
            (2, 2, 0) => 0,
            (2, 3, 0) => 0,
            (2, 4, 0) => 0,
            (2, 5, 0) => 0,
            (2, 6, 0) => 0,
            (2, 7, 0) => 0,
            (2, 8, 0) => 0,
            (2, 1, 1) => 0,
            (2, 2, 1) => 0,
            (2, 3, 1) => 0,
            (2, 4, 1) => 0,
            (2, 5, 1) => 0,
            (2, 6, 1) => 0,
            (2, 7, 1) => 0,
            (2, 8, 1) => 0,
            (2, 9, 1) => 0,
            (2, 10, 1) => 0,
            (2, 11, 1) => 0,
            (2, 12, 1) => 0,
            (2, 1, 2) => 0,
            (2, 2, 2) => 0,
            (2, 3, 2) => 0,
            (2, 4, 2) => 0,
            (2, 5, 2) => 0,
            (2, 6, 2) => 0,
            (2, 1, 3) => 2,
        )
        @test @expected expected_object_num_elements k -> Geometry.get_num_elements(
            geometry, k[1]; local_object_id=k[2], geometric_dim=k[3]
        )

        expected_vertex_coordinates = Dict{Int, NTuple{8, NTuple{3, Float64}}}(
            1 => (
                (0.0, 0.0, 0.0),
                (2.0, 0.0, 0.0),
                (2.0, 1.0, 0.0),
                (0.0, 1.0, 0.0),
                (0.0, 0.0, 1.0),
                (2.0, 0.0, 1.0),
                (2.0, 1.0, 1.0),
                (0.0, 1.0, 1.0),
            ),
            2 => (
                (0.0, 0.0, 0.0),
                (2.0, 0.0, 0.0),
                (2.0, 3.0, 0.0),
                (0.0, 3.0, 0.0),
                (0.0, 0.0, 1.0),
                (2.0, 0.0, 1.0),
                (2.0, 3.0, 1.0),
                (0.0, 3.0, 1.0),
            ),
        )
        @test @expected expected_vertex_coordinates k ->
            Geometry.get_vertex_coordinates(geometry, k) op=approx_nested
        expected_edge_coordinates = Dict{Int, Any}(
            1 => (
                ((2.0, 1.0, 1.0), (0.0, 1.0, 1.0)),
                ((2.0, 0.0, 1.0), (0.0, 0.0, 1.0)),
                ((2.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
                ((2.0, 1.0, 0.0), (0.0, 1.0, 0.0)),
                ((2.0, 1.0, 1.0), (2.0, 0.0, 1.0)),
                ((0.0, 1.0, 1.0), (0.0, 0.0, 1.0)),
                ((0.0, 1.0, 0.0), (0.0, 0.0, 0.0)),
                ((2.0, 1.0, 0.0), (2.0, 0.0, 0.0)),
                ((2.0, 1.0, 1.0), (2.0, 1.0, 0.0)),
                ((0.0, 1.0, 1.0), (0.0, 1.0, 0.0)),
                ((0.0, 0.0, 1.0), (0.0, 0.0, 0.0)),
                ((2.0, 0.0, 1.0), (2.0, 0.0, 0.0)),
            ),
            2 => (
                ((2.0, 3.0, 1.0), (0.0, 3.0, 1.0)),
                ((2.0, 0.0, 1.0), (0.0, 0.0, 1.0)),
                ((2.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
                ((2.0, 3.0, 0.0), (0.0, 3.0, 0.0)),
                ((2.0, 3.0, 1.0), (2.0, 0.0, 1.0)),
                ((0.0, 3.0, 1.0), (0.0, 0.0, 1.0)),
                ((0.0, 3.0, 0.0), (0.0, 0.0, 0.0)),
                ((2.0, 3.0, 0.0), (2.0, 0.0, 0.0)),
                ((2.0, 3.0, 1.0), (2.0, 3.0, 0.0)),
                ((0.0, 3.0, 1.0), (0.0, 3.0, 0.0)),
                ((0.0, 0.0, 1.0), (0.0, 0.0, 0.0)),
                ((2.0, 0.0, 1.0), (2.0, 0.0, 0.0)),
            ),
        )
        @test @expected expected_edge_coordinates k ->
            Geometry.get_edge_coordinates(geometry, k) op=approx_flat

        expected_canonical_points = Dict{NTuple{3, Int}, Vector{NTuple{3, Float64}}}(
            (1, 0, 3) => [(0.0, 0.0, 0.0)],
            (2, 0, 3) => [(1.0, 0.0, 0.0)],
            (3, 0, 3) => [(1.0, 1.0, 0.0)],
            (4, 0, 3) => [(0.0, 1.0, 0.0)],
            (5, 0, 3) => [(0.0, 0.0, 1.0)],
            (6, 0, 3) => [(1.0, 0.0, 1.0)],
            (7, 0, 3) => [(1.0, 1.0, 1.0)],
            (8, 0, 3) => [(0.0, 1.0, 1.0)],
            (1, 1, 3) => [(0.0, 1.0, 1.0), (0.5, 1.0, 1.0), (1.0, 1.0, 1.0)],
            (2, 1, 3) => [(0.0, 0.0, 1.0), (0.5, 0.0, 1.0), (1.0, 0.0, 1.0)],
            (3, 1, 3) => [(0.0, 0.0, 0.0), (0.5, 0.0, 0.0), (1.0, 0.0, 0.0)],
            (4, 1, 3) => [(0.0, 1.0, 0.0), (0.5, 1.0, 0.0), (1.0, 1.0, 0.0)],
            (5, 1, 3) => [(1.0, 0.0, 1.0), (1.0, 0.5, 1.0), (1.0, 1.0, 1.0)],
            (6, 1, 3) => [(0.0, 0.0, 1.0), (0.0, 0.5, 1.0), (0.0, 1.0, 1.0)],
            (7, 1, 3) => [(0.0, 0.0, 0.0), (0.0, 0.5, 0.0), (0.0, 1.0, 0.0)],
            (8, 1, 3) => [(1.0, 0.0, 0.0), (1.0, 0.5, 0.0), (1.0, 1.0, 0.0)],
            (9, 1, 3) => [(1.0, 1.0, 0.0), (1.0, 1.0, 0.5), (1.0, 1.0, 1.0)],
            (10, 1, 3) => [(0.0, 1.0, 0.0), (0.0, 1.0, 0.5), (0.0, 1.0, 1.0)],
            (11, 1, 3) => [(0.0, 0.0, 0.0), (0.0, 0.0, 0.5), (0.0, 0.0, 1.0)],
            (12, 1, 3) => [(1.0, 0.0, 0.0), (1.0, 0.0, 0.5), (1.0, 0.0, 1.0)],
            (1, 2, 3) => [
                (0.0, 0.0, 0.0),
                (0.0, 0.5, 0.0),
                (0.0, 1.0, 0.0),
                (0.0, 0.0, 0.5),
                (0.0, 0.5, 0.5),
                (0.0, 1.0, 0.5),
                (0.0, 0.0, 1.0),
                (0.0, 0.5, 1.0),
                (0.0, 1.0, 1.0),
            ],
            (2, 2, 3) => [
                (1.0, 0.0, 0.0),
                (1.0, 0.5, 0.0),
                (1.0, 1.0, 0.0),
                (1.0, 0.0, 0.5),
                (1.0, 0.5, 0.5),
                (1.0, 1.0, 0.5),
                (1.0, 0.0, 1.0),
                (1.0, 0.5, 1.0),
                (1.0, 1.0, 1.0),
            ],
            (3, 2, 3) => [
                (0.0, 0.0, 0.0),
                (0.5, 0.0, 0.0),
                (1.0, 0.0, 0.0),
                (0.0, 0.0, 0.5),
                (0.5, 0.0, 0.5),
                (1.0, 0.0, 0.5),
                (0.0, 0.0, 1.0),
                (0.5, 0.0, 1.0),
                (1.0, 0.0, 1.0),
            ],
            (4, 2, 3) => [
                (0.0, 1.0, 0.0),
                (0.5, 1.0, 0.0),
                (1.0, 1.0, 0.0),
                (0.0, 1.0, 0.5),
                (0.5, 1.0, 0.5),
                (1.0, 1.0, 0.5),
                (0.0, 1.0, 1.0),
                (0.5, 1.0, 1.0),
                (1.0, 1.0, 1.0),
            ],
            (5, 2, 3) => [
                (0.0, 0.0, 0.0),
                (0.5, 0.0, 0.0),
                (1.0, 0.0, 0.0),
                (0.0, 0.5, 0.0),
                (0.5, 0.5, 0.0),
                (1.0, 0.5, 0.0),
                (0.0, 1.0, 0.0),
                (0.5, 1.0, 0.0),
                (1.0, 1.0, 0.0),
            ],
            (6, 2, 3) => [
                (0.0, 0.0, 1.0),
                (0.5, 0.0, 1.0),
                (1.0, 0.0, 1.0),
                (0.0, 0.5, 1.0),
                (0.5, 0.5, 1.0),
                (1.0, 0.5, 1.0),
                (0.0, 1.0, 1.0),
                (0.5, 1.0, 1.0),
                (1.0, 1.0, 1.0),
            ],
            (1, 3, 3) => [
                (0.0, 0.0, 0.0),
                (0.5, 0.0, 0.0),
                (1.0, 0.0, 0.0),
                (0.0, 0.5, 0.0),
                (0.5, 0.5, 0.0),
                (1.0, 0.5, 0.0),
                (0.0, 1.0, 0.0),
                (0.5, 1.0, 0.0),
                (1.0, 1.0, 0.0),
                (0.0, 0.0, 0.5),
                (0.5, 0.0, 0.5),
                (1.0, 0.0, 0.5),
                (0.0, 0.5, 0.5),
                (0.5, 0.5, 0.5),
                (1.0, 0.5, 0.5),
                (0.0, 1.0, 0.5),
                (0.5, 1.0, 0.5),
                (1.0, 1.0, 0.5),
                (0.0, 0.0, 1.0),
                (0.5, 0.0, 1.0),
                (1.0, 0.0, 1.0),
                (0.0, 0.5, 1.0),
                (0.5, 0.5, 1.0),
                (1.0, 0.5, 1.0),
                (0.0, 1.0, 1.0),
                (0.5, 1.0, 1.0),
                (1.0, 1.0, 1.0),
            ],
        )
        @test @expected expected_canonical_points k ->
            get_canonical_point_list(Geometry.get_topology(geometry), k...) op=approx_nested

        @test Geometry.get_breakpoints(geometry, 1) ==
            ([0.0, 1.0, 2.0], [0.0, 1.0], [0.0, 0.5, 1.0])
        @test Geometry.get_breakpoints_per_dim(geometry, 1, 1) == [0.0, 1.0, 2.0]
        @test Geometry.get_breakpoint(geometry, 1, 1, 1) == 0.0
    end
end

############################################################################################
#                                     Argument errors                                      #
############################################################################################
@testset "argument errors" begin
    geometry = Geometry.CartesianGeometry((LinRange(0.5, 2.5, 5), LinRange(-0.75, 0.75, 3)))
    geometry_multi_patch = Geometry.CartesianGeometry(
        ntuple(100) do i
            return (LinRange((i - 1) * 1.0, i * 1.0, i + 1),)
        end,
        Topology.MeshTopology(ntuple(i -> (i, i + 1), 100), Topology.LINE),
    )

    @testset "element id out of range" begin
        # The geometry has 8 elements and the multi-patch geometry 5050.
        @test_throws ArgumentError Geometry.get_patch_id(geometry, 9)
        @test_throws ArgumentError Geometry.get_patch_id(geometry_multi_patch, 5051)
        @test_throws ArgumentError Geometry.get_patch_and_local_element_id(geometry, 9)
        @test_throws ArgumentError Geometry.get_patch_and_local_element_id(
            geometry_multi_patch, 5051
        )
    end

    @testset "patch id out of range" begin
        @test_throws ArgumentError Geometry.get_global_element_id(geometry, 2, 1)
        @test_throws ArgumentError Geometry.get_global_element_id(
            geometry_multi_patch, 101, 3
        )
    end

    @testset "local element id out of range" begin
        # Too high for the geometry.
        @test_throws ArgumentError Geometry.get_global_element_id(geometry, 1, 12)
        @test_throws ArgumentError Geometry.get_global_element_id(
            geometry_multi_patch, 30, 6000
        )
        # Too high for the patch, but not for the geometry.
        @test_throws ArgumentError Geometry.get_global_element_id(
            geometry_multi_patch, 30, 45
        )
    end
end

end
