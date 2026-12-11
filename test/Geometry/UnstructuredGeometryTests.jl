module UnstructuredGeometryTests

using Mantis

using Test
using StaticArrays

include("../TestHelpers.jl")

@testset "1D" begin
    @testset "1 patch, 1 element, Cartesian" begin
        geometry = Geometry.UnstructuredGeometry((Geometry.CartesianGeometry(([-1, 1],)),))

        # Geometry.jl
        @test Geometry.get_manifold_dim(geometry) == 1
        @test Geometry.get_image_dim(geometry) == 1
        @test Geometry.get_num_patches(geometry) == 1
        @test_broken eltype(geometry) == Int
        @test Geometry.get_topology(geometry) == geometry.topology
        @test Geometry.get_patch_id(geometry, 1) == 1
        @test_throws ArgumentError Geometry.get_patch_id(geometry, 2)
        @test Geometry.get_patch_and_local_element_id(geometry, 1) == (1, 1)
        @test Geometry.get_global_element_id(geometry, 1, 1) == 1
        @test Geometry.get_num_elements(geometry) == 1
        @test Geometry.get_num_elements(geometry, 1) == 1
        @test Geometry.get_num_elements_per_patch(geometry) == [1]
        @test Geometry.get_element_measure(geometry, 1) == 2.0
        @test Geometry.get_element_lengths(geometry, 1) == (2.0,)
        @test Geometry.get_element_vertices(geometry, 1) == ((-1, 1),)
    end

    @testset "2 patches, Int and Float64 Cartesian" begin
        # The element type of the geometry is the promotion of those of its patches.
        topology = Topology.MeshTopology(((1, 2), (2, 3)), Topology.LINE)
        cg_int = Geometry.CartesianGeometry(([0, 1],))
        cg_float = Geometry.CartesianGeometry(([1.0, 2.0],))
        geometry = Geometry.UnstructuredGeometry((cg_int, cg_float), topology)

        @test eltype(cg_int) == Int
        @test eltype(cg_float) == Float64
        @test eltype(geometry) == Float64
        @test_broken eltype(Geometry.UnstructuredGeometry((cg_int, cg_int), topology)) ==
            Int

        # The element type is the default type of the coordinates of vertices and edges.
        expected_vertex_coordinates = Dict(1 => ((0.0,), (1.0,)), 2 => ((1.0,), (2.0,)))
        @test @expected expected_vertex_coordinates k ->
            Geometry.get_vertex_coordinates(geometry, k)
        # In 1D, the patch itself is the edge.
        expected_edge_coordinates = Dict(1 => ((0.0,), (1.0,)), 2 => ((1.0,), (2.0,)))
        @test @expected expected_edge_coordinates k ->
            Geometry.get_edge_coordinates(geometry, k, 1)
    end

    @testset "3 patches, different geometry types" begin
        # The patches are a Cartesian geometry, a mapped geometry (f(x) = x² + 1) and another
        # Cartesian geometry, with 2, 3 and 2 elements, respectively. Every element must be
        # delegated to the geometry of its own patch, using the patch-local element id.
        S11 = SMatrix{1, 1, Float64, 1}
        mapping = Geometry.Mapping(
            (1, 1), x -> x[1]^2 + 1.0, x -> S11(2.0 * x[1]), x -> (S11(2.0),)
        )
        cartesian_1 = Geometry.CartesianGeometry([0.0, 0.5, 1.0])
        mapped = Geometry.MappedGeometry(
            Geometry.CartesianGeometry([0.0, 1 / 3, 2 / 3, 1.0]), mapping
        )
        cartesian_3 = Geometry.CartesianGeometry([3.0, 4.0, 6.0])
        geometry = Geometry.UnstructuredGeometry(
            (cartesian_1, mapped, cartesian_3),
            Topology.MeshTopology(((1, 2), (2, 3), (3, 4)), Topology.LINE),
        )

        @test Geometry.get_manifold_dim(geometry) == 1
        @test Geometry.get_image_dim(geometry) == 1
        @test Geometry.get_num_patches(geometry) == 3
        @test eltype(geometry) == Float64
        @test Geometry.get_num_elements(geometry) == 7
        @test Geometry.get_num_elements_per_patch(geometry) == [2, 3, 2]
        @test @expected Dict(1 => 2, 2 => 3, 3 => 2) k ->
            Geometry.get_num_elements(geometry, k)

        # The geometries of the patches.
        @test all(
            map(
                ===,
                Geometry.get_geometry_per_patch(geometry),
                (cartesian_1, mapped, cartesian_3),
            ),
        )
        @test @expected Dict(1 => true, 2 => true, 3 => true) k ->
            Geometry.get_geometry(geometry, k) === (cartesian_1, mapped, cartesian_3)[k]

        expected_patch_ids = Dict(1 => 1, 2 => 1, 3 => 2, 4 => 2, 5 => 2, 6 => 3, 7 => 3)
        @test @expected expected_patch_ids k -> Geometry.get_patch_id(geometry, k)
        expected_patch_and_local_element_ids = Dict(
            1 => (1, 1),
            2 => (1, 2),
            3 => (2, 1),
            4 => (2, 2),
            5 => (2, 3),
            6 => (3, 1),
            7 => (3, 2),
        )
        @test @expected expected_patch_and_local_element_ids k ->
            Geometry.get_patch_and_local_element_id(geometry, k)
        expected_global_element_ids = Dict(
            (1, 1) => 1,
            (1, 2) => 2,
            (2, 1) => 3,
            (2, 2) => 4,
            (2, 3) => 5,
            (3, 1) => 6,
            (3, 2) => 7,
        )
        @test @expected expected_global_element_ids k ->
            Geometry.get_global_element_id(geometry, k...)

        # The sizes are those of the base geometries; the mapping does not change them.
        approx(a, b) = all(isapprox.(a, b, atol=1e-14, rtol=1e-14))
        expected_element_lengths = Dict(
            1 => (0.5,),
            2 => (0.5,),
            3 => (1 / 3,),
            4 => (1 / 3,),
            5 => (1 / 3,),
            6 => (1.0,),
            7 => (2.0,),
        )
        @test @expected expected_element_lengths k ->
            Geometry.get_element_lengths(geometry, k) op=approx
        expected_element_measures = Dict(
            1 => 0.5, 2 => 0.5, 3 => 1 / 3, 4 => 1 / 3, 5 => 1 / 3, 6 => 1.0, 7 => 2.0
        )
        @test @expected expected_element_measures k ->
            Geometry.get_element_measure(geometry, k) op=approx
        expected_element_vertices = Dict(
            1 => ((0.0, 0.5),),
            2 => ((0.5, 1.0),),
            3 => ((0.0, 1 / 3),),
            4 => ((1 / 3, 2 / 3),),
            5 => ((2 / 3, 1.0),),
            6 => ((3.0, 4.0),),
            7 => ((4.0, 6.0),),
        )
        @test @expected expected_element_vertices k ->
            Geometry.get_element_vertices(geometry, k) op=(a, b) ->
            all(all.(map((u, v) -> isapprox.(u, v, atol=1e-14), a, b)))

        # The elements on the objects of a patch are numbered globally.
        # Keys are (patch_id, local_object_id, geometric_dim).
        expected_elements = Dict(
            (1, 1, 0) => [1],
            (1, 2, 0) => [2],
            (1, 1, 1) => [1, 2],
            (2, 1, 0) => [3],
            (2, 2, 0) => [5],
            (2, 1, 1) => [3, 4, 5],
            (3, 1, 0) => [6],
            (3, 2, 0) => [7],
            (3, 1, 1) => [6, 7],
        )
        @test @expected expected_elements k -> Geometry.get_elements(geometry, k...)

        xi = Points.TensorProductPoints((LinRange(0.0, 1.0, 2),))
        expected_evaluate = Dict{Int, Matrix{Float64}}(
            1 => [0.0; 0.5;;],
            2 => [0.5; 1.0;;],
            3 => [1.0; 1 + 1 / 9;;],
            4 => [1 + 1 / 9; 1 + 4 / 9;;],
            5 => [1 + 4 / 9; 2.0;;],
            6 => [3.0; 4.0;;],
            7 => [4.0; 6.0;;],
        )
        @test @expected expected_evaluate k -> Geometry.evaluate(geometry, k, xi) op=approx

        # The Jacobian of the mapped patch is f'(x) h = 2x / 3.
        expected_jacobian = Dict{Int, Vector{SMatrix{1, 1, Float64, 1}}}(
            1 => [S11(0.5), S11(0.5)],
            2 => [S11(0.5), S11(0.5)],
            3 => [S11(0.0), S11(2 / 9)],
            4 => [S11(2 / 9), S11(4 / 9)],
            5 => [S11(4 / 9), S11(2 / 3)],
            6 => [S11(1.0), S11(1.0)],
            7 => [S11(2.0), S11(2.0)],
        )
        @test @expected expected_jacobian k -> Geometry.jacobian(geometry, k, xi) op=approx

        # The Hessian of the mapped patch is f''(x) h² = 2 / 9.
        zero_hessian = (S11(0.0),)
        mapped_hessian = (S11(2 / 9),)
        expected_hessian = Dict{Int, Vector{Tuple{SMatrix{1, 1, Float64, 1}}}}(
            1 => [zero_hessian, zero_hessian],
            2 => [zero_hessian, zero_hessian],
            3 => [mapped_hessian, mapped_hessian],
            4 => [mapped_hessian, mapped_hessian],
            5 => [mapped_hessian, mapped_hessian],
            6 => [zero_hessian, zero_hessian],
            7 => [zero_hessian, zero_hessian],
        )
        @test @expected expected_hessian k -> Geometry.hessian(geometry, k, xi) op=(a, b) ->
            all(all(isapprox.(pa, pb, atol=1e-14)) for (pa, pb) in zip(a, b))
    end
end

@testset "2D" begin
    @testset "2 patches, both Cartesian" begin
        brk1 = (LinRange(0.5, 2.5, 5), LinRange(-0.75, 0.75, 3))
        brk2 = (LinRange(2.5, 5.0, 6), LinRange(-0.75, 0.75, 5))
        cg1 = Geometry.CartesianGeometry(brk1)
        cg2 = Geometry.CartesianGeometry(brk2)
        topology = Topology.MeshTopology(((1, 2, 3, 4), (2, 5, 6, 3)), Topology.QUAD)
        georef = Geometry.CartesianGeometry((brk1, brk2), topology)
        geometry = Geometry.UnstructuredGeometry((cg1, cg2), topology)

        # Geometry.jl
        @test Geometry.get_manifold_dim(geometry) == 2
        @test Geometry.get_image_dim(geometry) == 2
        @test Geometry.get_num_patches(geometry) == 2
        @test eltype(geometry) == Float64
        @test Geometry.get_topology(geometry) == geometry.topology
        @test Geometry.get_patch_id(geometry, 1) == 1
        @test Geometry.get_patch_and_local_element_id(geometry, 1) == (1, 1)
        @test Geometry.get_global_element_id(geometry, 1, 1) == 1
        @test Geometry.get_num_elements(geometry) == 28

        expected_num_elements = Dict(1 => 8, 2 => 20)
        @test @expected expected_num_elements k -> Geometry.get_num_elements(geometry, k)
        @test Geometry.get_num_elements_per_patch(geometry) == [8, 20]
        @test Geometry.get_element_measure(geometry, 1) == 0.375
        @test Geometry.get_element_lengths(geometry, 1) == (0.5, 0.75)
        @test Geometry.get_element_vertices(geometry, 1) == ((0.5, 1.0), (-0.75, 0.0))

        xi = Points.TensorProductPoints((LinRange(0.0, 1.0, 2), LinRange(0.0, 1.0, 2)))

        expected_evaluate = Dict{Int, Matrix{Float64}}()
        expected_jacobian = Dict{Int, Vector{SMatrix{2, 2, Float64, 4}}}()
        expected_hessian = Dict{Int, Vector{NTuple{2, SMatrix{2, 2, Float64, 4}}}}()
        for i in 1:Geometry.get_num_elements(georef)
            expected_evaluate[i] = Geometry.evaluate(georef, i, xi)
            expected_jacobian[i] = Geometry.jacobian(georef, i, xi)
            expected_hessian[i] = Geometry.hessian(georef, i, xi)
        end
        @test @expected expected_evaluate k -> Geometry.evaluate(geometry, k, xi)
        @test @expected expected_jacobian k -> Geometry.jacobian(geometry, k, xi)
        @test @expected expected_hessian k -> Geometry.hessian(geometry, k, xi)
    end

    @testset "2 patches, both Cartesian: second patch and objects" begin
        # The first patch has 4 x 2 elements and the second one 5 x 4 elements, so the elements
        # of the second patch are numbered from 9 to 28 and are looked up with their local id.
        cg1 = Geometry.CartesianGeometry((LinRange(0.5, 2.5, 5), LinRange(-0.75, 0.75, 3)))
        cg2 = Geometry.CartesianGeometry((LinRange(2.5, 5.0, 6), LinRange(-0.75, 0.75, 5)))
        geometry = Geometry.UnstructuredGeometry(
            (cg1, cg2), Topology.MeshTopology(((1, 2, 3, 4), (2, 5, 6, 3)), Topology.QUAD)
        )

        @test all(map(===, Geometry.get_geometry_per_patch(geometry), (cg1, cg2)))
        @test Geometry.get_geometry(geometry, 1) === cg1
        @test Geometry.get_geometry(geometry, 2) === cg2

        expected_patch_ids = Dict(1 => 1, 8 => 1, 9 => 2, 28 => 2)
        @test @expected expected_patch_ids k -> Geometry.get_patch_id(geometry, k)
        expected_patch_and_local_element_ids = Dict(
            1 => (1, 1), 8 => (1, 8), 9 => (2, 1), 28 => (2, 20)
        )
        @test @expected expected_patch_and_local_element_ids k ->
            Geometry.get_patch_and_local_element_id(geometry, k)
        expected_global_element_ids = Dict(
            (1, 1) => 1, (1, 8) => 8, (2, 1) => 9, (2, 20) => 28
        )
        @test @expected expected_global_element_ids k ->
            Geometry.get_global_element_id(geometry, k...)

        approx(a, b) = all(isapprox.(a, b, atol=1e-14, rtol=1e-14))
        expected_element_lengths = Dict(
            8 => (0.5, 0.75), 9 => (0.5, 0.375), 28 => (0.5, 0.375)
        )
        @test @expected expected_element_lengths k ->
            Geometry.get_element_lengths(geometry, k) op=approx
        expected_element_measures = Dict(8 => 0.375, 9 => 0.1875, 28 => 0.1875)
        @test @expected expected_element_measures k ->
            Geometry.get_element_measure(geometry, k) op=approx
        expected_element_vertices = Dict(
            8 => ((2.0, 2.5), (0.0, 0.75)),
            9 => ((2.5, 3.0), (-0.75, -0.375)),
            28 => ((4.5, 5.0), (0.375, 0.75)),
        )
        @test @expected expected_element_vertices k ->
            Geometry.get_element_vertices(geometry, k) op=(a, b) ->
            all(all.(map((u, v) -> isapprox.(u, v, atol=1e-14), a, b)))

        # The elements on the objects of a patch are numbered globally, so those on the
        # second patch are offset by the 8 elements of the first patch.
        # Keys are (patch_id, local_object_id, geometric_dim).
        expected_elements = Dict(
            (1, 1, 0) => [1],
            (1, 2, 0) => [4],
            (1, 3, 0) => [8],
            (1, 4, 0) => [5],
            (1, 1, 1) => [1, 5],
            (1, 2, 1) => [4, 8],
            (1, 3, 1) => [1, 2, 3, 4],
            (1, 4, 1) => [5, 6, 7, 8],
            (1, 1, 2) => collect(1:8),
            (2, 1, 0) => [9],
            (2, 2, 0) => [13],
            (2, 3, 0) => [28],
            (2, 4, 0) => [24],
            (2, 1, 1) => [9, 14, 19, 24],
            (2, 2, 1) => [13, 18, 23, 28],
            (2, 3, 1) => [9, 10, 11, 12, 13],
            (2, 4, 1) => [24, 25, 26, 27, 28],
            (2, 1, 2) => collect(9:28),
        )
        @test @expected expected_elements k -> Geometry.get_elements(geometry, k...)
    end
end

############################################################################################
#                                   Construction errors                                    #
############################################################################################
@testset "construction errors" begin
    line_1 = Geometry.CartesianGeometry([0.0, 1.0])
    line_2 = Geometry.CartesianGeometry([1.0, 2.0])
    line_3 = Geometry.CartesianGeometry([2.0, 3.0])
    topology = Topology.MeshTopology(((1, 2), (2, 3)), Topology.LINE)

    # The number of geometries has to match the number of patches of the topology.
    @test_throws ArgumentError Geometry.UnstructuredGeometry(
        (line_1, line_2, line_3), topology
    )
    @test_throws ArgumentError Geometry.UnstructuredGeometry((line_1,), topology)
    # Without a topology, only a single patch is possible.
    @test_throws MethodError Geometry.UnstructuredGeometry((line_1, line_2))
    # Every geometry has to be a single patch geometry ...
    two_patch_line = Geometry.CartesianGeometry(
        ((LinRange(0.0, 1.0, 2),), (LinRange(1.0, 2.0, 2),)), topology
    )
    @test_throws ArgumentError Geometry.UnstructuredGeometry(
        (two_patch_line, line_3), topology
    )
    # ... of the same manifold dimension as the topology.
    square = Geometry.CartesianGeometry((LinRange(0.0, 1.0, 2), LinRange(0.0, 1.0, 2)))
    @test_throws MethodError Geometry.UnstructuredGeometry((line_1, square), topology)
end

############################################################################################
#                                     Argument errors                                      #
############################################################################################
@testset "argument errors" begin
    geometry = Geometry.UnstructuredGeometry(
        (
            Geometry.CartesianGeometry([0.0, 1.0]),
            Geometry.CartesianGeometry([1.0, 2.0, 3.0]),
        ),
        Topology.MeshTopology(((1, 2), (2, 3)), Topology.LINE),
    )
    xi = Points.TensorProductPoints(([0.5],))

    @testset "element id out of range" begin
        # The geometry has 3 elements.
        @test_throws ArgumentError Geometry.get_patch_id(geometry, 4)
        @test_throws ArgumentError Geometry.get_patch_and_local_element_id(geometry, 4)
        @test_throws ArgumentError Geometry.get_element_lengths(geometry, 4)
        @test_throws ArgumentError Geometry.evaluate(geometry, 4, xi)
    end

    @testset "patch id out of range" begin
        @test_throws ArgumentError Geometry.get_global_element_id(geometry, 3, 1)
        @test_throws BoundsError Geometry.get_geometry(geometry, 3)
        @test_throws BoundsError Geometry.get_elements(geometry, 3, 1, 0)
    end

    @testset "local element id out of range" begin
        # The first patch has a single element.
        @test_throws ArgumentError Geometry.get_global_element_id(geometry, 1, 2)
    end
end

end
