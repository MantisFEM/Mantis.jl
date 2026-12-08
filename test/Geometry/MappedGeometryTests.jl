module MappedGeometryTests
# suggestion: add tests for `eltype`/`get_vertex_coordinates` with a tuple of base
# geometries, and for a multi-patch base with a different image dimension.

using Mantis

using Test
using StaticArrays

include("../TestHelpers.jl")

const zeros_2x2 = zeros(SMatrix{2, 2})
const S11 = SMatrix{1, 1, Float64, 1}

# Comparison of arrays (of arrays) and of vectors of tuples of matrices up to rounding.
approx_array(a, b) = all(isapprox.(a, b; atol=1e-14, rtol=1e-14))
function approx_hessian(a, b)
    return length(a) == length(b) &&
           all(all(isapprox.(pa, pb; atol=1e-14, rtol=1e-14)) for (pa, pb) in zip(a, b))
end

@testset "1D" begin
    @testset "1 patch, 1 element, identity map" begin
        function mapping_I(x::AbstractVector{Float64})
            return x[1]
        end
        function dmapping_I(x::AbstractVector{Float64})
            return zeros(SMatrix{1, 1})
        end
        mapping_I_obj = Geometry.Mapping((1, 1), mapping_I, dmapping_I)
        geometry = Geometry.MappedGeometry(
            Geometry.CartesianGeometry((LinRange(0.0, 1.0, 2),)), mapping_I_obj
        )

        # Geometry.jl
        @test Geometry.get_manifold_dim(geometry) == 1
        @test Geometry.get_image_dim(geometry) == 1
        @test Geometry.get_num_patches(geometry) == 1
        @test Geometry.get_topology(geometry) == geometry.topology
        @test Geometry.get_patch_id(geometry, 1) == 1
        @test Geometry.get_patch_and_local_element_id(geometry, 1) == (1, 1)
        @test Geometry.get_global_element_id(geometry, 1, 1) == 1
        @test Geometry.get_num_elements(geometry) == 1
        @test Geometry.get_num_elements(geometry, 1) == 1
        @test Geometry.get_num_elements_per_patch(geometry) == (1,)
        @test Geometry.get_element_measure(geometry, 1) == 1.0
        @test Geometry.get_element_lengths(geometry, 1) == (1.0,)
        @test Geometry.get_element_vertices(geometry, 1) == ((0.0, 1.0),)
    end

    @testset "1 patch, 3 elements, nonlinear map" begin
        # f(x) = x^2, such that the Jacobian and Hessian of the mapping are not constant.
        mapping = Geometry.Mapping(
            (1, 1),
            x -> x[1]^2,
            x -> SMatrix{1, 1, Float64, 1}(2.0 * x[1]),
            x -> (SMatrix{1, 1, Float64, 1}(2.0),),
        )
        base_geometry = Geometry.CartesianGeometry([0.0, 0.5, 1.0, 2.0])
        geometry = Geometry.MappedGeometry(base_geometry, mapping)

        @test Geometry.get_manifold_dim(geometry) == 1
        @test Geometry.get_image_dim(geometry) == 1
        @test Geometry.get_num_patches(geometry) == 1
        @test eltype(geometry) == Float64
        @test Geometry.get_num_elements(geometry) == 3
        @test Geometry.get_num_elements_per_patch(geometry) == (3,)
        @test Geometry.get_base_geometry(geometry) === base_geometry
        @test Geometry.get_mapping(geometry) === mapping

        # The element sizes are those of the base geometry; the mapping does not change them.
        expected_element_lengths = Dict(1 => (0.5,), 2 => (0.5,), 3 => (1.0,))
        @test @expected expected_element_lengths k ->
            Geometry.get_element_lengths(geometry, k)
        expected_element_measures = Dict(1 => 0.5, 2 => 0.5, 3 => 1.0)
        @test @expected expected_element_measures k ->
            Geometry.get_element_measure(geometry, k)
        expected_element_vertices = Dict(
            1 => ((0.0, 0.5),), 2 => ((0.5, 1.0),), 3 => ((1.0, 2.0),)
        )
        @test @expected expected_element_vertices k ->
            Geometry.get_element_vertices(geometry, k)

        # Keys are (patch_id, local_object_id, geometric_dim).
        expected_elements = Dict((1, 1, 0) => [1], (1, 2, 0) => [3], (1, 1, 1) => [1, 2, 3])
        @test @expected expected_elements k -> Geometry.get_elements(geometry, k...)

        xi = Points.TensorProductPoints((LinRange(0.0, 1.0, 3),))
        expected_evaluate = Dict{Int, Matrix{Float64}}(
            1 => [0.0; 0.0625; 0.25;;], 2 => [0.25; 0.5625; 1.0;;], 3 => [1.0; 2.25; 4.0;;]
        )
        @test @expected expected_evaluate k -> Geometry.evaluate(geometry, k, xi) op=approx_array

        # The chain rule is d/dxi f(x(xi)) = f'(x) dx/dxi, with dx/dxi the element length.
        expected_jacobian = Dict{Int, Vector{SMatrix{1, 1, Float64, 1}}}(
            1 => [S11(0.0), S11(0.25), S11(0.5)],
            2 => [S11(0.5), S11(0.75), S11(1.0)],
            3 => [S11(2.0), S11(3.0), S11(4.0)],
        )
        @test @expected expected_jacobian k -> Geometry.jacobian(geometry, k, xi) op=approx_array

        # The second derivative is f''(x) (dx/dxi)^2.
        expected_hessian = Dict{Int, Vector{Tuple{SMatrix{1, 1, Float64, 1}}}}(
            1 => fill((S11(0.5),), 3), 2 => fill((S11(0.5),), 3), 3 => fill((S11(2.0),), 3)
        )
        @test @expected expected_hessian k -> Geometry.hessian(geometry, k, xi) op=approx_hessian

        # The mapping can also be evaluated on its own, for points in the base geometry.
        @test Geometry.get_manifold_dim(mapping) == 1
        @test Geometry.get_image_dim(mapping) == 1
        points = [0.5; 1.5;;]
        @test Geometry.evaluate(mapping, points) == [0.25; 2.25;;]
        @test Geometry.jacobian(mapping, points) == [S11(1.0), S11(3.0)]
        @test Geometry.hessian(mapping, points) == [(S11(2.0),), (S11(2.0),)]
    end

    @testset "3 patches, tuples of geometries and mappings" begin
        # Every patch is mapped affinely onto its own interval: [0, 2], [2, 5] and [5, 6].
        mapping_1 = Geometry.Mapping(
            (1, 1), x -> 2.0 * x[1], x -> S11(2.0), x -> (S11(0.0),)
        )
        mapping_2 = Geometry.Mapping(
            (1, 1), x -> 2.0 + 3.0 * x[1], x -> S11(3.0), x -> (S11(0.0),)
        )
        mapping_3 = Geometry.Mapping(
            (1, 1), x -> 5.0 + x[1], x -> S11(1.0), x -> (S11(0.0),)
        )
        mappings = (mapping_1, mapping_2, mapping_3)
        base_geometries = (
            Geometry.CartesianGeometry([0.0, 0.5, 1.0]),
            Geometry.CartesianGeometry([0.0, 1.0]),
            Geometry.CartesianGeometry(LinRange(0.0, 1.0, 4)),
        )
        geometry = Geometry.MappedGeometry(
            base_geometries,
            mappings,
            Topology.MeshTopology(((1, 2), (2, 3), (3, 4)), Topology.LINE),
        )

        @test Geometry.get_manifold_dim(geometry) == 1
        @test Geometry.get_image_dim(geometry) == 1
        @test Geometry.get_num_patches(geometry) == 3
        @test Geometry.get_num_elements(geometry) == 6
        @test Geometry.get_num_elements_per_patch(geometry) == (2, 1, 3)
        @test @expected Dict(1 => 2, 2 => 1, 3 => 3) k ->
            Geometry.get_num_elements(geometry, k)

        # Every patch uses its own base geometry and mapping.
        @test @expected Dict(1 => true, 2 => true, 3 => true) k ->
            Geometry.get_base_geometry(geometry, k) === base_geometries[k]
        @test @expected Dict(1 => true, 2 => true, 3 => true) k ->
            Geometry.get_mapping(geometry, k) === mappings[k]

        expected_patch_ids = Dict(1 => 1, 2 => 1, 3 => 2, 4 => 3, 5 => 3, 6 => 3)
        @test @expected expected_patch_ids k -> Geometry.get_patch_id(geometry, k)
        expected_patch_and_local_element_ids = Dict(
            1 => (1, 1), 2 => (1, 2), 3 => (2, 1), 4 => (3, 1), 5 => (3, 2), 6 => (3, 3)
        )
        @test @expected expected_patch_and_local_element_ids k ->
            Geometry.get_patch_and_local_element_id(geometry, k)

        expected_element_lengths = Dict(
            1 => (0.5,),
            2 => (0.5,),
            3 => (1.0,),
            4 => (1 / 3,),
            5 => (1 / 3,),
            6 => (1 / 3,),
        )
        @test @expected expected_element_lengths k ->
            Geometry.get_element_lengths(geometry, k) op=approx_array
        expected_element_vertices = Dict(
            1 => ((0.0, 0.5),),
            2 => ((0.5, 1.0),),
            3 => ((0.0, 1.0),),
            4 => ((0.0, 1 / 3),),
            5 => ((1 / 3, 2 / 3),),
            6 => ((2 / 3, 1.0),),
        )
        @test @expected expected_element_vertices k ->
            Geometry.get_element_vertices(geometry, k) op=(a, b) ->
            all(all.(map((u, v) -> isapprox.(u, v, atol=1e-14), a, b)))

        # The elements are numbered globally, so the elements of later patches are offset.
        # Keys are (patch_id, local_object_id, geometric_dim).
        expected_elements = Dict(
            (1, 1, 0) => [1],
            (1, 2, 0) => [2],
            (1, 1, 1) => [1, 2],
            (2, 1, 0) => [3],
            (2, 2, 0) => [3],
            (2, 1, 1) => [3],
            (3, 1, 0) => [4],
            (3, 2, 0) => [6],
            (3, 1, 1) => [4, 5, 6],
        )
        @test @expected expected_elements k -> Geometry.get_elements(geometry, k...)

        xi = Points.TensorProductPoints((LinRange(0.0, 1.0, 2),))
        expected_evaluate = Dict{Int, Matrix{Float64}}(
            1 => [0.0; 1.0;;],
            2 => [1.0; 2.0;;],
            3 => [2.0; 5.0;;],
            4 => [5.0; 5 + 1 / 3;;],
            5 => [5 + 1 / 3; 5 + 2 / 3;;],
            6 => [5 + 2 / 3; 6.0;;],
        )
        @test @expected expected_evaluate k -> Geometry.evaluate(geometry, k, xi) op=approx_array

        # The Jacobian is the slope of the mapping times the length of the base element.
        expected_jacobian = Dict{Int, Vector{SMatrix{1, 1, Float64, 1}}}(
            1 => fill(S11(1.0), 2),
            2 => fill(S11(1.0), 2),
            3 => fill(S11(3.0), 2),
            4 => fill(S11(1 / 3), 2),
            5 => fill(S11(1 / 3), 2),
            6 => fill(S11(1 / 3), 2),
        )
        @test @expected expected_jacobian k -> Geometry.jacobian(geometry, k, xi) op=approx_array
        expected_hessian = Dict{Int, Vector{Tuple{SMatrix{1, 1, Float64, 1}}}}(
            k => fill((S11(0.0),), 2) for k in 1:6
        )
        @test @expected expected_hessian k -> Geometry.hessian(geometry, k, xi) op=approx_hessian
    end

    @testset "2 patches, one base geometry for all patches" begin
        # Both patches reuse the same base geometry, with 3 elements, and are shifted by 0
        # and 10 respectively.
        base_geometry = Geometry.CartesianGeometry([0.0, 1.0, 2.0, 3.0])
        mapping_shift_0 = Geometry.Mapping(
            (1, 1), x -> x[1], x -> S11(1.0), x -> (S11(0.0),)
        )
        mapping_shift_10 = Geometry.Mapping(
            (1, 1), x -> x[1] + 10.0, x -> S11(1.0), x -> (S11(0.0),)
        )
        geometry = Geometry.MappedGeometry(
            base_geometry,
            (mapping_shift_0, mapping_shift_10),
            Topology.MeshTopology(((1, 2), (2, 3)), Topology.LINE),
        )

        @test Geometry.get_num_patches(geometry) == 2
        @test Geometry.get_num_elements(geometry) == 6
        @test Geometry.get_num_elements_per_patch(geometry) == (3, 3)
        @test @expected Dict(1 => true, 2 => true) k ->
            Geometry.get_base_geometry(geometry, k) === base_geometry
        @test Geometry.get_mapping(geometry, 1) === mapping_shift_0
        @test Geometry.get_mapping(geometry, 2) === mapping_shift_10

        # The base element is looked up with the patch-local element id.
        expected_patch_and_local_element_ids = Dict(
            1 => (1, 1), 3 => (1, 3), 4 => (2, 1), 6 => (2, 3)
        )
        @test @expected expected_patch_and_local_element_ids k ->
            Geometry.get_patch_and_local_element_id(geometry, k)
        xi = Points.TensorProductPoints((LinRange(0.0, 1.0, 2),))
        expected_evaluate = Dict{Int, Matrix{Float64}}(
            1 => [0.0; 1.0;;], 3 => [2.0; 3.0;;], 4 => [10.0; 11.0;;], 6 => [12.0; 13.0;;]
        )
        @test @expected expected_evaluate k -> Geometry.evaluate(geometry, k, xi) op=approx_array

        # The elements on the objects of the second patch are the global ids, which are
        # offset by the number of elements in the first patch.
        expected_elements = Dict(
            (1, 1, 0) => [1],
            (1, 2, 0) => [3],
            (1, 1, 1) => [1, 2, 3],
            (2, 1, 0) => [4],
            (2, 2, 0) => [6],
            (2, 1, 1) => [4, 5, 6],
        )
        @test @expected expected_elements k -> Geometry.get_elements(geometry, k...)
        expected_elements_patch_1 = Dict(
            (1, 1, 0) => [1], (1, 2, 0) => [3], (1, 1, 1) => [1, 2, 3]
        )
        @test @expected expected_elements_patch_1 k -> Geometry.get_elements(geometry, k...)
    end
end

# Mappings to create the deformed geometries.

# Two-patch slant
# The mappings are defined with reference to the unit square [0,1]x[0,1] as parametric
# domain.
const slant_factor = 0.25
function mapping_patch_1_slant(x::AbstractVector{Float64})
    return [x[1] + slant_factor * x[1] * x[2], x[2]]
end
function dmapping_patch_1_slant(x::AbstractVector{Float64})
    return SMatrix{2, 2, Float64, 4}(
        1.0 + slant_factor * x[2], 0.0, slant_factor * x[1], 1.0
    )
end
const Hp1 = SMatrix{2, 2, Float64, 4}(0.0, slant_factor, slant_factor, 0.0)
function ddmapping_patch_1_slant(x::AbstractVector{Float64})
    return Hp1, zeros_2x2
end
const mapping_patch_1_slanted = Geometry.Mapping(
    (2, 2), mapping_patch_1_slant, dmapping_patch_1_slant, ddmapping_patch_1_slant
)

function mapping_patch_2_slant(x::AbstractVector{Float64})
    return [x[1] + 1.0 + slant_factor * (1.0 - x[1]) * x[2], x[2]]
end
function dmapping_patch_2_slant(x::AbstractVector{Float64})
    return SMatrix{2, 2, Float64, 4}(
        1.0 - slant_factor * x[2], 0.0, slant_factor * (1.0 - x[1]), 1.0
    )
end
const Hp2 = SMatrix{2, 2, Float64, 4}(0.0, -slant_factor, -slant_factor, 0.0)
function ddmapping_patch_2_slant(x::AbstractVector{Float64})
    return Hp2, zeros_2x2
end
const mapping_patch_2_slanted = Geometry.Mapping(
    (2, 2), mapping_patch_2_slant, dmapping_patch_2_slant, ddmapping_patch_1_slant
)
const num_elements_per_dim_per_patch = ((4, 4), (5, 6))
const geom_cart_patch_1 = Geometry.CartesianGeometry((
    0.0:(1.0 / num_elements_per_dim_per_patch[1][1]):1.0,
    0.0:(1.0 / num_elements_per_dim_per_patch[1][2]):1.0,
))
const geom_cart_patch_2 = Geometry.CartesianGeometry((
    0.0:(1.0 / num_elements_per_dim_per_patch[2][1]):1.0,
    0.0:(1.0 / num_elements_per_dim_per_patch[2][2]):1.0,
))

# Left patch is rotated, right is trivial.
function mapping_patch_1_geo2mapped(x::AbstractVector{Float64})
    return SVector{2}(-x[2], x[1])
end
function dmapping_patch_1_geo2mapped(x::AbstractVector{Float64})
    return SMatrix{2, 2}(0.0, -1.0, 1.0, 0.0)
end
const mapping_obj_1_geo2mapped = Geometry.Mapping(
    (2, 2), mapping_patch_1_geo2mapped, dmapping_patch_1_geo2mapped
)
function mapping_patch_2_geo2mapped(x::AbstractVector{Float64})
    return SVector{2}(x[1], x[2])
end
function dmapping_patch_2_geo2mapped(x::AbstractVector{Float64})
    return SMatrix{2, 2}(1.0, 0.0, 0.0, 1.0)
end
const mapping_obj_2_geo2mapped = Geometry.Mapping(
    (2, 2), mapping_patch_2_geo2mapped, dmapping_patch_2_geo2mapped
)
const geo2mapped_topology = Topology.MeshTopology(
    ((1, 2, 3, 4), (1, 5, 6, 2)), Topology.QUAD
)

@testset "2D" begin
    @testset "Tuples of mappings and patches" begin
        geometry = Geometry.MappedGeometry(
            (geom_cart_patch_1, geom_cart_patch_2),
            (mapping_patch_1_slanted, mapping_patch_2_slanted),
            Topology.MeshTopology([(1, 2, 3, 4), (2, 5, 6, 3)], Topology.QUAD, Val(2)),
        )

        @test Geometry.get_manifold_dim(geometry) == 2
        @test Geometry.get_image_dim(geometry) == 2
        @test Geometry.get_num_patches(geometry) == 2
        @test Geometry.get_topology(geometry) == geometry.topology
        @test Geometry.get_patch_id(geometry, 1) == 1
        @test Geometry.get_patch_and_local_element_id(geometry, 1) == (1, 1)
        @test Geometry.get_global_element_id(geometry, 1, 1) == 1
        @test Geometry.get_num_elements(geometry) == 46
        @test Geometry.get_num_elements(geometry, 1) == 16
        @test Geometry.get_num_elements_per_patch(geometry) == (16, 30)
        @test Geometry.get_element_measure(geometry, 1) == 0.0625
        @test Geometry.get_element_lengths(geometry, 1) == (0.25, 0.25)
        @test Geometry.get_element_vertices(geometry, 1) == ((0.0, 0.25), (0.0, 0.25))
    end

    @testset "Tuples of mappings with one geometry" begin
        geometry = Geometry.MappedGeometry(
            Geometry.CartesianGeometry((LinRange(0.0, 1.0, 5), LinRange(0.0, 1.0, 7)),),
            (mapping_patch_1_slanted, mapping_patch_2_slanted),
            Topology.MeshTopology(((1, 2, 3, 4), (2, 5, 6, 3)), Topology.QUAD),
        )

        @test Geometry.get_manifold_dim(geometry) == 2
        @test Geometry.get_image_dim(geometry) == 2
        @test Geometry.get_num_patches(geometry) == 2
        @test Geometry.get_topology(geometry) == geometry.topology
        @test Geometry.get_patch_id(geometry, 1) == 1
        @test Geometry.get_patch_and_local_element_id(geometry, 1) == (1, 1)
        @test Geometry.get_global_element_id(geometry, 1, 1) == 1
        @test Geometry.get_num_elements(geometry) == 48
        @test Geometry.get_num_elements(geometry, 1) == 24
        @test Geometry.get_num_elements_per_patch(geometry) == (24, 24)
        @test Geometry.get_element_measure(geometry, 1) == 1.0 / 24.0
        @test Geometry.get_element_lengths(geometry, 1) == (0.25, 1.0 / 6.0)
        @test Geometry.get_element_vertices(geometry, 1) == ((0.0, 0.25), (0.0, 1.0 / 6.0))
    end

    @testset "Tuples of geometries with one mapping" begin
        geometry = Geometry.MappedGeometry(
            (
                Geometry.CartesianGeometry((LinRange(0.0, 0.25, 3), LinRange(0.0, 1.0, 7))),
                Geometry.CartesianGeometry((LinRange(0.25, 0.5, 4), LinRange(0.0, 1.0, 7))),
                Geometry.CartesianGeometry((LinRange(0.5, 0.75, 5), LinRange(0.0, 1.0, 7))),
                Geometry.CartesianGeometry((LinRange(0.75, 1.0, 6), LinRange(0.0, 1.0, 7))),
            ),
            mapping_patch_1_slanted,
            Topology.MeshTopology(
                [(1, 2, 3, 4), (2, 5, 6, 3), (5, 7, 8, 6), (7, 9, 10, 8)],
                Topology.QUAD,
                Val(4),
            ),
        )

        @test Geometry.get_manifold_dim(geometry) == 2
        @test Geometry.get_image_dim(geometry) == 2
        @test Geometry.get_num_patches(geometry) == 4
        @test Geometry.get_topology(geometry) == geometry.topology
        @test Geometry.get_patch_id(geometry, 1) == 1
        @test Geometry.get_patch_and_local_element_id(geometry, 1) == (1, 1)
        @test Geometry.get_global_element_id(geometry, 1, 1) == 1
        @test Geometry.get_num_elements(geometry) == 84
        @test Geometry.get_num_elements(geometry, 1) == 12
        @test Geometry.get_num_elements_per_patch(geometry) == (12, 18, 24, 30)
        @test Geometry.get_element_measure(geometry, 1) == 1.0 / 48.0
        @test Geometry.get_element_lengths(geometry, 1) == (0.125, 1.0 / 6.0)
        @test Geometry.get_element_vertices(geometry, 1) == ((0.0, 0.125), (0.0, 1.0 / 6.0))
    end

    @testset "One mapping with one geometry" begin
        geometry = Geometry.MappedGeometry(geom_cart_patch_1, mapping_patch_1_slanted)

        @test Geometry.get_manifold_dim(geometry) == 2
        @test Geometry.get_image_dim(geometry) == 2
        @test Geometry.get_num_patches(geometry) == 1
        @test Geometry.get_topology(geometry) == geometry.topology
        @test Geometry.get_patch_id(geometry, 1) == 1
        @test Geometry.get_patch_and_local_element_id(geometry, 1) == (1, 1)
        @test Geometry.get_global_element_id(geometry, 1, 1) == 1
        @test Geometry.get_num_elements(geometry) == 16
        @test Geometry.get_num_elements(geometry, 1) == 16
        @test Geometry.get_num_elements_per_patch(geometry) == (16,)
        @test Geometry.get_element_measure(geometry, 1) == 0.0625
        @test Geometry.get_element_lengths(geometry, 1) == (0.25, 0.25)
        @test Geometry.get_element_vertices(geometry, 1) == ((0.0, 0.25), (0.0, 0.25))
    end

    @testset "Rotated patch, multi-patch base" begin
        geometry = Mantis.Geometry.MappedGeometry(
            Mantis.Geometry.CartesianGeometry(
                (
                    (LinRange(0.0, 1.0, 3), LinRange(0.0, 1.0, 3)),
                    (LinRange(0.0, 1.0, 3), LinRange(0.0, 1.0, 4)),
                ),
                geo2mapped_topology,
            ),
            (mapping_obj_1_geo2mapped, mapping_obj_2_geo2mapped),
            geo2mapped_topology,
        )

        @test Geometry.get_manifold_dim(geometry) == 2
        @test Geometry.get_image_dim(geometry) == 2
        @test Geometry.get_num_patches(geometry) == 2
        @test Geometry.get_topology(geometry) == geometry.topology
        @test Geometry.get_patch_id(geometry, 1) == 1
        @test Geometry.get_patch_and_local_element_id(geometry, 1) == (1, 1)
        @test Geometry.get_global_element_id(geometry, 1, 1) == 1
        @test Geometry.get_num_elements(geometry) == 10
        @test Geometry.get_num_elements(geometry, 1) == 4
        @test Geometry.get_num_elements_per_patch(geometry) == (4, 6)
        @test Geometry.get_element_measure(geometry, 1) == 0.25
        @test Geometry.get_element_lengths(geometry, 1) == (0.5, 0.5)
        @test Geometry.get_element_vertices(geometry, 1) == ((0.0, 0.5), (0.0, 0.5))
    end

    @testset "Rotated patch, tuple of geometries as base" begin
        geometry = Mantis.Geometry.MappedGeometry(
            (
                Mantis.Geometry.CartesianGeometry((
                    LinRange(0.0, 1.0, 3), LinRange(0.0, 1.0, 3)
                )),
                Mantis.Geometry.CartesianGeometry((
                    LinRange(0.0, 1.0, 3), LinRange(0.0, 1.0, 4)
                )),
            ),
            (mapping_obj_1_geo2mapped, mapping_obj_2_geo2mapped),
            Topology.MeshTopology([(1, 2, 3, 4), (1, 5, 6, 2)], Topology.QUAD, Val(2)),
        )

        @test Geometry.get_manifold_dim(geometry) == 2
        @test Geometry.get_image_dim(geometry) == 2
        @test Geometry.get_num_patches(geometry) == 2
        @test Geometry.get_topology(geometry) == geometry.topology
        @test Geometry.get_patch_id(geometry, 1) == 1
        @test Geometry.get_patch_and_local_element_id(geometry, 1) == (1, 1)
        @test Geometry.get_global_element_id(geometry, 1, 1) == 1
        @test Geometry.get_num_elements(geometry) == 10
        @test Geometry.get_num_elements(geometry, 1) == 4
        @test Geometry.get_num_elements_per_patch(geometry) == (4, 6)
        @test Geometry.get_element_measure(geometry, 1) == 0.25
        @test Geometry.get_element_lengths(geometry, 1) == (0.5, 0.5)
        @test Geometry.get_element_vertices(geometry, 1) == ((0.0, 0.5), (0.0, 0.5))
    end

    @testset "Geometry helpers: curvilinear square" begin
        # Curvilinear mapping
        geometry = Geometry.create_curvilinear_square((0.0, 0.0), (1.0, 1.0), (4, 4))

        @test Geometry.get_manifold_dim(geometry) == 2
        @test Geometry.get_image_dim(geometry) == 2
        @test Geometry.get_num_patches(geometry) == 1
        @test Geometry.get_topology(geometry) == geometry.topology
        @test Geometry.get_patch_id(geometry, 1) == 1
        @test Geometry.get_patch_and_local_element_id(geometry, 1) == (1, 1)
        @test Geometry.get_global_element_id(geometry, 1, 1) == 1
        @test Geometry.get_num_elements(geometry) == 16
        @test Geometry.get_num_elements(geometry, 1) == 16
        @test Geometry.get_num_elements_per_patch(geometry) == (16,)
        @test Geometry.get_element_measure(geometry, 1) == 0.0625
        @test Geometry.get_element_lengths(geometry, 1) == (0.25, 0.25)
        @test Geometry.get_element_vertices(geometry, 1) == ((0.0, 0.25), (0.0, 0.25))
    end
end

const ddg = (
    zeros(SMatrix{2, 2, Float64, 4}),
    zeros(SMatrix{2, 2, Float64, 4}),
    SMatrix{2, 2, Float64, 4}(0.0, 1.0, 1.0, 0.0),
)
const ddgs = (
    zeros(SMatrix{2, 2, Float64, 4}),
    zeros(SMatrix{2, 2, Float64, 4}),
    SMatrix{2, 2, Float64, 4}(0.0, 1 / 16, 1 / 16, 0.0),
)
@testset "3D" begin
    @testset "surface" begin
        geo(x) = (x[1], x[2], x[1] * x[2])
        dgeo(x) = SMatrix{3, 2, Float64, 6}(1.0, 0.0, x[2], 0.0, 1.0, x[1])
        ddgeo(x) = ddg
        mapping = Mantis.Geometry.Mapping((2, 3), geo, dgeo, ddgeo)
        geometry = Mantis.Geometry.MappedGeometry(geom_cart_patch_1, mapping)

        # Geometry.jl
        @test Geometry.get_manifold_dim(geometry) == 2
        @test Geometry.get_image_dim(geometry) == 3
        @test Geometry.get_num_patches(geometry) == 1
        @test Geometry.get_topology(geometry) == geometry.topology
        @test Geometry.get_patch_id(geometry, 1) == 1
        @test Geometry.get_patch_and_local_element_id(geometry, 1) == (1, 1)
        @test Geometry.get_global_element_id(geometry, 1, 1) == 1
        @test Geometry.get_num_elements(geometry) == 16
        @test Geometry.get_num_elements(geometry, 1) == 16
        @test Geometry.get_num_elements_per_patch(geometry) == (16,)
        @test Geometry.get_element_measure(geometry, 1) == 0.0625
        @test Geometry.get_element_lengths(geometry, 1) == (0.25, 0.25)
        @test Geometry.get_element_vertices(geometry, 1) == ((0.0, 0.25), (0.0, 0.25))

        xi = Points.TensorProductPoints((LinRange(0.0, 1.0, 2), LinRange(0.0, 1.0, 2)))

        expected_evaluate = Dict{Int, Matrix{Float64}}()
        expected_jacobian = Dict{Int, Vector{SMatrix{3, 2, Float64, 6}}}()
        expected_hessian = Dict{Int, Vector{NTuple{3, SMatrix{2, 2, Float64, 4}}}}()

        for (k, IJ) in enumerate(CartesianIndices((4, 4)))
            i, j = Tuple(IJ)
            xans = [
                x_i for _ in (1, 2) for
                x_i in LinRange((i - 1) * 1.0 / 16.0, i * 1.0 / 16.0, 2)
            ]
            yans = [
                y_i for y_i in LinRange((j - 1) * 1.0 / 16.0, j * 1.0 / 16.0, 2) for
                _ in (1, 2)
            ]

            temp = zeros(4, 3)
            for (e, (xei, yei)) in enumerate(zip(xans, yans))
                temp[e, :] = [xei * 4, yei * 4, xei * yei * 4^2]
            end
            expected_evaluate[k] = temp
            expected_jacobian[k] = [
                SMatrix{3, 2, Float64, 6}(0.25, 0.0, yans[p], 0.0, 0.25, xans[p]) for
                p in eachindex(xans, yans)
            ]
            expected_hessian[k] = [ddgs for p in eachindex(xans, yans)]
        end
        @test @expected expected_evaluate k -> Geometry.evaluate(geometry, k, xi)
        @test @expected expected_jacobian k -> Geometry.jacobian(geometry, k, xi)
        @test @expected expected_hessian k -> Geometry.hessian(geometry, k, xi)
    end

    @testset "curve: twisted cubic" begin
        # The mapping t -> (t, t^2, t^3) maps the 1D base geometry into 3D.
        curve(t) = (t[1], t[1]^2, t[1]^3)
        dcurve(t) = SMatrix{3, 1, Float64, 3}(1.0, 2.0 * t[1], 3.0 * t[1]^2)
        ddcurve(t) = (S11(0.0), S11(2.0), S11(6.0 * t[1]))
        mapping = Geometry.Mapping((1, 3), curve, dcurve, ddcurve)
        geometry = Geometry.MappedGeometry(
            Geometry.CartesianGeometry([0.0, 0.25, 0.5, 1.0]), mapping
        )

        @test Geometry.get_manifold_dim(geometry) == 1
        @test Geometry.get_image_dim(geometry) == 3
        @test Geometry.get_num_patches(geometry) == 1
        @test Geometry.get_num_elements(geometry) == 3
        @test Geometry.get_num_elements_per_patch(geometry) == (3,)
        @test Geometry.get_mapping(geometry) === mapping
        @test Geometry.get_manifold_dim(mapping) == 1
        @test Geometry.get_image_dim(mapping) == 3

        expected_element_lengths = Dict(1 => (0.25,), 2 => (0.25,), 3 => (0.5,))
        @test @expected expected_element_lengths k ->
            Geometry.get_element_lengths(geometry, k)
        expected_element_vertices = Dict(
            1 => ((0.0, 0.25),), 2 => ((0.25, 0.5),), 3 => ((0.5, 1.0),)
        )
        @test @expected expected_element_vertices k ->
            Geometry.get_element_vertices(geometry, k)

        xi = Points.TensorProductPoints((LinRange(0.0, 1.0, 3),))
        # The elements are [0, 1/4], [1/4, 1/2] and [1/2, 1], with the points at the ends and
        # at the centre of each element.
        expected_evaluate = Dict{Int, Matrix{Float64}}(
            1 => [
                0.0 0.0 0.0
                0.125 0.015625 0.001953125
                0.25 0.0625 0.015625
            ],
            2 => [
                0.25 0.0625 0.015625
                0.375 0.140625 0.052734375
                0.5 0.25 0.125
            ],
            3 => [
                0.5 0.25 0.125
                0.75 0.5625 0.421875
                1.0 1.0 1.0
            ],
        )
        @test @expected expected_evaluate k -> Geometry.evaluate(geometry, k, xi) op=approx_array

        # The Jacobian is h (1, 2t, 3t^2), with h the length of the base element.
        J(h, t) = SMatrix{3, 1, Float64, 3}(h, 2 * h * t, 3 * h * t^2)
        expected_jacobian = Dict{Int, Vector{SMatrix{3, 1, Float64, 3}}}(
            1 => [J(0.25, 0.0), J(0.25, 0.125), J(0.25, 0.25)],
            2 => [J(0.25, 0.25), J(0.25, 0.375), J(0.25, 0.5)],
            3 => [J(0.5, 0.5), J(0.5, 0.75), J(0.5, 1.0)],
        )
        @test @expected expected_jacobian k -> Geometry.jacobian(geometry, k, xi) op=approx_array

        # The Hessian is h^2 (0, 2, 6t).
        H(h, t) = (S11(0.0), S11(2 * h^2), S11(6 * h^2 * t))
        expected_hessian = Dict{Int, Vector{NTuple{3, SMatrix{1, 1, Float64, 1}}}}(
            1 => [H(0.25, 0.0), H(0.25, 0.125), H(0.25, 0.25)],
            2 => [H(0.25, 0.25), H(0.25, 0.375), H(0.25, 0.5)],
            3 => [H(0.5, 0.5), H(0.5, 0.75), H(0.5, 1.0)],
        )
        @test @expected expected_hessian k -> Geometry.hessian(geometry, k, xi) op=approx_hessian
    end

    @testset "volume: 3D to 3D" begin
        # g(x) = (x1 + x2 / 2, x2 + x3^2, x3 (1 + x1)). Every component has a different
        # Hessian, and the Jacobian is not diagonal, so the chain rule is fully exercised.
        volume(x) = (x[1] + 0.5 * x[2], x[2] + x[3]^2, x[3] * (1.0 + x[1]))
        dvolume(x) = SMatrix{3, 3, Float64, 9}(
            1.0, 0.0, x[3], 0.5, 1.0, 0.0, 0.0, 2.0 * x[3], 1.0 + x[1]
        )
        H_volume = (
            zeros(SMatrix{3, 3, Float64, 9}),
            SMatrix{3, 3, Float64, 9}(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0),
            SMatrix{3, 3, Float64, 9}(0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0),
        )
        ddvolume(x) = H_volume
        mapping = Geometry.Mapping((3, 3), volume, dvolume, ddvolume)
        base_geometry = Geometry.CartesianGeometry((
            LinRange(0.0, 1.0, 3), LinRange(0.0, 1.0, 2), LinRange(0.0, 1.0, 2)
        ))
        geometry = Geometry.MappedGeometry(base_geometry, mapping)

        @test Geometry.get_manifold_dim(geometry) == 3
        @test Geometry.get_image_dim(geometry) == 3
        @test Geometry.get_num_patches(geometry) == 1
        @test Geometry.get_num_elements(geometry) == 2
        @test Geometry.get_num_elements_per_patch(geometry) == (2,)
        @test Geometry.get_topology(geometry) == Topology.SINGLE_PATCH_TOPOLOGY_3D
        @test Geometry.get_base_geometry(geometry) === base_geometry
        @test Geometry.get_mapping(geometry) === mapping
        @test Geometry.get_manifold_dim(mapping) == 3
        @test Geometry.get_image_dim(mapping) == 3

        expected_element_lengths = Dict(1 => (0.5, 1.0, 1.0), 2 => (0.5, 1.0, 1.0))
        @test @expected expected_element_lengths k ->
            Geometry.get_element_lengths(geometry, k)
        expected_element_measures = Dict(1 => 0.5, 2 => 0.5)
        @test @expected expected_element_measures k ->
            Geometry.get_element_measure(geometry, k)
        expected_element_vertices = Dict(
            1 => ((0.0, 0.5), (0.0, 1.0), (0.0, 1.0)),
            2 => ((0.5, 1.0), (0.0, 1.0), (0.0, 1.0)),
        )
        @test @expected expected_element_vertices k ->
            Geometry.get_element_vertices(geometry, k)

        # Keys are (patch_id, local_object_id, geometric_dim). The elements are numbered in
        # the x-direction first.
        expected_elements = Dict(
            (1, 1, 0) => [1],
            (1, 2, 0) => [2],
            (1, 7, 0) => [2],
            (1, 8, 0) => [1],
            (1, 1, 2) => [1],
            (1, 2, 2) => [2],
            (1, 1, 3) => [1, 2],
        )
        @test @expected expected_elements k -> Geometry.get_elements(geometry, k...)

        xi = Points.TensorProductPoints((
            LinRange(0.0, 1.0, 2), LinRange(0.0, 1.0, 2), LinRange(0.0, 1.0, 2)
        ))
        # The points of an element are ordered with the first coordinate running fastest. The
        # base points of element 1 are (0 or 1/2, 0 or 1, 0 or 1), and those of element 2 are
        # (1/2 or 1, 0 or 1, 0 or 1). The images follow from g.
        base_point(element, px, py, pz) = (0.5 * (element - 1) + 0.5 * px, py, pz)
        point_indices = [(px, py, pz) for pz in (0, 1) for py in (0, 1) for px in (0, 1)]
        expected_evaluate = Dict{Int, Matrix{Float64}}(
            element => vcat(
                [collect(volume(base_point(element, p...)))' for p in point_indices]...
            ) for element in 1:2
        )
        @test @expected expected_evaluate k -> Geometry.evaluate(geometry, k, xi) op=approx_array

        # The Jacobian of g, scaled column-wise by the element lengths (1/2, 1, 1).
        expected_jacobian = Dict{Int, Vector{SMatrix{3, 3, Float64, 9}}}(
            element => [
                dvolume(base_point(element, p...)) *
                SMatrix{3, 3}(0.5, 0, 0, 0, 1, 0, 0, 0, 1) for p in point_indices
            ] for element in 1:2
        )
        @test @expected expected_jacobian k -> Geometry.jacobian(geometry, k, xi) op=approx_array

        # The Hessians are constant and scaled by the element lengths: h_a h_b H[a, b].
        scaled_H_volume = (
            zeros(SMatrix{3, 3, Float64, 9}),
            SMatrix{3, 3, Float64, 9}(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0),
            SMatrix{3, 3, Float64, 9}(0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0),
        )
        expected_hessian = Dict{Int, Vector{NTuple{3, SMatrix{3, 3, Float64, 9}}}}(
            element => fill(scaled_H_volume, 8) for element in 1:2
        )
        @test @expected expected_hessian k -> Geometry.hessian(geometry, k, xi) op=approx_hessian

        # The mapping can also be evaluated on its own.
        points = [0.0 0.0 0.0; 1.0 1.0 1.0]
        @test Geometry.evaluate(mapping, points) == [0.0 0.0 0.0; 1.5 2.0 2.0]
        @test Geometry.jacobian(mapping, points) ==
            [dvolume([0.0, 0.0, 0.0]), dvolume([1.0, 1.0, 1.0])]
        @test Geometry.hessian(mapping, points) == [H_volume, H_volume]
    end

    @testset "surface: two patches" begin
        # The first patch is the unit square in the xy-plane, and the second patch is a wall
        # (1, y, x) that is attached to its x = 1 edge.
        mapping_floor = Geometry.Mapping(
            (2, 3),
            x -> (x[1], x[2], 0.0),
            x -> SMatrix{3, 2, Float64, 6}(1.0, 0.0, 0.0, 0.0, 1.0, 0.0),
            x -> ntuple(_ -> zeros(SMatrix{2, 2, Float64, 4}), 3),
        )
        mapping_wall = Geometry.Mapping(
            (2, 3),
            x -> (1.0, x[2], x[1]),
            x -> SMatrix{3, 2, Float64, 6}(0.0, 0.0, 1.0, 0.0, 1.0, 0.0),
            x -> ntuple(_ -> zeros(SMatrix{2, 2, Float64, 4}), 3),
        )
        base_geometries = (
            Geometry.CartesianGeometry((LinRange(0.0, 1.0, 3), LinRange(0.0, 1.0, 3))),
            Geometry.CartesianGeometry((LinRange(0.0, 1.0, 4), LinRange(0.0, 1.0, 2))),
        )
        geometry = Geometry.MappedGeometry(
            base_geometries,
            (mapping_floor, mapping_wall),
            Topology.MeshTopology(((1, 2, 3, 4), (2, 5, 6, 3)), Topology.QUAD),
        )

        @test Geometry.get_manifold_dim(geometry) == 2
        @test Geometry.get_image_dim(geometry) == 3
        @test Geometry.get_num_patches(geometry) == 2
        @test Geometry.get_num_elements(geometry) == 7
        @test Geometry.get_num_elements_per_patch(geometry) == (4, 3)
        @test Geometry.get_mapping(geometry, 1) === mapping_floor
        @test Geometry.get_mapping(geometry, 2) === mapping_wall
        @test Geometry.get_base_geometry(geometry, 1) === base_geometries[1]
        @test Geometry.get_base_geometry(geometry, 2) === base_geometries[2]

        expected_patch_ids = Dict(1 => 1, 4 => 1, 5 => 2, 7 => 2)
        @test @expected expected_patch_ids k -> Geometry.get_patch_id(geometry, k)
        expected_element_lengths = Dict(
            1 => (0.5, 0.5), 4 => (0.5, 0.5), 5 => (1 / 3, 1.0), 7 => (1 / 3, 1.0)
        )
        @test @expected expected_element_lengths k ->
            Geometry.get_element_lengths(geometry, k) op=approx_array
        expected_element_measures = Dict(1 => 0.25, 4 => 0.25, 5 => 1 / 3, 7 => 1 / 3)
        @test @expected expected_element_measures k ->
            Geometry.get_element_measure(geometry, k) op=approx_array

        # Keys are (patch_id, local_object_id, geometric_dim). The elements of the second
        # patch are offset by the 4 elements of the first patch.
        expected_elements = Dict(
            (1, 2, 0) => [2],
            (1, 4, 0) => [3],
            (1, 1, 1) => [1, 3],
            (1, 2, 1) => [2, 4],
            (1, 3, 1) => [1, 2],
            (1, 4, 1) => [3, 4],
            (1, 1, 2) => [1, 2, 3, 4],
            (2, 1, 0) => [5],
            (2, 2, 0) => [7],
            (2, 4, 0) => [5],
            (2, 1, 1) => [5],
            (2, 2, 1) => [7],
            (2, 3, 1) => [5, 6, 7],
            (2, 1, 2) => [5, 6, 7],
        )
        @test @expected expected_elements k -> Geometry.get_elements(geometry, k...)

        xi = Points.TensorProductPoints((LinRange(0.0, 1.0, 2), LinRange(0.0, 1.0, 2)))
        # Element 4 is the last element of the floor, element 5 the first of the wall, and
        # element 7 the last of the wall. The points are ordered with x running fastest.
        expected_evaluate = Dict{Int, Matrix{Float64}}(
            1 => [0.0 0.0 0.0; 0.5 0.0 0.0; 0.0 0.5 0.0; 0.5 0.5 0.0],
            4 => [0.5 0.5 0.0; 1.0 0.5 0.0; 0.5 1.0 0.0; 1.0 1.0 0.0],
            5 => [1.0 0.0 0.0; 1.0 0.0 1 / 3; 1.0 1.0 0.0; 1.0 1.0 1 / 3],
            7 => [1.0 0.0 2 / 3; 1.0 0.0 1.0; 1.0 1.0 2 / 3; 1.0 1.0 1.0],
        )
        @test @expected expected_evaluate k -> Geometry.evaluate(geometry, k, xi) op=approx_array

        # The floor is scaled by the element lengths (1/2, 1/2); the wall by (1/3, 1).
        expected_jacobian = Dict{Int, Vector{SMatrix{3, 2, Float64, 6}}}(
            1 => fill(SMatrix{3, 2, Float64, 6}(0.5, 0.0, 0.0, 0.0, 0.5, 0.0), 4),
            4 => fill(SMatrix{3, 2, Float64, 6}(0.5, 0.0, 0.0, 0.0, 0.5, 0.0), 4),
            5 => fill(SMatrix{3, 2, Float64, 6}(0.0, 0.0, 1 / 3, 0.0, 1.0, 0.0), 4),
            7 => fill(SMatrix{3, 2, Float64, 6}(0.0, 0.0, 1 / 3, 0.0, 1.0, 0.0), 4),
        )
        @test @expected expected_jacobian k -> Geometry.jacobian(geometry, k, xi) op=approx_array

        # Both patches are planar, so the Hessians vanish.
        zero_hessian = ntuple(_ -> zeros(SMatrix{2, 2, Float64, 4}), 3)
        expected_hessian = Dict{Int, Vector{NTuple{3, SMatrix{2, 2, Float64, 4}}}}(
            k => fill(zero_hessian, 4) for k in (1, 4, 5, 7)
        )
        @test @expected expected_hessian k -> Geometry.hessian(geometry, k, xi) op=approx_hessian
    end
end

@testset "Construction errors" begin
    # Non-matching number of patches
    @test_throws MethodError Geometry.MappedGeometry(
        Geometry.CartesianGeometry(
            (
                (LinRange(0.0, 0.25, 3), LinRange(0.0, 1.0, 7)),
                (LinRange(0.0, 0.25, 3), LinRange(0.0, 1.0, 7)),
            ),
            Topology.MeshTopology(((1, 2, 3, 4), (1, 5, 6, 2)), Topology.QUAD),
        ),
        (mapping_patch_1_slanted, mapping_patch_2_slanted, mapping_patch_2_slanted),
        Topology.MeshTopology(((1, 2, 3, 4), (1, 5, 6, 2)), Topology.QUAD),
    )
    @test_throws ArgumentError Geometry.MappedGeometry(
        Geometry.CartesianGeometry(
            (
                (LinRange(0.0, 0.25, 3), LinRange(0.0, 1.0, 7)),
                (LinRange(0.0, 0.25, 3), LinRange(0.0, 1.0, 7)),
            ),
            Topology.MeshTopology(((1, 2, 3, 4), (1, 5, 6, 2)), Topology.QUAD),
        ),
        (mapping_patch_1_slanted, mapping_patch_2_slanted, mapping_patch_2_slanted),
        Topology.MeshTopology(((1, 2, 3, 4), (1, 5, 6, 2), (5, 7, 8, 6)), Topology.QUAD),
    )
    # No topology
    @test_throws MethodError Geometry.MappedGeometry(
        Geometry.CartesianGeometry((
            (LinRange(0.0, 0.25, 3), LinRange(0.0, 1.0, 7)),
            (LinRange(0.0, 0.25, 3), LinRange(0.0, 1.0, 7)),
        )),
        (mapping_patch_1_slanted, mapping_patch_2_slanted),
    )
end

end
