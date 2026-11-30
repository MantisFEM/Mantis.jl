module PatchGeometryTests

using Mantis
using Test

include("../TestHelpers.jl")

# Helpers ----------------------------------------------------------------------------------
function create_patch_geometry(factor_num_elements::NTuple{N, Int}) where {N}
    parent_geometry = Geometry.create_cartesian_box(
        ntuple(_ -> 0.0, N), ntuple(_ -> 1.0, N), factor_num_elements
    )

    return Geometry.PatchGeometry(parent_geometry)
end

# Number of elements normal to direction `k`, assuming the parent elements are on a grid.
function num_elements_normal_to(factor_num_elements, k)
    return div(prod(factor_num_elements), factor_num_elements[k]) *
           (factor_num_elements[k] + 1)
end

# Relations that must hold for any number of parent elements.
function property_tests(factor_num_elements)
    parent_dim = length(factor_num_elements)
    geometry = create_patch_geometry(factor_num_elements)
    num_parent_elements = prod(factor_num_elements)
    num_elements = Geometry.get_num_elements(geometry)
    parent_to_elements = [
        Geometry.parent_to_elements(geometry, p) for p in 1:num_parent_elements
    ]

    @testset "Sizes, $(factor_num_elements)" begin
        @test Geometry.get_num_parent_elements(geometry) == num_parent_elements
        @test num_elements ==
            sum(num_elements_normal_to(factor_num_elements, k) for k in 1:parent_dim)
    end

    # Expected element-to-parent-element relation, obtained by inverting
    # `parent_to_elements`: a parent element is after its element at xₖ = -1 and
    # before its element at xₖ = 1. Elements with only one parent element keep a `0` on the
    # other side.
    expected_element_to_parents = Dict{Int, Tuple{Int, Int}}()
    for parent_element_id in 1:num_parent_elements, k in 1:parent_dim
        minus_element = parent_to_elements[parent_element_id][2k - 1]
        plus_element = parent_to_elements[parent_element_id][2k]
        before, _ = get(expected_element_to_parents, minus_element, (0, 0))
        expected_element_to_parents[minus_element] = (before, parent_element_id)
        _, after = get(expected_element_to_parents, plus_element, (0, 0))
        expected_element_to_parents[plus_element] = (parent_element_id, after)
    end

    @testset "parent_to_elements ↔ element_to_parents, $(factor_num_elements)" begin
        # Every element belongs to some parent element.
        @test sort(collect(keys(expected_element_to_parents))) == 1:num_elements
        @test @expected expected_element_to_parents e ->
            Geometry.element_to_parents(geometry, e)
    end

    @testset "Boundary elements, $(factor_num_elements)" begin
        # Each direction contributes the two outer layers of its element grid.
        num_boundary_elements = count(
            e -> Geometry.is_boundary_element(geometry, e), 1:num_elements
        )
        @test num_boundary_elements ==
            2 *
              sum(div(num_parent_elements, factor_num_elements[k]) for k in 1:parent_dim)
        # An element is on the boundary iff it has only one parent element.
        expected_boundary = Dict(
            element_id => 0 in parent_elements for
            (element_id, parent_elements) in expected_element_to_parents
        )
        @test @expected expected_boundary e -> Geometry.is_boundary_element(geometry, e)
    end

    @testset "Shared elements, $(factor_num_elements)" begin
        # Brute force: two distinct parent elements are neighbours iff their elements
        # intersect.
        parent_pairs = [
            (p, n) for p in 1:num_parent_elements for n in 1:num_parent_elements
        ]
        common_elements = Dict(
            (p, n) => intersect(parent_to_elements[p], parent_to_elements[n]) for
            (p, n) in parent_pairs
        )
        expected_share = Dict(
            (p, n) => p != n && !isempty(common_elements[(p, n)]) for (p, n) in parent_pairs
        )
        @test @expected expected_share pair -> Geometry.share_element(geometry, pair...)

        neighbour_pairs = filter(pair -> expected_share[pair], parent_pairs)
        expected_element = Dict(
            pair => only(common_elements[pair]) for pair in neighbour_pairs
        )
        @test @expected expected_element pair ->
            Geometry.get_shared_element(geometry, pair...)

        # Position of the shared element in each parent element's
        # `parent_to_elements`.
        expected_local_elements = Dict(
            (p, n) => (
                findfirst(==(element_id), parent_to_elements[p]),
                findfirst(==(element_id), parent_to_elements[n]),
            ) for ((p, n), element_id) in expected_element
        )
        @test @expected expected_local_elements pair ->
            Geometry.get_shared_local_elements(geometry, pair...)

        for pair in parent_pairs
            expected_share[pair] && continue
            @test_throws ArgumentError Geometry.get_shared_element(geometry, pair...)
            @test_throws ArgumentError Geometry.get_shared_local_elements(geometry, pair...)
        end
    end

    return nothing
end

# These are called in the assembly loops, so they must not allocate.
function allocation_tests(geometry)
    # Compile first.
    Geometry.parent_to_elements(geometry, 2)
    Geometry.element_to_parents(geometry, 3)
    Geometry.is_boundary_element(geometry, 3)
    Geometry.share_element(geometry, 1, 2)
    Geometry.get_shared_element(geometry, 1, 2)
    Geometry.get_shared_local_elements(geometry, 1, 2)

    @test (@allocated Geometry.parent_to_elements(geometry, 2)) == 0
    @test (@allocated Geometry.element_to_parents(geometry, 3)) == 0
    @test (@allocated Geometry.is_boundary_element(geometry, 3)) == 0
    @test (@allocated Geometry.share_element(geometry, 1, 2)) == 0
    @test (@allocated Geometry.get_shared_element(geometry, 1, 2)) == 0
    @test (@allocated Geometry.get_shared_local_elements(geometry, 1, 2)) == 0

    return nothing
end

# 1D parent --------------------------------------------------------------------------------
@testset "1D parent" begin
    # The elements would be points, which are not supported.
    @test_throws ArgumentError Geometry.PatchGeometry(
        Geometry.create_cartesian_box((0.0,), (1.0,), (3,))
    )
end

# 2D parent --------------------------------------------------------------------------------
@testset "2D parent" begin
    # 2 × 3 parent elements (in brackets). Elements normal to x₁ form a 3 × 3 grid with ids
    # 1:9, elements normal to x₂ form a 2 × 4 grid with ids 10:17. Both grids are numbered
    # with the first direction varying fastest.
    #        16      17
    #    7  [5]  8  [6]  9
    #        14      15
    #    4  [3]  5  [4]  6
    #        12      13
    #    1  [1]  2  [2]  3
    #        10      11
    geometry = create_patch_geometry((2, 3))

    @testset "Getters" begin
        @test Geometry.get_manifold_dim(geometry) == 1
        @test Geometry.get_image_dim(geometry) == 2
        @test Geometry.get_num_patches(geometry) == 1
        @test Geometry.get_num_parent_elements(geometry) == 6
        @test Geometry.get_num_elements(geometry) == 17
    end

    @testset "parent_to_elements" begin
        # Local order: x₁ = -1, x₁ = 1, x₂ = -1, x₂ = 1.
        expected = Dict(1 => (1, 2, 10, 12), 4 => (5, 6, 13, 15), 6 => (8, 9, 15, 17))
        @test @expected expected p -> Geometry.parent_to_elements(geometry, p)
    end

    @testset "element_to_parents" begin
        # (parent element before the element, parent element after it), `0` if outside the
        # patch.
        expected = Dict(5 => (3, 4), 9 => (6, 0), 10 => (0, 1), 14 => (3, 5), 17 => (6, 0))
        @test @expected expected e -> Geometry.element_to_parents(geometry, e)
    end

    @testset "get_shared_element" begin
        # The result does not depend on the order of the parent elements.
        expected = Dict((3, 4) => 5, (4, 3) => 5, (2, 4) => 13)
        @test @expected expected pair -> Geometry.get_shared_element(geometry, pair...)
    end

    @testset "get_shared_local_elements" begin
        # Parent element 4 is to the right of 3 (x₁ = 1 on 3, x₁ = -1 on 4) and above 2
        # (x₂ = -1 on 4, x₂ = 1 on 2).
        expected = Dict((3, 4) => (2, 1), (4, 2) => (3, 4), (4, 3) => (1, 2))
        @test @expected expected pair ->
            Geometry.get_shared_local_elements(geometry, pair...)
    end

    @testset "Evaluation" begin
        # The parent elements are 1/2 × 1/3 on [0, 1]². Elements 5 (between parent
        # elements 3 and 4) and 14 (between 3 and 5) are interior. Element 3 is on the
        # boundary at x₁ = 1 of parent element 2, and element 10 at x₂ = 0 of parent
        # element 1, so both sides of a boundary element are covered.
        xi = Mantis.Points.TensorProductPoints(([0.0, 0.5, 1.0],))
        element_ids = (3, 5, 10, 14)

        @testset "evaluate" begin
            # One row per point. Elements normal to x₁ run along x₂ and elements normal to
            # x₂ run along x₁, from the start to the end of their parent element.
            expected = Dict(
                3 => [1.0 0.0; 1.0 1 / 6; 1.0 1 / 3],
                5 => [0.5 1 / 3; 0.5 1 / 2; 0.5 2 / 3],
                10 => [0.0 0.0; 0.25 0.0; 0.5 0.0],
                14 => [0.0 2 / 3; 0.25 2 / 3; 0.5 2 / 3],
            )
            @test @expected expected op = isapprox e -> Geometry.evaluate(geometry, e, xi)
        end

        @testset "jacobian" begin
            # The parent jacobian is diag(1/2, 1/3), the parent element lengths. Elements
            # normal to x₁ keep the x₂ column, elements normal to x₂ the x₁ column, so
            # each is a 2 × 1 matrix (image_dim × manifold_dim), the same at every point.
            expected = Dict(
                3 => [0.0; 1 / 3;;],
                5 => [0.0; 1 / 3;;],
                10 => [0.5; 0.0;;],
                14 => [0.5; 0.0;;],
            )
            @test @expected expected op = isapprox e ->
                only(unique(Geometry.jacobian(geometry, e, xi)))
        end

        @testset "hessian" begin
            # The parent geometry is affine, so its hessian, and the restriction of it to
            # the element, is zero: one 1 × 1 matrix per image direction, at every point.
            expected = Dict(e => (zeros(1, 1), zeros(1, 1)) for e in element_ids)
            @test @expected expected e -> only(unique(Geometry.hessian(geometry, e, xi)))
        end
    end

    @testset "Errors" begin
        # The second direction has a single breakpoint, so no parent elements.
        @test_throws ArgumentError Geometry.PatchGeometry(
            Geometry.CartesianGeometry(([0.0, 1.0], [0.0]))
        )
        # Only single-patch parent geometries are supported.
        two_patches = Geometry.CartesianGeometry((
            ([0.0, 1.0], [0.0, 1.0]), ([1.0, 2.0], [0.0, 1.0])
        ))
        @test_throws ArgumentError Geometry.PatchGeometry(two_patches)
        @test_throws BoundsError Geometry.parent_to_elements(geometry, 7)
        @test_throws BoundsError Geometry.element_to_parents(geometry, 0)
        @test_throws BoundsError Geometry.element_to_parents(geometry, 18)
    end

    @testset "Properties" begin
        for factor_num_elements in [(1, 1), (3, 2), (1, 4)]
            property_tests(factor_num_elements)
        end
    end

    @testset "Allocations" begin
        allocation_tests(create_patch_geometry((3, 2)))
    end
end

# 3D parent --------------------------------------------------------------------------------
@testset "3D parent" begin
    @testset "Properties" begin
        for factor_num_elements in [(1, 1, 1), (2, 3, 4)]
            property_tests(factor_num_elements)
        end
    end

    @testset "Allocations" begin
        allocation_tests(create_patch_geometry((3, 2, 2)))
    end
end

end
