module PatchTopologyTests

using Mantis
using Test

include("../TestHelpers.jl")

# Helpers ----------------------------------------------------------------------------------
# Number of facets normal to direction `k`, assuming the elements are on a grid.
function num_facets_normal_to(factor_num_elements, k)
    return div(prod(factor_num_elements), factor_num_elements[k]) *
           (factor_num_elements[k] + 1)
end

# Relations that must hold for any number of elements.
function property_tests(factor_num_elements)
    manifold_dim = length(factor_num_elements)
    topology = Geometry.PatchTopology(factor_num_elements)
    num_elements = prod(factor_num_elements)
    num_facets = Geometry.get_num_facets(topology)
    element_to_facets = [Geometry.element_to_facets(topology, e) for e in 1:num_elements]

    @testset "Sizes, $(factor_num_elements)" begin
        @test Geometry.get_num_elements(topology) == num_elements
        @test num_facets ==
            sum(num_facets_normal_to(factor_num_elements, k) for k in 1:manifold_dim)
    end

    # Expected facet-to-element relation, obtained by inverting `element_to_facets`: an
    # element is after its facet at xₖ = -1 and before its facet at xₖ = 1. Facets with only
    # one element keep a `0` on the other side.
    expected_facet_to_elements = Dict{Int, Tuple{Int, Int}}()
    for element_id in 1:num_elements, k in 1:manifold_dim
        minus_facet = element_to_facets[element_id][2k - 1]
        plus_facet = element_to_facets[element_id][2k]
        before, _ = get(expected_facet_to_elements, minus_facet, (0, 0))
        expected_facet_to_elements[minus_facet] = (before, element_id)
        _, after = get(expected_facet_to_elements, plus_facet, (0, 0))
        expected_facet_to_elements[plus_facet] = (element_id, after)
    end

    @testset "element_to_facets ↔ facet_to_elements, $(factor_num_elements)" begin
        # Every facet belongs to some element.
        @test sort(collect(keys(expected_facet_to_elements))) == 1:num_facets
        @test @expected expected_facet_to_elements f ->
            Geometry.facet_to_elements(topology, f)
    end

    @testset "Boundary facets, $(factor_num_elements)" begin
        # Each direction contributes the two outer layers of its facet grid.
        num_boundary_facets = count(
            f -> Geometry.is_boundary_facet(topology, f), 1:num_facets
        )
        @test num_boundary_facets ==
            2 * sum(div(num_elements, factor_num_elements[k]) for k in 1:manifold_dim)
        # A facet is on the boundary iff it has only one element.
        expected_boundary = Dict(
            facet_id => 0 in elements for (facet_id, elements) in expected_facet_to_elements
        )
        @test @expected expected_boundary f -> Geometry.is_boundary_facet(topology, f)
    end

    @testset "Shared facets, $(factor_num_elements)" begin
        # Brute force: two distinct elements are neighbours iff their facets intersect.
        element_pairs = [(e, n) for e in 1:num_elements for n in 1:num_elements]
        common_facets = Dict(
            (e, n) => intersect(element_to_facets[e], element_to_facets[n]) for
            (e, n) in element_pairs
        )
        expected_share = Dict(
            (e, n) => e != n && !isempty(common_facets[(e, n)]) for (e, n) in element_pairs
        )
        @test @expected expected_share pair -> Geometry.share_facet(topology, pair...)

        neighbour_pairs = filter(pair -> expected_share[pair], element_pairs)
        expected_facet = Dict(pair => only(common_facets[pair]) for pair in neighbour_pairs)
        @test @expected expected_facet pair -> Geometry.get_shared_facet(topology, pair...)

        # Position of the shared facet in each element's `element_to_facets`.
        expected_local_facets = Dict(
            (e, n) => (
                findfirst(==(facet_id), element_to_facets[e]),
                findfirst(==(facet_id), element_to_facets[n]),
            ) for ((e, n), facet_id) in expected_facet
        )
        @test @expected expected_local_facets pair ->
            Geometry.get_shared_local_facets(topology, pair...)

        for pair in element_pairs
            expected_share[pair] && continue
            @test_throws ArgumentError Geometry.get_shared_facet(topology, pair...)
            @test_throws ArgumentError Geometry.get_shared_local_facets(topology, pair...)
        end
    end

    return nothing
end

# These are called in the assembly loops, so they must not allocate.
function allocation_tests(topology)
    # Compile first.
    Geometry.element_to_facets(topology, 2)
    Geometry.facet_to_elements(topology, 3)
    Geometry.is_boundary_facet(topology, 3)
    Geometry.share_facet(topology, 1, 2)
    Geometry.get_shared_facet(topology, 1, 2)
    Geometry.get_shared_local_facets(topology, 1, 2)

    @test (@allocated Geometry.element_to_facets(topology, 2)) == 0
    @test (@allocated Geometry.facet_to_elements(topology, 3)) == 0
    @test (@allocated Geometry.is_boundary_facet(topology, 3)) == 0
    @test (@allocated Geometry.share_facet(topology, 1, 2)) == 0
    @test (@allocated Geometry.get_shared_facet(topology, 1, 2)) == 0
    @test (@allocated Geometry.get_shared_local_facets(topology, 1, 2)) == 0

    return nothing
end

# 1D ---------------------------------------------------------------------------------------
@testset "1D" begin
    # 3 elements (in brackets): the facets are the 4 breakpoints, numbered from left to
    # right.
    #   1 [1] 2 [2] 3 [3] 4
    topology = Geometry.PatchTopology((3,))

    @testset "Getters" begin
        @test Geometry.get_factor_num_elements(topology) == (3,)
        @test Geometry.get_num_elements(topology) == 3
        @test Geometry.get_num_facets(topology) == 4
    end

    @testset "element_to_facets" begin
        # Local order: x₁ = -1, x₁ = 1.
        expected = Dict(1 => (1, 2), 2 => (2, 3), 3 => (3, 4))
        @test @expected expected e -> Geometry.element_to_facets(topology, e)
    end

    @testset "facet_to_elements" begin
        # (element before the facet, element after it), `0` if outside the patch.
        expected = Dict(1 => (0, 1), 2 => (1, 2), 3 => (2, 3), 4 => (3, 0))
        @test @expected expected f -> Geometry.facet_to_elements(topology, f)
    end

    @testset "is_boundary_facet" begin
        expected = Dict(1 => true, 2 => false, 3 => false, 4 => true)
        @test @expected expected f -> Geometry.is_boundary_facet(topology, f)
    end

    @testset "Errors" begin
        @test_throws ArgumentError Geometry.PatchTopology((-1,))
    end

    @testset "Properties" begin
        for factor_num_elements in [(1,), (4,)]
            property_tests(factor_num_elements)
        end
    end

    @testset "Allocations" begin
        allocation_tests(Geometry.PatchTopology((3,)))
    end
end

# 2D ---------------------------------------------------------------------------------------
@testset "2D" begin
    # 2 × 3 elements (in brackets). Facets normal to x₁ form a 3 × 3 grid with ids 1:9,
    # facets normal to x₂ form a 2 × 4 grid with ids 10:17. Both grids are numbered with
    # the first direction varying fastest.
    #        16      17
    #    7  [5]  8  [6]  9
    #        14      15
    #    4  [3]  5  [4]  6
    #        12      13
    #    1  [1]  2  [2]  3
    #        10      11
    topology = Geometry.PatchTopology((2, 3))

    @testset "Getters" begin
        @test Geometry.get_factor_num_elements(topology) == (2, 3)
        @test Geometry.get_num_elements(topology) == 6
        @test Geometry.get_num_facets(topology) == 17
    end

    @testset "element_to_facets" begin
        # Local order: x₁ = -1, x₁ = 1, x₂ = -1, x₂ = 1.
        expected = Dict(1 => (1, 2, 10, 12), 4 => (5, 6, 13, 15), 6 => (8, 9, 15, 17))
        @test @expected expected e -> Geometry.element_to_facets(topology, e)
    end

    @testset "facet_to_elements" begin
        # (element before the facet, element after it), `0` if outside the patch.
        expected = Dict(5 => (3, 4), 9 => (6, 0), 10 => (0, 1), 14 => (3, 5), 17 => (6, 0))
        @test @expected expected f -> Geometry.facet_to_elements(topology, f)
    end

    @testset "get_shared_facet" begin
        # The result does not depend on the order of the elements.
        expected = Dict((3, 4) => 5, (4, 3) => 5, (2, 4) => 13)
        @test @expected expected pair -> Geometry.get_shared_facet(topology, pair...)
    end

    @testset "get_shared_local_facets" begin
        # Element 4 is to the right of 3 (x₁ = 1 on 3, x₁ = -1 on 4) and above 2
        # (x₂ = -1 on 4, x₂ = 1 on 2).
        expected = Dict((3, 4) => (2, 1), (4, 2) => (3, 4), (4, 3) => (1, 2))
        @test @expected expected pair -> Geometry.get_shared_local_facets(topology, pair...)
    end

    @testset "Errors" begin
        @test_throws ArgumentError Geometry.PatchTopology((2, 0))
        @test_throws BoundsError Geometry.element_to_facets(topology, 7)
        @test_throws BoundsError Geometry.facet_to_elements(topology, 0)
        @test_throws BoundsError Geometry.facet_to_elements(topology, 18)
    end

    @testset "Properties" begin
        for factor_num_elements in [(1, 1), (3, 2), (1, 4)]
            property_tests(factor_num_elements)
        end
    end

    @testset "Allocations" begin
        allocation_tests(Geometry.PatchTopology((3, 2)))
    end
end

# 3D ---------------------------------------------------------------------------------------
@testset "3D" begin
    @testset "Properties" begin
        for factor_num_elements in [(1, 1, 1), (2, 3, 4)]
            property_tests(factor_num_elements)
        end
    end

    @testset "Allocations" begin
        allocation_tests(Geometry.PatchTopology((3, 2, 2)))
    end
end

end
