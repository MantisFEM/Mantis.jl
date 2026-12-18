module C0SpaceTests
# issue(blocking): missing tests for boundary dofs on a 3D multi-patch mesh (e.g. 2×2×1),
# closed/periodic topologies (C0 ring, periodic GTB, single-patch `get_interface_dofs`), a
# 3D edge shared by more than 2 patches, constructor errors (element-count mismatch, more
# than one dof per vertex), and `FEGeometry(C0Space, coeffs)`.

using Mantis
using StaticArrays
using Test

include("../../../TestHelpers.jl")

############################################################################################
#                                         Helpers                                          #
############################################################################################
# Every test mesh consists of (possibly rotated or mirrored) boxes. A mesh is described by
# the global vertex ids of each patch (`vertex_lists`), the coordinates of every global
# vertex (`coordinates`) and the number of elements of every patch along each of its local
# axes (`num_elements`). The geometry of a patch is the unit box mapped multilinearly onto
# its vertices, so the meshes are actual (non-overlapping) geometries.

patch_type(::Val{1}) = Topology.LINE
patch_type(::Val{2}) = Topology.QUAD
patch_type(::Val{3}) = Topology.HEX

manifold_dim_from_patch_vertices(::Val{2}) = 1
manifold_dim_from_patch_vertices(::Val{4}) = 2
manifold_dim_from_patch_vertices(::Val{8}) = 3

approx_array(a, b) = all(isapprox.(a, b; atol=1e-12, rtol=1e-12))

# Mapping from the unit box onto the box spanned by the vertices (given in the local vertex
# order of the patch), and its Jacobian.
function multilinear_mapping(
    vertex_coordinates::Vector{Vector{Float64}}, ::Val{manifold_dim}
) where {manifold_dim}
    image_dim = length(first(vertex_coordinates))
    patch = patch_type(Val(manifold_dim))
    signs = [Topology.id_to_position(patch, 0, v) for v in eachindex(vertex_coordinates)]

    # Factor of the multilinear shape function of a vertex along one axis.
    factor(s, x) = s == 1 ? x : 1 - x

    function mapping(x)
        image = zeros(image_dim)
        for (v, coordinates) in enumerate(vertex_coordinates)
            weight = prod(factor(signs[v][a], x[a]) for a in 1:manifold_dim)
            image .+= weight .* coordinates
        end
        return image_dim == 1 ? image[1] : SVector{image_dim, Float64}(image)
    end
    function dmapping(x)
        jacobian = zeros(image_dim, manifold_dim)
        for (v, coordinates) in enumerate(vertex_coordinates), a in 1:manifold_dim
            weight =
                signs[v][a] *
                prod(factor(signs[v][b], x[b]) for b in 1:manifold_dim if b != a; init=1.0)
            jacobian[:, a] .+= weight .* coordinates
        end
        return SMatrix{image_dim, manifold_dim, Float64}(jacobian)
    end

    return Geometry.Mapping((manifold_dim, image_dim), mapping, dmapping)
end

function create_geometry(mesh)
    manifold_dim = manifold_dim_from_patch_vertices(Val(length(first(mesh.vertex_lists))))
    topology = Topology.MeshTopology(
        Tuple(Tuple.(mesh.vertex_lists)), patch_type(Val(manifold_dim))
    )
    base_geometries = ntuple(length(mesh.vertex_lists)) do patch_id
        return Geometry.CartesianGeometry(
            map(n -> LinRange(0.0, 1.0, n + 1), mesh.num_elements[patch_id])
        )
    end
    mappings = ntuple(length(mesh.vertex_lists)) do patch_id
        return multilinear_mapping(
            [mesh.coordinates[v] for v in mesh.vertex_lists[patch_id]], Val(manifold_dim)
        )
    end

    return Geometry.MappedGeometry(base_geometries, mappings, topology)
end

# Maximally smooth B-spline space of the given degree on the unit box.
function patch_space(
    num_elements::NTuple{manifold_dim, Int}, degree::Int
) where {manifold_dim}
    return FunctionSpaces.create_bspline_space(
        ntuple(_ -> 0.0, manifold_dim),
        ntuple(_ -> 1.0, manifold_dim),
        num_elements,
        ntuple(_ -> degree, manifold_dim),
        ntuple(_ -> degree - 1, manifold_dim),
    )
end

function create_patch_spaces(mesh, degree)
    return [patch_space(mesh.num_elements[p], degree) for p in 1:length(mesh.vertex_lists)]
end

# Greville abscissae of the maximally smooth B-splines with `num_elements` elements. A
# B-spline function with coefficients given by a linear function evaluated at these points
# is that linear function.
function greville(num_elements::Int, degree::Int)
    knots = vcat(zeros(degree), range(0.0, 1.0; length=num_elements + 1), ones(degree))
    return [sum(knots[(i + 1):(i + degree)]) / degree for i in 1:(num_elements + degree)]
end

# Physical location of the local dof `local_dof` of patch `patch_id`.
function dof_location(mesh, degree, patch_id, local_dof)
    num_elements = mesh.num_elements[patch_id]
    manifold_dim = length(num_elements)
    patch = patch_type(Val(manifold_dim))

    # The first axis runs fastest.
    sizes = map(n -> n + degree, num_elements)
    multi_id = Tuple(CartesianIndices(sizes)[local_dof])
    xi = [greville(num_elements[a], degree)[multi_id[a]] for a in 1:manifold_dim]

    location = zeros(length(first(values(mesh.coordinates))))
    for (local_vertex, vertex) in enumerate(mesh.vertex_lists[patch_id])
        position = Topology.id_to_position(patch, 0, local_vertex)
        weight = prod(position[a] == 1 ? xi[a] : 1 - xi[a] for a in 1:manifold_dim)
        location .+= weight .* mesh.coordinates[vertex]
    end
    return location
end

# Physical location of every global dof of the space.
function global_dof_locations(space, mesh, degree)
    return map(1:FunctionSpaces.get_num_basis(space)) do global_dof
        patch_id, local_dof = first(space.global_to_local_dof_dict[global_dof])
        return dof_location(mesh, degree, patch_id, local_dof)
    end
end

############################################################################################
#                                          Checks                                          #
############################################################################################
# The core check of the dof matching. The physical dof locations are computed independently
# of C0Space from the vertex coordinates. If the matching is correct, then, for every global
# dof, all patch-local dofs that it is linked to sit at the same location, and different
# global dofs sit at different locations.
function check_dof_matching(space, mesh, degree)
    global_to_location = Dict{Int, Vector{Float64}}()
    location_to_global = Dict{Vector{Float64}, Int}()
    consistent = true
    for ((patch_id, local_dof), global_dof) in space.local_to_global_dof_dict
        location = round.(dof_location(mesh, degree, patch_id, local_dof); digits=10)
        # The same global dof should always sit at the same location, ...
        consistent &= get!(global_to_location, global_dof, location) == location
        # ... and the same location should always have the same global dof.
        consistent &= get!(location_to_global, location, global_dof) == global_dof
    end
    return consistent
end

# Every local dof of every patch must be linked to exactly one global dof, with the
# dictionaries and the partition consistent with each other.
function check_bookkeeping(space, patch_spaces)
    num_basis = FunctionSpaces.get_num_basis(space)
    ok = true
    for (patch_id, patch_space) in pairs(patch_spaces)
        patch_dofs = 1:FunctionSpaces.get_num_basis(patch_space)
        global_dofs = [space.local_to_global_dof_dict[(patch_id, i)] for i in patch_dofs]
        ok &= all(1 .<= global_dofs .<= num_basis)
        ok &= all(
            space.global_to_local_dof_dict[g][patch_id] == i for
            (i, g) in zip(patch_dofs, global_dofs)
        )
        # The partition of a patch contains all its dofs once.
        partition_dofs = reduce(vcat, FunctionSpaces.get_dof_partition(space)[patch_id])
        ok &= sort(partition_dofs) == sort(global_dofs)
    end
    # No global dof is left unused.
    ok &= sort(collect(keys(space.global_to_local_dof_dict))) == collect(1:num_basis)
    return ok
end

# The basis functions form a partition of unity on each element, with valid unique indices.
function check_partition_of_unity(space)
    manifold_dim = FunctionSpaces.get_manifold_dim(space)
    xi = Points.TensorProductPoints(ntuple(_ -> [0.0, 0.3, 0.7, 1.0], manifold_dim))
    ok = true
    for element_id in 1:FunctionSpaces.get_num_elements(space)
        evaluations = FunctionSpaces.evaluate(space, element_id, xi, 0)
        ok &= all(isapprox.(sum(evaluations[1][1][1]; dims=2), 1.0; atol=1e-12))
        # # ok &= allunique(indices)
        # ok &= all(1 .<= indices .<= FunctionSpaces.get_num_basis(space))
    end
    return ok
end

# A function in the space is continuous: where points of different patches coincide
# physically, they have the same value.
function check_continuity(space, geometry)
    manifold_dim = FunctionSpaces.get_manifold_dim(space)
    coefficients = [sin(1.3 * g) + 0.1 * g for g in 1:FunctionSpaces.get_num_basis(space)]
    xi = Points.TensorProductPoints(ntuple(_ -> [0.0, 0.5, 1.0], manifold_dim))

    seen = Dict{Vector{Float64}, Tuple{Int, Float64}}() # Location => (patch id, value).
    consistent = true
    num_coinciding_across_patches = 0
    for element_id in 1:FunctionSpaces.get_num_elements(space)
        patch_id = Geometry.get_patch_id(geometry, element_id)
        locations = Geometry.evaluate(geometry, element_id, xi)
        values = FunctionSpaces.evaluate(space, element_id, xi, 0, coefficients)[1][1][1]
        for (point, value) in enumerate(values)
            key = round.(locations[point, :]; digits=8)
            other_patch, other_value = get!(seen, key, (patch_id, value))
            consistent &= isapprox(value, other_value; atol=1e-12)
            num_coinciding_across_patches += other_patch != patch_id
        end
    end

    # Make sure that the check actually compared points across patches.
    return consistent && num_coinciding_across_patches > 0
end

# Functions that are linear in the physical coordinates are reproduced exactly (values and
# derivatives with respect to the element coordinates, which follow from the Jacobian of
# the geometry), when the coefficients are the function evaluated at the dof locations.
function check_linear_reproduction(space, geometry, mesh, degree)
    manifold_dim = FunctionSpaces.get_manifold_dim(space)
    image_dim = Geometry.get_image_dim(geometry)
    gradient = collect(1.0:image_dim)
    linear_function(x) = 0.5 + sum(gradient .* x)

    coefficients = linear_function.(global_dof_locations(space, mesh, degree))
    xi = Points.TensorProductPoints(ntuple(_ -> [0.0, 0.2, 0.5, 1.0], manifold_dim))
    ok = true
    for element_id in 1:FunctionSpaces.get_num_elements(space)
        locations = Geometry.evaluate(geometry, element_id, xi)
        jacobians = Geometry.jacobian(geometry, element_id, xi)
        evaluations = FunctionSpaces.evaluate(space, element_id, xi, 1, coefficients)

        expected_values = [linear_function(locations[i, :]) for i in axes(locations, 1)]
        ok &= op=approx_array(evaluations[1][1][1], expected_values)
        for axis in 1:manifold_dim
            expected_derivatives = [gradient' * jacobian[:, axis] for jacobian in jacobians]
            ok &= op=approx_array(evaluations[2][axis][1], expected_derivatives)
        end
    end
    return ok
end

############################################################################################
#                                      Vertex coordinates                                  #
############################################################################################
coordinates_1D = Dict(1 => [0.0], 2 => [1.0], 3 => [2.0], 4 => [3.0])

# Two unit squares next to each other.
coordinates_2D = Dict(
    1 => [0.0, 0.0],
    2 => [1.0, 0.0],
    3 => [1.0, 1.0],
    4 => [0.0, 1.0],
    5 => [2.0, 0.0],
    6 => [2.0, 1.0],
)

# Three unit squares around the origin.
coordinates_2D_vertex = Dict(
    1 => [0.0, 0.0],
    2 => [1.0, 0.0],
    3 => [1.0, 1.0],
    4 => [0.0, 1.0],
    5 => [-1.0, 1.0],
    6 => [-1.0, 0.0],
    7 => [-1.0, -1.0],
    8 => [0.0, -1.0],
)

# Two unit cubes next to each other, at x in [0, 1] and [1, 2].
coordinates_3D = Dict(
    1 => [0.0, 0.0, 0.0],
    2 => [1.0, 0.0, 0.0],
    3 => [1.0, 1.0, 0.0],
    4 => [0.0, 1.0, 0.0],
    5 => [0.0, 0.0, 1.0],
    6 => [1.0, 0.0, 1.0],
    7 => [1.0, 1.0, 1.0],
    8 => [0.0, 1.0, 1.0],
    9 => [2.0, 0.0, 0.0],
    10 => [2.0, 1.0, 0.0],
    11 => [2.0, 0.0, 1.0],
    12 => [2.0, 1.0, 1.0],
)
patch_3D_1 = (1, 2, 3, 4, 5, 6, 7, 8)

# In the tests below, the number of dofs per axis of a patch is the number of elements plus
# the degree, and the dofs on a shared edge or face are counted once.

############################################################################################
#                                           1D                                             #
############################################################################################
@testset "1D" begin
    @testset "Chain with reversed patch" begin
        mesh = (;
            vertex_lists=[(1, 2), (3, 2), (3, 4)],
            coordinates=coordinates_1D,
            num_elements=((2,), (3,), (4,)),
        )
        geometry = create_geometry(mesh)
        degrees = (1, 2, 3)
        patch_spaces = Dict(d => create_patch_spaces(mesh, d) for d in degrees)
        spaces = Dict(
            d => FunctionSpaces.C0Space(patch_spaces[d], geometry) for d in degrees
        )
        all_true = Dict(d => true for d in degrees)

        expected_num_basis = Dict(d => (2 + d) + (3 + d) + (4 + d) - 2 for d in degrees)
        @test @expected expected_num_basis d -> FunctionSpaces.get_num_basis(spaces[d])
        @test @expected Dict(d => 9 for d in degrees) d ->
            FunctionSpaces.get_num_elements(spaces[d])
        @test @expected Dict(d => [2, 3, 4] for d in degrees) d ->
            FunctionSpaces.get_num_elements_per_patch(spaces[d])

        @test @expected all_true d -> check_bookkeeping(spaces[d], patch_spaces[d])
        @test @expected all_true d -> check_dof_matching(spaces[d], mesh, d)
        @test @expected all_true d -> check_partition_of_unity(spaces[d])
        @test @expected all_true d -> check_continuity(spaces[d], geometry)
        @test @expected all_true d ->
            check_linear_reproduction(spaces[d], geometry, mesh, d)

        # The vertices shared by the patches share their dof: the last dof of patch 1 is the
        # last dof of patch 2 (which is reversed), and the first dofs of patches 2 and 3 are
        # the same.
        dof(d, patch_id, local_dof) =
            spaces[d].local_to_global_dof_dict[(patch_id, local_dof)]
        last_dof(d, patch_id) = FunctionSpaces.get_num_basis(patch_spaces[d][patch_id])
        @test @expected all_true d -> dof(d, 1, last_dof(d, 1)) == dof(d, 2, last_dof(d, 2))
        @test @expected all_true d -> dof(d, 2, 1) == dof(d, 3, 1)
    end
end

############################################################################################
#                                           2D                                             #
############################################################################################
@testset "2D" begin
    @testset "Aligned patches" begin
        mesh = (;
            vertex_lists=[(1, 2, 3, 4), (2, 5, 6, 3)],
            coordinates=coordinates_2D,
            num_elements=((3, 4), (2, 4)),
        )
        geometry = create_geometry(mesh)
        degrees = (1, 2, 3)
        patch_spaces = Dict(d => create_patch_spaces(mesh, d) for d in degrees)
        spaces = Dict(
            d => FunctionSpaces.C0Space(patch_spaces[d], geometry) for d in degrees
        )
        all_true = Dict(d => true for d in degrees)

        expected_num_basis = Dict(
            d => (3 + d) * (4 + d) + (2 + d) * (4 + d) - (4 + d) for d in degrees
        )
        @test @expected expected_num_basis d -> FunctionSpaces.get_num_basis(spaces[d])
        @test @expected Dict(d => 20 for d in degrees) d ->
            FunctionSpaces.get_num_elements(spaces[d])
        @test @expected Dict(d => [12, 8] for d in degrees) d ->
            FunctionSpaces.get_num_elements_per_patch(spaces[d])

        @test @expected all_true d -> check_bookkeeping(spaces[d], patch_spaces[d])
        @test @expected all_true d -> check_dof_matching(spaces[d], mesh, d)
        @test @expected all_true d -> check_partition_of_unity(spaces[d])
        @test @expected all_true d -> check_continuity(spaces[d], geometry)
        @test @expected all_true d ->
            check_linear_reproduction(spaces[d], geometry, mesh, d)
    end

    @testset "Flipped edge" begin
        # Patch 2 is rotated by 90 degrees, so that it traverses the shared edge in the
        # opposite direction: its first axis points down, its second axis to the right.
        mesh = (;
            vertex_lists=[(1, 2, 3, 4), (3, 2, 5, 6)],
            coordinates=coordinates_2D,
            num_elements=((3, 4), (4, 2)),
        )
        geometry = create_geometry(mesh)
        degrees = (1, 2, 3)
        patch_spaces = Dict(d => create_patch_spaces(mesh, d) for d in degrees)
        spaces = Dict(
            d => FunctionSpaces.C0Space(patch_spaces[d], geometry) for d in degrees
        )
        all_true = Dict(d => true for d in degrees)

        expected_num_basis = Dict(
            d => (3 + d) * (4 + d) + (4 + d) * (2 + d) - (4 + d) for d in degrees
        )
        @test @expected expected_num_basis d -> FunctionSpaces.get_num_basis(spaces[d])
        @test @expected Dict(d => 20 for d in degrees) d ->
            FunctionSpaces.get_num_elements(spaces[d])
        @test @expected Dict(d => [12, 8] for d in degrees) d ->
            FunctionSpaces.get_num_elements_per_patch(spaces[d])

        @test @expected all_true d -> check_bookkeeping(spaces[d], patch_spaces[d])
        @test @expected all_true d -> check_dof_matching(spaces[d], mesh, d)
        @test @expected all_true d -> check_partition_of_unity(spaces[d])
        @test @expected all_true d -> check_continuity(spaces[d], geometry)
        @test @expected all_true d ->
            check_linear_reproduction(spaces[d], geometry, mesh, d)

        # The dofs of the shared edge are in opposite order in the two patches. Local edge 2
        # of patch 1 and local edge 3 of patch 2 are the shared edge, and they have
        # (4 + d) - 2 dofs that are interior to the edge.
        edge_dofs_patch_1(d) = FunctionSpaces.get_dofs(spaces[d], 1, 1, 2)
        edge_dofs_patch_2(d) = FunctionSpaces.get_dofs(spaces[d], 2, 1, 3)
        @test @expected Dict(d => 4 + d - 2 for d in degrees) d ->
            length(edge_dofs_patch_1(d))
        @test @expected Dict(d => reverse(edge_dofs_patch_2(d)) for d in degrees) d ->
            edge_dofs_patch_1(d)

        # The vertices at the ends of the edge are matched as well: vertex 2 of patch 1 is
        # vertex 2 of patch 2, vertex 3 of patch 1 is vertex 1 of patch 2.
        vertex_dofs(d, patch_id, vertex_id) =
            FunctionSpaces.get_dofs(spaces[d], patch_id, 0, vertex_id)
        @test @expected Dict(d => vertex_dofs(d, 1, 2) for d in degrees) d ->
            vertex_dofs(d, 2, 2)
        @test @expected Dict(d => vertex_dofs(d, 1, 3) for d in degrees) d ->
            vertex_dofs(d, 2, 1)
    end

    @testset "Mirrored patch" begin
        # Patch 2 has opposite orientation, but still shares the same edge.
        mesh = (;
            vertex_lists=[(1, 2, 3, 4), (3, 6, 5, 2)],
            coordinates=coordinates_2D,
            num_elements=((3, 4), (2, 4)),
        )
        geometry = create_geometry(mesh)
        degrees = (1, 2)
        patch_spaces = Dict(d => create_patch_spaces(mesh, d) for d in degrees)
        spaces = Dict(
            d => FunctionSpaces.C0Space(patch_spaces[d], geometry) for d in degrees
        )
        all_true = Dict(d => true for d in degrees)

        expected_num_basis = Dict(
            d => (3 + d) * (4 + d) + (2 + d) * (4 + d) - (4 + d) for d in degrees
        )
        @test @expected expected_num_basis d -> FunctionSpaces.get_num_basis(spaces[d])
        @test @expected all_true d -> check_bookkeeping(spaces[d], patch_spaces[d])
        @test @expected all_true d -> check_dof_matching(spaces[d], mesh, d)
        @test @expected all_true d -> check_partition_of_unity(spaces[d])
        @test @expected all_true d -> check_continuity(spaces[d], geometry)
        @test @expected all_true d ->
            check_linear_reproduction(spaces[d], geometry, mesh, d)
    end

    # Patches 1 and 2 share edge (1, 4), patches 2 and 3 share edge (1, 6), and all patches
    # share vertex 1. Each patch is oriented differently in the three variants.
    @testset "Three patches around a vertex" begin
        mesh = (;
            vertex_lists=[(1, 2, 3, 4), (1, 4, 5, 6), (1, 6, 7, 8)],
            coordinates=coordinates_2D_vertex,
            num_elements=((3, 3), (3, 3), (3, 3)),
        )
        geometry = create_geometry(mesh)
        degrees = (1, 2, 3)
        patch_spaces = Dict(d => create_patch_spaces(mesh, d) for d in degrees)
        spaces = Dict(
            d => FunctionSpaces.C0Space(patch_spaces[d], geometry) for d in degrees
        )
        all_true = Dict(d => true for d in degrees)

        expected_num_basis = Dict(d => 3 * (3 + d)^2 - 2 * (3 + d) for d in degrees)
        @test @expected expected_num_basis d -> FunctionSpaces.get_num_basis(spaces[d])
        @test @expected Dict(d => [9, 9, 9] for d in degrees) d ->
            FunctionSpaces.get_num_elements_per_patch(spaces[d])
        @test @expected all_true d -> check_bookkeeping(spaces[d], patch_spaces[d])
        @test @expected all_true d -> check_dof_matching(spaces[d], mesh, d)
        @test @expected all_true d -> check_partition_of_unity(spaces[d])
        @test @expected all_true d -> check_continuity(spaces[d], geometry)
        @test @expected all_true d ->
            check_linear_reproduction(spaces[d], geometry, mesh, d)
    end

    @testset "Three patches around a vertex, rotated" begin
        mesh = (;
            vertex_lists=[(2, 3, 4, 1), (4, 1, 6, 5), (7, 8, 1, 6)],
            coordinates=coordinates_2D_vertex,
            num_elements=((3, 3), (3, 3), (3, 3)),
        )
        geometry = create_geometry(mesh)
        degrees = (1, 2, 3)
        patch_spaces = Dict(d => create_patch_spaces(mesh, d) for d in degrees)
        spaces = Dict(
            d => FunctionSpaces.C0Space(patch_spaces[d], geometry) for d in degrees
        )
        all_true = Dict(d => true for d in degrees)

        expected_num_basis = Dict(d => 3 * (3 + d)^2 - 2 * (3 + d) for d in degrees)
        @test @expected expected_num_basis d -> FunctionSpaces.get_num_basis(spaces[d])
        @test @expected all_true d -> check_bookkeeping(spaces[d], patch_spaces[d])
        @test @expected all_true d -> check_dof_matching(spaces[d], mesh, d)
        @test @expected all_true d -> check_partition_of_unity(spaces[d])
        @test @expected all_true d -> check_continuity(spaces[d], geometry)
        @test @expected all_true d ->
            check_linear_reproduction(spaces[d], geometry, mesh, d)
    end

    @testset "Three patches around a vertex, mirrored" begin
        mesh = (;
            vertex_lists=[(1, 4, 3, 2), (6, 5, 4, 1), (8, 1, 6, 7)],
            coordinates=coordinates_2D_vertex,
            num_elements=((3, 3), (3, 3), (3, 3)),
        )
        geometry = create_geometry(mesh)
        degrees = (1, 2, 3)
        patch_spaces = Dict(d => create_patch_spaces(mesh, d) for d in degrees)
        spaces = Dict(
            d => FunctionSpaces.C0Space(patch_spaces[d], geometry) for d in degrees
        )
        all_true = Dict(d => true for d in degrees)

        expected_num_basis = Dict(d => 3 * (3 + d)^2 - 2 * (3 + d) for d in degrees)
        @test @expected expected_num_basis d -> FunctionSpaces.get_num_basis(spaces[d])
        @test @expected all_true d -> check_bookkeeping(spaces[d], patch_spaces[d])
        @test @expected all_true d -> check_dof_matching(spaces[d], mesh, d)
        @test @expected all_true d -> check_partition_of_unity(spaces[d])
        @test @expected all_true d -> check_continuity(spaces[d], geometry)
        @test @expected all_true d ->
            check_linear_reproduction(spaces[d], geometry, mesh, d)
    end

    @testset "Mismatching spaces" begin
        mesh = (;
            vertex_lists=[(1, 2, 3, 4), (2, 5, 6, 3)],
            coordinates=coordinates_2D,
            num_elements=((3, 4), (2, 4)),
        )
        geometry = create_geometry(mesh)
        # Different number of elements on the shared edge.
        @test_throws ArgumentError FunctionSpaces.C0Space(
            [patch_space((3, 4), 2), patch_space((2, 3), 2)], geometry
        )
        # Different degree on the shared edge.
        @test_throws ArgumentError FunctionSpaces.C0Space(
            [patch_space((3, 4), 2), patch_space((2, 4), 3)], geometry
        )
    end
end

############################################################################################
#                                           3D                                             #
############################################################################################
@testset "3D" begin
    @testset "Aligned" begin
        mesh = (;
            vertex_lists=[patch_3D_1, (2, 9, 10, 3, 6, 11, 12, 7)],
            coordinates=coordinates_3D,
            num_elements=((2, 3, 4), (3, 3, 4)),
        )
        geometry = create_geometry(mesh)
        degrees = (1, 2)
        patch_spaces = Dict(d => create_patch_spaces(mesh, d) for d in degrees)
        spaces = Dict(
            d => FunctionSpaces.C0Space(patch_spaces[d], geometry) for d in degrees
        )
        all_true = Dict(d => true for d in degrees)

        expected_num_basis = Dict(
            d =>
                (2 + d) * (3 + d) * (4 + d) + (3 + d) * (3 + d) * (4 + d) -
                (3 + d) * (4 + d) for d in degrees
        )
        @test @expected expected_num_basis d -> FunctionSpaces.get_num_basis(spaces[d])
        @test @expected Dict(d => 24 + 36 for d in degrees) d ->
            FunctionSpaces.get_num_elements(spaces[d])
        @test @expected all_true d -> check_bookkeeping(spaces[d], patch_spaces[d])
        @test @expected all_true d -> check_dof_matching(spaces[d], mesh, d)
        @test @expected all_true d -> check_partition_of_unity(spaces[d])
        @test @expected all_true d -> check_continuity(spaces[d], geometry)
        @test @expected all_true d ->
            check_linear_reproduction(spaces[d], geometry, mesh, d)
    end

    @testset "Rotated face" begin
        # First axis of patch 2 along y, second along z, third along x: the shared face is
        # rotated with respect to patch 1.
        mesh = (;
            vertex_lists=[patch_3D_1, (2, 3, 7, 6, 9, 10, 12, 11)],
            coordinates=coordinates_3D,
            num_elements=((2, 3, 4), (3, 4, 2)),
        )
        geometry = create_geometry(mesh)
        degrees = (1, 2)
        patch_spaces = Dict(d => create_patch_spaces(mesh, d) for d in degrees)
        spaces = Dict(
            d => FunctionSpaces.C0Space(patch_spaces[d], geometry) for d in degrees
        )
        all_true = Dict(d => true for d in degrees)

        expected_num_basis = Dict(
            d =>
                (2 + d) * (3 + d) * (4 + d) + (3 + d) * (4 + d) * (2 + d) -
                (3 + d) * (4 + d) for d in degrees
        )
        @test @expected expected_num_basis d -> FunctionSpaces.get_num_basis(spaces[d])
        @test @expected all_true d -> check_bookkeeping(spaces[d], patch_spaces[d])
        @test @expected all_true d -> check_dof_matching(spaces[d], mesh, d)
        @test @expected all_true d -> check_partition_of_unity(spaces[d])
        @test @expected all_true d -> check_continuity(spaces[d], geometry)
        @test @expected all_true d ->
            check_linear_reproduction(spaces[d], geometry, mesh, d)
    end

    @testset "Transposed face" begin
        # First axis of patch 2 along z, second along y, third along x: the shared face is
        # transposed with respect to patch 1.
        mesh = (;
            vertex_lists=[patch_3D_1, (2, 6, 7, 3, 9, 11, 12, 10)],
            coordinates=coordinates_3D,
            num_elements=((2, 3, 4), (4, 3, 2)),
        )
        geometry = create_geometry(mesh)
        degrees = (1, 2, 3)
        patch_spaces = Dict(d => create_patch_spaces(mesh, d) for d in degrees)
        spaces = Dict(
            d => FunctionSpaces.C0Space(patch_spaces[d], geometry) for d in degrees
        )
        all_true = Dict(d => true for d in degrees)

        expected_num_basis = Dict(
            d =>
                (2 + d) * (3 + d) * (4 + d) + (4 + d) * (3 + d) * (2 + d) -
                (3 + d) * (4 + d) for d in degrees
        )
        @test @expected expected_num_basis d -> FunctionSpaces.get_num_basis(spaces[d])
        @test @expected all_true d -> check_bookkeeping(spaces[d], patch_spaces[d])
        @test @expected all_true d -> check_dof_matching(spaces[d], mesh, d)
        @test @expected all_true d -> check_partition_of_unity(spaces[d])
        @test @expected all_true d -> check_continuity(spaces[d], geometry)
        @test @expected all_true d ->
            check_linear_reproduction(spaces[d], geometry, mesh, d)
    end

    @testset "Flipped axis" begin
        # Same as the aligned case, but with the y axis of patch 2 reversed (the patch is
        # mirrored, which is fine topologically).
        mesh = (;
            vertex_lists=[patch_3D_1, (3, 10, 9, 2, 7, 12, 11, 6)],
            coordinates=coordinates_3D,
            num_elements=((2, 3, 4), (3, 3, 4)),
        )
        geometry = create_geometry(mesh)
        degrees = (1, 2)
        patch_spaces = Dict(d => create_patch_spaces(mesh, d) for d in degrees)
        spaces = Dict(
            d => FunctionSpaces.C0Space(patch_spaces[d], geometry) for d in degrees
        )
        all_true = Dict(d => true for d in degrees)

        expected_num_basis = Dict(
            d =>
                (2 + d) * (3 + d) * (4 + d) + (3 + d) * (3 + d) * (4 + d) -
                (3 + d) * (4 + d) for d in degrees
        )
        @test @expected expected_num_basis d -> FunctionSpaces.get_num_basis(spaces[d])
        @test @expected all_true d -> check_bookkeeping(spaces[d], patch_spaces[d])
        @test @expected all_true d -> check_dof_matching(spaces[d], mesh, d)
        @test @expected all_true d -> check_partition_of_unity(spaces[d])
        @test @expected all_true d -> check_continuity(spaces[d], geometry)
        @test @expected all_true d ->
            check_linear_reproduction(spaces[d], geometry, mesh, d)
    end

    @testset "Mismatching spaces" begin
        mesh = (;
            vertex_lists=[patch_3D_1, (2, 3, 7, 6, 9, 10, 12, 11)],
            coordinates=coordinates_3D,
            num_elements=((2, 3, 4), (3, 4, 2)),
        )
        geometry = create_geometry(mesh)
        # Patch 2 has its elements in (y, z, x), so (3, 4, 2) matches (x, y, z) = (2, 3, 4)
        # on the face, while (3, 5, 2) does not.
        @test_throws ArgumentError FunctionSpaces.C0Space(
            [patch_space((2, 3, 4), 2), patch_space((3, 5, 2), 2)], geometry
        )
        # Sizes that would match only if the face were not rotated.
        @test_throws ArgumentError FunctionSpaces.C0Space(
            [patch_space((2, 3, 4), 2), patch_space((4, 3, 2), 2)], geometry
        )
    end
end

############################################################################################
#                                        Evaluation                                        #
############################################################################################
@testset "Evaluation" begin
    @testset "2D flipped edge" begin
        mesh = (;
            vertex_lists=[(1, 2, 3, 4), (3, 2, 5, 6)],
            coordinates=coordinates_2D,
            num_elements=((3, 4), (4, 2)),
        )
        geometry = create_geometry(mesh)
        degrees = (1, 2, 3)
        patch_spaces = Dict(d => create_patch_spaces(mesh, d) for d in degrees)
        spaces = Dict(
            d => FunctionSpaces.C0Space(patch_spaces[d], geometry) for d in degrees
        )
        num_elements = FunctionSpaces.get_num_elements(spaces[1])
        xi = Points.TensorProductPoints(([0.0, 0.25, 0.5, 1.0], [0.0, 0.3, 1.0]))

        # The function f(x, y) = 2x - 3y + 1 is in the space. Its coefficients are its values
        # at the dof locations, and its derivatives follow from the chain rule.
        f(x) = 2.0 * x[1] - 3.0 * x[2] + 1.0
        coefficients = Dict(
            d => f.(global_dof_locations(spaces[d], mesh, d)) for d in degrees
        )
        keys_de = [(d, e) for d in degrees for e in 1:num_elements]

        locations = Dict(e => Geometry.evaluate(geometry, e, xi) for e in 1:num_elements)
        expected_values = Dict(
            (d, e) => [f(locations[e][i, :]) for i in axes(locations[e], 1)] for
            (d, e) in keys_de
        )
        @test @expected expected_values k ->
            FunctionSpaces.evaluate(spaces[k[1]], k[2], xi, 0, coefficients[k[1]])[1][1][1] op=approx_array

        # Derivatives with respect to the element coordinates: grad(f) . dx/dxi_axis.
        jacobians = Dict(e => Geometry.jacobian(geometry, e, xi) for e in 1:num_elements)
        for axis in 1:2
            expected_derivatives = Dict(
                (d, e) => [[2.0, -3.0]' * J[:, axis] for J in jacobians[e]] for
                (d, e) in keys_de
            )
            @test @expected expected_derivatives k ->
                FunctionSpaces.evaluate(spaces[k[1]], k[2], xi, 1, coefficients[k[1]])[2][axis][1] op=approx_array
        end

        # Evaluating with coefficients is the same as combining the basis functions.
        coefficients_random = Dict(
            d => [cos(0.7 * g) for g in 1:FunctionSpaces.get_num_basis(spaces[d])] for
            d in degrees
        )
        function evaluate_by_hand(k)
            d, e = k
            evaluations = FunctionSpaces.evaluate(spaces[d], e, xi, 0)
            indices = FunctionSpaces.get_basis_indices(spaces[d], e)
            return evaluations[1][1][1] * coefficients_random[d][indices]
        end
        expected_combined = Dict(
            k => FunctionSpaces.evaluate(
                spaces[k[1]], k[2], xi, 0, coefficients_random[k[1]]
            )[1][1][1] for k in keys_de
        )
        @test @expected expected_combined evaluate_by_hand op=approx_array

        # The basis functions are non-negative, and the derivatives of a partition of unity
        # sum to zero.
        function basis_properties(k)
            d, e = k
            evaluations = FunctionSpaces.evaluate(spaces[d], e, xi, 1)
            return all(evaluations[1][1][1] .>= -1e-14) &&
                   all(isapprox.(sum(evaluations[2][1][1]; dims=2), 0.0; atol=1e-12)) &&
                   all(isapprox.(sum(evaluations[2][2][1]; dims=2), 0.0; atol=1e-12))
        end
        @test @expected Dict(k => true for k in keys_de) basis_properties

        # Every element has (degree + 1)^2 non-zero basis functions, and a basis function of
        # a shared edge is non-zero on elements of both patches.
        expected_basis_per_element = Dict((d, e) => (d + 1)^2 for (d, e) in keys_de)
        @test @expected expected_basis_per_element k ->
            length(FunctionSpaces.get_basis_indices(spaces[k[1]], k[2]))
        shared_dofs(d) = FunctionSpaces.get_dofs(spaces[d], 1, 1, 2)
        function support_patches(k)
            d, basis_id = k
            support = FunctionSpaces.get_support(spaces[d], basis_id)
            return sort(unique(Geometry.get_patch_id.(Ref(geometry), support)))
        end
        @test @expected Dict(
            (d, basis_id) => [1, 2] for d in degrees for basis_id in shared_dofs(d)
        ) support_patches
    end

    @testset "3D transposed face" begin
        mesh = (;
            vertex_lists=[patch_3D_1, (2, 6, 7, 3, 9, 11, 12, 10)],
            coordinates=coordinates_3D,
            num_elements=((2, 3, 4), (4, 3, 2)),
        )
        geometry = create_geometry(mesh)
        degree = 2
        patch_spaces = create_patch_spaces(mesh, degree)
        space = FunctionSpaces.C0Space(patch_spaces, geometry)
        num_elements = FunctionSpaces.get_num_elements(space)
        xi = Points.TensorProductPoints(([0.0, 0.5, 1.0], [0.0, 1.0], [0.25, 0.75]))

        # The function f(x, y, z) = x - 2y + 4z is in the space.
        f(x) = x[1] - 2.0 * x[2] + 4.0 * x[3]
        coefficients = f.(global_dof_locations(space, mesh, degree))

        locations = Dict(e => Geometry.evaluate(geometry, e, xi) for e in 1:num_elements)
        expected_values = Dict(
            e => [f(locations[e][i, :]) for i in axes(locations[e], 1)] for
            e in 1:num_elements
        )
        @test @expected expected_values e ->
            FunctionSpaces.evaluate(space, e, xi, 0, coefficients)[1][1][1] op=approx_array

        # The shared face is face 2 of patch 1 and face 5 of patch 2. Both patches use the
        # same global dofs on it, but in a different order, as the face is transposed.
        face_dofs_patch_1 = FunctionSpaces.get_dofs(space, 1, 2, 2)
        face_dofs_patch_2 = FunctionSpaces.get_dofs(space, 2, 2, 5)
        @test length(face_dofs_patch_1) ==
            (3 + degree) * (4 + degree) - 2 * (3 + degree) - 2 * (4 + degree) + 4
        @test sort(face_dofs_patch_1) == sort(face_dofs_patch_2)
        @test face_dofs_patch_1 != face_dofs_patch_2 # Transposed, so in different order.
    end
end

############################################################################################
#                                  Space interface (2D)                                    #
############################################################################################
@testset "Space interface" begin
    mesh = (;
        vertex_lists=[(1, 2, 3, 4), (3, 2, 5, 6)],
        coordinates=coordinates_2D,
        num_elements=((3, 4), (4, 2)),
    )
    geometry = create_geometry(mesh)
    degree = 2
    patch_spaces = create_patch_spaces(mesh, degree)
    space = FunctionSpaces.C0Space(patch_spaces, geometry)

    @test FunctionSpaces.get_patch_spaces(space) === patch_spaces
    @test FunctionSpaces.get_manifold_dim(space) == 2
    @test FunctionSpaces.get_num_components(space) == 1
    @test FunctionSpaces.get_num_patches(space) == 2
    @test FunctionSpaces.get_geometry(space) === geometry
    @test FunctionSpaces.get_max_local_dim(space) == 9

    # Element lookups are forwarded to the patch spaces (patch 2 starts at element 13).
    expected_element_lengths = Dict(
        1 => FunctionSpaces.get_element_lengths(patch_spaces[1], 1),
        12 => FunctionSpaces.get_element_lengths(patch_spaces[1], 12),
        13 => FunctionSpaces.get_element_lengths(patch_spaces[2], 1),
        17 => FunctionSpaces.get_element_lengths(patch_spaces[2], 5),
    )
    @test @expected expected_element_lengths e ->
        FunctionSpaces.get_element_lengths(space, e)
    expected_element_vertices = Dict(
        1 => FunctionSpaces.get_element_vertices(patch_spaces[1], 1),
        13 => FunctionSpaces.get_element_vertices(patch_spaces[2], 1),
        17 => FunctionSpaces.get_element_vertices(patch_spaces[2], 5),
    )
    @test @expected expected_element_vertices e ->
        FunctionSpaces.get_element_vertices(space, e)

    # The basis functions are those of the patch spaces, with global indices.
    xi = Points.TensorProductPoints(([0.0, 0.5, 1.0], [0.0, 1.0]))
    patch_and_local_element = Dict(4 => (1, 4), 13 => (2, 1), 15 => (2, 3))
    expected_evaluations = Dict(
        e => FunctionSpaces.evaluate(patch_spaces[p], l, xi, 1) for
        (e, (p, l)) in patch_and_local_element
    )
    @test @expected expected_evaluations e -> FunctionSpaces.evaluate(space, e, xi, 1) op=(
        a, b
    ) -> a == b
    expected_indices = Dict(
        e => [
            space.local_to_global_dof_dict[(p, i)] for
            i in FunctionSpaces.get_basis_indices(patch_spaces[p], l)
        ] for (e, (p, l)) in patch_and_local_element
    )
    @test @expected expected_indices e -> FunctionSpaces.get_basis_indices(space, e)

    # The support of a basis function on the shared edge spans both patches, in global
    # element ids, and it contains exactly the elements that use it.
    shared_dof = FunctionSpaces.get_dofs(space, 1, 1, 2)[1]
    support = FunctionSpaces.get_support(space, shared_dof)
    @test issorted(support)
    @test any(<=(12), support) && any(>(12), support)
    expected_in_support = Dict(
        e => (e in support) for e in 1:FunctionSpaces.get_num_elements(space)
    )
    @test @expected expected_in_support e ->
        shared_dof in FunctionSpaces.get_basis_indices(space, e)

    # An interior basis function lives in a single patch.
    interior_dof = FunctionSpaces.get_interior_dofs(space, 1)[1]
    @test all(<=(12), FunctionSpaces.get_support(space, interior_dof))

    # get_support does not modify the patch spaces (regression: aliasing).
    local_support = copy(FunctionSpaces.get_support(patch_spaces[2], 3))
    FunctionSpaces.get_support(space, space.local_to_global_dof_dict[(2, 3)])
    @test FunctionSpaces.get_support(patch_spaces[2], 3) == local_support

    # Boundary dofs: all dofs except the interior dofs and those interior to the shared edge.
    boundary_dofs = FunctionSpaces.get_boundary_dofs(space)
    @test allunique(boundary_dofs)
    @test length(boundary_dofs) ==
        FunctionSpaces.get_num_basis(space) -
          length(FunctionSpaces.get_interior_dofs(space)) - (4 + degree - 2)
end

end
