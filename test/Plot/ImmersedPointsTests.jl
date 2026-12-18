module ImmersedPointsTests

using Mantis

using LinearAlgebra
using Test

const radius = 0.8

# Measure of the exported cells. Lagrange cells are measured by their bounding box, which is
# exact for the axis-aligned Cartesian geometries used here.
function exported_measure(
    geometry::Geometry.AbstractGeometry{manifold_dim}, global_points
) where {manifold_dim}
    simplex_type = Plot.simplex_cell_type(Val(manifold_dim))
    measure = 0.0
    for base_id in 1:Plot.get_num_base_elements(global_points)
        element_id = Plot.get_element_id(global_points, base_id)
        for subcells in Plot.get_element_blocks(global_points, base_id)
            iszero(Plot.get_num_vertices(subcells)) && continue
            x = Geometry.evaluate(geometry, element_id, Plot.get_points(subcells))[
                Plot.get_vertex_order(subcells), :,
            ]
            for (cell_type, connectivity) in Plot.get_cells(subcells)
                vertices = x[connectivity, :]
                if cell_type == simplex_type
                    edges = vertices[2:end, :] .- vertices[1:1, :]
                    measure += abs(det(edges)) / factorial(manifold_dim)
                else
                    measure += prod(maximum(vertices; dims=1) .- minimum(vertices; dims=1))
                end
            end
        end
    end

    return measure
end

# Largest level set value at the vertices of the clipped (simplex) cells.
function max_simplex_level_set(
    geometry::Geometry.AbstractGeometry{manifold_dim}, global_points, level_set
) where {manifold_dim}
    simplex_type = Plot.simplex_cell_type(Val(manifold_dim))
    max_value = -Inf
    num_boundary_vertices = 0
    for base_id in 1:Plot.get_num_base_elements(global_points)
        Plot.is_cut(global_points, base_id) || continue
        element_id = Plot.get_element_id(global_points, base_id)
        for subcells in Plot.get_element_blocks(global_points, base_id)
            iszero(Plot.get_num_vertices(subcells)) && continue
            x = Geometry.evaluate(geometry, element_id, Plot.get_points(subcells))
            for (cell_type, connectivity) in Plot.get_cells(subcells)
                cell_type == simplex_type || continue
                for vertex in connectivity
                    value = level_set(Tuple(x[vertex, :]))
                    max_value = max(max_value, value)
                    num_boundary_vertices += abs(value) < 1e-10
                end
            end
        end
    end

    return max_value, num_boundary_vertices
end

function test_immersed_points(background_geometry, level_set, exact_measure)
    active_elements, cut_elements = Geometry.element_identification(
        background_geometry, level_set
    )
    errors = map((1, 2, 4)) do n_subcells
        global_points = Plot.ImmersedPoints(
            background_geometry,
            active_elements,
            cut_elements,
            level_set;
            n_subcells=n_subcells,
            degree=2,
        )
        max_value, num_boundary_vertices = max_simplex_level_set(
            background_geometry, global_points, level_set
        )
        @test max_value < 1e-10
        @test num_boundary_vertices > 0

        return abs(exported_measure(background_geometry, global_points) - exact_measure)
    end
    @test issorted(errors; rev=true)
    # The boundary is piecewise linear, so the error decreases quadratically.
    @test errors[3] < errors[1] / 8

    return errors
end

@testset "1D interval" begin
    background_geometry = Geometry.create_cartesian_box((-1.0,), (2.0,), (7,))
    level_set(x) = abs(x[1]) - radius
    active_elements, cut_elements = Geometry.element_identification(
        background_geometry, level_set
    )
    global_points = Plot.ImmersedPoints(
        background_geometry, active_elements, cut_elements, level_set; n_subcells=3
    )
    # The boundary vertices are exact, so the length is exact.
    @test exported_measure(background_geometry, global_points) ≈ 2 * radius atol = 1e-12
end

@testset "2D disc" begin
    background_geometry = Geometry.create_cartesian_box((-1.0, -1.0), (2.0, 2.0), (20, 20))
    level_set(x) = x[1]^2 + x[2]^2 - radius^2
    errors = test_immersed_points(background_geometry, level_set, π * radius^2)
    @test errors[3] < 1e-3

    # Non-cut elements are plotted as for the standard points.
    active_elements, cut_elements = Geometry.element_identification(
        background_geometry, level_set
    )
    global_points = Plot.ImmersedPoints(
        background_geometry, active_elements, cut_elements, level_set; n_subcells=2
    )
    base_id = findfirst(!, cut_elements)
    @test length(collect(Plot.get_element_blocks(global_points, base_id))) == 4
    # Only the active elements are plotted.
    @test Plot.get_num_base_elements(global_points) == length(active_elements)
    @test Plot.get_element_id(global_points, base_id) == active_elements[base_id]
end

@testset "3D ball" begin
    background_geometry = Geometry.create_cartesian_box(
        (-1.0, -1.0, -1.0), (2.0, 2.0, 2.0), (10, 10, 10)
    )
    level_set(x) = x[1]^2 + x[2]^2 + x[3]^2 - radius^2
    errors = test_immersed_points(background_geometry, level_set, 4 / 3 * π * radius^3)
    @test errors[3] < 1e-2
end

@testset "Export" begin
    output_directory_tree = [
        dirname(dirname(pathof(Mantis))), "test", "data", "output", "Plot"
    ]
    background_geometry = Geometry.create_cartesian_box((-1.0, -1.0), (2.0, 2.0), (10, 10))
    level_set(x) = x[1]^2 + x[2]^2 - radius^2
    active_elements, cut_elements = Geometry.element_identification(
        background_geometry, level_set
    )
    global_points = Plot.ImmersedPoints(
        background_geometry,
        active_elements,
        cut_elements,
        level_set;
        n_subcells=2,
        degree=2,
    )
    @test_nowarn Plot.export_geometry_to_vtk(
        background_geometry,
        global_points,
        "immersed_disc";
        output_directory_tree=output_directory_tree,
    )
    form = Forms.AnalyticalFormField(
        0, x -> [x[:, 1] .* x[:, 2]], background_geometry, "xy"
    )
    @test_nowarn Plot.export_form_fields_to_vtk(
        (form,), global_points, "immersed_disc"; output_directory_tree=output_directory_tree
    )
end

end
