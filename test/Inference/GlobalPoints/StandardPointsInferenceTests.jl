module StandardPointsInferenceTests

include("GlobalPointsInferenceTestSetup.jl")

for setup in setups
    dim = Val(setup.manifold_dim)
    num_elements = Geometry.get_num_elements(setup.geometry)
    standard_points = setup.standard_points
    element_id = setup.non_cut_element_id

    # Construction
    @test_opt Plot.StandardPoints(dim, num_elements, n_subcells, degree)
    @test_opt Plot.node_ordering(dim, degree)
    @test_opt Plot.lagrange_cell_type(dim)
    @test_opt Plot.simplex_cell_type(dim)

    # Interface
    @test_opt Plot.get_num_subcells(standard_points)
    @test_opt Plot.get_plot_degree(standard_points)
    @test_opt Plot.get_num_base_elements(standard_points)
    @test_opt Plot.get_element_id(standard_points, element_id)
    @test_opt Plot.is_cut(standard_points, element_id)
    @test_opt Plot.get_element_blocks(standard_points, element_id)
    # The cells are generated lazily, so also check the body of the generator.
    @test_opt first(Plot.get_element_blocks(standard_points, element_id))

    # CellBlock
    block = first(Plot.get_element_blocks(standard_points, element_id))
    @test_opt Plot.get_points(block)
    @test_opt Plot.get_vertex_order(block)
    @test_opt Plot.get_cells(block)
    @test_opt Plot.get_num_vertices(block)
end

end
