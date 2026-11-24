module ImmersedPointsInferenceTests

include("GlobalPointsInferenceTestSetup.jl")

for setup in setups
    dim = Val(setup.manifold_dim)
    geometry = setup.geometry
    active_elements = setup.active_elements
    cut_elements = setup.cut_elements
    immersed_points = setup.immersed_points
    cut_element_id = setup.cut_element_id
    non_cut_element_id = setup.non_cut_element_id

    # Construction
    @test_opt Plot.ImmersedPoints(
        geometry,
        active_elements,
        cut_elements,
        level_set;
        n_subcells=n_subcells,
        degree=degree,
    )

    # Interface
    @test_opt Plot.get_num_subcells(immersed_points)
    @test_opt Plot.get_plot_degree(immersed_points)
    @test_opt Plot.get_num_base_elements(immersed_points)
    @test_opt Plot.get_element_id(immersed_points, cut_element_id)
    @test_opt Plot.is_cut(immersed_points, cut_element_id)
    @test_opt Plot.get_element_blocks(immersed_points, cut_element_id)
    @test_opt Plot.get_element_blocks(immersed_points, non_cut_element_id)
    @test_opt first(Plot.get_element_blocks(immersed_points, non_cut_element_id))

    # CellBlock of a cut element
    block = first(Plot.get_element_blocks(immersed_points, cut_element_id))
    @test_opt Plot.get_points(block)
    @test_opt Plot.get_vertex_order(block)
    @test_opt Plot.get_cells(block)
    @test_opt Plot.get_num_vertices(block)

    # Clipping
    simplices = Plot.kuhn_simplices(dim)
    @test_opt Plot.kuhn_simplices(dim)
    φ = ξ -> level_set(ntuple(k -> 2.0 * ξ[k] - 1.0, dim))
    @test_opt Plot.clip_element(φ, immersed_points.standard_points, simplices, 1e-12, 50)

    cells = Tuple{Plot.VTKCellType, Vector{Int}}[]
    simplex_vertices = [CartesianIndex(offset) for offset in first(simplices)]
    inside = I -> I == first(simplex_vertices)
    corner! = I -> 1
    crossing! = (I_in, I_out) -> 2
    @test_opt Plot.clip_simplex!(
        cells, Plot.simplex_cell_type(dim), simplex_vertices, inside, corner!, crossing!
    )
    @test_opt Plot.edge_root(t -> t - 0.5, -0.5, 0.5, 1e-12, 50)
end

end
