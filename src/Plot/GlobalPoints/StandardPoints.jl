"""
    StandardPoints{manifold_dim} <: AbstractGlobalPoints{manifold_dim}

Splits every element into `n_subcells^manifold_dim` subcells, each sampled at
`(degree + 1)^manifold_dim` equispaced points and exported as a single Lagrange cell of
degree `degree`.

# Fields
- `num_elements::Int`: The number of elements.
- `n_subcells::Int`: The number of subcells per manifold dimension in each element.
- `degree::Int`: The polynomial degree of the Lagrange cells.
- `ξ_ref::LinRange{Float64, Int}`: The univariate evaluation points of a subcell.
- `I_ref::Vector{Int}`: The VTK ordering of the tensor-product evaluation points.
- `connectivity::Vector{Int}`: The (local) connectivity of the Lagrange cell.
"""
struct StandardPoints{manifold_dim} <: AbstractGlobalPoints{manifold_dim}
    num_elements::Int
    n_subcells::Int
    degree::Int
    ξ_ref::LinRange{Float64, Int}
    I_ref::Vector{Int}
    connectivity::Vector{Int}

    """
        StandardPoints(
            ::Val{manifold_dim}, num_elements::Int, n_subcells::Int, degree::Int
        ) where {manifold_dim}

    Build the plotting points of `num_elements` elements of dimension `manifold_dim`.

    # Examples
    ```jldoctest
    julia> using Mantis

    julia> standard_points = Plot.StandardPoints(Val(2), 4, 2, 3);

    julia> Plot.get_num_subcells(standard_points)
    2

    julia> Plot.get_plot_degree(standard_points)
    3
    ```
    """
    function StandardPoints(
        dim::Val{manifold_dim}, num_elements::Int, n_subcells::Int, degree::Int
    ) where {manifold_dim}
        ξ_ref = LinRange(0.0, 1.0, degree + 1)
        I_ref = node_ordering(dim, degree)

        return new{manifold_dim}(
            num_elements, n_subcells, degree, ξ_ref, I_ref, collect(1:length(I_ref))
        )
    end
end

get_num_base_elements(global_points::StandardPoints) = global_points.num_elements
get_element_id(::StandardPoints, base_id::Int) = base_id

function get_element_blocks(
    global_points::StandardPoints{manifold_dim}, base_id::Int
) where {manifold_dim}
    n_subcells = get_num_subcells(global_points)
    dξ = 1.0 / n_subcells
    cell = (lagrange_cell_type(Val(manifold_dim)), global_points.connectivity)

    return (
        begin
            ξ_shift = dξ .* (Tuple(subcell_id) .- 1)
            ξ = Points.TensorProductPoints(
                ntuple(dim -> ξ_shift[dim] .+ dξ .* global_points.ξ_ref, manifold_dim)
            )
            CellBlock(ξ, global_points.I_ref, [cell])
        end for subcell_id in CartesianIndices(ntuple(_ -> n_subcells, manifold_dim))
    )
end
