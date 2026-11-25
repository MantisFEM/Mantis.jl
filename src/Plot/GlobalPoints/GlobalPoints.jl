############################################################################################
#                                      Global Points                                       #
############################################################################################

"""
    AbstractGlobalPoints{manifold_dim}

Supertype for the description of where an object is sampled when plotting, for example a
geometry or a form, and how the sampled points are connected into VTK cells.
"""
abstract type AbstractGlobalPoints{manifold_dim} end

const VTKCellType = WriteVTK.VTKCellTypes.VTKCellType

"""
    CellBlock{manifold_dim, P <: Points.AbstractPoints{manifold_dim}}

A set of canonical evaluation points of an element together with the VTK cells where the
points are placed.

# Fields
- `points::P`: The canonical evaluation points, in ``[0, 1]^{manifold_dim}``.
- `vertex_order::Vector{Int}`: The order in which the evaluated `points` are written to the
    VTK file, i.e., the `i`-th written vertex is `points[vertex_order[i]]`.
- `cells::Vector{Tuple{VTKCellType, Vector{Int}}}`: The cell types and their connectivity,
    given as local indices into the written (i.e., reordered) vertices.
"""
struct CellBlock{manifold_dim, P <: Points.AbstractPoints{manifold_dim}}
    points::P
    vertex_order::Vector{Int}
    cells::Vector{Tuple{VTKCellType, Vector{Int}}}
end

get_points(subcells::CellBlock) = subcells.points
get_vertex_order(subcells::CellBlock) = subcells.vertex_order
get_cells(subcells::CellBlock) = subcells.cells
get_num_vertices(subcells::CellBlock) = length(get_vertex_order(subcells))

"""
    get_element_blocks(global_points::AbstractGlobalPoints, element_id::Int)

Return the VTK blocks where the points from `global_points` associated with `element_id` are
written to.
"""
function get_element_blocks(global_points::AbstractGlobalPoints, element_id::Int)
    return throw(MethodError(get_element_blocks, (global_points, element_id)))
end

"""
    get_num_subcells(global_points::AbstractGlobalPoints)

Return the number of subcells per manifold dimension in each element.
"""
get_num_subcells(global_points::AbstractGlobalPoints) = global_points.n_subcells

"""
    get_plot_degree(global_points::AbstractGlobalPoints)

Return the polynomial degree of the Lagrange cells used in `global_points`.
"""
get_plot_degree(global_points::AbstractGlobalPoints) = global_points.degree

"""
    is_cut(global_points::AbstractGlobalPoints, element_id::Int)

Whether the element given by `element_id` is cut by the level set curve. Only relevant for
[`ImmersedPoints`](@ref).
"""
is_cut(global_points::AbstractGlobalPoints, element_id::Int) = false

function lagrange_cell_type(::Val{1})
    return WriteVTK.VTKCellTypes.VTK_LAGRANGE_CURVE
end

function lagrange_cell_type(::Val{2})
    return WriteVTK.VTKCellTypes.VTK_LAGRANGE_QUADRILATERAL
end

function lagrange_cell_type(::Val{3})
    return WriteVTK.VTKCellTypes.VTK_LAGRANGE_HEXAHEDRON
end

function lagrange_cell_type(::Val{manifold_dim}) where {manifold_dim}
    return throw(
        ArgumentError(
            LazyString(
                "Paraview can only plot up to 3D geometries. Manifold dimension ",
                manifold_dim,
                " is not supported.",
            ),
        ),
    )
end

function simplex_cell_type(::Val{1})
    return WriteVTK.VTKCellTypes.VTK_LINE
end

function simplex_cell_type(::Val{2})
    return WriteVTK.VTKCellTypes.VTK_TRIANGLE
end

function simplex_cell_type(::Val{3})
    return WriteVTK.VTKCellTypes.VTK_TETRA
end

function simplex_cell_type(::Val{manifold_dim}) where {manifold_dim}
    return throw(
        ArgumentError(
            LazyString(
                "Paraview can only plot up to 3D geometries. Manifold dimension ",
                manifold_dim,
                " is not supported.",
            ),
        ),
    )
end

include("StandardPoints.jl")
include("ImmersedPoints.jl")
