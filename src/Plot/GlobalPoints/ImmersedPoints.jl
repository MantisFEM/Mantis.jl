"""
    ImmersedPoints{manifold_dim} <: AbstractGlobalPoints{manifold_dim}

Plotting points of a domain immersed in a geometry and defined by a level set, where the
domain is given by `level_set(x) < 0`.

Only a subset of the elements of the geometry, the base elements, is plotted. These are
indexed by a base id, i.e. their position in `base_elements`, as in
`Quadrature.ImmersedQuadrature`. Non-cut base elements are plotted as in
[`StandardPoints`](@ref). Every subcell of a cut element is classified by the sign of the
level set at its corners: subcells with all corners inside are exported as a Lagrange cell,
those with all corners outside are skipped, and the others are cut at the zero level set.
Cutting an element splits the subcell into simplices, using the Kuhn subdivision
[Kuhn1960](@cite), which is conforming across subcells and removes the ambiguous cases of
marching squares/cubes [Lorensen1987](@cite). Moreover, it keeps the simplices inside the
domain, and exports them as linear simplices, as in marching tetrahedra [Doi1991](@cite).
The vertices on the boundary are found by a root search of the level set along the simplex
edges [Dowell1971](@cite), so they lie exactly on the zero level set.

# Fields
- `standard_points::StandardPoints{manifold_dim}`: The plotting points of non-cut base
    elements.
- `base_elements::Vector{Int}`: The element ids, in the geometry, of the base elements.
- `cut_elements::BitVector`: Whether each base element is cut. Indexed by base id.
- `base_to_cut::Vector{Int}`: Maps the base id of a cut element to its cut id, i.e. its
    index in `cut_cells`. Entries of non-cut elements are left undefined.
- `cut_cells::Vector{CellBlock}`: The cells of the cut elements. Indexed by cut id.
"""
struct ImmersedPoints{manifold_dim} <: AbstractGlobalPoints{manifold_dim}
    standard_points::StandardPoints{manifold_dim}
    base_elements::Vector{Int}
    cut_elements::BitVector
    base_to_cut::Vector{Int}
    cut_cells::Vector{
        CellBlock{
            manifold_dim,
            Points.PointSet{manifold_dim, Float64, NTuple{manifold_dim, Vector{Float64}}},
        },
    }
end

"""
    ImmersedPoints(
        geometry::Geometry.AbstractGeometry{manifold_dim},
        base_elements::Vector{Int},
        cut_elements::BitVector,
        level_set::Function;
        n_subcells::Int=1,
        degree::Int=1,
        root_tol::Float64=1e-12,
        max_iterations::Int=50,
    ) where {manifold_dim}

Build the plotting points of the domain `level_set(x) < 0` immersed in `geometry`.

# Arguments
- `geometry`: The geometry in which the domain is immersed, whose element vertices define
    the coordinates in which `level_set` is evaluated (as in
    `Quadrature.ImmersedQuadrature`).
- `base_elements`, `cut_elements`: The active and cut elements of `geometry`, as returned by
    [`Geometry.element_identification`](@ref). Only the base elements are plotted.
- `level_set`: The level set function, taking an `NTuple{manifold_dim, Float64}`.
- `n_subcells`: The number of subcells per direction in each element. Increasing it refines
    the approximation of the boundary.
- `degree`: The polynomial degree of the Lagrange cells of uncut subcells.
- `root_tol`: The tolerance on `|level_set|` for the boundary vertices.
- `max_iterations`: The maximum number of iterations of the root search.

# Throws
- `ArgumentError`: If `base_elements` and `cut_elements` have different lengths.
"""
function ImmersedPoints(
    geometry::Geometry.AbstractGeometry{manifold_dim},
    base_elements::Vector{Int},
    cut_elements::BitVector,
    level_set::F;
    n_subcells::Int=1,
    degree::Int=1,
    root_tol::Float64=1e-12,
    max_iterations::Int=50,
) where {manifold_dim, F <: Function}
    num_base_elements = length(base_elements)
    if num_base_elements != length(cut_elements)
        throw(
            ArgumentError(
                LazyString(
                    "The number of base elements must match the length of ",
                    "cut-element identification vector. Got ",
                    num_base_elements,
                    " and ",
                    length(cut_elements),
                    ".",
                ),
            ),
        )
    end

    standard_points = StandardPoints(
        Val(manifold_dim), num_base_elements, n_subcells, degree
    )
    cut_cells = Vector{
        CellBlock{
            manifold_dim,
            Points.PointSet{manifold_dim, Float64, NTuple{manifold_dim, Vector{Float64}}},
        },
    }(
        undef, sum(cut_elements)
    )
    base_to_cut = Vector{Int}(undef, num_base_elements)
    simplices = kuhn_simplices(Val(manifold_dim))
    cut_id = 1
    for (base_id, element_id) in enumerate(base_elements)
        # When an element is interior we use the `StandardPoints` for plotting.
        if !cut_elements[base_id]
            continue
        end

        vertices = Geometry.get_element_vertices(geometry, element_id)
        # Define the bounding box of the element
        ll = ntuple(k -> Float64(vertices[k][1]), manifold_dim)
        ur = ntuple(k -> Float64(vertices[k][2]), manifold_dim)
        cut_cells[cut_id] = clip_element(
            ξ -> level_set(ntuple(k -> ll[k] + ξ[k] * (ur[k] - ll[k]), manifold_dim)),
            standard_points,
            simplices,
            root_tol,
            max_iterations,
        )
        base_to_cut[base_id] = cut_id
        cut_id += 1
    end

    return ImmersedPoints(
        standard_points, base_elements, cut_elements, base_to_cut, cut_cells
    )
end

get_num_subcells(global_points::ImmersedPoints) =
    get_num_subcells(global_points.standard_points)
get_plot_degree(global_points::ImmersedPoints) =
    get_plot_degree(global_points.standard_points)
get_num_base_elements(global_points::ImmersedPoints) = length(global_points.base_elements)
get_element_id(global_points::ImmersedPoints, base_id::Int) =
    global_points.base_elements[base_id]
is_cut(global_points::ImmersedPoints, base_id::Int) = global_points.cut_elements[base_id]

function get_element_blocks(global_points::ImmersedPoints, base_id::Int)
    # STABILITY: This results in a `Union` type due to the tensor-product/point-set
    # disparity, as in `Quadrature.ImmersedQuadrature`.
    if is_cut(global_points, base_id)
        return (global_points.cut_cells[global_points.base_to_cut[base_id]],)
    end

    return get_element_blocks(global_points.standard_points, base_id)
end

############################################################################################
#                                         Clipping                                         #
############################################################################################

"""
    kuhn_simplices(::Val{manifold_dim}) where {manifold_dim}

Return the Kuhn subdivision [Kuhn1960](@cite) of the unit `manifold_dim`-cube into
`manifold_dim!` simplices, each given by its vertices as 0/1 offsets from the origin. Using
the same subdivision on every (sub)cell results in a conforming simplicial mesh.
"""
function kuhn_simplices(::Val{manifold_dim}) where {manifold_dim}
    return map(permutations(manifold_dim)) do permutation
        vertices = [zeros(Int, manifold_dim)]
        for dim in permutation
            vertex = copy(vertices[end])
            vertex[dim] = 1
            push!(vertices, vertex)
        end

        return [ntuple(k -> vertex[k], manifold_dim) for vertex in vertices]
    end
end

"""
    permutations(n::Int)

Return all permutations of `1:n`.

# Examples
```jldoctest
julia> using Mantis

julia> Plot.permutations(2)
2-element Vector{Vector{Int64}}:
 [2, 1]
 [1, 2]
```
"""
function permutations(n::Int)
    n == 1 && return [[1]]

    return [
        insert!(copy(permutation), position, n) for permutation in permutations(n - 1) for
        position in 1:n
    ]
end

"""
    clip_element(
        level_set::F,
        standard_points::StandardPoints{manifold_dim},
        simplices::Vector{Vector{NTuple{manifold_dim, Int}}},
        root_tol::Float64,
        max_iterations::Int,
    ) where {manifold_dim, F <: Function}

Compute the cells of a cut element, where `level_set` is the level set in the element's
canonical coordinates. See [`ImmersedPoints`](@ref).
"""
function clip_element(
    level_set::F,
    standard_points::StandardPoints{manifold_dim},
    simplices::Vector{Vector{NTuple{manifold_dim, Int}}},
    root_tol::Float64,
    max_iterations::Int,
) where {manifold_dim, F <: Function}
    n_subcells = get_num_subcells(standard_points)
    dξ = 1.0 / n_subcells
    lattice_point(I::CartesianIndex) = ntuple(k -> (I[k] - 1) * dξ, manifold_dim)
    lattice = CartesianIndices(ntuple(_ -> n_subcells + 1, manifold_dim))
    level_set_lattice = map(I -> level_set(lattice_point(I)), lattice)
    inside(I::CartesianIndex) = level_set_lattice[I] < 0.0

    nodes = NTuple{manifold_dim, Float64}[]
    cells = Tuple{VTKCellType, Vector{Int}}[]

    corner_ids = Dict{CartesianIndex{manifold_dim}, Int}()
    crossing_ids = Dict{NTuple{2, CartesianIndex{manifold_dim}}, Int}()

    # The two following functions are element local, and therefore recreated here for every
    # element. They depend on the element since the level set has to be pulled back to
    # element coordinates.
    #
    # `corner!` and `crossing!` both store vertices of subcells inside a given cut element.
    # The vertices of a subcell inside the domain are stored in `corner_ids` with `corner!`
    # and vertices generated from a cut edge are stored in `crossing_ids` and indexed by the
    # edge that originated them; the edge is defined by the vertex inside the domain `I_in`
    # and the one outside `I_out`.

    function corner!(I::CartesianIndex)
        return get!(corner_ids, I) do
            push!(nodes, lattice_point(I))

            return length(nodes)
        end
    end

    function crossing!(I_in::CartesianIndex, I_out::CartesianIndex)
        return get!(crossing_ids, (I_in, I_out)) do
            ξ_in = lattice_point(I_in)
            ξ_out = lattice_point(I_out)
            edge_point(t) = ntuple(k -> ξ_in[k] + t * (ξ_out[k] - ξ_in[k]), manifold_dim)
            t = edge_root(
                t -> level_set(edge_point(t)),
                level_set_lattice[I_in],
                level_set_lattice[I_out],
                root_tol,
                max_iterations,
            )
            push!(nodes, edge_point(t))

            return length(nodes)
        end
    end

    lagrange_type = lagrange_cell_type(Val(manifold_dim))
    simplex_type = simplex_cell_type(Val(manifold_dim))
    lagrange_nodes = CartesianIndices(
        ntuple(_ -> get_plot_degree(standard_points) + 1, manifold_dim)
    )
    subcell_corners = CartesianIndices(ntuple(_ -> 0:1, manifold_dim))
    for subcell_id in CartesianIndices(ntuple(_ -> n_subcells, manifold_dim))
        corners_inside = map(offset -> inside(subcell_id + offset), subcell_corners)
        if all(corners_inside)
            ξ_shift = dξ .* (Tuple(subcell_id) .- 1)
            first_node = length(nodes) + 1
            for node_id in standard_points.I_ref
                I = lagrange_nodes[node_id]
                push!(
                    nodes,
                    ntuple(
                        k -> ξ_shift[k] + dξ * standard_points.ξ_ref[I[k]], manifold_dim
                    ),
                )
            end

            push!(cells, (lagrange_type, collect(first_node:length(nodes))))
        elseif any(corners_inside)
            for simplex in simplices
                simplex_vertices = [
                    subcell_id + CartesianIndex(offset) for offset in simplex
                ]
                clip_simplex!(
                    cells, simplex_type, simplex_vertices, inside, corner!, crossing!
                )
            end
        end
    end

    points = Points.PointSet(ntuple(k -> Float64[node[k] for node in nodes], manifold_dim))

    return CellBlock(points, collect(1:length(nodes)), cells)
end

"""
    clip_simplex!(cells, simplex_type, vertices, inside, corner!, crossing!)

Append to `cells` a simplicial decomposition of the part of the simplex with `vertices` that
is inside the domain. `corner!(I)` and `crossing!(I_in, I_out)` return the ids of a simplex
vertex and of the boundary point on the edge between an inside and an outside vertex,
respectively.

This is the volume counterpart of marching tetrahedra [Doi1991](@cite): the inside part of
the simplex is a smaller simplex or a prism (a quadrilateral in 2D), which is split into
simplices.
"""
function clip_simplex!(
    cells, simplex_type, vertices, inside::F1, corner!::F2, crossing!::F3
) where {F1 <: Function, F2 <: Function, F3 <: Function}
    vertices_in = filter(inside, vertices)
    vertices_out = filter(!inside, vertices)
    num_in = length(vertices_in)
    num_in == 0 && return cells

    manifold_dim = length(vertices) - 1
    if isempty(vertices_out)
        push!(cells, (simplex_type, corner!.(vertices)))
        return cells
    end

    x(i, o) = crossing!(vertices_in[i], vertices_out[o])
    c(i) = corner!(vertices_in[i])
    if num_in == 1
        # A smaller simplex at the inside vertex.
        push!(cells, (simplex_type, [c(1); [x(1, o) for o in 1:manifold_dim]]))
    elseif manifold_dim == 2
        # A quadrilateral, split into two triangles.
        push!(cells, (simplex_type, [c(1), c(2), x(2, 1)]))
        push!(cells, (simplex_type, [c(1), x(2, 1), x(1, 1)]))
    elseif num_in == 3
        # A prism between the inside face and its crossings with the outside vertex.
        push_prism!(cells, simplex_type, (c(1), c(2), c(3)), (x(1, 1), x(2, 1), x(3, 1)))
    else
        # A prism between the inside edge and the crossings on the edges to the two
        # outside vertices.
        push_prism!(cells, simplex_type, (c(1), x(1, 1), x(1, 2)), (c(2), x(2, 1), x(2, 2)))
    end

    return cells
end

"""
    push_prism!(cells, simplex_type, a::NTuple{3, Int}, b::NTuple{3, Int})

Split the prism with triangles `a` and `b`, where `a[k]` and `b[k]` are connected by an edge,
into three tetrahedra and append them to `cells`.
"""
function push_prism!(cells, simplex_type, a::NTuple{3, Int}, b::NTuple{3, Int})
    push!(cells, (simplex_type, [a[1], a[2], a[3], b[1]]))
    push!(cells, (simplex_type, [a[2], a[3], b[1], b[2]]))
    push!(cells, (simplex_type, [a[3], b[1], b[2], b[3]]))

    return cells
end

"""
    edge_root(f, f_in, f_out, tol, max_iterations)

Find the root of `f` in ``[0, 1]`` with the Illinois (modified regula falsi) method
[Dowell1971](@cite), where `f_in = f(0) < 0` and `f_out = f(1) ≥ 0`. The first iterate is
the root of the linear interpolant.
"""
function edge_root(
    f::Function, f_in::Float64, f_out::Float64, tol::Float64, max_iterations::Int
)
    a, b = 0.0, 1.0
    f_a, f_b = f_in, f_out
    t = 1.0
    side = 0
    for _ in 1:max_iterations
        t = (a * f_b - b * f_a) / (f_b - f_a)
        f_t = f(t)
        (abs(f_t) <= tol || b - a <= eps(b)) && return t
        if f_t < 0.0
            a, f_a = t, f_t
            side == -1 && (f_b /= 2)
            side = -1
        else
            b, f_b = t, f_t
            side == 1 && (f_a /= 2)
            side = 1
        end
    end

    return t
end
