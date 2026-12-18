function _plot(
    geometry::Geometry.AbstractGeometry{manifold_dim};
    n_subcells::Int=1,
    degree::Int=1,
    kwargs...,
) where {manifold_dim}
    global_points = StandardPoints(
        Val(manifold_dim), Geometry.get_num_elements(geometry), n_subcells, degree
    )

    return _plot(geometry, global_points; kwargs...)
end

"""
    _plot(
        geometry::Geometry.AbstractGeometry{manifold_dim};
        n_subcells::Int=1,
        degree::Int=1,
        kwargs...,
    )
    _plot(
        geometry::Geometry.AbstractGeometry{manifold_dim},
        global_points::AbstractGlobalPoints{manifold_dim};
        vtk_filename::String="geometry",
        ascii=false,
        compress=true,
        subcell_wireframe=true,
    )

Write `geometry`, sampled at and split into the cells of `global_points`, to the VTK file
`vtk_filename`. Without `global_points`, [`StandardPoints`](@ref) are built from
`n_subcells` and `degree`.

`ascii` and `compress` are passed to `WriteVTK.vtk_grid`. If `subcell_wireframe` is `true`
and `manifold_dim > 1`, the subcell edges are also written to `"\$(vtk_filename)_wireframe"`.
"""
function _plot(
    geometry::Geometry.AbstractGeometry{manifold_dim},
    global_points::AbstractGlobalPoints;
    vtk_filename::String="geometry",
    ascii=false,
    compress=true,
    subcell_wireframe=true,
) where {manifold_dim}
    # Each element is plotted as the (disconnected) cells given by `global_points`, so
    # connectivity between elements is lost, which requires less information from the mesh.
    # Given Paraview's capabilities, the range_dim must be at most 3.
    range_dim = Geometry.get_image_dim(geometry)
    @assert range_dim <= 3 && manifold_dim <= 3 "Paraview can only plot 3D geometries."

    vertices, _, cells = _collect_blocks(geometry, global_points)
    WriteVTK.vtk_grid(
        vtk_filename,
        vertices,
        cells;
        append=false,
        ascii=ascii,
        compress=compress,
        vtkversion=:latest,
    ) do vtk
        return vtk.version == "2.2"
    end

    if manifold_dim > 1 && subcell_wireframe
        _export_wireframe(
            geometry, global_points, vtk_filename * "_wireframe", ascii, compress
        )
    end
end

function _plot(
    form::Forms.AbstractForm{manifold_dim, form_rank, 0},
    offset::Union{Nothing, Function}=nothing;
    n_subcells::Int=1,
    degree::Int=1,
    kwargs...,
) where {manifold_dim, form_rank}
    # Enforce that degree is at least 1, which is the minimum required by paraview
    geometry = Forms.get_geometry(form)
    global_points = StandardPoints(
        Val(Geometry.get_manifold_dim(geometry)),
        Geometry.get_num_elements(geometry),
        n_subcells,
        max(degree, 1),
    )

    return _plot(form, global_points, offset; kwargs...)
end

"""
    _plot(
        form::Forms.AbstractForm{manifold_dim, form_rank, 0},
        offset::Union{Nothing, Function}=nothing;
        n_subcells::Int=1,
        degree::Int=1,
        kwargs...,
    )
    _plot(
        form::Forms.AbstractForm{manifold_dim, form_rank, 0},
        global_points::AbstractGlobalPoints{manifold_dim},
        offset::Union{Nothing, Function}=nothing;
        vtk_filename::String="form",
        ascii=false,
        compress=true,
        subcell_wireframe=true,
    )

Write the geometry of `form`, sampled at and split into the cells of `global_points`, to
the VTK file `vtk_filename`, with the values of `form` as point data (see
[`_evaluate_point_data`](@ref)). Without `global_points`, [`StandardPoints`](@ref) are built
from `n_subcells` and `degree`, where `degree` is at least 1.

If given, `offset(x)` is subtracted from the point data, where `x` is the matrix of
evaluated vertices (one per row). The other keyword arguments are as in the geometry
version of `_plot`.
"""
function _plot(
    form::Forms.AbstractForm{manifold_dim, form_rank, 0},
    global_points::AbstractGlobalPoints,
    offset::Union{Nothing, Function}=nothing;
    vtk_filename::String="form",
    ascii=false,
    compress=true,
    subcell_wireframe=true,
) where {manifold_dim, form_rank}
    # Given Paraview's capabilities, the range_dim must be at most 3.
    geometry = Forms.get_geometry(form)
    range_dim = Geometry.get_image_dim(geometry)
    @assert range_dim <= 3 && manifold_dim <= 3 "Paraview can only plot 3D geometries."

    # 1-forms in 2D are plotted as 3D vector fields
    num_components =
        form_rank == 1 && manifold_dim == 2 ? 3 : binomial(manifold_dim, form_rank)
    vertices, point_data, cells = _collect_blocks(
        geometry, global_points
    ) do element_id, ξ, vertex_order, element_vertices
        data = _evaluate_point_data(
            form, element_id, ξ, vertex_order, num_components, range_dim
        )
        if !isnothing(offset)
            data .-= offset(element_vertices')'
        end

        return data
    end
    point_data = reshape(point_data, num_components, :)

    WriteVTK.vtk_grid(
        vtk_filename,
        vertices,
        cells;
        append=false,
        ascii=ascii,
        compress=compress,
        vtkversion=:latest,
    ) do vtk
        vtk.version == "2.2"
        return vtk[Forms.get_label(form), WriteVTK.VTKPointData()] = point_data
    end

    if manifold_dim > 1 && subcell_wireframe
        _export_wireframe(
            geometry, global_points, vtk_filename * "_wireframe", ascii, compress
        )
    end
end

"""
    _collect_blocks(
        [point_data_function,]
        geometry::Geometry.AbstractGeometry,
        global_points::AbstractGlobalPoints,
    )

Evaluate `geometry` at the points of every [`CellBlock`](@ref) of `global_points` and
collect the VTK cells. Only the base elements of `global_points` are evaluated (see
[`get_num_base_elements`](@ref)).

`point_data_function(element_id, ξ, vertex_order, element_vertices)` returns the point data
(as a `num_components × num_vertices` matrix) of the vertices `element_vertices`, which are
the (reordered) evaluations of the canonical points `ξ`.

Returns the `range_dim × num_vertices` matrix of vertices, the flattened point data and the
cells.
"""
function _collect_blocks(
    point_data_function::Union{Nothing, Function},
    geometry::Geometry.AbstractGeometry,
    global_points::AbstractGlobalPoints,
)
    range_dim = Geometry.get_image_dim(geometry)
    vertices = Float64[]
    point_data = Float64[]
    cells = WriteVTK.MeshCell[]
    vertex_offset = 0
    for base_id in 1:get_num_base_elements(global_points)
        element_id = get_element_id(global_points, base_id)
        for block in get_element_blocks(global_points, base_id)
            num_vertices = get_num_vertices(block)
            iszero(num_vertices) && continue

            ξ = get_points(block)
            vertex_order = get_vertex_order(block)
            element_vertices = Geometry.evaluate(geometry, element_id, ξ)'[:, vertex_order]
            append!(vertices, element_vertices)
            if !isnothing(point_data_function)
                append!(
                    point_data,
                    point_data_function(element_id, ξ, vertex_order, element_vertices),
                )
            end

            for (cell_type, connectivity) in get_cells(block)
                push!(cells, WriteVTK.MeshCell(cell_type, vertex_offset .+ connectivity))
            end

            vertex_offset += num_vertices
        end
    end

    return reshape(vertices, range_dim, :), point_data, cells
end

function _collect_blocks(
    geometry::Geometry.AbstractGeometry, global_points::AbstractGlobalPoints
)
    return _collect_blocks(nothing, geometry, global_points)
end

"""
    _evaluate_point_data(
        form::Forms.AbstractForm{manifold_dim, form_rank, 0},
        element_id::Int,
        ξ::Points.AbstractPoints,
        vertex_order::Vector{Int},
        num_components::Int,
        range_dim::Int,
    ) where {manifold_dim, form_rank}

Return the values of `form` at the canonical points `ξ` of element `element_id`, as a
`num_components × num_vertices` matrix with columns in `vertex_order`.

0-forms are written as their values and top forms as the values of their Hodge star.
1-forms are written as their vector proxy, and 2-forms in 3D as the vector proxy of their
Hodge star; in 2D a zero third component is added. Any other form is written as zeros.
"""
function _evaluate_point_data(
    form::Forms.AbstractForm{manifold_dim, form_rank, 0},
    element_id::Int,
    ξ::Points.AbstractPoints,
    vertex_order::Vector{Int},
    num_components::Int,
    range_dim::Int,
) where {manifold_dim, form_rank}
    if form_rank == 0
        return hcat(Forms.evaluate(form, element_id, ξ)[1]...)'[:, vertex_order]
    elseif form_rank == manifold_dim
        return hcat(Forms.evaluate(Forms.Hodge(form), element_id, ξ)[1]...)'[
            :, vertex_order
        ]
    elseif form_rank == 1 || (form_rank == 2 && manifold_dim == 3)
        # 1-forms are plotted as their vector proxy: the sharp followed by the
        # push-forward. 2-forms in 3D are plotted as the vector proxy of their Hodge
        # star, a 1-form.
        vector_form = form_rank == 1 ? form : Forms.Hodge(form)
        vector_proxy = Forms.evaluate_sharp_pushforward(vector_form, element_id, ξ)[1]
        sharp_eval = hcat(reduce.(+, vector_proxy; dims=2)...)'
        if range_dim == 2
            return vcat(sharp_eval, zeros(1, size(sharp_eval, 2)))[:, vertex_order]
        elseif range_dim == 3
            return sharp_eval[:, vertex_order]
        end
    end

    return zeros(num_components, length(vertex_order))
end

"""
    _export_wireframe(
        geometry::Geometry.AbstractGeometry{manifold_dim},
        global_points::AbstractGlobalPoints{manifold_dim},
        vtk_filename::String,
        ascii,
        compress,
    ) where {manifold_dim}

Write the subcell edges of `geometry` to the VTK file `vtk_filename`, as Lagrange curves of
the plot degree of `global_points`. Only for `manifold_dim` 1, 2 and 3. Cut elements are
skipped.
"""
function _export_wireframe(
    geometry::Geometry.AbstractGeometry{manifold_dim},
    global_points::AbstractGlobalPoints{manifold_dim},
    vtk_filename::String,
    ascii,
    compress,
) where {manifold_dim}
    if manifold_dim == 1
        edge_ordering = line_edge_ordering()
        corner_vertices = reference_line_corner_vertices()
    elseif manifold_dim == 2
        edge_ordering = quadrilateral_edge_ordering()
        corner_vertices = reference_quadrilateral_corner_vertices()
    elseif manifold_dim == 3
        edge_ordering = hexahedron_edge_ordering()
        corner_vertices = reference_hexahedron_corner_vertices()
    end
    n_subcells = get_num_subcells(global_points)
    degree = get_plot_degree(global_points)
    ξ_ref_per_dir = LinRange(0.0, 1.0, degree + 1)
    I_ref = node_ordering(Val(1), degree)

    range_dim = Geometry.get_image_dim(geometry)
    vertices_on_edges = Float64[]
    edges = WriteVTK.MeshCell[]
    n_vertices_per_subedge = degree + 1
    vertex_offset = 0
    dξ = 1.0 / n_subcells
    for base_id in 1:get_num_base_elements(global_points)
        # Cut elements are skipped, since their edges extend outside of the plotted domain.
        # This would require another algorithm to make the wireframe conforming to the level
        # set.
        is_cut(global_points, base_id) && continue
        element_id = get_element_id(global_points, base_id)

        for edge_verts_ids in edge_ordering
            # corner vertices that form this edge
            edge_verts = [corner_vertices[i] for i in edge_verts_ids]
            # step size along the edge
            dξ_edge = dξ .* (edge_verts[2] .- edge_verts[1])
            # reference coordinates along the edge
            ξ_ref_scaled = Tuple(
                (dξ_edge[i] > 0.0) ? (dξ .* ξ_ref_per_dir) : [edge_verts[1][i] * 1.0] for
                i in 1:manifold_dim
            )

            for subcell_idx in 1:n_subcells
                ξ_shift_per_dir = dξ_edge .* (subcell_idx - 1)
                ξ = Points.TensorProductPoints(
                    ntuple(
                        dim -> collect(ξ_shift_per_dir[dim] .+ ξ_ref_scaled[dim]),
                        manifold_dim,
                    ),
                )
                # evaluate geometry and rearrange
                append!(
                    vertices_on_edges, Geometry.evaluate(geometry, element_id, ξ)'[:, I_ref]
                )
                push!(
                    edges,
                    WriteVTK.MeshCell(
                        WriteVTK.VTKCellTypes.VTK_LAGRANGE_CURVE,
                        collect(
                            (vertex_offset + 1):(vertex_offset + n_vertices_per_subedge)
                        ),
                    ),
                )

                vertex_offset += n_vertices_per_subedge
            end
        end
    end

    WriteVTK.vtk_grid(
        vtk_filename,
        reshape(vertices_on_edges, range_dim, :),
        edges;
        append=false,
        ascii=ascii,
        compress=compress,
        vtkversion=:latest,
    ) do vtk
        return vtk.version == "2.2"
    end
end

"""
    n_verts_between(n::Int, frm::NTuple{3, Int}, to::NTuple{3, Int})

Place `n` equispaced vertices strictly between `frm` and `to`, in coordinates scaled by
`n + 1` so that they are integers.
"""
function n_verts_between(n::Int, frm::NTuple{3, Int}, to::NTuple{3, Int})
    return NTuple{3, Int}[ntuple(i -> frm[i] * (n + 1 - k) + to[i] * k, 3) for k in 1:n]
end

function line_edge_ordering()
    return [(1, 2)]
end

function reference_line_corner_vertices()
    return [(0, 0, 0), (1, 0, 0)]
end

function number_line(corner_verts::Vector{NTuple{3, Int}}, order::Int; skip::Bool=false)
    """Outputs the list of coordinates of a line of arbitrary order in the right ordering"""
    # initialize empty coordinates
    coords = Vector{NTuple{3, Int}}(undef, 0)
    # second: edges
    num_verts_on_edge = order - 1
    edges = line_edge_ordering()
    for (frm, to) in edges
        if !skip
            coords = vcat(
                coords,
                n_verts_between(num_verts_on_edge, corner_verts[frm], corner_verts[to]),
            )
        end
    end
    # first: vertices
    coords = if !skip
        vcat([corner_verts[i] .* order for i in eachindex(corner_verts)], coords) # add corners if not skipped
    else
        coords # add corners if not skipped
    end # add corners if not skipped
    return coords
end

function quadrilateral_edge_ordering()
    return [(1, 2), (2, 3), (4, 3), (1, 4)]
end

function reference_quadrilateral_corner_vertices()
    return [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)]
end

function number_quadrilateral(
    corner_verts::Vector{NTuple{3, Int}}, order::Int; skip::Bool=false
)
    """Outputs the list of coordinates of a right-angled quadrilateral of arbitrary order in the right ordering"""
    # initialize empty coordinates
    coords = Vector{NTuple{3, Int}}(undef, 0)
    # second: edges
    num_verts_on_edge = order - 1
    edges = quadrilateral_edge_ordering()
    for (frm, to) in edges
        if !skip
            coords = vcat(
                coords,
                n_verts_between(num_verts_on_edge, corner_verts[frm], corner_verts[to]),
            )
        end
    end

    # third: face
    e_x = corner_verts[2] .- corner_verts[1]
    e_y = corner_verts[4] .- corner_verts[1]
    for j in 1:num_verts_on_edge
        pos_y = corner_verts[1] .* order .+ (j .* e_y)
        for i in 1:num_verts_on_edge
            pos_yx = pos_y .+ (i .* e_x)
            push!(coords, pos_yx)
        end
    end

    # first: vertices
    coords = if !skip
        vcat([corner_verts[i] .* order for i in eachindex(corner_verts)], coords)
    else
        coords
    end

    return coords
end

function hexahedron_edge_ordering()
    return [
        (1, 2),
        (2, 3),
        (4, 3),
        (1, 4),
        (5, 6),
        (6, 7),
        (8, 7),
        (5, 8),
        (1, 5),
        (2, 6),
        (3, 7),
        (4, 8),
    ]
end

function hexahedron_face_ordering()
    return [
        (1, 4, 8, 5), (2, 3, 7, 6), (1, 2, 6, 5), (4, 3, 7, 8), (1, 2, 3, 4), (5, 6, 7, 8)
    ]
end

function reference_hexahedron_corner_vertices()
    return [
        (0, 0, 0),
        (1, 0, 0),
        (1, 1, 0),
        (0, 1, 0),
        (0, 0, 1),
        (1, 0, 1),
        (1, 1, 1),
        (0, 1, 1),
    ]
end

function number_hexahedron(corner_verts::Vector{NTuple{3, Int}}, order::Int)
    """Outputs the list of coordinates of a right-angled hexahedron of arbitrary order in the right ordering"""
    # initialize empty coords
    coords = Vector{NTuple{3, Int}}(undef, 0)
    # second: edges
    edges = hexahedron_edge_ordering()
    num_verts_on_edge = order - 1
    for (frm, to) in edges
        coords = vcat(
            coords, n_verts_between(num_verts_on_edge, corner_verts[frm], corner_verts[to])
        )
    end
    # third: faces
    faces = hexahedron_face_ordering()
    for indices in faces
        sub_corner_verts = [corner_verts[q] for q in indices]
        face_coords = number_quadrilateral(sub_corner_verts, order; skip=true) # use number_quadrilateral to number face, but skip corners and edges
        coords = vcat(coords, face_coords)
    end
    # fourth: interior
    e_x = corner_verts[2] .- corner_verts[1]
    e_y = corner_verts[4] .- corner_verts[1]
    e_z = corner_verts[5] .- corner_verts[1]
    for k in 1:num_verts_on_edge
        pos_z = corner_verts[1] .* order .+ (k .* e_z)
        for j in 1:num_verts_on_edge
            pos_zy = pos_z .+ (j .* e_y)
            for i in 1:num_verts_on_edge
                pos_zyx = pos_zy .+ (i .* e_x)
                push!(coords, pos_zyx)
            end
        end
    end
    # first: corner vertices
    return vcat([corner_verts[i] .* order for i in eachindex(corner_verts)], coords)
end

function reduced_node_ordering(
    ordering::Vector{NTuple{3, Int}}, manifold_dim::Int, order::Int
)
    # max dimensions in each direction
    max_dim = [(order + 1) .* ones(Int, manifold_dim); zeros(Int, 3 - manifold_dim)]
    # linearize and convert to 1-based indexing
    return [
        ordering[i][1] + ordering[i][2] * max_dim[1] + ordering[i][3] * prod(max_dim[1:2])
        for i in eachindex(ordering)
    ] .+ 1
end

"""
    _check_node_ordering_degree(degree::Int)

Throw an `ArgumentError` unless `1 ≤ degree ≤ 10`, the degrees supported by
[`node_ordering`](@ref).
"""
function _check_node_ordering_degree(degree::Int)
    if degree < 1 || degree > 10
        throw(ArgumentError("degree must in interval [1, 10]"))
    end

    return nothing
end

"""
    node_ordering(::Val{manifold_dim}, degree::Int) where {manifold_dim}

The VTK ordering of the evaluation points of an `manifold_dim`-dimensional object with the
given `degree`.
"""
function node_ordering(::Val{manifold_dim}, degree::Int) where {manifold_dim}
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

function node_ordering(::Val{1}, degree::Int)
    _check_node_ordering_degree(degree)

    return reduced_node_ordering(
        number_line(reference_line_corner_vertices(), degree), 1, degree
    )
end

function node_ordering(::Val{2}, degree::Int)
    _check_node_ordering_degree(degree)

    return reduced_node_ordering(
        number_quadrilateral(reference_quadrilateral_corner_vertices(), degree), 2, degree
    )
end

function node_ordering(::Val{3}, degree::Int)
    _check_node_ordering_degree(degree)

    return reduced_node_ordering(
        number_hexahedron(reference_hexahedron_corner_vertices(), degree), 3, degree
    )
end
