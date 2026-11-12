const LINE_incidence_relations = (
    (
        Vector{Vector{Int}}(),  # [1][1]: vertex to vertex
        [[1], [1]],             # [1][2]: vertex to edge
    ), (
        [[1, 2]],               # [2][1]: edge to vertex
        Vector{Vector{Int}}(),  # [2][2]: edge to edge
    )
)

const LINE_n_geometric_objects = (2, 1)

const LINE_map_id_to_position = Dict(
    # Vertex numbering
    (0, 1) => (-1,),
    (0, 2) => (1,),
    # Edge numbering
    (1, 1) => (0,),
)

const LINE_map_position_to_id = Dict(
    # Vertex numbering
    (-1,) => 1,
    (1,) => 2,
    # Edge numbering
    (0,) => 1,
)

const LINE_dof_placement = Dict(
    # Vertex numbering
    (0, 1) => 1,
    (0, 2) => 3,
    # Edge numbering
    (1, 1) => 2,
)
