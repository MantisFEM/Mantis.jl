const QUAD_incidence_relations = (
    (
        Vector{Vector{Int}}(),            # [1][1]: vertex to vertex
        [[1, 3], [2, 3], [2, 4], [1, 4]], # [1][2]: vertex to edge
        [[1], [1], [1], [1]],             # [1][3]: vertex to face
    ),
    (
        [[1, 4], [2, 3], [1, 2], [4, 3]],  # [2][1]: edge to vertex
        Vector{Vector{Int}}(),             # [2][2]: edge to edge
        [[1], [1], [1], [1]],              # [2][3]: edge to face
    ),
    (
        [[1, 2, 3, 4]],         # [3][1]: face to vertex
        [[1, 2, 3, 4]],         # [3][2]: face to edge
        Vector{Vector{Int}}(),  # [3][3]: face to face
    ),
)

const QUAD_n_geometric_objects = (4, 4, 1)

const QUAD_map_id_to_position = Dict(
    # Vertex numbering
    (0, 1) => (-1, -1),
    (0, 2) => (1, -1),
    (0, 3) => (1, 1),
    (0, 4) => (-1, 1),
    # Edge numbering
    (1, 1) => (-1, 0),
    (1, 2) => (1, 0),
    (1, 3) => (0, -1),
    (1, 4) => (0, 1),
    # Face numbering
    (2, 1) => (0, 0),
)

const QUAD_map_position_to_id = Dict(
    # Vertex numbering
    (-1, -1) => 1,
    (1, -1) => 2,
    (1, 1) => 3,
    (-1, 1) => 4,
    # Edge numbering
    (-1, 0) => 1,
    (1, 0) => 2,
    (0, -1) => 3,
    (0, 1) => 4,
    # Face numbering
    (0, 0) => 1,
)

const QUAD_dof_placement = Dict(
    # Vertex numbering
    (0, 1) => 1,
    (0, 2) => 3,
    (0, 3) => 9,
    (0, 4) => 7,
    # Edge numbering
    (1, 1) => 4,
    (1, 2) => 6,
    (1, 3) => 2,
    (1, 4) => 8,
    # Face numbering
    (2, 1) => 5,
)
