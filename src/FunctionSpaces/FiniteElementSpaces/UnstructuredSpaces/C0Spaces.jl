############################################################################################
#                                      Dof numbering                                       #
############################################################################################
# The helpers below handle the bookkeeping shared by the multi-patch spaces built from
# single-patch tensor-product-like spaces (C0 now; broken and C1 spaces later). They only
# deal with *where* a dof lives (patch, topological object, local dof) and with matching up
# dofs on objects shared by several patches. Which objects are shared, and how the dofs are
# glued, is decided by the space constructors.

"""
    DofNumbering{num_patches}

Mutable bookkeeping state used while numbering the global dofs of a multi-patch space.

# Fields
- `num_dofs::Int`: number of global dofs assigned so far.
- `dof_partition`: for each patch, for each dof division, the global dofs in that division,
    ordered like the local dofs of the patch space on that division.
- `global_to_local`: maps a global dof to a `patch_id => local_dof` dictionary.
- `local_to_global`: maps `(patch_id, local_dof)` to the global dof.
"""
mutable struct DofNumbering{num_patches}
    num_dofs::Int
    dof_partition::NTuple{num_patches, Vector{Vector{Int}}}
    global_to_local::Dict{Int, Dict{Int, Int}}
    local_to_global::Dict{Tuple{Int, Int}, Int}
end

function DofNumbering(::Val{num_patches}, num_divisions::Int) where {num_patches}
    dof_partition = ntuple(_ -> [Int[] for _ in 1:num_divisions], Val(num_patches))
    return DofNumbering{num_patches}(
        0, dof_partition, Dict{Int, Dict{Int, Int}}(), Dict{Tuple{Int, Int}, Int}()
    )
end

"""
    link_dofs!(numbering, patch_id, division, local_dofs, global_dofs)

Record that `local_dofs[i]` of patch `patch_id` is the global dof `global_dofs[i]`, and that
these dofs belong to the dof division `division` of that patch.
"""
function link_dofs!(
    numbering::DofNumbering,
    patch_id::Int,
    division::Int,
    local_dofs::AbstractVector{Int},
    global_dofs::AbstractVector{Int},
)
    for (local_dof, global_dof) in zip(local_dofs, global_dofs)
        push!(numbering.dof_partition[patch_id][division], global_dof)
        numbering.local_to_global[(patch_id, local_dof)] = global_dof
        patch_dict = get!(numbering.global_to_local, global_dof, Dict{Int, Int}())
        patch_dict[patch_id] = local_dof
    end

    return nothing
end

"""
    new_global_dofs!(numbering, num_new_dofs)

Reserve `num_new_dofs` new global dof ids and return them as a range.
"""
function new_global_dofs!(numbering::DofNumbering, num_new_dofs::Int)
    new_dofs = (numbering.num_dofs + 1):(numbering.num_dofs + num_new_dofs)
    numbering.num_dofs += num_new_dofs

    return new_dofs
end

"""
    number_unshared_dofs!(numbering, patch_id, division, local_dofs)

Assign new, unshared global dofs to `local_dofs` of patch `patch_id`. Returns the global
dofs. This is used for all dofs that are not connected to any other patch.
"""
function number_unshared_dofs!(
    numbering::DofNumbering, patch_id::Int, division::Int, local_dofs::AbstractVector{Int}
)
    global_dofs = new_global_dofs!(numbering, length(local_dofs))
    link_dofs!(numbering, patch_id, division, local_dofs, global_dofs)

    return global_dofs
end

"""
    get_local_object_dofs(function_spaces, topology, patch_id, global_object_id, dim)

Return `(division, local_dofs, local_id)` for the object of dimension `dim` and global id
`global_object_id` as seen from patch `patch_id`: the dof division it corresponds to, its
dofs in the patch space, and its (unsigned) local id in the patch.
"""
function get_local_object_dofs(
    function_spaces,
    topology::Topology.AbstractTopology,
    patch_id::Int,
    global_object_id::Int,
    dim::Int,
)
    # The sign only encodes the orientation, which is handled separately.
    local_id = abs(Topology.get_local_id(topology, patch_id, global_object_id, dim))
    division = Topology.id_to_dof_division(
        Topology.get_topological_patch(topology), dim, local_id
    )
    local_dofs = get_dofs(function_spaces[patch_id], 1, dim, local_id)

    return division, local_dofs, local_id
end

"""
    get_axis_interior_dofs(space, topological_patch)

Return, for each axis of the patch, the number of dofs in the interior of the 1D factor
along that axis. These are the sizes of the dof grids on edges, faces and volumes (the dofs
of a face parallel to axes `a` and `b` form an array of size `(n[a], n[b])`, with `a`
running fastest).
"""
function get_axis_interior_dofs(
    space::AbstractFESpace{manifold_dim}, topological_patch::Topology.AbstractPatch
) where {manifold_dim}
    interior_dofs = zeros(Int, manifold_dim)
    for edge_id in 1:size(topological_patch, 2)
        position = Topology.id_to_position(topological_patch, 1, edge_id)
        axis = findfirst(==(0), position)
        interior_dofs[axis] = length(get_dofs(space, 1, 1, edge_id))
    end

    return interior_dofs
end

"""
    get_object_corners(topology, patch_id, local_id, dim)

Describe how patch `patch_id` parametrises its local object of dimension `dim` and local id
`local_id`. Returns `(vertex_ids, corners, free_axes)`:

- `vertex_ids`: the global ids of the vertices of the object.
- `corners`: a `dim × length(vertex_ids)` matrix; column `i` holds the (0 or 1) coordinates
    of vertex `i` in the object's local dof grid.
- `free_axes`: the patch axes the object extends along. The dof grid of the object is
    ordered with the first free axis running fastest.
"""
function get_object_corners(
    topology::Topology.AbstractTopology{manifold_dim},
    patch_id::Int,
    local_id::Int,
    dim::Int,
) where {manifold_dim}
    topological_patch = Topology.get_topological_patch(topology)
    patch_vertices = topology[manifold_dim + 1, 1][patch_id]
    local_vertices = topological_patch[dim + 1, 1][local_id]
    free_axes = findall(==(0), Topology.id_to_position(topological_patch, dim, local_id))

    vertex_ids = [abs(patch_vertices[v]) for v in local_vertices]
    corners = zeros(Int, dim, length(local_vertices))
    for (i, local_vertex) in enumerate(local_vertices)
        position = Topology.id_to_position(topological_patch, 0, local_vertex)
        for (k, axis) in enumerate(free_axes)
            corners[k, i] = (position[axis] + 1) ÷ 2
        end
    end

    return vertex_ids, corners, free_axes
end

"""
    get_axis_map(ref_vertices, ref_corners, vertices, corners)

Return `(axis_map, flipped)` describing how the dof grid axes of a reference parametrisation
of an object (see [`get_object_corners`](@ref)) map to the axes of another parametrisation
of the same object: reference axis `k` is axis `axis_map[k]` of the other grid, reversed if
`flipped[k]`.
"""
function get_axis_map(
    ref_vertices::Vector{Int},
    ref_corners::Matrix{Int},
    vertices::Vector{Int},
    corners::Matrix{Int},
)
    dim = size(ref_corners, 1)
    corner_of(vertex_id) = corners[:, findfirst(==(vertex_id), vertices)]

    # The vertex at the origin of the reference grid, and those one step along each axis.
    origin_id = findfirst(i -> all(==(0), view(ref_corners, :, i)), eachindex(ref_vertices))
    origin_corner = corner_of(ref_vertices[origin_id])
    axis_map = zeros(Int, dim)
    flipped = falses(dim)
    for k in 1:dim
        step_id = findfirst(
            i -> all(j -> ref_corners[j, i] == (j == k ? 1 : 0), 1:dim),
            eachindex(ref_vertices),
        )
        step_corner = corner_of(ref_vertices[step_id])
        axis_map[k] = findfirst(!=(0), step_corner .- origin_corner)
        flipped[k] = origin_corner[axis_map[k]] == 1
    end

    return axis_map, flipped
end

"""
    get_matching_dof_permutation(
        topology,
        reference_patch_id,
        reference_local_id,
        patch_id,
        local_id,
        dim,
        interior_dofs,
    )

Return the permutation `perm` such that the `i`-th dof of the object (of dimension `dim`)
as seen from the reference patch coincides with the `perm[i]`-th dof of the same object as
seen from patch `patch_id`. This accounts for edges that are traversed in opposite
directions, and for faces that are rotated, flipped or transposed, between patches.

`interior_dofs[patch_id]` must be the output of [`get_axis_interior_dofs`](@ref) for the
patch space.
"""
function get_matching_dof_permutation(
    topology::Topology.AbstractTopology,
    reference_patch_id::Int,
    reference_local_id::Int,
    patch_id::Int,
    local_id::Int,
    dim::Int,
    interior_dofs,
)
    # Vertices are single dofs.
    # question: Is there necessarily true? for example, we have the option for `n_dofs_left`
    # in BSplines.
    dim == 0 && return [1]

    ref_vertices, ref_corners, ref_axes = get_object_corners(
        topology, reference_patch_id, reference_local_id, dim
    )
    vertices, corners, axes = get_object_corners(topology, patch_id, local_id, dim)
    axis_map, flipped = get_axis_map(ref_vertices, ref_corners, vertices, corners)

    ref_sizes = interior_dofs[reference_patch_id][ref_axes]
    sizes = interior_dofs[patch_id][axes]
    if any(k -> ref_sizes[k] != sizes[axis_map[k]], 1:dim)
        throw(
            ArgumentError(
                LazyString(
                    "The dof grids on a shared object of dimension ",
                    dim,
                    " have sizes ",
                    ref_sizes,
                    " (patch ",
                    reference_patch_id,
                    ") and ",
                    sizes,
                    " (patch ",
                    patch_id,
                    ") which cannot be matched by a rotation or reflection.",
                ),
            ),
        )
    end

    # Strides of the dof grid of this patch (first axis fastest).
    strides = ones(Int, dim)
    for k in 2:dim
        strides[k] = strides[k - 1] * sizes[k - 1]
    end

    # Loop over the dofs of the reference grid, decoding the multi-index with a mixed radix
    # (avoiding tuples of run-time length, to keep this type stable).
    perm = Vector{Int}(undef, prod(ref_sizes))
    for linear_id in eachindex(perm)
        remainder = linear_id - 1
        index = 1
        for k in 1:dim
            i = remainder % ref_sizes[k]
            remainder = remainder ÷ ref_sizes[k]
            j = flipped[k] ? ref_sizes[k] - 1 - i : i
            index += j * strides[axis_map[k]]
        end
        perm[linear_id] = index
    end

    return perm
end

"""
    number_interior_dofs!(numbering, function_spaces, topology)

Number all dofs in the interior of the patches (surfaces in 2D, volumes in 3D, etc.).
These are never shared.
"""
function number_interior_dofs!(
    numbering::DofNumbering, function_spaces, topology::Topology.AbstractTopology
)
    manifold_dim = Topology.get_manifold_dim(topology)
    topological_patch = Topology.get_topological_patch(topology)
    division = Topology.id_to_dof_division(topological_patch, manifold_dim, 1)
    for (patch_id, space) in pairs(function_spaces)
        number_unshared_dofs!(numbering, patch_id, division, get_interior_dofs(space, 1))
    end

    return nothing
end

"""
    number_unshared_object!(numbering, function_spaces, topology, dim, object_id)

Number the dofs of the object of dimension `dim` and global id `object_id` for each of the
patches it belongs to, without connecting the patches (every patch gets its own dofs).
For an object on the boundary there is only one patch. For an interface, this breaks the
connection between the patches (as needed for broken spaces).
"""
function number_unshared_object!(
    numbering::DofNumbering,
    function_spaces,
    topology::Topology.AbstractTopology{manifold_dim},
    dim::Int,
    object_id::Int,
) where {manifold_dim}
    for patch_id in topology[dim + 1, manifold_dim + 1][object_id]
        division, local_dofs, _ = get_local_object_dofs(
            function_spaces, topology, patch_id, object_id, dim
        )
        number_unshared_dofs!(numbering, patch_id, division, local_dofs)
    end

    return nothing
end

"""
    number_shared_object!(
        numbering, function_spaces, topology, dim, object_id, interior_dofs
    )

Number the dofs of the object of dimension `dim` and global id `object_id` which is shared
by several patches, so that all patches use the same global dofs on it. The global dofs
are created while processing the first patch, and the dofs of the remaining patches are
matched to them taking the relative orientation of the object in the patches into account.
"""
function number_shared_object!(
    numbering::DofNumbering,
    function_spaces,
    topology::Topology.AbstractTopology{manifold_dim},
    dim::Int,
    object_id::Int,
    interior_dofs,
) where {manifold_dim}
    patch_ids = topology[dim + 1, manifold_dim + 1][object_id]

    # The first patch creates the global dofs.
    patch1 = patch_ids[1]
    division1, dofs1, local_id1 = get_local_object_dofs(
        function_spaces, topology, patch1, object_id, dim
    )
    global_dofs = number_unshared_dofs!(numbering, patch1, division1, dofs1)

    # The others only need to be matched to those.
    for patch_id in patch_ids[2:end]
        division, dofs, local_id = get_local_object_dofs(
            function_spaces, topology, patch_id, object_id, dim
        )

        if length(dofs) != length(dofs1)
            throw(
                ArgumentError(
                    LazyString(
                        "While processing interface ",
                        object_id,
                        " of dimension ",
                        dim,
                        " (0 = point, 1 = edge, 2 = surface, etc.) with local ids",
                        " (patch_id, local_interface_id) ",
                        (patch1, local_id1),
                        " and ",
                        (patch_id, local_id),
                        ", the space on patch ",
                        patch1,
                        " was found to have ",
                        length(dofs1),
                        " dofs on this interface, while the space on patch ",
                        patch_id,
                        " has ",
                        length(dofs),
                        " dofs on this interface. The spaces can't be stitched",
                        " if the number of dofs on an interface doesn't match.",
                    ),
                ),
            )
        end

        perm = get_matching_dof_permutation(
            topology, patch1, local_id1, patch_id, local_id, dim, interior_dofs
        )
        # The i-th reference dof is the perm[i]-th local dof; link in local order, so the
        # dof partition is ordered like the local dofs.
        global_in_local_order = similar(dofs)
        global_in_local_order[perm] = global_dofs
        link_dofs!(numbering, patch_id, division, dofs, global_in_local_order)
    end

    return nothing
end

"""
    build_global_extraction_operator(function_spaces, numbering)

Build the extraction operator of the multi-patch space whose elements are the elements of
the patch spaces (patch by patch) and whose basis functions are the patch basis functions
renumbered with the global dofs from `numbering`.
"""
function build_global_extraction_operator(function_spaces, numbering::DofNumbering)
    num_elements_per_patch = map(get_num_elements, function_spaces)
    elems_per_patch_offset = (0, cumsum(Base.front(num_elements_per_patch))...)
    num_elements = sum(num_elements_per_patch)

    extraction_coefficients = Vector{NTuple{1, typeof(LinearAlgebra.I)}}(
        undef, num_elements
    )
    basis_indices = Vector{Indices{1, Vector{Int}, UnitRange{Int}}}(undef, num_elements)
    for (patch_id, space) in pairs(function_spaces)
        for local_elem_id in 1:num_elements_per_patch[patch_id]
            global_elem_id = elems_per_patch_offset[patch_id] + local_elem_id
            indices = get_basis_indices(space, local_elem_id)

            extraction_coefficients[global_elem_id] = (LinearAlgebra.I,)
            basis_indices[global_elem_id] = Indices(
                [numbering.local_to_global[(patch_id, local_dof)] for local_dof in indices],
                (1:length(indices),),
            )
        end
    end

    return ExtractionOperator(
        extraction_coefficients, basis_indices, num_elements, numbering.num_dofs
    )
end

############################################################################################
#                                         C0 space                                         #
############################################################################################
# praise: great work on this one!
"""
    C0Space{manifold_dim, num_patches, T, G, GP, TE, TI, TJ} <:
       AbstractFESpace{manifold_dim, 1, num_patches}

Unstructured multi-patch space of continuous (C0) functions (across the patch interfaces)
built from single-patch spaces `function_spaces` on the patches of the `geometry`. The
`function_spaces` on a patch can be arbitrarily smooth. The spaces on shared
interfaces (edges, faces, vertices) must have matching dofs.

# Constructors
- `C0Space(
        function_spaces::T,
        geometry::G,
        parametric_geometry::GP=Geometry.UnstructuredGeometry(
            map(get_parametric_geometry, function_spaces), Geometry.get_topology(geometry)
        ),
    ) where {
        manifold_dim,
        image_dim,
        num_patches,
        T <: NTuple{num_patches, AbstractFESpace{manifold_dim, 1, 1}},
        G <: Geometry.AbstractGeometry{manifold_dim, image_dim, num_patches},
        GP <: Geometry.AbstractGeometry,
    }`: General constructor. Takes care of numbering the dofs on unstructured patch layouts
        type: account -> accounts
        based on the topology of the given geometries. Also account for rotated and/or
        flipped geometric objects.

# Fields
- `function_spaces::T`: The patch spaces.
- `geometry::G`: The physical geometry.
- `parametric_geometry::GP`: The parametric geometry on which the space is constructed.
- `extraction_op::ExtractionOperator{1, TE, TI, TJ}`: The [`ExtractionOperator`](@ref).
- `dof_partition::NTuple{num_patches, Vector{Vector{Int}}}`: The dof partition.
- `global_to_local_dof_dict::Dict{Int, Dict{Int, Int}}`: Mapping to convert a global dof to
    a local dof, with the Dict{Int, Int} storing the patch_id to local dof mapping.
- `local_to_global_dof_dict::Dict{Tuple{Int, Int}, Int}`: Mapping to convert a local dof (a
    tuple of patch_id and local_dof) to a global dof.

# Type parameters
issue(blocking): missing `T`
- `manifold_dim, num_patches`: See [`AbstractFESpace`](@ref) for the details.
- `G`, `GP`: Geometry types (see [`Geometry.AbstractGeometry`](@ref)) for the physical and
    (typo: parameteric -> parametric)
    parameteric geometries.
- `TE`, `TI`, `TJ`: Type parameters of the stored [`ExtractionOperator`](@ref).
"""
struct C0Space{manifold_dim, num_patches, T, G, GP, TE, TI, TJ} <:
       AbstractFESpace{manifold_dim, 1, num_patches}
    function_spaces::T
    geometry::G
    parametric_geometry::GP
    extraction_op::ExtractionOperator{1, TE, TI, TJ}
    dof_partition::NTuple{num_patches, Vector{Vector{Int}}}
    global_to_local_dof_dict::Dict{Int, Dict{Int, Int}}
    local_to_global_dof_dict::Dict{Tuple{Int, Int}, Int}
end

function C0Space(
    function_spaces::T,
    geometry::G,
    parametric_geometry::GP=Geometry.UnstructuredGeometry(
        map(get_parametric_geometry, function_spaces), Geometry.get_topology(geometry)
    ),
) where {
    manifold_dim,
    image_dim,
    num_patches,
    T <: NTuple{num_patches, AbstractFESpace{manifold_dim, 1, 1}},
    G <: Geometry.AbstractGeometry{manifold_dim, image_dim, num_patches},
    GP <: Geometry.AbstractGeometry,
}
    # suggestion(blocking): we should check that the number of elements of the function
    # spaces and geometries match for each patch
    topology = Geometry.get_topology(geometry)
    topological_patch = Topology.get_topological_patch(topology)
    numbering = DofNumbering(Val(num_patches), 3^manifold_dim)

    # Step 1: interior dofs. Never shared.
    number_interior_dofs!(numbering, function_spaces, topology)

    # Step 2: boundaries, i.e. objects of dimension < manifold_dim that belong to a single
    # patch. Not shared either.
    boundaries, interfaces = Topology.get_boundaries_and_interfaces(topology)
    for (dim, boundary_id) in boundaries
        number_unshared_object!(numbering, function_spaces, topology, dim, boundary_id)
    end

    # Step 3: interfaces, i.e. objects of dimension < manifold_dim shared by several
    # patches. These get the same global dofs on all patches.
    interior_dofs = map(
        space -> get_axis_interior_dofs(space, topological_patch), function_spaces
    )
    for (dim, interface_id) in interfaces
        number_shared_object!(
            numbering, function_spaces, topology, dim, interface_id, interior_dofs
        )
    end

    E = build_global_extraction_operator(function_spaces, numbering)

    return C0Space{manifold_dim, num_patches, T, G, GP, get_EIJ_types(E)...}(
        function_spaces,
        geometry,
        parametric_geometry,
        E,
        numbering.dof_partition,
        numbering.global_to_local,
        numbering.local_to_global,
    )
end

get_patch_spaces(space::C0Space) = space.function_spaces

function get_local_basis(
    space::C0Space{manifold_dim},
    element_id::Int,
    xi::Points.AbstractPoints{manifold_dim},
    nderivatives::Int,
    component_id::Int=1,
) where {manifold_dim}
    patch_id, local_element_id = get_patch_and_local_element_id(space, element_id)

    # Only keep the evaluations, not the indices.
    # issue(non-blocking): we have a runtime indexing of the spaces tuple, but we don't
    # restrict the types to be the same. This will be type stable unstable.
    # Do we want to enforce homogeneous types?
    # issue(non-blocking): also, if we have an indentity extraction, why overload
    # `get_local_basis` and not `evaluate`?
    return evaluate(space.function_spaces[patch_id], local_element_id, xi, nderivatives)[1]
end

function get_num_elements_per_patch(space::C0Space)
    return map(get_num_elements, get_patch_spaces(space))
end

function get_max_local_dim(space::C0Space)
    max_local_dim = mapreduce(get_max_local_dim, max, get_patch_spaces(space))
    return max_local_dim
end

function get_element_lengths(space::C0Space, element_id::Int)
    patch_id, local_element_id = get_patch_and_local_element_id(space, element_id)
    return get_element_lengths(space.function_spaces[patch_id], local_element_id)
end

function get_element_vertices(space::C0Space, element_id::Int)
    patch_id, local_element_id = get_patch_and_local_element_id(space, element_id)
    return get_element_vertices(space.function_spaces[patch_id], local_element_id)
end

function get_support(space::C0Space, basis_id::Int)
    num_elements_per_patch = get_num_elements_per_patch(space)
    support = Int[]
    for (patch_id, local_basis_id) in space.global_to_local_dof_dict[basis_id]
        elements_before = sum(i -> num_elements_per_patch[i], 1:(patch_id - 1); init=0)
        local_support = get_support(space.function_spaces[patch_id], local_basis_id)
        append!(support, local_support .+ elements_before)
    end

    return sort!(support)
end
