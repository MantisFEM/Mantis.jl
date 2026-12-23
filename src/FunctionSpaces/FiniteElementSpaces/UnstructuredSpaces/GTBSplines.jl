"""
    GTBSplineSpace{T, G, GP, TE, TI} <: AbstractFESpace{1, 1}

Constructs a GTBSplineSpace from a tuple of NURBS or B-spline spaces and a vector of
regularity conditions. Periodic spaces are a special case of GTBSplines for
`num_patches = 1` and `regularity = [r]` with `r > -1`; see [Hiemstra2020](@cite).

# Fields
- `patch_spaces::Vector{T}`: A vector of NURBS or B-spline spaces, one per patch.
- `extraction_op::ExtractionOperator{1, TE, TI}`: The extraction operator for the GTBSpline 
    space.
- `dof_partition::Vector{Vector{Vector{Int}}}`: A vector of vectors of vectors of integers
    representing the degree of freedom partitioning.
- `regularity::Vector{Int}`: A vector of regularity conditions at the interfaces between
    the spaces.

# Arguments for constructor
- `patch_spaces::Vector{T}`: A vector of NURBS or B-spline spaces, one per patch.
- `regularity::Vector{Int}`: A vector of regularity conditions at the interfaces between
    the spaces.
- `num_dofs_left::Int`: The number of degrees of freedom at the left boundary. Default is
    -1, which means it will be computed automatically.
- `num_dofs_right::Int`: The number of degrees of freedom at the right boundary. Default is
    -1, which means it will be computed automatically.

# Throws
- `ArgumentError`: If the number of regularity conditions does not match the number of
    interfaces.
- `ArgumentError`: If the minimal polynomial degree of any pair of adjacent spaces is less
    than the corresponding regularity condition.
"""
struct GTBSplineSpace{T, G, GP, TE, TI} <: AbstractFESpace{1, 1}
    patch_spaces::Vector{T}
    geometry::G
    parametric_geometry::GP
    extraction_op::ExtractionOperator{1, 1, 1, TE, TI}
    dof_partition::Vector{Vector{Vector{Int}}}
    regularity::Vector{Int}
    num_dofs_left::Int
    num_dofs_right::Int
    gtb_spline_to_b_spline_map::Vector{AbstractVector{Int}}

    function GTBSplineSpace(
        patch_spaces::Tuple,
        regularity::Vector{Int},
        num_dofs_left::Int=-1,
        num_dofs_right::Int=-1,
    )
        return GTBSplineSpace([patch_spaces...], regularity, num_dofs_left, num_dofs_right)
    end

    function GTBSplineSpace(
        patch_spaces::Vector{T},
        regularity::Vector{Int},
        num_dofs_left::Int=-1,
        num_dofs_right::Int=-1,
    ) where {T <: Union{BSplineSpace, RationalFESpace}}
        # Create the multi-patch geometry from the geometries of the given spaces. Each of
        # those geometries is restricted to have only one patch.
        patch_geometries = map(get_geometry, patch_spaces)
        num_patches = length(patch_spaces)
        # The patches form a periodic chain: patch i meets patch i + 1, and the last meets
        # the first. An interface is opened up by a regularity of -1, not by the topology.
        # question: for num_patches = 1, won't this create a self-looping single patch? Can
        # we handle this?
        topology = Topology.MeshTopology(
            Tuple((i, mod1(i + 1, num_patches)) for i in 1:num_patches), Topology.LINE
        )
        geometry = Geometry.UnstructuredGeometry(patch_geometries, topology)
        patch_parametric_geometries = map(get_parametric_geometry, patch_spaces)
        parametric_geometry = Geometry.UnstructuredGeometry(
            patch_parametric_geometries, topology
        )

        # Check if the number of regularity conditions matches the number of interfaces
        if length(regularity) != num_patches
            throw(ArgumentError("""\
                The number of regularity conditions should be equal to the number of \
                bspline interfaces. You have $(num_patches) interfaces and \
                $(length(regularity)) regularity conditions.\
                """))
        end

        # Check if the polynomial degree of each pair of adjacent spaces is sufficient for
        # the regularity condition
        for i in 1:num_patches
            j = i
            k = i + 1
            if i == num_patches
                k = 1
            end
            polynomial_degree = min(
                get_polynomial_degree(patch_spaces[j], 1),
                get_polynomial_degree(patch_spaces[k], 1),
            )
            if polynomial_degree < regularity[i]
                throw(ArgumentError("""\
                    The minimal polynomial degrees must be greater than or equal to the \
                    regularity. The minimal degree is $(polynomial_degree) and there is
                    regularity $(regularity[i]) at index $(i).\
                    """))
            end
        end

        # Create the extraction operator
        extraction_op, gtb_spline_to_b_spline_map = extract_and_relate_gtbspline_to_bspline(
            patch_spaces, regularity
        )

        # number of element offsets per patch
        num_elements_offset = cumsum([0; collect(get_num_elements.(patch_spaces))])

        function _get_boundary_dof_inds(patch_id::Int, right_bnd::Bool)
            # get dof partitioning of the first patch space
            dof_partition_loc = get_dof_partition(patch_spaces[patch_id])
            # get all non-zero basis function indices at boundary
            patch_el_id = 1
            bnd_id = 1
            if right_bnd
                patch_el_id = get_num_elements(patch_spaces[patch_id])
                bnd_id = 3
            end
            # get indices as per local numbering
            dof_inds_loc = get_basis_indices(patch_spaces[patch_id], patch_el_id)
            nnz_loc = [findfirst(dof_inds_loc .== i) for i in dof_partition_loc[1][bnd_id]]
            # find all non-zero basis function indices at left end of first element
            el_id = num_elements_offset[patch_id] + 1
            if right_bnd
                el_id = num_elements_offset[patch_id + 1]
            end
            dof_inds_global = get_basis_indices(extraction_op, el_id)
            nnz_global = findall(
                get_extraction_coefficients(extraction_op, el_id)[nnz_loc, :] .!= 0
            )
            return unique([
                dof_inds_global[nnz_global[i][2]] for i in eachindex(nnz_global)
            ])
        end

        # Allocate memory for degree of freedom partitioning: note, even if the 1D space is
        # implemented as a multipatch object, the dof partition treats it as a single patch!
        dof_partition = Vector{Vector{Vector{Int}}}(undef, num_patches)
        for i in 1:num_patches
            dof_partition[i] = Vector{Vector{Int}}(undef, 3)
        end
        # Construct the dof-partitioning at the beginning and end of the patch.
        if num_dofs_left >= 0 # the number of dofs has been manually set
            dof_partition[1][1] = collect(1:num_dofs_left)
        else
            dof_partition[1][1] = _get_boundary_dof_inds(1, false)
        end
        if num_dofs_right >= 0 # the number of dofs has been manually set
            dof_partition[num_patches][3] = collect(
                (get_num_basis(extraction_op) - num_dofs_right + 1):get_num_basis(
                    extraction_op
                ),
            )
        else
            dof_partition[num_patches][3] = _get_boundary_dof_inds(num_patches, true)
        end

        # Then build the dof-partitioning at the interior patch interfaces ...
        for i in 2:(num_patches)
            dof_partition[i - 1][3] = _get_boundary_dof_inds(i - 1, true)
            dof_partition[i][1] = _get_boundary_dof_inds(i, false)
        end
        # ... and then the interiors.
        for i in 1:num_patches
            nel1 = num_elements_offset[i]
            nel2 = num_elements_offset[i + 1]
            bnd_dofs = vcat(dof_partition[i][1], dof_partition[i][3])
            dof_partition[i][2] = setdiff(
                get_basis_indices(extraction_op, nel1 + 1), bnd_dofs
            )
            for j in (nel1 + 1):nel2
                append!(
                    dof_partition[i][2],
                    setdiff(get_basis_indices(extraction_op, j), bnd_dofs),
                )
            end
            dof_partition[i][2] = unique(dof_partition[i][2])
        end

        return new{
            T, typeof(geometry), typeof(parametric_geometry), get_EI_types(extraction_op)...
        }(
            patch_spaces,
            geometry,
            parametric_geometry,
            extraction_op,
            dof_partition,
            regularity,
            num_dofs_left,
            num_dofs_right,
            gtb_spline_to_b_spline_map,
        )
    end
end

function get_num_local_basis_per_patch(space::GTBSplineSpace)
    return [
        get_num_basis(get_patch_spaces(space)[patch_id]) for
        patch_id in get_num_patches(space)
    ]
end

function get_element_lengths(space::GTBSplineSpace, element_id::Int)
    patch_id, local_element_id = get_patch_and_local_element_id(space, element_id)

    return get_element_lengths(get_patch_spaces(space)[patch_id], local_element_id)
end

function get_element_vertices(space::GTBSplineSpace, element_id::Int)
    patch_id, local_element_id = get_patch_and_local_element_id(space, element_id)

    return get_element_vertices(get_patch_spaces(space)[patch_id], local_element_id)
end

function get_local_basis(
    space::GTBSplineSpace, element_id::Int, xi::Points.AbstractPoints{1}, nderivatives::Int
)
    # We need space ID and local element ID to know which function space to evaluate.
    patch_id, patch_element_id = get_patch_and_local_element_id(space, element_id)

    return evaluate(get_patch_spaces(space)[patch_id], patch_element_id, xi, nderivatives)
end

get_patch_spaces(space::GTBSplineSpace) = space.patch_spaces
function get_max_local_dim(space::GTBSplineSpace)
    return maximum(get_max_local_dim.(get_patch_spaces(space)))
end

function get_derivative_space(space::GTBSplineSpace)
    patch_spaces_der = [
        get_derivative_space(get_patch_spaces(space)[patch_id]) for
        patch_id in 1:get_num_patches(space)
    ]
    regularity_der = space.regularity .- 1
    regularity_der = [max(r, -1) for r in regularity_der]

    return GTBSplineSpace(
        patch_spaces_der,
        regularity_der,
        max(space.num_dofs_left - 1, -1),
        max(space.num_dofs_right - 1, -1),
    )
end

function get_support(space::GTBSplineSpace, basis_id::Int)
    # get the B-splines that form this GTB-spline
    bspline_ids = space.gtb_spline_to_b_spline_map[basis_id]
    # Number of local basis functions
    num_local_basis = get_num_local_basis_per_patch(space)
    num_local_basis_offset = cumsum([0; num_local_basis...])

    # find the supports of B-splines
    function _get_bspline_support(basis_id::Int)
        patch_id = findlast(c -> c < basis_id, num_local_basis_offset)
        basis_id -= num_local_basis_offset[patch_id]
        return get_global_element_id.(
            Ref(space),
            Ref(patch_id),
            get_support(get_patch_spaces(space)[patch_id], basis_id),
        )
    end
    return union!(_get_bspline_support.(bspline_ids)...)
end

function assemble_global_extraction_matrix(
    space::GTBSplineSpace{num_patches}
) where {num_patches}
    # Number of global basis functions
    num_global_basis = get_num_basis(space)
    # Number of elements
    nel = get_num_elements(space)
    # Number of local basis functions
    num_local_basis = get_num_local_basis_per_patch(space)
    num_local_basis_offset = cumsum([0; num_local_basis...])
    # Initialize the global extraction matrix
    global_extraction_matrix = zeros(Float64, num_local_basis_offset[end], num_global_basis)

    # Loop over all patches
    for el_id in 1:nel
        patch_id, local_element_id = get_patch_and_local_element_id(space, el_id)
        # get extraction coefficients on this element
        extraction_coefficients = get_extraction_coefficients(space, el_id)
        global_basis_indices = get_basis_indices(space, el_id)
        # get local basis indices
        local_basis_indices =
            get_basis_indices(get_patch_spaces(space)[patch_id], local_element_id) .+
            num_local_basis_offset[patch_id]

        # Assemble the global extraction matrix
        global_extraction_matrix[local_basis_indices, global_basis_indices] =
            extraction_coefficients
    end

    return SparseArrays.sparse(global_extraction_matrix)
end

get_constructor_num_dofs_left(space::GTBSplineSpace) = space.num_dofs_left
get_constructor_num_dofs_right(space::GTBSplineSpace) = space.num_dofs_right
get_patch_interface_regularities(space::GTBSplineSpace) = space.regularity

function get_basis_integrals(
    space::GTBSplineSpace{num_patches}, element_id::Int
) where {num_patches}
    patch_id, local_element_id = get_patch_and_local_element_id(space, element_id)
    local_basis_integrals = get_basis_integrals(
        get_patch_spaces(space)[patch_id], local_element_id
    )
    extraction_coefficients = get_extraction_coefficients(space, element_id)

    return extraction_coefficients' * local_basis_integrals
end
