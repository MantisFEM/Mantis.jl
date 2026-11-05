############################################################################################
#                                    Form construction                                     #
############################################################################################
function build_form_field(form::AbstractFormSpace, label::Nothing=nothing)
    return FormField(form, zeros(get_num_basis(form)), Forms.get_label(form))
end
function build_form_field(form::AbstractFormSpace, label::AbstractString)
    return FormField(form, zeros(get_num_basis(form)), label)
end

function build_form_field(
    form::AbstractFormSpace, coeffs::Vector{Float64}, label::Nothing=nothing
)
    return FormField(form, coeffs, Forms.get_label(form))
end
function build_form_field(
    form::AbstractFormSpace, coeffs::Vector{Float64}, label::AbstractString
)
    return FormField(form, coeffs, label)
end

function build_form_fields(
    form_spaces::FS, labels::Nothing=nothing
) where {num_forms, FS <: NTuple{num_forms, AbstractFormSpace}}
    new_labels = ntuple(num_forms) do _
        return nothing
    end

    return map(build_form_field, form_spaces, new_labels)
end
function build_form_fields(
    form_spaces::FS, labels::L
) where {
    num_forms,
    FS <: NTuple{num_forms, AbstractFormSpace},
    L <: NTuple{num_forms, AbstractString},
}
    return map(build_form_field, form_spaces, labels)
end

function build_form_fields(
    form_spaces::FS, coeffs::Vector{Float64}, labels::Nothing=nothing
) where {num_forms, FS <: NTuple{num_forms, AbstractFormSpace}}
    new_labels = ntuple(num_forms) do _
        return nothing
    end

    num_basis_per_form = map(get_num_basis, form_spaces)
    start_ids = (0, cumsum(num_basis_per_form)...)
    split_coeffs = ntuple(num_forms) do i
        return coeffs[(start_ids[i] + 1):start_ids[i + 1]]
    end

    return map(build_form_field, form_spaces, split_coeffs, new_labels)
end

function build_form_fields(
    form_spaces::FS, coeffs::Vector{Float64}, labels::L
) where {
    num_forms, FS <: NTuple{num_forms, AbstractFormSpace}, L <: NTuple{num_forms, String}
}
    num_basis_per_form = map(get_num_basis, form_spaces)
    start_ids = (0, cumsum(num_basis_per_form)...)
    split_coeffs = ntuple(num_forms) do i
        return coeffs[(start_ids[i] + 1):start_ids[i + 1]]
    end

    return map(build_form_field, form_spaces, split_coeffs, labels)
end

################################################################################
# Tensor-product B-spline de Rham complex
################################################################################

"""
    get_basis_index_combinations(manifold_dim::Int, form_rank::Int)

Generate all possible k-form basis index combinations.

# Arguments
- `manifold_dim::Int`: the dimension of the manifold.
- `form_rank::Int`: the rank of the form.

# Returns
- `NTuple{binomial(manifold_dim, form_rank), Vector{Int}}`: the basis index combinations.
"""
function get_basis_index_combinations(manifold_dim::Int, form_rank::Int)

    # generate all possible k-form basis index combinations
    if form_rank == 2 && manifold_dim == 3
        # canonical ordering of the degree-deficit combinations
        return ([2, 3], [1, 3], [1, 2])::NTuple{3, Vector{Int}}
    else
        return tuple(
            Combinatorics.combinations(1:manifold_dim, form_rank)...
        )::NTuple{binomial(manifold_dim, form_rank), Vector{Int}}
    end
end

"""
    create_tensor_product_bspline_de_rham_complex(
        starting_points::NTuple{manifold_dim, Float64},
        box_sizes::NTuple{manifold_dim, Float64},
        num_elements::NTuple{manifold_dim, Int},
        section_spaces::NTuple{manifold_dim, F},
        regularities::NTuple{manifold_dim, Int},
        geometry::G,
    ) where {
        manifold_dim,
        F <: FunctionSpaces.AbstractCanonicalSpace,
        G <: Geometry.AbstractGeometry{manifold_dim},
    }

Create a tensor-product B-spline de Rham complex.

# Arguments
- `starting_points::NTuple{manifold_dim, Float64}`: the starting points of the domain.
- `box_sizes::NTuple{manifold_dim, Float64}`: the sizes of the domain.
- `num_elements::NTuple{manifold_dim, Int}`: the number of elements in each direction.
- `section_spaces::NTuple{manifold_dim, F}`: the section spaces.
- `regularities::NTuple{manifold_dim, Int}`: the regularities of the B-spline spaces.
- `geometry::G`: the geometry of the domain.

# Returns
- `::Tuple{<:AbstractFormSpace{manifold_dim, form_rank}}`: Tuple with the form
    spaces of the complex, for each `form_rank` from `0` to `manifold_dim+1`.
"""
function create_tensor_product_bspline_de_rham_complex(
    starting_points::NTuple{manifold_dim, Float64},
    box_sizes::NTuple{manifold_dim, Float64},
    num_elements::NTuple{manifold_dim, Int},
    section_spaces::NTuple{manifold_dim, F},
    regularities::NTuple{manifold_dim, Int},
) where {manifold_dim, F <: FunctionSpaces.AbstractCanonicalSpace}

    # number of dofs on the left and right boundary of the domain
    # n_dofs_left = tuple((1 for _ in 1:manifold_dim)...)
    # n_dofs_right = tuple((1 for _ in 1:manifold_dim)...)

    # store all univariate FEM spaces helper
    fem_spaces = Vector{NTuple{manifold_dim, FunctionSpaces.AbstractFESpace{1, 1}}}(
        undef, 2
    )
    # first, create all univariate FEM spaces corresponding to directional-zero forms
    fem_spaces[1] = FunctionSpaces.create_dim_wise_bspline_spaces(
        starting_points, box_sizes, num_elements, section_spaces, regularities
    )
    # next, create all univariate FEM spaces corresponding to directional-one forms
    fem_spaces[2] = map(FunctionSpaces.get_derivative_space, fem_spaces[1])

    # Build all the form spaces of the complex.
    form_spaces = ntuple(manifold_dim + 1) do k
        k = k - 1 # Because form ranks range from 0 to manifold_dim.
        # Get k-form basis indices, these also inform the directional degree-deficits.
        k_form_basis_idxs = get_basis_index_combinations(manifold_dim, k)
        num_form_components = length(k_form_basis_idxs)
        # Generate tuple with all the k-form finite element spaces.
        k_form_fem_spaces = ntuple(num_form_components) do component
            # By default, use direction-zero forms...
            fem_space_idxs = ones(Int, manifold_dim)
            # ...unless the basis index is present in the k-form basis indices.
            fem_space_idxs[k_form_basis_idxs[component]] .= 2
            # Build and store factor spaces of the tensor-product FEM space.
            tp_factor_spaces = ntuple(manifold_dim) do dim
                return fem_spaces[fem_space_idxs[dim]][dim]
            end
            # Build and return the corresponding tensor-product FEM space.
            return FunctionSpaces.TensorProductSpace(tp_factor_spaces)
        end
        if num_form_components == 1
            return FormSpace(k, k_form_fem_spaces[1], "ω_$k")
        else
            return FormSpace(k, FunctionSpaces.DirectSumSpace(k_form_fem_spaces), "ω_$k")
        end
    end

    return form_spaces
end

function create_tensor_product_bspline_de_rham_complex(
    starting_points::NTuple{manifold_dim, Float64},
    box_sizes::NTuple{manifold_dim, Float64},
    num_elements::NTuple{manifold_dim, Int},
    section_spaces::NTuple{manifold_dim, F},
    regularities::NTuple{manifold_dim, Int},
    pullback::Type{P},
    destination::Type{D}=Canonical,
) where {
    manifold_dim,
    F <: FunctionSpaces.AbstractCanonicalSpace,
    P <: AbstractPullback,
    D <: AbstractPullbackLocation,
}
    spaces = create_tensor_product_bspline_de_rham_complex(
        starting_points, box_sizes, num_elements, section_spaces, regularities
    )
    return map(pullback, spaces, ntuple(i -> destination, manifold_dim + 1))
end

"""
    create_tensor_product_bspline_de_rham_complex(
        starting_points::NTuple{manifold_dim, Float64},
        box_sizes::NTuple{manifold_dim, Float64},
        num_elements::NTuple{manifold_dim, Int},
        section_spaces::NTuple{manifold_dim, F},
        regularities::NTuple{manifold_dim, Int},
		mapping::M,
    ) where {
        manifold_dim,
        F <: FunctionSpaces.AbstractCanonicalSpace,
    	M <: Geometry.AbstractMapping{manifold_dim},
    }

Create a tensor-product B-spline de Rham complex.

# Arguments
- `starting_points::NTuple{manifold_dim, Float64}`: the starting points of the domain.
- `box_sizes::NTuple{manifold_dim, Float64}`: the sizes of the domain.
- `num_elements::NTuple{manifold_dim, Int}`: the number of elements in each direction.
- `section_spaces::NTuple{manifold_dim, F}`: the section spaces.
- `regularities::NTuple{manifold_dim, Int}`: the regularities of the B-spline spaces.
- `mapping::M`: the mapping that applied to be base geometry.

# Returns
- `::Tuple{<:AbstractFormSpace{manifold_dim, form_rank}}`: Tuple with the form
    spaces of the complex, for each `form_rank` from `0` to `manifold_dim+1`.
"""
function create_tensor_product_bspline_de_rham_complex(
    starting_points::NTuple{manifold_dim, Float64},
    box_sizes::NTuple{manifold_dim, Float64},
    num_elements::NTuple{manifold_dim, Int},
    section_spaces::NTuple{manifold_dim, F},
    regularities::NTuple{manifold_dim, Int},
    mapping::M,
) where {
    manifold_dim,
    F <: FunctionSpaces.AbstractCanonicalSpace,
    M <: Geometry.AbstractMapping{manifold_dim},
}

    # number of dofs on the left and right boundary of the domain
    # n_dofs_left = tuple((1 for _ in 1:manifold_dim)...)
    # n_dofs_right = tuple((1 for _ in 1:manifold_dim)...)

    # store all univariate FEM spaces helper
    fem_spaces = Vector{NTuple{manifold_dim, FunctionSpaces.AbstractFESpace{1, 1}}}(
        undef, 2
    )
    # first, create all univariate FEM spaces corresponding to directional-zero forms
    fem_spaces[1] = FunctionSpaces.create_dim_wise_bspline_spaces(
        starting_points, box_sizes, num_elements, section_spaces, regularities
    )
    # next, create all univariate FEM spaces corresponding to directional-one forms
    fem_spaces[2] = map(FunctionSpaces.get_derivative_space, fem_spaces[1])

    # Build all the form spaces of the complex.
    form_spaces = ntuple(manifold_dim + 1) do k
        k = k - 1 # Because form ranks range from 0 to manifold_dim.
        # Get k-form basis indices, these also inform the directional degree-deficits.
        k_form_basis_idxs = get_basis_index_combinations(manifold_dim, k)
        num_form_components = length(k_form_basis_idxs)
        # Generate tuple with all the k-form finite element spaces.
        k_form_fem_spaces = ntuple(num_form_components) do component
            # By default, use direction-zero forms...
            fem_space_idxs = ones(Int, manifold_dim)
            # ...unless the basis index is present in the k-form basis indices.
            fem_space_idxs[k_form_basis_idxs[component]] .= 2
            # Build and store factor spaces of the tensor-product FEM space.
            tp_factor_spaces = ntuple(manifold_dim) do dim
                return fem_spaces[fem_space_idxs[dim]][dim]
            end
            # Build and return the corresponding tensor-product FEM space.
            return FunctionSpaces.TensorProductSpace(tp_factor_spaces, mapping)
        end
        if num_form_components == 1
            return FormSpace(k, k_form_fem_spaces[1], "ω_$k")
        else
            return FormSpace(k, FunctionSpaces.DirectSumSpace(k_form_fem_spaces), "ω_$k")
        end
    end

    return form_spaces
end

function create_tensor_product_bspline_de_rham_complex(
    starting_points::NTuple{manifold_dim, Float64},
    box_sizes::NTuple{manifold_dim, Float64},
    num_elements::NTuple{manifold_dim, Int},
    section_spaces::NTuple{manifold_dim, F},
    regularities::NTuple{manifold_dim, Int},
    mapping::M,
    pullback::Type{P},
    destination::Type{D}=Canonical,
) where {
    manifold_dim,
    F <: FunctionSpaces.AbstractCanonicalSpace,
    M <: Geometry.AbstractMapping{manifold_dim},
    P <: AbstractPullback,
    D <: AbstractPullbackLocation,
}
    spaces = create_tensor_product_bspline_de_rham_complex(
        starting_points, box_sizes, num_elements, section_spaces, regularities, mapping
    )
    return map(pullback, spaces, ntuple(i -> destination, manifold_dim + 1))
end

"""
    create_tensor_product_bspline_de_rham_complex(
        starting_points::NTuple{manifold_dim, Float64},
        box_sizes::NTuple{manifold_dim, Float64},
        num_elements::NTuple{manifold_dim, Int},
        degrees::NTuple{manifold_dim, Int},
        regularities::NTuple{manifold_dim, Int},
    ) where {manifold_dim}

Create a tensor-product B-spline de Rham complex.

# Arguments
- `starting_points::NTuple{manifold_dim, Float64}`: the starting points of the domain.
- `box_sizes::NTuple{manifold_dim, Float64}`: the sizes of the domain.
- `num_elements::NTuple{manifold_dim, Int}`: the number of elements in each direction.
- `degrees::NTuple{manifold_dim, Int}`: the degrees of the B-spline spaces.
- `regularities::NTuple{manifold_dim, Int}`: the regularities of the B-spline spaces.

# Returns
- `Vector{AbstractFormSpace}`: the `manifold_dim+1` form spaces of the complex.
"""
function create_tensor_product_bspline_de_rham_complex(
    starting_points::NTuple{manifold_dim, Float64},
    box_sizes::NTuple{manifold_dim, Float64},
    num_elements::NTuple{manifold_dim, Int},
    degrees::NTuple{manifold_dim, Int},
    regularities::NTuple{manifold_dim, Int},
) where {manifold_dim}
    return create_tensor_product_bspline_de_rham_complex(
        starting_points,
        box_sizes,
        num_elements,
        map(FunctionSpaces.Bernstein, degrees),
        regularities,
    )
end

function create_tensor_product_bspline_de_rham_complex(
    starting_points::NTuple{manifold_dim, Float64},
    box_sizes::NTuple{manifold_dim, Float64},
    num_elements::NTuple{manifold_dim, Int},
    degrees::NTuple{manifold_dim, Int},
    regularities::NTuple{manifold_dim, Int},
    pullback::Type{P},
    destination::Type{D}=Canonical,
) where {manifold_dim, P <: AbstractPullback, D <: AbstractPullbackLocation}
    spaces = create_tensor_product_bspline_de_rham_complex(
        starting_points, box_sizes, num_elements, degrees, regularities
    )
    return map(pullback, spaces, ntuple(i -> destination, manifold_dim + 1))
end

"""
    create_curvilinear_tensor_product_bspline_de_rham_complex(
        starting_points::NTuple{manifold_dim, Float64},
        box_sizes::NTuple{manifold_dim, Float64},
        num_elements::NTuple{manifold_dim, Int},
        section_spaces::NTuple{manifold_dim, F},
        regularities::NTuple{manifold_dim, Int},
    ) where {manifold_dim, F <: FunctionSpaces.AbstractCanonicalSpace}

Create a tensor-product B-spline de Rham complex on a crazy mesh.

# Arguments
- `starting_points::NTuple{manifold_dim, Float64}`: the starting points of the domain.
- `box_sizes::NTuple{manifold_dim, Float64}`: the sizes of the domain.
- `num_elements::NTuple{manifold_dim, Int}`: the number of elements in each direction.
- `section_spaces::NTuple{manifold_dim, F}`: the section spaces.
- `regularities::NTuple{manifold_dim, Int}`: the regularities of the B-spline spaces.

# Returns
- `Vector{AbstractFormSpace}`: the `manifold_dim+1` form spaces of the complex.
"""
function create_curvilinear_tensor_product_bspline_de_rham_complex(
    starting_points::NTuple{manifold_dim, Float64},
    box_sizes::NTuple{manifold_dim, Float64},
    num_elements::NTuple{manifold_dim, Int},
    section_spaces::NTuple{manifold_dim, F},
    regularities::NTuple{manifold_dim, Int};
    c::Float64=0.1,
) where {manifold_dim, F <: FunctionSpaces.AbstractCanonicalSpace}
    mapping = Geometry.create_curvilinear_mapping(starting_points, box_sizes, c)

    return create_tensor_product_bspline_de_rham_complex(
        starting_points, box_sizes, num_elements, section_spaces, regularities, mapping
    )
end

"""
    create_curvilinear_tensor_product_bspline_de_rham_complex(
        starting_points::NTuple{manifold_dim, Float64},
        box_sizes::NTuple{manifold_dim, Float64},
        num_elements::NTuple{manifold_dim, Int},
        degrees::NTuple{manifold_dim, Int},
        regularities::NTuple{manifold_dim, Int},
    ) where {manifold_dim}

Create a tensor-product B-spline de Rham complex on a crazy geometry.

# Arguments
- `starting_points::NTuple{manifold_dim, Float64}`: the starting points of the domain.
- `box_sizes::NTuple{manifold_dim, Float64}`: the sizes of the domain.
- `num_elements::NTuple{manifold_dim, Int}`: the number of elements in each direction.
- `degrees::NTuple{manifold_dim, Int}`: the degrees of the B-spline spaces.
- `regularities::NTuple{manifold_dim, Int}`: the regularities of the B-spline spaces.

# Returns
- `Vector{AbstractFormSpace}`: the `manifold_dim+1` form spaces of the complex.
"""
function create_curvilinear_tensor_product_bspline_de_rham_complex(
    starting_points::NTuple{manifold_dim, Float64},
    box_sizes::NTuple{manifold_dim, Float64},
    num_elements::NTuple{manifold_dim, Int},
    degrees::NTuple{manifold_dim, Int},
    regularities::NTuple{manifold_dim, Int};
    c::Float64=0.1,
) where {manifold_dim}
    return create_curvilinear_tensor_product_bspline_de_rham_complex(
        starting_points,
        box_sizes,
        num_elements,
        map(FunctionSpaces.Bernstein, degrees),
        regularities;
        c=c,
    )
end

############################################################################################
#                               Hierarchical de Rham complex                               #
############################################################################################

"""
	create_hierarchical_de_rham_complex(
	    starting_points::NTuple{manifold_dim, Float64},
	    box_sizes::NTuple{manifold_dim, Float64},
	    num_elements::NTuple{manifold_dim, Int},
	    section_spaces::NTuple{manifold_dim, F},
	    regularities::NTuple{manifold_dim, Int},
	    num_subdivisions::NTuple{manifold_dim, Int},
	    ::Type{S},
	    ::Type{B},
	) where {
	    manifold_dim,
	    F <: FunctionSpaces.AbstractCanonicalSpace,
	    S <: FunctionSpaces.SelectionAlgorithm,
	    B <: FunctionSpaces.BasisType,
	}

Construct a hierarchical discrete de Rham complex of finite element spaces over a
tensor-product geometry, equivalent to a Cartesian grid, in `manifold_dim` dimensions.

This routine initializes, for each form degree `k = 0,…,manifold_dim`, a hierarchical
B-spline space of differential `k`‑forms without refinement. All the spaces share the same
[`Geometry.HierarchicalGeometry`](@ref), whose finest level is obtained by subdividing the
elements of the coarsest level by `num_subdivisions`, and is empty until refined with
[`update_hierarchical_de_rham_complex`](@ref).

!!! note
    Only complexes where all form spaces have a single component are supported, which
    currently restricts this routine to `manifold_dim = 1`. Multi-component hierarchical
    spaces are waiting for the multi-component extraction overhaul.

See also [`create_tensor_product_bspline_de_rham_complex`](@ref) and
[`FunctionSpaces.HierarchicalSpace`](@ref).

# Arguments
- `::Type{S}`: The algorithm used to select the active basis functions, such as
    [`FunctionSpaces.SelectionStandard`](@ref) or [`FunctionSpaces.SelectionSimple`](@ref).
- `::Type{B}`: The hierarchical basis representation, such as truncated hierarchical
    B-splines, [`FunctionSpaces.THB`](@ref), or hierarchical B-splines,
    [`FunctionSpaces.HB`](@ref).

# Returns
- A tuple with the `manifold_dim + 1` spaces that form the de Rham complex.
"""
function create_hierarchical_de_rham_complex(
    starting_points::NTuple{manifold_dim, Float64},
    box_sizes::NTuple{manifold_dim, Float64},
    num_elements::NTuple{manifold_dim, Int},
    section_spaces::NTuple{manifold_dim, F},
    regularities::NTuple{manifold_dim, Int},
    num_subdivisions::NTuple{manifold_dim, Int},
    ::Type{S},
    ::Type{B},
) where {
    manifold_dim,
    F <: FunctionSpaces.AbstractCanonicalSpace,
    S <: FunctionSpaces.SelectionAlgorithm,
    B <: FunctionSpaces.BasisType,
}
    # store all univariate FEM spaces helper
    fem_spaces = Vector{NTuple{manifold_dim, FunctionSpaces.AbstractFESpace{1, 1}}}(
        undef, 2
    )
    # first, create all univariate FEM spaces corresponding to directional-zero forms
    fem_spaces[1] = FunctionSpaces.create_dim_wise_bspline_spaces(
        starting_points, box_sizes, num_elements, section_spaces, regularities
    )
    # next, create all univariate FEM spaces corresponding to directional-one forms
    fem_spaces[2] = map(FunctionSpaces.get_derivative_space, fem_spaces[1])

    # Build the tensor-product FEM spaces of all the forms on the coarsest level.
    tp_spaces = ntuple(manifold_dim + 1) do k
        k = k - 1 # Because form ranks range from 0 to manifold_dim.
        # Get k-form basis indices, these also inform the directional degree-deficits.
        k_form_basis_idxs = get_basis_index_combinations(manifold_dim, k)
        if length(k_form_basis_idxs) > 1
            # TODO: Waiting for multi-component extraction overhaul.
            # https://github.com/MantisFEM/Mantis.jl/discussions/421
            return throw(
                ArgumentError(
                    LazyString(
                        "Hierarchical de Rham complexes with multi-component form ",
                        "spaces are not supported yet. Got ",
                        length(k_form_basis_idxs),
                        " components for the ",
                        k,
                        "-forms in ",
                        manifold_dim,
                        " dimensions.",
                    ),
                ),
            )
        end

        # By default, use direction-zero forms...
        fem_space_idxs = ones(Int, manifold_dim)
        # ...unless the basis index is present in the k-form basis indices.
        fem_space_idxs[first(k_form_basis_idxs)] .= 2
        # Build the tensor-product FEM space from its factor spaces.
        tp_factor_spaces = ntuple(manifold_dim) do dim
            return fem_spaces[fem_space_idxs[dim]][dim]
        end

        return FunctionSpaces.TensorProductSpace(tp_factor_spaces)
    end

    # The spaces of all forms share the same hierarchical geometry. Its coarsest level is
    # fully active, while its finest level is empty until the complex is refined.
    basis_scalings = map(
        space -> FunctionSpaces.scaling_uniform(space, num_subdivisions), tp_spaces
    )
    geometry_scaling = Geometry.scaling_uniform(
        FunctionSpaces.get_parametric_geometry(first(tp_spaces)),
        FunctionSpaces.get_parametric_geometry(get_child(first(basis_scalings))),
        num_subdivisions,
    )
    active_elements = ActiveInfo([collect(1:prod(num_elements)), Int[]])
    geometry = Geometry.HierarchicalGeometry(active_elements, (geometry_scaling,))

    form_spaces = ntuple(manifold_dim + 1) do k
        hierarchical_space = FunctionSpaces.HierarchicalSpace(
            geometry, (basis_scalings[k],), S, B
        )

        return FormSpace(k - 1, hierarchical_space, "ω_$(k - 1)")
    end

    return form_spaces
end

function create_hierarchical_de_rham_complex(
    starting_points::NTuple{manifold_dim, Float64},
    box_sizes::NTuple{manifold_dim, Float64},
    num_elements::NTuple{manifold_dim, Int},
    degrees::NTuple{manifold_dim, Int},
    regularities::NTuple{manifold_dim, Int},
    num_subdivisions::NTuple{manifold_dim, Int},
    ::Type{S},
    ::Type{B},
) where {
    manifold_dim, S <: FunctionSpaces.SelectionAlgorithm, B <: FunctionSpaces.BasisType
}
    return create_hierarchical_de_rham_complex(
        starting_points,
        box_sizes,
        num_elements,
        map(FunctionSpaces.Bernstein, degrees),
        regularities,
        num_subdivisions,
        S,
        B,
    )
end

"""
	update_hierarchical_de_rham_complex(
		complex::C,
		elements::Vector{Int};
		num_subdivisions::NTuple{manifold_dim, Int}=ntuple(_ -> 2, manifold_dim),
	) where {manifold_dim, num_forms, C <: NTuple{num_forms, AbstractFormSpace{manifold_dim}}}

Returns a refined hierarchical de Rham complex, based on the given `complex` and the marked
`elements`.

The marked elements are refined in the hierarchical geometry shared by all the spaces of the
complex, and then all the spaces are updated to the refined geometry. If an element on the
finest level is marked, a new level is created by subdividing the elements of the finest
level by `num_subdivisions`.

See also [`create_hierarchical_de_rham_complex`](@ref) and
[`FunctionSpaces.refine`](@ref).

# Arguments
- `complex::C`: The hierarchical B-spline de Rham complex, for example created with
    [`create_hierarchical_de_rham_complex`](@ref).
- `elements::Vector{Int}`: The marked elements, in hierarchical indexing, for example
    obtained with a [`FunctionSpaces.MarkingStrategy`](@ref).

# Keyword Arguments
- `num_subdivisions::NTuple{manifold_dim, Int}`: The number of subdivisions per dimension
    used if a new level is created.

# Returns
- `new_complex<:NTuple{num_forms, AbstractFormSpace}`:A tuple with the `manifold_dim + 1`
	refined spaces that form the de Rham complex.
"""
function update_hierarchical_de_rham_complex(
    complex::C,
    elements::Vector{Int};
    num_subdivisions::NTuple{manifold_dim, Int}=ntuple(_ -> 2, manifold_dim),
) where {manifold_dim, num_forms, C <: NTuple{num_forms, AbstractFormSpace{manifold_dim}}}
    spaces = map(get_fe_space, complex)
    for space in spaces
        if !(space isa FunctionSpaces.HierarchicalSpace)
            # TODO: Waiting for multi-component extraction overhaul.
            # https://github.com/MantisFEM/Mantis.jl/discussions/421
            return throw(
                ArgumentError(
                    LazyString(
                        "All the spaces of the complex should be single-component ",
                        "hierarchical spaces. Got ",
                        Base.typename(typeof(space)).wrapper,
                    ),
                ),
            )
        end
    end

    geometry = FunctionSpaces.get_parametric_geometry(first(spaces))
    if any(space -> !(FunctionSpaces.get_parametric_geometry(space) === geometry), spaces)
        return throw(
            ArgumentError(
                "All the spaces of the complex should share the same hierarchical geometry."
            ),
        )
    end

    # The marked elements are refined level by level, so we convert them to level indexing.
    elements_per_level = [Int[] for _ in 1:Geometry.get_num_levels(geometry)]
    for element_id in unique(elements)
        level, level_id = Geometry.convert_to_level_and_level_id(geometry, element_id)
        push!(elements_per_level[level], level_id)
    end

    # The scalings are only used if a new level is created. The new level of the geometry
    # has to be the parametric geometry of the new level of the spaces.
    basis_scalings = map(spaces) do space
        last_space = get_child(last(get_scalings(FunctionSpaces.get_basis(space))))

        return FunctionSpaces.scaling_uniform(last_space, num_subdivisions)
    end
    last_geometry = get_child(last(get_scalings(Geometry.get_hierarchy(geometry))))
    geometry_scaling = Geometry.scaling_uniform(
        last_geometry,
        FunctionSpaces.get_parametric_geometry(get_child(first(basis_scalings))),
        num_subdivisions,
    )
    for (level, level_elements) in enumerate(elements_per_level)
        if !isempty(level_elements)
            geometry = Geometry.refine(geometry, level, level_elements, geometry_scaling)
        end
    end

    new_complex = ntuple(num_forms) do k
        space = FunctionSpaces.update(spaces[k], geometry, geometry, basis_scalings[k])

        return FormSpace(get_form_rank(complex[k]), space, get_label(complex[k]))
    end

    return new_complex
end

################################################################################
# Polar B-spline de Rham complex
################################################################################

"""
    create_polar_spline_de_rham_complex(
        num_elements::NTuple{2, Int},
        degrees::NTuple{2, Int},
        regularities::NTuple{2, Int},
        R::Float64;
        refine::Bool=false,
        geom_coeffs_tp::Union{Nothing, Array{Float64,3}}=nothing
    )

Create a polar B-spline de Rham complex.

# Arguments
- `num_elements::NTuple{2, Int}`: the number of elements in each direction.
- `degrees::NTuple{2, Int}`: the degrees of the B-spline spaces.
- `regularities::NTuple{2, Int}`: the regularities of the B-spline spaces.
- `R::Float64`: the radius of the domain.
- `refine::Bool=false`: whether to refine the domain.
- `geom_coeffs_tp::Union{Nothing, Array{Float64,3}}=nothing`: the geometry coefficients.

# Returns
- `::Vector{AbstractFormSpace}`: the 3 form spaces of the complex.
- `::Vector{NTuple{N,SparseMatrixCSC{Float64,Int}} where {N}}`: the global extraction operators.
- `::NTuple{2, Array{Float64,3}}`: the geometry coefficients for the underlying tensor-product B-spline spaces.
"""
function create_polar_spline_de_rham_complex(
    num_elements::NTuple{2, Int},
    degrees::NTuple{2, Int},
    regularities::NTuple{2, Int};
    geom_coeffs_tp::Union{Nothing, Array{Float64, 3}}=nothing,
    R::Float64=1.0,
    two_poles::Bool=false,
    box_sizes::NTuple{2, Float64}=(1.0, 1.0),
    refine::Bool=false,
)
    return create_polar_spline_de_rham_complex(
        num_elements,
        FunctionSpaces.Bernstein.(degrees),
        regularities;
        geom_coeffs_tp=geom_coeffs_tp,
        R=R,
        two_poles=two_poles,
        box_sizes=box_sizes,
        refine=refine,
    )
end

"""
    create_polar_spline_de_rham_complex(
        num_elements::NTuple{2, Int},
        section_spaces::F,
        regularities::NTuple{2, Int},
        R::Float64;
        refine::Bool=false,
        geom_coeffs_tp::Union{Nothing, Array{Float64,3}}=nothing
    ) where {F <: NTuple{2, FunctionSpaces.AbstractCanonicalSpace}}

Create a polar B-spline de Rham complex.

# Arguments
- `num_elements::NTuple{2, Int}`: the number of elements in each direction.
- `section_spaces::F`: the section spaces.
- `regularities::NTuple{2, Int}`: the regularities of the B-spline spaces.
- `R::Float64`: the radius of the domain.
- `refine::Bool=false`: whether to refine the domain.
- `geom_coeffs_tp::Union{Nothing, Array{Float64,3}}=nothing`: the geometry coefficients.

# Returns
- `::Vector{AbstractFormSpace}`: the 3 form spaces of the complex.
- `::Vector{NTuple{N,SparseMatrixCSC{Float64,Int}} where {N}}`: the global extraction operators.
- `::NTuple{2, Array{Float64,3}}`: the geometry coefficients for the underlying tensor-product B-spline spaces.
"""
function create_polar_spline_de_rham_complex(
    num_elements::NTuple{2, Int},
    section_spaces::F,
    regularities::NTuple{2, Int};
    R::Float64=1.0,
    two_poles::Bool=false,
    box_sizes::NTuple{2, Float64}=(1.0, 1.0),
    # refine::Bool=false,
) where {F <: NTuple{2, FunctionSpaces.AbstractCanonicalSpace}}
    form_spaces = Vector{AbstractFormSpace}(undef, 3)

    ##############################
    # Geometry
    ##############################
    geometry, geom_coeffs_tp, parametric_geo = FunctionSpaces.create_polar_geometry_data(
        num_elements, section_spaces, regularities; R=R, box_sizes=box_sizes
    )
    # if refine
    #     P_geom, geom_coeffs_tp, num_elements = FunctionSpaces.refine_geometry_data(
    #         P_geom, geom_coeffs_polar; two_poles=two_pole
    #     )
    # end

    ##############################
    # 0-Forms
    ##############################
    P⁰ = FunctionSpaces.create_scalar_polar_spline_space(
        num_elements,
        section_spaces,
        regularities,
        geometry,
        parametric_geo;
        geom_coeffs_tp=geom_coeffs_tp,
        two_poles=two_poles,
        zero_at_poles=false,
        box_sizes=box_sizes,
    )
    form_spaces[1] = FormSpace(0, P⁰, "ω_0")

    ##############################
    # 1-Forms
    ##############################
    P¹ = FunctionSpaces.create_vector_polar_spline_space(
        num_elements,
        section_spaces,
        regularities,
        geometry,
        parametric_geo;
        geom_coeffs_tp=geom_coeffs_tp,
        two_poles=two_poles,
        box_sizes=box_sizes,
    )
    form_spaces[2] = FormSpace(1, P¹, "ω_1")

    ##############################
    # 2-Forms
    ##############################
    P² = FunctionSpaces.create_scalar_polar_spline_space(
        num_elements,
        section_spaces,
        regularities,
        geometry,
        parametric_geo;
        geom_coeffs_tp=geom_coeffs_tp,
        two_poles=two_poles,
        zero_at_poles=true,
        box_sizes=box_sizes,
    )
    form_spaces[3] = FormSpace(2, P², "ω_2")

    return form_spaces
end

############################################################################################
#                                   Boundary conditions                                    #
############################################################################################

"""
    set_dirichlet_boundary_conditions(form::AbstractFormSpace, value::Float64)

Creates a dictionary of Dirichlet boundary conditions for a given form space.

# Arguments
- `form::AbstractFormSpace`: The form for which to compute the boundary conditions.
- `value::Float64`: The value of the Dirichlet boundary condition.

# Returns
- `::Dict{Int, Float64}`: The dictionary of Dirichlet boundary conditions.
"""
function set_dirichlet_boundary_conditions(form::AbstractFormSpace, value::Float64)
    return Dict{Int, Float64}(i => value for i in trace_basis_idxs(form))
end

"""
    trace_basis_idxs(
        form::AbstractForm{manifold_dim, form_rank, expression_rank}
    ) where {manifold_dim, form_rank, expression_rank}

Creates a list of basis function idxs which control the trace of the form on the boundary.

# Arguments
- `form::AbstractForm`: The form for which to compute the boundary conditions.

# Returns
- `Vector{Int}`: The list of basis idxs.
"""
function trace_basis_idxs(
    form::AbstractForm{manifold_dim, form_rank, expression_rank}
) where {manifold_dim, form_rank, expression_rank}
    if FunctionSpaces.get_num_patches(get_fe_space(form)) > 1
        # This will require topological information to know which interfaces are outer
        # boundaries.
        throw(ArgumentError("trace_basis_idxs not implemented for multipatch geometries"))
    end
    dof_partition = FunctionSpaces.get_dof_partition(get_fe_space(form))
    num_sides = 3^manifold_dim
    basis_idxs = [
        i for j in setdiff(1:num_sides, Int((num_sides + 1) / 2)) for
        i in dof_partition[1][j]
    ]
    return basis_idxs
end

# All components of a form evaluation share the same (global) basis indices per expression,
# see [`evaluate`](@ref). Operators that combine several components into a single output
# component (e.g. `d`, `★`, `∧`) can therefore simply add the (weighted) evaluations of the
# combined components. The helpers below implement this.

"""
    _allocate_component_matrix(
        num_points::Int,
        indices::AbstractVector{<:AbstractVector{Int}},
        ::Val{expression_rank};
        T=Float64,
    ) where {expression_rank}

Allocates a zero array to store the evaluation of a component of an expression with the
given indices.

# Arguments
- `num_points::Int`: The number of evaluation points.
- `indices::AbstractVector{<:AbstractVector{Int}}`: The indices of the expression, per
    expression. See [`evaluate`](@ref).
- `::Val{expression_rank}`: The expression rank. Should be constructed from a type
    parameter, so that it is known at compile time. For expression rank 0, the (dummy)
    `indices` are ignored.

# Returns
- `::Array{T, 1 + expression_rank}`: Zero array of size
    `(num_points, length.(indices[1:expression_rank])...)`.

# Examples
```jldoctest
using Mantis

Mantis.Forms._allocate_component_matrix(2, [[3, 5, 7, 8]], Val(1))

# output

2×4 Matrix{Float64}:
 0.0  0.0  0.0  0.0
 0.0  0.0  0.0  0.0
```
"""
function _allocate_component_matrix(
    num_points::Int,
    indices::AbstractVector{<:AbstractVector{Int}},
    ::Val{expression_rank};
    T=Float64,
) where {expression_rank}
    return zeros(T, num_points, ntuple(e -> length(indices[e]), Val(expression_rank))...)
end

"""
    _add_outer_product!(
        out::AbstractArray{T},
        values_1::AbstractArray{T, num_dims_1},
        values_2::AbstractArray{T, num_dims_2},
        weight,
        ::Val{expression_rank_1},
        ::Val{expression_rank_2},
    ) where {T, num_dims_1, num_dims_2, expression_rank_1, expression_rank_2}

Adds the point-wise (outer) product of the evaluations of two components, scaled by
`weight`, to `out`, i.e. `out[p, j₁…, j₂…] += weight * values_1[p, j₁…] * values_2[p, j₂…]`.

# Arguments
- `out::AbstractArray{T}`: Array of size `(num_points, size(values_1)[2:end]...,
    size(values_2)[2:end]...)`. Modified in-place.
- `values_1::AbstractArray{T}`, `values_2::AbstractArray{T}`: Evaluations of the components
    to multiply, with the evaluation points along the first dimension, followed by one
    dimension per expression.
- `weight`: The scaling of the product.
- `::Val{expression_rank_1}`, `::Val{expression_rank_2}`: The expression ranks of
    `values_1` and `values_2`. Should be constructed from type parameters, so that they are
    known at compile time.

# Returns
- `out::AbstractArray{T}`.

# Examples
Computes `-α ⊗ β` for an `α` with two basis functions and a `β` with three basis functions:
```jldoctest
using Mantis

out = zeros(1, 2, 3)
Mantis.Forms._add_outer_product!(out, [1.0 2.0], [10.0 20.0 30.0], -1.0, Val(1), Val(1))

# output

1×2×3 Array{Float64, 3}:
[:, :, 1] =
 -10.0  -20.0

[:, :, 2] =
 -20.0  -40.0

[:, :, 3] =
 -30.0  -60.0
```
"""
function _add_outer_product!(
    out::AbstractArray{T},
    values_1::AbstractArray{T, num_dims_1},
    values_2::AbstractArray{T, num_dims_2},
    weight,
    val_1::Val{expression_rank_1},
    val_2::Val{expression_rank_2},
) where {T, num_dims_1, num_dims_2, expression_rank_1, expression_rank_2}
    expression_axes_1 = ntuple(e -> axes(values_1, 1 + e), val_1)
    expression_axes_2 = ntuple(e -> axes(values_2, 1 + e), val_2)
    point_axis = axes(out, 1)
    # We do the following dimension checks since we use `@inbounds` below.
    if num_dims_1 != (1 + expression_rank_1) ||
        num_dims_2 != (1 + expression_rank_2) ||
        axes(out) != (point_axis, expression_axes_1..., expression_axes_2...) ||
        axes(values_1, 1) != point_axis ||
        axes(values_2, 1) != point_axis
        throw(
            DimensionMismatch("The sizes of `out`, `values_1` and `values_2` do not match.")
        )
    end

    @inbounds for j_2 in CartesianIndices(expression_axes_2),
        j_1 in CartesianIndices(expression_axes_1)

        @simd for p in point_axis
            out[p, j_1, j_2] += weight * values_1[p, j_1] * values_2[p, j_2]
        end
    end

    return out
end

"""
    _add_weighted!(
        out::AbstractArray{T, num_dims},
        values::AbstractArray{T, num_dims},
        weights::Union{T, AbstractVector{T}},
    ) where {T, num_dims}

Adds the evaluation of a component, scaled per point by `weights`, to `out`, i.e.
`out[p, j…] += weights[p] * values[p, j…]`.

# Arguments
- `out::AbstractArray{T, num_dims}`: Array of the same size as `values`. Modified in-place.
- `values::AbstractArray{T, num_dims}`: Evaluation of the component to add, with the
    evaluation points along the first dimension.
- `weights::Union{T, AbstractVector{T}}`: Either a constant scaling, or the scaling per
    evaluation point. Per-point weights should be precomputed (e.g. as a contiguous column
    of a larger array), since they are read once per point and basis function.

# Returns
- `out::AbstractArray{T, num_dims}`.

# Examples
Computes `α₁ - 2α₂` for an `α₁` and `α₂` with two basis functions, evaluated at two points:
```jldoctest
using Mantis

out = zeros(2, 2)
Mantis.Forms._add_weighted!(out, [1.0 2.0; 3.0 4.0], [1.0, 1.0])
Mantis.Forms._add_weighted!(out, [10.0 20.0; 30.0 40.0], -2.0)

# output

2×2 Matrix{Float64}:
 -19.0  -38.0
 -57.0  -76.0
```
"""
function _add_weighted!(
    out::AbstractArray{T, num_dims},
    values::AbstractArray{T, num_dims},
    weights::Union{T, AbstractVector{T}},
) where {T, num_dims}
    # We do the following dimension checks since we use `@inbounds` below.
    if axes(out) != axes(values)
        throw(DimensionMismatch("The sizes of `out` and `values` do not match."))
    end

    if weights isa AbstractVector && axes(weights, 1) != axes(out, 1)
        throw(DimensionMismatch("The number of weights and points do not match."))
    end

    # With `Base.tail(axes(out))` we drop the point dimension and loop over the indices.
    @inbounds for j in CartesianIndices(Base.tail(axes(out)))
        @simd for p in axes(out, 1)
            out[p, j] += _point_weight(weights, p) * values[p, j]
        end
    end

    return out
end

_point_weight(weight::Number, ::Int) = weight
Base.@propagate_inbounds _point_weight(weights::AbstractVector, p::Int) = weights[p]

"""
    _point_weights(
        point_matrix, num_points::Int, num_rows::Int, num_cols::Int, ::Type{T}
    ) where {T}

Collects the entries of a matrix given per evaluation point into one array, such that the
weights of each entry are contiguous; see [`_add_weighted!`](@ref).

# Arguments
- `point_matrix`: Function of the point index returning the (at least `num_rows` by
    `num_cols`) matrix at that point. It is evaluated once per point.
- `num_points::Int`: The number of evaluation points.
- `num_rows::Int`, `num_cols::Int`: The number of rows and columns to collect.
- `::Type{T}`: The element type of the weights.

# Returns
- `::Array{T, 3}`: Array `W` of size `(num_points, num_rows, num_cols)`, with
    `W[p, row, col] = point_matrix(p)[row, col]`.

# Examples
```jldoctest
using Mantis

W = Mantis.Forms._point_weights(p -> [p 2p; 3p 4p], 2, 2, 2, Float64)
W[:, 1, 2]

# output

2-element Vector{Float64}:
 2.0
 4.0
```
"""
function _point_weights(
    point_matrix, num_points::Int, num_rows::Int, num_cols::Int, ::Type{T}
) where {T}
    weights = Array{T, 3}(undef, num_points, num_rows, num_cols)
    for p in 1:num_points
        matrix = point_matrix(p)
        for col in 1:num_cols, row in 1:num_rows
            weights[p, row, col] = matrix[row, col]
        end
    end

    return weights
end
