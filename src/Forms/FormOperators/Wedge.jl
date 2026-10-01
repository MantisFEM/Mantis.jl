############################################################################################
#                                        Structure                                         #
############################################################################################

"""
    Wedge{manifold_dim, form_rank, expression_rank, S, F1, F2, L} <:
    AbstractForm{manifold_dim, form_rank, expression_rank, S}

Represents the wedge between two differential forms.

Will always inherit the source location from the input forms, as long as they are the same.
If they are not the same, the `Wedge` will apply a pullback to the [`Canonical`](@ref)
domain. Furthermore, the wedge satisfies the following property with respect to the
pullback: Phi(Wedge(`form_1`, `form_2`)) = Wedge(Phi(`form_1`), Phi(`form_2`)), with Phi
the pullback.

The `manifold_dim` of the `Wedge` is inherited from the input forms (which have the same
`manifold_dim`). The `form_rank` and `expression_rank` of the `Wedge` are the sums of the
respective ranks of the input forms. If the `expression_rank` of the `Wedge` would become
larger than 2, an error is thrown.

# Constructors
- `Wedge(form_1::F1, form_2::F2)`: General constructor.

# Examples
```jldoctest
julia> using Mantis

julia> B = FunctionSpaces.create_bspline_space((0.0, 0.0), (1.0, 1.0), (2, 2), (2, 2), (1, 1));

julia> Λ⁰ₕ = Forms.FormSpace(0, B, "0-form");  # 0-form space with B as basis.

julia> Λ²ₕ = Forms.FormSpace(2, B, "2-form");  # 2-form space with B as basis.

julia> wedged = Λ⁰ₕ ∧ Λ²ₕ;  # Wedge operator between the two spaces.

julia> isa(wedged, Forms.Wedge{2, 2, 2})
true

```

# Fields
- `form_1::F1`: The first form.
- `form_2::F2`: The second form.
- `label::L`: A label for the wedge.

# Type parameters
- `manifold_dim`, `form_rank`, `expression_rank`, `S`: See [`AbstractForm`](@ref) for the
    details.
- `F1 <: Forms.AbstractForm`: The type of `form_1`.
- `F2 <: Forms.AbstractForm`: The type of `form_2`.
- `L <: AbstractString`: The type of the label. Since a "∧" is added to the label, this
    type may differ from the label type of the underlying form.
"""
struct Wedge{manifold_dim, form_rank, expression_rank, S, F1, F2, L} <:
       AbstractForm{manifold_dim, form_rank, expression_rank, S}
    form_1::F1
    form_2::F2
    label::L

    function Wedge(
        form_1::F1, form_2::F2
    ) where {
        manifold_dim,
        form_rank_1,
        form_rank_2,
        expression_rank_1,
        expression_rank_2,
        S,
        F1 <: AbstractForm{manifold_dim, form_rank_1, expression_rank_1, S},
        F2 <: AbstractForm{manifold_dim, form_rank_2, expression_rank_2, S},
    }
        form_rank = form_rank_1 + form_rank_2
        expression_rank = expression_rank_1 + expression_rank_2
        if form_rank > manifold_dim
            throw(ArgumentError("""\
                The resulting form rank ($(form_rank)) exceeds the\
                manifold dimension ($(manifold_dim)).\
                """))
        end

        if expression_rank > 2
            throw(ArgumentError("""\
                The resulting expression rank ($(expression_rank)) exceeds 2.\
                """))
        end

        check_geometry(form_1, form_2)
        new_label_type = promote_type(typeof(get_label(form_1)), typeof(get_label(form_2)))
        new_label = convert(
            new_label_type,
            "(" * get_label(form_1) * LaTeXStrings.L"\wedge" * get_label(form_2) * ")",
        )

        return new{manifold_dim, form_rank, expression_rank, S, F1, F2, typeof(new_label)}(
            form_1, form_2, new_label
        )
    end

    function Wedge(
        form_1::F1, form_2::F2
    ) where {
        manifold_dim,
        form_rank_1,
        form_rank_2,
        expression_rank_1,
        expression_rank_2,
        S1,
        S2,
        F1 <: AbstractForm{manifold_dim, form_rank_1, expression_rank_1, S1},
        F2 <: AbstractForm{manifold_dim, form_rank_2, expression_rank_2, S2},
    }
        # In this constructor, the provided forms do not have the same source.
        return Wedge(FormPullback(form_1, Canonical), FormPullback(form_2, Canonical))
    end
end

# The pullback distributes over the wedge.
function FormPullback(form::Wedge, ::Type{D}) where {D <: AbstractPullbackLocation}
    form1, form2 = get_forms(form)
    return Wedge(FormPullback(form1, D), FormPullback(form2, D))
end

"""
    ∧

Symbolic wrapper for the wedge operator. The unicode character command is `\\wedge`. See
[`Wedge`](@ref) for the details.
"""
const ∧ = Wedge

############################################################################################
#                                         Getters                                          #
############################################################################################

"""
    get_forms(form::Wedge)

Return both forms to which the wedge is applied.
"""
function get_forms(form::Wedge)
    return form.form_1, form.form_2
end

function get_form(form::Wedge)
    return throw(
        ArgumentError("'get_form' is not defined for Wedges. Use 'get_forms' instead.")
    )
end

function get_geometry(form::Wedge)
    return get_geometry(first(get_forms(form)))
end

function get_estimated_nnz_per_elem(form::Wedge)
    return prod(map(get_estimated_nnz_per_elem, get_forms(form)))
end

function get_max_local_dim(form::Wedge)
    return prod(map(get_estimated_nnz_per_elem, get_forms(form)))
end

"""
    get_basis_form(form::Wedge{manifold_dim, form_rank, 1}) where {manifold_dim, form_rank}

Return the factor of a `Wedge` with expression rank 1 that carries the basis.

A `Wedge` with expression rank 1 is the product of a form field (expression rank 0) and a
form expression with a basis (expression rank 1), e.g. `α⁰ₕ ∧ Λ¹ₕ`. All basis-related
queries (number of basis functions, finite element space, ...) are therefore forwarded to
the factor with expression rank 1.
"""
function get_basis_form(
    form::Wedge{manifold_dim, form_rank, 1}
) where {manifold_dim, form_rank}
    form_1, form_2 = get_forms(form)
    if get_expression_rank(form_1) == 1
        return form_1
    end

    return form_2
end

function get_num_basis_per_expression(
    form::Wedge{manifold_dim, form_rank, 1}, element_id::Int
) where {manifold_dim, form_rank}
    return get_num_basis_per_expression(get_basis_form(form), element_id)
end

function get_num_basis(
    form::Wedge{manifold_dim, form_rank, 1}
) where {manifold_dim, form_rank}
    return get_num_basis(get_basis_form(form))
end

function get_num_basis(
    form::Wedge{manifold_dim, form_rank, 1}, element_id::Int
) where {manifold_dim, form_rank}
    return get_num_basis(get_basis_form(form), element_id)
end

function get_fe_space(
    form::Wedge{manifold_dim, form_rank, 1}
) where {manifold_dim, form_rank}
    return get_fe_space(get_basis_form(form))
end

function get_form_space_tree(wedge::Wedge)
    return tuple(get_form_space_tree(wedge.form_1)..., get_form_space_tree(wedge.form_2)...)
end

############################################################################################
#                                     Evaluate methods                                     #
############################################################################################

function evaluate(
    wedge::Wedge{manifold_dim}, element_id::Int, xi::Points.AbstractPoints{manifold_dim}
) where {manifold_dim}
    return _evaluate_wedge(get_forms(wedge)..., element_id, xi)
end

"""
    _evaluate_wedge(
        form_expression_1::AbstractForm{manifold_dim, form_rank_1, expression_rank_1},
        form_expression_2::AbstractForm{manifold_dim, form_rank_2, expression_rank_2},
        element_id::Int,
        xi::Points.AbstractPoints{manifold_dim, T},
    ) where {
        manifold_dim, form_rank_1, form_rank_2, expression_rank_1, expression_rank_2, T
    }

Evaluates the wedge product of two form expressions. Each component of the wedge is a signed
sum of (point-wise outer) products of one component of each expression, as given by
[`_wedge_terms`](@ref).

# Returns
- `::Vector{Array{T, 1 + expression_rank_1 + expression_rank_2}}`: The evaluation
    per component of the wedge.
- `::Vector{<:AbstractVector{Int}}`: The indices of the wedge, shared by all its components.
    These are the indices of the first expression followed by the indices of the second
    expression, see [`_wedge_indices`](@ref).
"""
function _evaluate_wedge(
    form_expression_1::AbstractForm{manifold_dim, form_rank_1, expression_rank_1},
    form_expression_2::AbstractForm{manifold_dim, form_rank_2, expression_rank_2},
    element_id::Int,
    xi::Points.AbstractPoints{manifold_dim, T},
) where {manifold_dim, form_rank_1, form_rank_2, expression_rank_1, expression_rank_2, T}
    wedge_terms = _wedge_terms(form_expression_1, form_expression_2, T)
    form_expression_1_eval, form_expression_1_indices = evaluate(
        form_expression_1, element_id, xi
    )
    form_expression_2_eval, form_expression_2_indices = evaluate(
        form_expression_2, element_id, xi
    )
    n_evaluation_points = Points.get_num_points(xi)
    wedge_indices = _wedge_indices(
        form_expression_1_indices,
        form_expression_2_indices,
        Val(expression_rank_1),
        Val(expression_rank_2),
    )

    wedge_eval = [
        _allocate_component_matrix(
            n_evaluation_points,
            wedge_indices,
            Val(expression_rank_1 + expression_rank_2),
            T,
        ) for _ in eachindex(wedge_terms)
    ]
    for wedge_component_id in eachindex(wedge_terms),
        (sign, component_1, component_2) in wedge_terms[wedge_component_id]

        _add_outer_product!(
            wedge_eval[wedge_component_id],
            form_expression_1_eval[component_1],
            form_expression_2_eval[component_2],
            sign,
        )
    end

    return wedge_eval, wedge_indices
end

"""
    _wedge_indices(
        indices_1, indices_2, ::Val{expression_rank_1}, ::Val{expression_rank_2}
    ) where {expression_rank_1, expression_rank_2}

Returns the indices of the wedge of two expressions with the given indices: the indices of
the first expression followed by the indices of the second expression. Expressions of rank 0
have no indices, so if both have rank 0 the (dummy) indices `[[1]]` are returned.
"""
function _wedge_indices(indices_1, indices_2, ::Val{0}, ::Val{0})
    return [[1]]
end

function _wedge_indices(
    indices_1, indices_2, ::Val{expression_rank_1}, ::Val{0}
) where {expression_rank_1}
    return indices_1
end

function _wedge_indices(
    indices_1, indices_2, ::Val{0}, ::Val{expression_rank_2}
) where {expression_rank_2}
    return indices_2
end

function _wedge_indices(
    indices_1, indices_2, ::Val{expression_rank_1}, ::Val{expression_rank_2}
) where {expression_rank_1, expression_rank_2}
    # The indices of both expressions can have different types, so we convert them to a
    # common one.
    wedge_indices = Vector{Vector{Int}}(undef, expression_rank_1 + expression_rank_2)
    for e in 1:expression_rank_1
        wedge_indices[e] = indices_1[e]
    end

    for e in 1:expression_rank_2
        wedge_indices[expression_rank_1 + e] = indices_2[e]
    end

    return wedge_indices
end

"""
    _wedge_terms(
        form_expression_1::AbstractForm, form_expression_2::AbstractForm, T=Float64
    )

Returns the terms that make up each component of the wedge product of two forms.

# Returns
- `::NTuple{num_components, NTuple{N, Tuple{T, Int, Int}}}`: For each component of the
    wedge, the terms `(sign, component_1, component_2)`, such that the component of the
    wedge is `∑ sign * α[component_1] * β[component_2]`, where `α` and `β` are the first and
    second form, respectively.

# Exceptions
- `ArgumentError`: If the wedge of the given form ranks is not implemented.
"""
function _wedge_terms(
    form_expression_1::AbstractForm, form_expression_2::AbstractForm, T=Float64
)
    return throw(ArgumentError("Method not implemented for the given form expressions."))
end

# α⁰ ∧ β⁰ = (αβ)⁰
function _wedge_terms(
    ::AbstractForm{manifold_dim, 0}, ::AbstractForm{manifold_dim, 0}, T=Float64
) where {manifold_dim}
    return (((one(T), 1, 1),),)
end

# α⁰ ∧ βᵏ = ∑ᵢ αβᵢ dξⁱ, with dξⁱ the k-form basis.
function _wedge_terms(
    ::AbstractForm{manifold_dim, 0}, ::AbstractForm{manifold_dim, form_rank_2}, T=Float64
) where {manifold_dim, form_rank_2}
    num_components = get_num_components(Val(manifold_dim), Val(form_rank_2))

    return ntuple(component -> ((one(T), 1, component),), Val(num_components))
end

# αᵏ ∧ β⁰ = ∑ᵢ αᵢβ dξⁱ, with dξⁱ the k-form basis.
function _wedge_terms(
    ::AbstractForm{manifold_dim, form_rank_1}, ::AbstractForm{manifold_dim, 0}, T=Float64
) where {manifold_dim, form_rank_1}
    num_components = get_num_components(Val(manifold_dim), Val(form_rank_1))

    return ntuple(component -> ((one(T), component, 1),), Val(num_components))
end

# α¹ ∧ β¹ = (α₁β₂ - α₂β₁)dξ¹∧dξ² in 2D.
function _wedge_terms(::AbstractForm{2, 1}, ::AbstractForm{2, 1}, T=Float64)
    return (((one(T), 1, 2), (-one(T), 2, 1)),)
end

# α¹ ∧ β¹ = (α₂β₃ - α₃β₂)dξ²∧dξ³ + (α₃β₁ - α₁β₃)dξ³∧dξ¹ + (α₁β₂ - α₂β₁)dξ¹∧dξ² in 3D.
function _wedge_terms(::AbstractForm{3, 1}, ::AbstractForm{3, 1}, T=Float64)
    return (
        ((one(T), 2, 3), (-one(T), 3, 2)),
        ((one(T), 3, 1), (-one(T), 1, 3)),
        ((one(T), 1, 2), (-one(T), 2, 1)),
    )
end

# α¹ ∧ β² = (α₁β₁ + α₂β₂ + α₃β₃)dξ¹∧dξ²∧dξ³ in 3D, where
# β² = β₁dξ²∧dξ³ + β₂dξ³∧dξ¹ + β₃dξ¹∧dξ².
function _wedge_terms(::AbstractForm{3, 1}, ::AbstractForm{3, 2}, T=Float64)
    return (((one(T), 1, 1), (one(T), 2, 2), (one(T), 3, 3)),)
end

# α² ∧ β¹ = (α₁β₁ + α₂β₂ + α₃β₃)dξ¹∧dξ²∧dξ³ in 3D, where
# α² = α₁dξ²∧dξ³ + α₂dξ³∧dξ¹ + α₃dξ¹∧dξ².
function _wedge_terms(::AbstractForm{3, 2}, ::AbstractForm{3, 1}, T=Float64)
    return (((one(T), 1, 1), (one(T), 2, 2), (one(T), 3, 3)),)
end
