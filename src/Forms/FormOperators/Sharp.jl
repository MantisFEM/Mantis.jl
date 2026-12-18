############################################################################################
#                                        Structure                                         #
############################################################################################

"""
    Sharp{manifold_dim, F}

Represents the sharp operator, which converts a differential 1-form into a vector field.
The input form should have the [`Canonical`](@ref) domain as source location. If not, the
`Sharp` will apply a [`FormPullback`](@ref) to the canonical domain to correct this.

# Constructors
- `Sharp(form::F)`: General constructor.

# Examples
```jldoctest
julia> using Mantis

julia> Bx = FunctionSpaces.create_bspline_space((0.0, 0.0), (1.0, 1.0), (2, 2), (2, 1), (1, 0));

julia> By = FunctionSpaces.create_bspline_space((0.0, 0.0), (1.0, 1.0), (2, 2), (1, 2), (0, 1));

julia> B = FunctionSpaces.DirectSumSpace((Bx, By)); # A FunctionSpace with 2 components.

julia> Λ¹ₕ = Forms.FormPullback(Forms.FormSpace(1, B, "1-form"), Forms.Canonical);  # 1-form space with B as basis.

julia> β¹ₕ = Forms.FormField(Λ¹ₕ);

julia> ♯β¹ₕ = ♯(β¹ₕ); # This is no longer a form!

julia> isa(♯β¹ₕ, Forms.Sharp)
true

```

# Fields
- `form::F`: The differential 1-form to be converted into a vector field.

# Type Parameters
- `manifold_dim`: The dimension of the manifold.
- `F`: The type of the differential 1-form.
"""
struct Sharp{manifold_dim, F}
    form::F

    function Sharp(
        form::F
    ) where {manifold_dim, F <: AbstractForm{manifold_dim, 1, 0, Canonical}}
        if manifold_dim < 2
            throw(
                ArgumentError(
                    "Manifold dimension should be greater than 1. " *
                    "Dimension $(manifold_dim) was given.",
                ),
            )
        end

        return new{manifold_dim, F}(form)
    end

    function Sharp(form::AbstractForm{manifold_dim, 1, 0}) where {manifold_dim}
        return Sharp(Forms.FormPullback(form, Forms.Canonical))
    end
end

"""
    ♯

Symbolic wrapper for the sharp operator. The unicode character command is `\\sharp`. See
[`Sharp`](@ref) for the details.
"""
const ♯ = Sharp

############################################################################################
#                                         Getters                                          #
############################################################################################

# Since the Sharp is not an AbstractForm, we have to define a few simple method
# specifically for the Sharp.
get_form(sharp::Sharp) = sharp.form

function get_form_space_tree(sharp::Sharp)
    return get_form_space_tree(get_form(sharp))
end

############################################################################################
#                                     Evaluate methods                                     #
############################################################################################

"""
    evaluate(
        sharp::Sharp{manifold_dim}, element_id::Int, xi::Points.AbstractPoints{manifold_dim}
    ) where {manifold_dim}

Evaluates the sharp operator on a differential 1-form over a specified element of a
manifold, converting the form into a vector field. Note that both the 1-form and the
vector-field are defined in reference, curvilinear coordinates.

# Arguments
- `sharp::Sharp{manifold_dim}`: The sharp structure containing the form to be evaluated.
- `element_id::Int`: The identifier of the element on which the sharp is to be evaluated.
- `xi::Points.AbstractPoints{manifold_dim}`: The points in the canonical domain at which to
    evaluate the form. See [`Geometry`](@ref) and [`Points`](@ref) for more details on the
    canonical domain and point structure.

# Returns
- `::Vector{Matrix{T}}`: Each component of the vector, corresponding to each ∂ᵢ,
    stores the sharp evaluation. The size of each matrix is (number of evaluation
    points)x(number of basis functions).
- `::Vector{Vector{Int}}`: The (dummy) indices, see [`evaluate`](@ref). Since the sharp is
    only defined for expressions of rank 0, these are always `[[1]]`.
"""
function evaluate(
    sharp::Sharp{manifold_dim}, element_id::Int, xi::Points.AbstractPoints{manifold_dim}
) where {manifold_dim}
    form = get_form(sharp)

    return _evaluate_sharp(form, element_id, xi)
end

function _evaluate_sharp(
    form_expression::AbstractForm{manifold_dim},
    element_id::Int,
    xi::Points.AbstractPoints{manifold_dim, T},
) where {manifold_dim, T}
    inv_g, _, _ = Geometry.inv_metric(get_geometry(form_expression), element_id, xi)
    num_form_components = manifold_dim # = binomial(manifold_dim, 1)
    form_eval, form_indices = evaluate(form_expression, element_id, xi)
    num_points = Points.get_num_points(xi)
    sharp_eval = [zeros(T, num_points, 1) for _ in 1:num_form_components]
    weights = _point_weights(
        p -> inv_g[p], num_points, num_form_components, num_form_components, T
    )
    # ♯: dξⁱ ↦ ♯(dξⁱ) = gⁱʲ∂ⱼ
    for new_component in 1:num_form_components, old_component in 1:num_form_components
        weights_no = view(weights, :, new_component, old_component)
        all(iszero, weights_no) && continue
        # The form has expression rank 0, so its evaluations can be vectors or matrices with
        # a single column. `vec` makes both match without copying.
        _add_weighted!(
            vec(sharp_eval[new_component]), vec(form_eval[old_component]), weights_no
        )
    end

    return sharp_eval, form_indices
end
