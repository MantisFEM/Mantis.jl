"""
    evaluate_pushforward(
        vfield::AbstractVector{<:AbstractMatrix},
        jacobian::AbstractVector,
        manifold_dim::Int,
    )

Evaluate the pushforward of the vector field from the canonical to the physical domain.

The pushforward is the action of the Jacobian of the field on the field itself.

# Arguments
- `vfield::AbstractVector{<:AbstractMatrix}`: A pointwise evaluated vector field.
- `jacobian::AbstractVector`: The Jacobian of the vector field evaluated at the same points
    as `vfield`. Each entry in the vector should contain the evaluated Jacobian at that
    point. This is also the default output of [`Geometry.jacobian`](@ref).
- `manifold_dim::Int`: The dimension of the embedding manifold.

# Returns
- `::Vector{<:Matrix}`: The evaluated pushforward of the vector field, with the element
    type of `vfield`.
"""
function evaluate_pushforward(
    vfield::AbstractVector{<:AbstractMatrix}, jacobian::AbstractVector, manifold_dim::Int
)
    image_dim = size(jacobian[1], 1)
    # Gᵢ: v ↦ Gᵢ(v) = Jᵢⱼvʲ
    T = eltype(eltype(vfield))
    evaluated_pushforward = [zeros(T, size(vfield[1])) for _ in 1:image_dim]
    weights = _point_weights(p -> jacobian[p], length(jacobian), image_dim, manifold_dim, T)
    for new_component in 1:image_dim, old_component in 1:manifold_dim
        weights_no = view(weights, :, new_component, old_component)
        all(iszero, weights_no) && continue
        _add_weighted!(
            evaluated_pushforward[new_component], vfield[old_component], weights_no
        )
    end

    return evaluated_pushforward
end

"""
    evaluate_sharp_pushforward(
        form_expression::AbstractForm{manifold_dim, 1, 0},
        element_id::Int,
        xi::Points.AbstractPoints{manifold_dim},
    ) where {manifold_dim}

Compute the pushforward of the sharp of a differential 1-form. Note that the output vector-
field is defined in physical coordinates. See [`Sharp`](@ref) and
[`evaluate_pushforward`](@ref) for the details.

# Arguments
- `form::AbstractForm{manifold_dim, 1, 0}`: An expression representing
    the 1-form on the manifold.
- `element_id::Int`, `xi::Points.AbstractPoints{manifold_dim}`: See [`evaluate`](@ref).

# Returns
- `evaluated_pushforward::Vector{Matrix{Float64}}`: Each component of the vector, stores the
    evaluated pushforward of the sharp of the 1-form. The size of each matrix is (number of
    evaluation points)x(number of basis functions).
- `sharp_indices::Vector{Vector{Int}}`: The (dummy) indices of the sharp, see
    [`Sharp`](@ref).
"""
function evaluate_sharp_pushforward(
    form::AbstractForm{manifold_dim, 1, 0, Canonical},
    element_id::Int,
    xi::Points.AbstractPoints{manifold_dim},
) where {manifold_dim}
    sharp = Sharp(form)
    sharp_eval, sharp_indices = evaluate(sharp, element_id, xi)

    # dξⁱ ↦ G∘♯ (dξⁱ)
    jacobian = Geometry.jacobian(get_geometry(form), element_id, xi)
    evaluated_pushforward = evaluate_pushforward(sharp_eval, jacobian, manifold_dim)

    return evaluated_pushforward, sharp_indices
end

function evaluate_sharp_pushforward(
    form::AbstractForm{manifold_dim, 1, 0, Physical},
    element_id::Int,
    xi::Points.AbstractPoints{manifold_dim},
) where {manifold_dim}
    return evaluate(form, element_id, xi)
end
