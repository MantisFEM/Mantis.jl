############################################################################################
#                                        Structure                                         #
############################################################################################
"""
    Integral{manifold_dim, F, Q} <: AbstractRealValuedOperator{manifold_dim}

Integral of a form over a manifold.

The input form should have the [`Canonical`](@ref) domain as source location. If not, the
`Integral` will use a [`FormPullback`](@ref) to make this happen. Because the `Integral` is
itself not an `AbstractForm`, it does not have its own source location.

# Constructors
- `Integral(
        form::F, quad_rule::Q
    ) where {
        manifold_dim,
        F <: AbstractForm{manifold_dim, manifold_dim},
        Q <: Quadrature.AbstractGlobalQuadratureRule{manifold_dim},
    }`: General constructor.

# Examples
Basic syntax:
```jldoctest
julia> using Mantis

julia> B = FunctionSpaces.create_bspline_space((0.0, 0.0), (1.0, 1.0), (2, 2), (2, 2), (1, 1));

julia> Λ²ₕ_parametric = Forms.FormSpace(2, B, "2-form");  # 2-form space with B as basis.

julia> Λ²ₕ = Forms.FormPullback(Λ²ₕ_parametric, Forms.Canonical);

julia> canonical_qrule = Quadrature.tensor_product_rule((3, 3), Quadrature.gauss_legendre);

julia> dΩ = Quadrature.StandardQuadrature(canonical_qrule, 4);

julia> integral = ∫(Λ²ₕ, dΩ);

julia> isa(integral, Forms.Integral{2})
true

```

The `Integral` is more commonly used to represent inner products in combination with the
[`Wedge`](@ref) and [`Hodge`](@ref) operators:
```jldoctest
julia> using Mantis

julia> B = FunctionSpaces.create_bspline_space((0.0, 0.0), (1.0, 1.0), (2, 2), (2, 2), (1, 1));

julia> Λ⁰ₕ = Forms.FormSpace(0, B, "0-form");  # 0-form space with B as basis.

julia> canonical_qrule = Quadrature.tensor_product_rule((3, 3), Quadrature.gauss_legendre);

julia> dΩ = Quadrature.StandardQuadrature(canonical_qrule, 4);

julia> integral = ∫(Λ⁰ₕ ∧ ★(Λ⁰ₕ), dΩ);

julia> isa(integral, Forms.Integral{2})
true

julia> isa(Forms.get_form(integral), Forms.Wedge{2, 2})
true

```

# Fields
- `form::F`: The form expression to be integrated.
- `quad_rule::Quadrature.AbstractGlobalQuadratureRule{manifold_dim}`: The quadrature rule
    used for the integral.

# Type Parameters
- `manifold_dim::Int`: The dimension of the manifold.
- `F`: The type of the form expression.
- `Q`: The type of the quadrature expression.
"""
struct Integral{manifold_dim, F, Q} <: AbstractRealValuedOperator{manifold_dim}
    form::F
    quad_rule::Q

    function Integral(
        form::F, quad_rule::Q
    ) where {
        manifold_dim,
        expression_rank,
        S <: Canonical,
        F <: AbstractForm{manifold_dim, manifold_dim, expression_rank, S},
        Q <: Quadrature.AbstractGlobalQuadratureRule{manifold_dim},
    }
        return new{manifold_dim, F, Q}(form, quad_rule)
    end

    function Integral(
        form::AbstractForm{manifold_dim},
        quad_rule::Quadrature.AbstractGlobalQuadratureRule{manifold_dim},
    ) where {manifold_dim}
        # In this constructor, the provided form is not evaluated in the canonical domain,
        # so, we wrap the form in a FormPullback to the canonical domain to correct that.
        return Integral(FormPullback(form, Canonical), quad_rule)
    end
end

"""
    ∫

Symbolic wrapper for the integral operator. The unicode character command is `\\int`. See
[`Integral`](@ref) for the details.
"""
const ∫ = Integral

############################################################################################
#                                         Getters                                          #
############################################################################################

"""
    get_quadrature_rule(integral::Integral)

Returns the quadrature rule associated with the integral operator.

# Arguments
- `integral::Integral`: The integral operator.

# Returns
- `<:Quadrature.AbstractGlobalQuadratureRule`: Returns the quadrature rule associated with
    the integral operator.
"""
get_quadrature_rule(integral::Integral) = integral.quad_rule

"""
    get_num_elements(integral::Integral)

Returns the number of elements in the quadrature rule associated with the integral operator.

# Arguments
- `integral::Integral`: The integral operator.

# Returns
- `::Int`: The number of elements associated with the integral operator.
"""
function get_num_elements(integral::Integral)
    return Quadrature.get_num_elements(get_quadrature_rule(integral))
end

"""
    get_estimated_nnz_per_elem(integral::Integral)

Returns the estimated number of non-zero entries per element for the integral operator.

# Arguments
- `integral::Integral`: The integral operator.

# Returns
- `::Int`: The estimated number of non-zero entries per element associated with the integral
    operator.
"""
function get_estimated_nnz_per_elem(integral::Integral)
    return get_estimated_nnz_per_elem(get_form(integral))
end

############################################################################################
#                                        Evaluate                                          #
############################################################################################

"""
    evaluate(
        integral::Integral{manifold_dim, F, Q},
        base_id::Int,
    ) where {
        manifold_dim,
        form_rank,
        expression_rank,
        F <: AbstractForm{manifold_dim, form_rank, expression_rank},
    }

Evaluates the integral of a form over a given quadrature element using a specified
quadrature rule. See also [`Quadrature.AbstractGlobalQuadratureRule`](@ref).

# Arguments
- `integral::Integral{manifold_dim, F, Q}`: The integral operator to evaluate.
- `base_id::Int`: The quadrature element over which to evaluate the integral. This element
    corresponds to  some element of the underyling form.

# Returns
- `integral_eval::Vector{Float64}`: The evaluated integral.
- `integral_indices::Vector{Vector{Int}}`: The indices of the evaluated integral. The length
    of the outer vector depends on the `expression_rank` of the form expression.
"""
function evaluate(
    integral::Integral{manifold_dim, F, Q}, base_id::Int
) where {
    manifold_dim,
    form_rank,
    expression_rank,
    F <: AbstractForm{manifold_dim, form_rank, expression_rank},
    Q <: Quadrature.AbstractGlobalQuadratureRule{manifold_dim},
}
    quad_rule = get_quadrature_rule(integral)
    element_quad_rule = Quadrature.get_element_quadrature_rule(quad_rule, base_id)
    nodes = Quadrature.get_nodes(element_quad_rule)
    weights = Quadrature.get_weights(element_quad_rule)

    # STABILITY: This barrier is an attempt to mitigate the instability coming from
    # `get_nodes`  which might return different point types depending on `base_id`.
    return _evaluate_integral(
        get_form(integral), Quadrature.get_element_id(quad_rule, base_id), nodes, weights
    )
end

function _evaluate_integral(
    form::AbstractForm{manifold_dim, form_rank, expression_rank}, element_id, nodes, weights
) where {manifold_dim, form_rank, expression_rank}
    form_eval, basis_indices = evaluate(form, element_id, nodes)
    num_basis_indices = ntuple(i -> length(basis_indices[i]), max(expression_rank, 1))
    integral_eval = zeros(Points.get_point_type(nodes), num_basis_indices)
    for ord_id in CartesianIndices(num_basis_indices), node_id in eachindex(nodes)
        integral_eval[ord_id] += weights[node_id] * form_eval[1][node_id, ord_id]
    end

    return integral_eval, basis_indices
end
