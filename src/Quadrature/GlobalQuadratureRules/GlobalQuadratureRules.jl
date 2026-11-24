"""
    get_num_elements(quad_rule::AbstractGlobalQuadratureRule)

Get the number of base elements in the global quadrature rule. Each base element has an
associated element index. This way, the objects evaluating quadrature rules do _not_ need to
have a matching indexing with said quadrature rules, or even the same number of elements.

# Arguments
- `quad_rule::AbstractGlobalQuadratureRule`: The global quadrature rule.

# Returns
- `Int`: The number of base elements in the global quadrature rule.
"""
function get_num_elements(quad_rule::AbstractGlobalQuadratureRule)
    return quad_rule.num_elements
end

"""
    get_element_quadrature_rule(
        quad_rule::AbstractGlobalQuadratureRule, base_id::Int
    )

Get the quadrature rule for a specific quadrature element index .

# Arguments
- `quad_rule::AbstractGlobalQuadratureRule`: The global quadrature rule.
- `base_id::Int`: The base index of the quadrature element.

# Returns
- `AbstractElementQuadratureRule`: The quadrature rule for the specified quadrature element.
"""
function get_element_quadrature_rule(quad_rule::AbstractGlobalQuadratureRule, base_id::Int)
    return throw(MethodError(get_element_quadrature_rule, (quad_rule, base_id)))
end

"""
    get_element_id(quad_rule::AbstractGlobalQuadratureRule, base_id::Int)

Return the element index corresponding to the `base_id` of `quad_rule`.
"""
function get_element_id(quad_rule::AbstractGlobalQuadratureRule, base_id::Int)
    return throw(MethodError(get_element_id, (quad_rule, base_id)))
end

# Specific implementations.
include("StandardQuadrature.jl")
include("ImmersedQuadrature.jl")
