"""
    StandardQuadrature{manifold_dim, Q} <: AbstractGlobalQuadratureRule{manifold_dim}

Represents a standard quadrature rule for a given manifold dimension, where each element has
the same canonical rule `Q`.

# Fields
- `canonical_qrule::Q`: The canonical quadrature rule used for the elements.
- `num_elements::Int`: The number of elements in the quadrature rule.

# Type parameters
- `manifold_dim`: Dimension of the domain
- `Q`: Type of the canonical quadrature rule.

# Inner Constructors
- `StandardQuadrature(canonical_qrule::Q, num_elements::Int)`: Creates a new
    `StandardQuadrature` instance with the specified canonical quadrature rule and number of
    elements.
"""
struct StandardQuadrature{manifold_dim, Q} <: AbstractGlobalQuadratureRule{manifold_dim}
    canonical_qrule::Q
    num_elements::Int

    function StandardQuadrature(
        canonical_qrule::Q, num_elements::Int
    ) where {manifold_dim, Q <: CanonicalQuadratureRule{manifold_dim}}
        return new{manifold_dim, Q}(canonical_qrule, num_elements)
    end
end

"""
    get_canonical_quadrature_rule(quad_rule::StandardQuadrature)

Get the canonical quadrature rule of the standard quadrature.

# Arguments
- `quad_rule::StandardQuadrature`: The standard quadrature rule.

# Returns
- `CanonicalQuadratureRule`: The canonical quadrature rule of the standard quadrature.
"""
function get_canonical_quadrature_rule(quad_rule::StandardQuadrature)
    return quad_rule.canonical_qrule
end

get_element_id(quad_rule::StandardQuadrature, element_id::Int) = element_id

function get_element_quadrature_rule(quad_rule::StandardQuadrature, element_id::Int)
    return get_canonical_quadrature_rule(quad_rule)
end
