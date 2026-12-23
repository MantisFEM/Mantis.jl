"""
    get_canonical_quadrature_rules(
        quad_rule::Function,
        nq_single::NTuple{manifold_dim, Int},
        nq_others::NTuple{manifold_dim, Int}...,
    ) where {manifold_dim}

Build one tensor-product [`CanonicalQuadratureRule`](@ref) for each tuple of quadrature
point counts given. `quad_rule` is the one-dimensional rule used in every direction (e.g.
[`gauss_legendre`](@ref)), and each tuple gives the number of points per direction.

With a single tuple, the rule itself is returned, and with several, a tuple of rules in the
same order.

# Examples
```jldoctest
julia> using Mantis

julia> q = Quadrature.get_canonical_quadrature_rules(Quadrature.gauss_legendre, (2, 3));

julia> length(Quadrature.get_weights(q))
6

julia> q_low, q_high = Quadrature.get_canonical_quadrature_rules(
           Quadrature.gauss_legendre, (2, 2), (4, 4)
       );

julia> length(Quadrature.get_weights(q_low)), length(Quadrature.get_weights(q_high))
(4, 16)
```
"""
function get_canonical_quadrature_rules(
    quad_rule::Function,
    nq_single::NTuple{manifold_dim, Int},
    nq_others::NTuple{manifold_dim, Int}...,
) where {manifold_dim}
    q_single = tensor_product_rule(nq_single, quad_rule)
    q_others = map(nq -> get_canonical_quadrature_rules(quad_rule, nq), nq_others)

    return (q_single, q_others...)
end

"""
    get_global_quadrature_rules(
        quad_rule::Function,
        num_elements::Int,
        nq_single::NTuple{manifold_dim, Int},
        nq_others::NTuple{manifold_dim, Int}...,
    ) where {manifold_dim}

Build one [`StandardQuadrature`](@ref) over `num_elements` elements for each tuple of
quadrature point counts given. Every element uses the same tensor-product rule, built as in
[`get_canonical_quadrature_rules`](@ref).

With a single tuple, the rule itself is returned, and with several, a tuple of rules in the
same order.

# Examples
```jldoctest
julia> using Mantis

julia> dΩ = Quadrature.get_global_quadrature_rules(Quadrature.gauss_legendre, 4, (2, 2));

julia> length(Quadrature.get_weights(Quadrature.get_canonical_quadrature_rule(dΩ)))
4

julia> dΩ_low, dΩ_high = Quadrature.get_global_quadrature_rules(
           Quadrature.gauss_legendre, 4, (2, 2), (3, 3)
       );

julia> length(Quadrature.get_weights(Quadrature.get_canonical_quadrature_rule(dΩ_high)))
9
```
"""
function get_global_quadrature_rules(
    quad_rule::Function,
    num_elements::Int,
    nq_single::NTuple{manifold_dim, Int},
    nq_others::NTuple{manifold_dim, Int}...,
) where {manifold_dim}
    q_single = StandardQuadrature(tensor_product_rule(nq_single, quad_rule), num_elements)
    q_others = map(
        nq -> get_global_quadrature_rules(quad_rule, num_elements, nq), nq_others
    )

    return (q_single, q_others...)
end

function get_canonical_quadrature_rules(
    quad_rule::F, nq_single::NTuple{manifold_dim, Int}
) where {manifold_dim, F <: Function}
    return tensor_product_rule(nq_single, quad_rule)
end

function get_global_quadrature_rules(
    quad_rule::F, num_elements::Int, nq_single::NTuple{manifold_dim, Int}
) where {manifold_dim, F <: Function}
    return StandardQuadrature(tensor_product_rule(nq_single, quad_rule), num_elements)
end
