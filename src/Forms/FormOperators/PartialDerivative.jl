############################################################################################
#                                        Structure                                         #
############################################################################################

"""
    PartialDerivative{manifold_dim, form_rank, expression_rank, S, F, O, L} <:
    AbstractForm{manifold_dim, form_rank, expression_rank, S}

The partial derivative `∂ˢ = ∂^|s| / ∂x₁^s₁ ⋯ ∂xₙ^sₙ` of each component of a form, where
`s` are the `orders`.

Every component of `form`, as returned by [`evaluate`](@ref), is differentiated on its own.
The derivatives are taken with respect to the coordinates `xᵢ` of the source location `S` of
`form`, which the result keeps. For example, for a [`FormSpace`](@ref) in the
[`Parametric`](@ref) domain these are the parametric coordinates. There is one order per
coordinate, so `orders` has as many entries as the dimension of `S` (see `get_dim`).

The result is the form whose components are the partial derivatives of the components of
`form`, in the coordinates of `S`. Unlike the [`ExteriorDerivative`](@ref), this operation
depends on the coordinates; it does not commute with pullbacks, so the result depends on the
source location `S`.

The orders that are supported depend on the geometry `get_geometry(form, S)` that maps the
canonical element to the domain of `S`:
- If it is a [`Geometry.BackgroundGeometry`](@ref), i.e. an axis-aligned geometry such as
  a Cartesian, Cartesian tensor-product or hierarchical geometry, or the facets of one, any
  order is supported. On these, the Jacobian is constant on each element. On facets, the
  derivatives normal to the facet cannot be computed, and evaluating them throws an
  `ArgumentError`.
- Otherwise, only orders with `sum(orders) ≤ 1` are supported. The first derivatives are
  computed with the pseudo-inverse `J⁺ = (JᵀJ)⁻¹Jᵀ` of the Jacobian `J`, which also covers
  manifolds embedded in a higher-dimensional space. Then the result is the tangential
  derivative.

Only [`FormSpace`](@ref)s and [`FormField`](@ref)s can currently be evaluated.

# Constructors
- `PartialDerivative(form::F, orders::NTuple{N, Int})`: The partial derivative of `form`.
    Throws an `ArgumentError` if an order is negative, if `N` is not the dimension of the
    source location of `form`, or if `sum(orders) > 1` on a geometry that is not a
    [`Geometry.BackgroundGeometry`](@ref).

# Aliases
- `∂`: See [`∂`](@ref) (unicode character command `\\partial`).

# Fields
- `form::F`: The form whose components are differentiated.
- `orders::O`: The order of the derivative in each coordinate.
- `label::L`: The label, `"∂" * string(orders) * "(" * label of form * ")"`.

# Examples
A quadratic Bernstein basis on the interval `[0, 2]`, with one element. In canonical
coordinates `ξ = x / 2`, the basis functions are `(1 - ξ)²`, `2ξ(1 - ξ)` and `ξ²`, so their
second derivatives with respect to `x` are `(2, -4, 2) / 2² = (0.5, -1, 0.5)`.
```jldoctest
julia> using Mantis

julia> B = FunctionSpaces.create_bspline_space((0.0,), (2.0,), (1,), (2,), (1,));

julia> u = Forms.FormSpace(0, B, "u");

julia> ∂²u = Forms.∂(u, (2,));

julia> Forms.get_label(∂²u)
"∂(2,)(u)"

julia> ∂²u_eval, _ = Forms.evaluate(∂²u, 1, Points.TensorProductPoints(([0.5],)));

julia> ∂²u_eval[1]
1×3 Matrix{Float64}:
 0.5  -1.0  0.5
```
"""
struct PartialDerivative{manifold_dim, form_rank, expression_rank, S, F, O, L} <:
       AbstractForm{manifold_dim, form_rank, expression_rank, S}
    form::F
    orders::O
    label::L

    function PartialDerivative(
        form::F, orders::O
    ) where {
        manifold_dim,
        form_rank,
        expression_rank,
        S,
        F <: AbstractForm{manifold_dim, form_rank, expression_rank, S},
        N,
        O <: NTuple{N, Int},
    }
        source_dim = get_dim(form, S)
        if N != source_dim
            throw(
                ArgumentError(
                    LazyString(
                        "One derivative order per coordinate of the source location ",
                        S,
                        " is needed, i.e. ",
                        source_dim,
                        ". Got ",
                        N,
                        " orders: ",
                        orders,
                        ".",
                    ),
                ),
            )
        end

        if any(<(0), orders)
            throw(
                ArgumentError(
                    LazyString("Derivative orders must be non-negative. Got ", orders, ".")
                ),
            )
        end

        _check_partial_derivative_orders(get_geometry(form, S), orders)

        old_label = get_label(form)
        new_label = convert(typeof(old_label), "∂" * string(orders) * "(" * old_label * ")")

        return new{manifold_dim, form_rank, expression_rank, S, F, O, typeof(new_label)}(
            form, orders, new_label
        )
    end
end

"""
    ∂

Symbolic wrapper for the partial derivative operator. See [`PartialDerivative`](@ref) for
the details.
"""
const ∂ = PartialDerivative

get_orders(form::PartialDerivative) = form.orders

# On axis-aligned geometries the Jacobian is constant and diagonal (up to the ordering of
# the axes) on each element, so derivatives of any order are a scaling of the canonical
# ones.
_check_partial_derivative_orders(::Geometry.BackgroundGeometry, _) = nothing

# Otherwise, higher-order derivatives would need the derivatives of the Jacobian.
function _check_partial_derivative_orders(::Geometry.AbstractGeometry, orders)
    if sum(orders) > 1
        throw(
            ArgumentError(
                LazyString(
                    "Partial derivatives of order larger than one are only supported on ",
                    "a `Geometry.BackgroundGeometry`. Got orders ",
                    orders,
                    ".",
                ),
            ),
        )
    end

    return nothing
end

############################################################################################
#                                     Evaluate methods                                     #
############################################################################################

function evaluate(
    form::PartialDerivative{manifold_dim},
    element_id::Int,
    xi::Points.AbstractPoints{manifold_dim},
) where {manifold_dim}
    return _evaluate_partial_derivative(get_form(form), get_orders(form), element_id, xi)
end

function _evaluate_partial_derivative(
    form::AbstractForm{manifold_dim},
    orders,
    element_id::Int,
    xi::Points.AbstractPoints{manifold_dim},
) where {manifold_dim}
    return throw(MethodError(_evaluate_partial_derivative, (form, orders, element_id, xi)))
end

function _evaluate_partial_derivative(
    form_space::FormSpace{manifold_dim},
    orders,
    element_id::Int,
    xi::Points.AbstractPoints{manifold_dim},
) where {manifold_dim}
    fe_space = get_fe_space(form_space)
    # Derivatives of all components with respect to the canonical coordinates.
    fe_evals = FunctionSpaces.evaluate(fe_space, element_id, xi, sum(orders))
    # All components share the same basis indices, and `expression_rank=1`.
    form_indices = [FunctionSpaces.get_basis_indices(fe_space, element_id)]
    geometry = get_geometry(form_space, get_source_location(form_space))
    partial_evals = _canonical_to_source_derivative(
        geometry, fe_evals, orders, element_id, xi
    )

    return partial_evals, form_indices
end

function _evaluate_partial_derivative(
    form_field::FormField{manifold_dim},
    orders,
    element_id::Int,
    xi::Points.AbstractPoints{manifold_dim},
) where {manifold_dim}
    space_evals, space_indices = _evaluate_partial_derivative(
        get_form(form_field), orders, element_id, xi
    )
    element_coefficients = get_coefficients(form_field)[space_indices[1]]
    field_evals = [component * element_coefficients for component in space_evals]

    return field_evals, [[1]]
end

############################################################################################
#                                Canonical to source domain                                #
############################################################################################

# On a Cartesian element of lengths `hₖ`, `xₖ = x₀ₖ + hₖ ξₖ`, so `∂/∂xₖ = (1 / hₖ) ∂/∂ξₖ`.
# Every axis is spanned, so any orders are valid.
function _canonical_to_source_derivative(
    geometry::Geometry.AxisAlignedGeometry,
    fe_evals,
    orders::NTuple{manifold_dim, Int},
    element_id::Int,
    ::Points.AbstractPoints{manifold_dim},
) where {manifold_dim}
    lengths = Geometry.get_element_lengths(geometry, element_id)
    scaling = prod(ntuple(k -> lengths[k]^(-orders[k]), Val(manifold_dim)))

    return _scale_canonical_derivative(fe_evals, orders, scaling)
end

# Each column `k` of the Jacobian of a facet has a single nonzero entry, `J[r, k]`, so the
# canonical coordinate `ξₖ` only scales along the axis `xᵣ`, with `∂xᵣ/∂ξₖ = J[r, k]`. Then
# `∂/∂xᵣ = (1 / J[r, k]) ∂/∂ξₖ`. Since the normal depends on the facet, this can only be
# checked here, and not when the `PartialDerivative` is constructed.
function _canonical_to_source_derivative(
    geometry::Geometry._AxisAlignedPatchGeometry,
    fe_evals,
    orders::NTuple{image_dim, Int},
    element_id::Int,
    xi::Points.AbstractPoints{manifold_dim},
) where {image_dim, manifold_dim}
    # NOTE: The Jacobian is constant on the element, so `first` is enough.
    J = first(Geometry.jacobian(geometry, element_id, xi))
    axes_rows = ntuple(k -> argmax(J[:, k]), Val(manifold_dim))
    canonical_orders = ntuple(k -> orders[axes_rows[k]], Val(manifold_dim))
    if sum(canonical_orders) != sum(orders)
        throw(
            ArgumentError(
                LazyString(
                    "Element ",
                    element_id,
                    " only spans the axes ",
                    axes_rows,
                    ", so the derivatives with orders ",
                    orders,
                    " cannot be computed.",
                ),
            ),
        )
    end

    scaling = prod(
        ntuple(k -> J[axes_rows[k], k]^(-canonical_orders[k]), Val(manifold_dim))
    )

    return _scale_canonical_derivative(fe_evals, canonical_orders, scaling)
end

# Only first derivatives are supported here (see `_check_partial_derivative_orders`). By the
# chain rule, `∂/∂xᵢ = ∑ⱼ J⁺[j, i] ∂/∂ξⱼ`, with `J⁺ = (JᵀJ)⁻¹Jᵀ` the pseudo-inverse of the
# Jacobian, which is the inverse when `J` is square.
function _canonical_to_source_derivative(
    geometry::Geometry.AbstractGeometry,
    fe_evals,
    orders::NTuple{image_dim, Int},
    element_id::Int,
    xi::Points.AbstractPoints{manifold_dim, T},
) where {image_dim, manifold_dim, T}
    values = fe_evals[1][1]
    if iszero(sum(orders))
        return values
    end

    direction = argmax(orders)
    J = Geometry.jacobian(geometry, element_id, xi)
    num_points = Points.get_num_points(xi)
    weights = Matrix{T}(undef, num_points, manifold_dim)
    for p in 1:num_points
        # TODO: `inv_metric` does not return the jacobian, and we need both here. There
        # should be a method taking in a precomputed jacobian.
        Jᵀ = transpose(J[p])
        pinv_J = (Jᵀ * J[p]) \ Jᵀ
        for j in 1:manifold_dim
            weights[p, j] = pinv_J[j, direction]
        end
    end

    partial_evals = [zeros(T, size(component)) for component in values]
    for j in 1:manifold_dim
        der_evals = fe_evals[2][_first_derivative_idx(Val(manifold_dim), j)]
        for (component, der_component) in zip(partial_evals, der_evals)
            _add_weighted!(component, der_component, view(weights, :, j))
        end
    end

    return partial_evals
end

# The canonical derivative of all components with the given orders, times `scaling`.
function _scale_canonical_derivative(fe_evals, canonical_orders, scaling)
    der_idx = FunctionSpaces.get_derivative_idx(canonical_orders)

    return [
        scaling .* component for component in fe_evals[sum(canonical_orders) + 1][der_idx]
    ]
end
