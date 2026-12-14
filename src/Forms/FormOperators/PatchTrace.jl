"""
    PatchTrace{manifold_dim, form_rank, expression_rank, S, F, L}

The tangential trace `γ` of a form defined on the facets of a single patch, such as a
[`Jump`](@ref).

On the facet normal to direction `d`, the trace is the pullback of the form to the facet: it
keeps the components without `dξ_d` and drops the rest. The facet coordinates are those of
the patch without `ξ_d`, in increasing order, so the trace is a `form_rank`-form on a
`manifold_dim`-dimensional manifold, one dimension less than the underlying form. The trace
does not depend on the metric.

# Constructors
- `PatchTrace(form::F)`: The trace of `form`. The geometry of `form` must be a
  [`Geometry.PatchGeometry`](@ref), and `form` cannot be a top form, whose trace is zero.

# Fields
- `form::F`: The form whose trace is taken.
- `label::L`: The label, `"γ" * label of form`.

# Examples
```jldoctest
julia> using Mantis

julia> B = FunctionSpaces.create_bspline_space(
           (0.0, 0.0), (1.0, 1.0), (2, 1), (1, 1), (-1, 0)
       );

julia> u = Forms.FormSpace(0, B, "u");

julia> Forms.get_label(Forms.PatchTrace(Forms.Jump(u)))
"γ[\$\\Phi^*\$(u)]"

julia> trace = Forms.PatchTrace(Forms.Jump(Forms.ExteriorDerivative(u)));

julia> Forms.get_manifold_dim(trace), Forms.get_form_rank(trace)
(1, 1)

julia> trace_eval, _ = Forms.evaluate(trace, 2, Points.TensorProductPoints(([0.5],)));

julia> length(trace_eval) # Facet 2 is normal to ξ₁, so only the dξ₂ component remains.
1
```
"""
struct PatchTrace{manifold_dim, form_rank, expression_rank, S, F, L} <:
       AbstractForm{manifold_dim, form_rank, expression_rank, S}
    form::F
    label::L

    function PatchTrace(
        form::F
    ) where {
        manifold_dim,
        form_rank,
        expression_rank,
        S,
        F <: AbstractForm{manifold_dim, form_rank, expression_rank, S},
    }
        _check_patch_geometry(form)
        if manifold_dim == form_rank
            throw(ArgumentError("The trace of a top-form is zero."))
        end

        label = "γ" * get_label(form)

        return new{manifold_dim - 1, form_rank, expression_rank, S, F, typeof(label)}(
            form, label
        )
    end
end

"""
    NormalPatchTrace{manifold_dim, form_rank, expression_rank, S, F, L}

The normal trace `γₙ` of a form defined on the facets of a single patch, such as a
[`Jump`](@ref).

On the facet normal to direction `d`, the normal trace is the tangential trace (see
[`PatchTrace`](@ref)) of the contraction `ι_v` of the form with `v = ∂ξ_d / (n · ∂ξ_d)`,
where `n` is the unit normal of the facet and `∂ξ_d` the coordinate vector. The vector `v`
has unit normal component, so when `∂ξ_d` is orthogonal to the facet, as on axis-aligned
geometries, `v = n` and this is the contraction with the unit normal. The normal trace is a
`(form_rank - 1)`-form on a `manifold_dim`-dimensional manifold, one dimension less than
the underlying form. As in [`Jump`](@ref), the normal points in the direction of
increasing `ξ_d`.

In practice, the contraction `ι_{∂ξ_d}` is taken in the canonical coordinates of the
element, and then multiplied by `1 / (n · ∂ξ_d)`, the ratio of the facet and element
volume elements. On a Cartesian element this is `1 / h_d`, with `h_d` the element length
in direction `d`. With the unit normal, the normal trace is measured the same way as the
tangential trace, so both can be combined with a single weight, as in a ghost penalty.

!!! warning
    The scaling is computed on one of the two elements of the facet, after taking the
    form's values. For the normal trace of a `Jump` to be meaningful, the Jacobian must
    therefore be continuous across the facet: on a Cartesian patch both elements need the
    same size in direction `d`, and a mapped patch needs an affine or C¹ map.

# Constructors
- `NormalPatchTrace(form::F)`: The normal trace of `form`. The geometry of `form` must be a
  [`Geometry.PatchGeometry`](@ref), and `form` cannot be a 0-form, whose normal trace is
  zero.

# Fields
- `form::F`: The form whose normal trace is taken.
- `label::L`: The label, `"γₙ" * label of form`.

# Examples
```jldoctest
julia> using Mantis

julia> B = FunctionSpaces.create_bspline_space(
           (0.0, 0.0), (1.0, 1.0), (2, 1), (1, 1), (-1, 0)
       );

julia> du = Forms.ExteriorDerivative(Forms.FormSpace(0, B, "u"));

julia> normal_trace = Forms.NormalPatchTrace(Forms.Jump(du));

julia> Forms.get_manifold_dim(normal_trace), Forms.get_form_rank(normal_trace)
(1, 0)
```
"""
struct NormalPatchTrace{manifold_dim, form_rank, expression_rank, S, F, L} <:
       AbstractForm{manifold_dim, form_rank, expression_rank, S}
    form::F
    label::L

    function NormalPatchTrace(
        form::F
    ) where {
        manifold_dim,
        form_rank,
        expression_rank,
        S,
        F <: AbstractForm{manifold_dim, form_rank, expression_rank, S},
    }
        _check_patch_geometry(form)
        if form_rank == 0
            throw(ArgumentError("The normal trace of a zero-form is zero."))
        end

        label = "γₙ" * get_label(form)

        return new{manifold_dim - 1, form_rank - 1, expression_rank, S, F, typeof(label)}(
            form, label
        )
    end
end

"""
    γ

Symbolic wrapper for the tangential trace. The unicode character command is `\\gamma`. See
[`PatchTrace`](@ref) for the details.
"""
const γ = PatchTrace

"""
    γₙ

Symbolic wrapper for the normal trace. The unicode character commands are `\\gamma` followed
by `\\_n`. See [`NormalPatchTrace`](@ref) for the details.
"""
const γₙ = NormalPatchTrace

function _check_patch_geometry(form::AbstractForm)
    if !(get_geometry(form) isa Geometry.PatchGeometry)
        throw(
            ArgumentError("The geometry of the underlying form must be a `PatchGeometry`.")
        )
    end

    return nothing
end

const AnyPatchTrace = Union{PatchTrace, NormalPatchTrace}

# Like for `Jump`, the default would return the parametric geometry of the FE space, which
# is not the one of the facets.
get_geometry(form::AnyPatchTrace, ::Type{Parametric}) =
    get_geometry(get_form(form), Parametric)

############################################################################################
#                                       Evaluation                                         #
############################################################################################

# A trace is a signed selection of components of the underlying form. Each map is a tuple
# of `(component, sign)`, one per component of the trace, for the facet normal to `d`.
# Components follow `get_basis_index_combinations`: in 3D the 2-forms are ordered as
# (dξ₂∧dξ₃, dξ₃∧dξ₁, dξ₁∧dξ₂).

# The tangential trace keeps the components without dξ_d.
_trace_map(::Val{manifold_dim}, ::Val{0}, d) where {manifold_dim} = ((1, 1),)

function _trace_map(::Val{manifold_dim}, ::Val{1}, d) where {manifold_dim}
    return ntuple(i -> (i < d ? i : i + 1, 1), Val(manifold_dim - 1))
end

function _trace_map(::Val{3}, ::Val{2}, d)
    if d == 1
        return ((1, 1),) # dξ₂∧dξ₃
    elseif d == 2
        return ((2, -1),) # dξ₃∧dξ₁ = -dξ₁∧dξ₃
    else
        return ((3, 1),) # dξ₁∧dξ₂
    end
end

# The normal trace keeps the components with dξ_d, contracted with ∂ξ_d.
_normal_trace_map(::Val{manifold_dim}, ::Val{1}, d) where {manifold_dim} = ((d, 1),)

function _normal_trace_map(::Val{3}, ::Val{2}, d)
    if d == 1
        return ((3, 1), (2, -1)) # dξ₂ ← +dξ₁∧dξ₂,  dξ₃ ← -dξ₃∧dξ₁
    elseif d == 2
        return ((3, -1), (1, 1)) # dξ₁ ← -dξ₁∧dξ₂,  dξ₃ ← +dξ₂∧dξ₃
    else
        return ((2, 1), (1, -1)) # dξ₁ ← +dξ₃∧dξ₁,  dξ₂ ← -dξ₂∧dξ₃
    end
end

# Top forms: ι_{∂ξ_d}(dξ₁∧…∧dξₙ) = (-1)^(d - 1) dξ₁∧…∧dξₙ without dξ_d.
_normal_trace_map(::Val{2}, ::Val{2}, d) = ((1, isodd(d) ? 1 : -1),)
_normal_trace_map(::Val{3}, ::Val{3}, d) = ((1, isodd(d) ? 1 : -1),)

function _apply_map(form_eval, comp_and_sign)
    return [s * form_eval[c] for (c, s) in comp_and_sign]
end

function evaluate(
    form::PatchTrace{manifold_dim, form_rank},
    element_id::Int,
    xi::Points.AbstractPoints{manifold_dim},
) where {manifold_dim, form_rank}
    d, _ = Geometry._element_position(get_geometry(form), element_id)
    form_eval, form_indices = evaluate(get_form(form), element_id, xi)
    comp_and_sign = _trace_map(Val(manifold_dim + 1), Val(form_rank), d)

    return _apply_map(form_eval, comp_and_sign), form_indices
end

function evaluate(
    form::NormalPatchTrace{manifold_dim, form_rank},
    element_id::Int,
    xi::Points.AbstractPoints{manifold_dim},
) where {manifold_dim, form_rank}
    geometry = get_geometry(form)
    d, _ = Geometry._element_position(geometry, element_id)
    form_eval, form_indices = evaluate(get_form(form), element_id, xi)
    # The underlying form has rank `form_rank + 1`.
    comp_and_sign = _normal_trace_map(Val(manifold_dim + 1), Val(form_rank + 1), d)
    trace_eval = _apply_map(form_eval, comp_and_sign)
    # Scale by 1/(n · ∂ξ_d) to get the contraction with the unit normal (see docstring).
    scaling = Geometry._unit_normal_scaling(geometry, element_id, xi)
    for c in trace_eval
        c .*= scaling
    end

    return trace_eval, form_indices
end
