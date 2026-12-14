"""
    Jump{manifold_dim, form_rank, expression_rank, S, F, G, L}

The jump of a form across the facets between elements of a single patch.

For the facet between a `minus` and a `plus` element, the jump is `[u] = u⁺ - u⁻`.
The `minus` element comes before the facet in the facet's normal direction, and the
`plus` element comes after it. On a boundary facet the missing side is taken as zero.

Pointwise, the jump is still a `form_rank`-form on a `manifold_dim`-dimensional manifold,
but it is only defined on the facets. Its geometry is therefore the
[`Geometry.PatchGeometry`](@ref) of the geometry of `form`, whose elements are the facets,
and a `Jump` is evaluated per element of the patch geometry, or facet.

# Constructors
- `Jump(form::F)`: The jump of `form`. The geometry of `form` must be a single-patch.

# Fields
- `form::F`: The form whose jump is taken.
- `geometry::G`: The `PatchGeometry` whose elements are the facets of the geometry of
  `form`.
- `label::L`: The label, `"[label of form]"`.

# Examples
```jldoctest
julia> using Mantis

julia> B = FunctionSpaces.create_bspline_space(
           (0.0, 0.0), (1.0, 1.0), (2, 1), (1, 1), (0, 0)
       );

julia> u = Forms.FormSpace(0, B, "u");

julia> jump_u = Forms.Jump(u);

julia> Forms.get_label(jump_u)
"[\$\\Phi^*\$(u)]"

julia> Forms.get_num_elements(jump_u) # The number of facets.
7
```
"""
struct Jump{manifold_dim, form_rank, expression_rank, F, G, L} <:
       AbstractForm{manifold_dim, form_rank, expression_rank, Canonical}
    form::F
    geometry::G
    label::L

    function Jump(
        form::F
    ) where {
        manifold_dim,
        form_rank,
        expression_rank,
        F <: AbstractForm{manifold_dim, form_rank, expression_rank, Canonical},
    }
        label = "[" * get_label(form) * "]"
        # The jump is only defined on the facets, so its geometry is the `PatchGeometry`.
        geometry = Geometry.PatchGeometry(get_geometry(form))

        return new{
            manifold_dim, form_rank, expression_rank, F, typeof(geometry), typeof(label)
        }(
            form, geometry, label
        )
    end
end

Jump(form) = Jump(FormPullback(form, Canonical))

get_geometry(form::Jump) = form.geometry

function get_geometry(form::Jump, ::Type{Parametric})
    return Geometry.PatchGeometry(get_geometry(get_form(form), Parametric))
end

"""
    evaluate(
        form::Jump{manifold_dim}, element_id::Int, xi::Points.AbstractPoints{facet_dim}
    ) where {manifold_dim, facet_dim}

Evaluate the jump of the underlying form on element `element_id` of its
[`Geometry.PatchGeometry`](@ref), i.e. on a facet. The points `xi` lie in the canonical
element of the `PatchGeometry`, so `facet_dim` must be `manifold_dim - 1`. The jump is
still a form on the `manifold_dim`-dimensional manifold: the number of components is that
of the underlying form.

# Returns
- The evaluations, one array per form component. The first dimension runs over the points;
  each further dimension runs over the basis functions of one expression rank.
- The basis indices, one vector per expression rank. On an interior facet these are the
  union of the indices of both elements: first those of the `minus` element, then those
  only present on the `plus` element.

# Examples
A 0-form that is discontinuous in the first direction, on a patch with 2 × 1 elements.
Facet 1 is the left boundary and facet 2 lies between the two elements (see
[`Geometry.PatchGeometry`](@ref)).
```jldoctest
julia> using Mantis

julia> B = FunctionSpaces.create_bspline_space(
           (0.0, 0.0), (1.0, 1.0), (2, 1), (1, 1), (-1, 0)
       );

julia> jump_u = Forms.Jump(Forms.FormSpace(0, B, "u"));

julia> xi = Points.TensorProductPoints(([0.5],));

julia> jump_eval, jump_indices = Forms.evaluate(jump_u, 2, xi); # internal facet

julia> jump_eval[1]
1×8 Matrix{Float64}:
 0.0  -0.5  0.0  -0.5  0.5  0.0  0.5  0.0

julia> println(jump_indices[1])
[1, 2, 5, 6, 3, 4, 7, 8]

julia> jump_eval, jump_indices = Forms.evaluate(jump_u, 1, xi); # boundary facet

julia> jump_eval[1]
1×4 Matrix{Float64}:
 0.5  0.0  0.5  0.0

julia> println(jump_indices[1])
[1, 2, 5, 6]
```
"""
function evaluate(
    form::Jump{manifold_dim}, element_id::Int, xi::Points.AbstractPoints{facet_dim}
) where {manifold_dim, facet_dim}
    return throw(MethodError(evaluate, (form, element_id, xi)))
end

# The following are the only supported methods, which enforce facet_dim = manifold_dim - 1
# at compile time, so that we don't have to check this at every `evaluate` call.
# NOTE: 1D is missing because doing immersed methods in 1D is non-sensical.

function evaluate(form::Jump{2}, element_id::Int, xi::Points.AbstractPoints{1})
    return _evaluate(form, element_id, xi)
end

function evaluate(form::Jump{3}, element_id::Int, xi::Points.AbstractPoints{2})
    return _evaluate(form, element_id, xi)
end

function _evaluate(
    form::Jump{manifold_dim, form_rank, expression_rank},
    element_id::Int,
    xi::Points.AbstractPoints{facet_dim, T},
) where {manifold_dim, form_rank, expression_rank, facet_dim, T}
    # The geometry is a `PatchGeometry` so the `element_id` refers to a facet.
    geometry = get_geometry(form)
    minus_el, plus_el = Geometry.element_to_parents(geometry, element_id)
    d, _ = Geometry._element_position(geometry, element_id)
    # On boundary facets we set the missing side to zero
    if iszero(minus_el)
        return evaluate(get_form(form), plus_el, Points.embed(xi, d, zero(T)))
    elseif iszero(plus_el)
        boundary_eval, boundary_indices = evaluate(
            get_form(form), minus_el, Points.embed(xi, d, one(T))
        )

        return map(-, boundary_eval), boundary_indices
    end

    minus_eval, minus_indices = evaluate(
        get_form(form), minus_el, Points.embed(xi, d, one(T))
    )
    plus_eval, plus_indices = evaluate(
        get_form(form), plus_el, Points.embed(xi, d, zero(T))
    )
    # useful to distinguish between `Vector` and `Matrix` of size n_p x 1.

    effective_rank = max(expression_rank, 1)
    effective_val = Val(effective_rank)
    union_data = ntuple(
        r -> _union_with_local_ids(minus_indices[r], plus_indices[r]), effective_val
    )
    minus_local_ids = ntuple(r -> union_data[r][2], expression_rank)
    plus_local_ids = ntuple(r -> union_data[r][3], expression_rank)
    union_lengths = ntuple(r -> length(union_data[r][1]), expression_rank)
    jump_eval = similar(plus_eval)
    # NOTE: `Points.embed` preserves the number of points in `xi`
    num_points = Points.get_num_points(xi)
    for c in eachindex(plus_eval)
        jump = zeros(T, num_points, union_lengths...)
        @views jump[:, minus_local_ids...] .-= minus_eval[c]
        @views jump[:, plus_local_ids...] .+= plus_eval[c]
        jump_eval[c] = jump
    end

    jump_indices = [first(union_data[r]) for r in 1:effective_rank]

    return jump_eval, jump_indices
end

# Return the union of `v` and `w`, and the positions of the entries of `v` and of `w` in
# that union. Assumes neither vector has duplicates.
function _union_with_local_ids(v::AbstractVector{Int}, w::AbstractVector{Int})
    # We keep the order of `v` so that access is contiguous to one of the vectors
    union_ids = collect(v)
    w_local_ids = Vector{Int}(undef, length(w))
    for (i, id) in enumerate(w)
        # NOTE: We only need to search `v` to know if the id is already present
        ui = findfirst(==(id), v)
        if isnothing(ui)
            push!(union_ids, id)
            w_local_ids[i] = length(union_ids)
        else
            w_local_ids[i] = ui
        end
    end

    return union_ids, Base.OneTo(length(v)), w_local_ids
end

function get_estimated_nnz_per_elem(form::Jump)
    return 2 * get_estimated_nnz_per_elem(get_form(form))
end
