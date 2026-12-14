module PatchTraceTests

using Mantis
using Test

include("../../TestHelpers.jl")

############################################################################################
#                                         Helpers                                          #
############################################################################################

const atol = 1e-12

# The de Rham complex of B-splines of degree `degree` on the unit box, as a tuple of the
# 0- to `manifold_dim`-form spaces.
function create_complex(
    num_elements::NTuple{manifold_dim, Int}, degree::Int, regularities
) where {manifold_dim}
    return Forms.create_tensor_product_bspline_de_rham_complex(
        ntuple(_ -> 0.0, manifold_dim),
        ntuple(_ -> 1.0, manifold_dim),
        num_elements,
        ntuple(_ -> FunctionSpaces.Bernstein(degree), manifold_dim),
        regularities,
    )
end

# Normal direction of `facet_id`, counted independently of `Geometry.PatchGeometry`: the
# facets normal to direction `k` form a grid of size `factor_num_elements` with entry `k`
# increased by one, and are numbered direction by direction.
function facet_direction(
    factor_num_elements::NTuple{manifold_dim, Int}, facet_id::Int
) where {manifold_dim}
    offset = 0
    for k in 1:manifold_dim
        offset += prod(ntuple(j -> factor_num_elements[j] + (j == k), manifold_dim))
        facet_id <= offset && return k
    end

    return throw(ArgumentError("Facet $(facet_id) out of range."))
end

function facet_direction(jump::Forms.Jump, facet_id::Int)
    parent_geometry = Geometry.get_parent_geometry(Forms.get_geometry(jump))

    return facet_direction(Geometry.get_factor_num_elements(parent_geometry), facet_id)
end

# The factor by which `trace` scales the components of `jump` on `facet_id`. The tangential
# trace is a pullback, so the factor is one. The normal trace contracts with the unit normal
# `n = ∂ξ_d / h_d` instead of `∂ξ_d`, so the factor is `1 / h_d`. All complexes here are on
# the unit box with uniform elements, so `h_d` is one over the number of elements in
# direction `d`.
trace_scaling(::Forms.PatchTrace, jump::Forms.Jump, facet_id::Int) = 1.0

function trace_scaling(::Forms.NormalPatchTrace, jump::Forms.Jump, facet_id::Int)
    parent_geometry = Geometry.get_parent_geometry(Forms.get_geometry(jump))
    num_elements = Geometry.get_factor_num_elements(parent_geometry)

    return Float64(num_elements[facet_direction(jump, facet_id)])
end

# The trace `trace` of `jump` on `facet_id` as a map `((c₁, s₁), (c₂, s₂), ...)`: component
# `j` of the trace is `sⱼ` times component `cⱼ` of the jump, times `trace_scaling`. Entry
# `j` is `nothing` if no such pair exists.
function recover_map(trace, jump::Forms.Jump, facet_id::Int, xi)
    trace_eval, _ = Forms.evaluate(trace, facet_id, xi)
    jump_eval, _ = Forms.evaluate(jump, facet_id, xi)
    scaling = trace_scaling(trace, jump, facet_id)
    candidates = [(c, s) for c in eachindex(jump_eval) for s in (1, -1)]

    return Tuple(
        map(trace_eval) do component
            i = findfirst(candidates) do (c, s)
                return isapprox(component, scaling * s * jump_eval[c]; atol=atol)
            end

            return isnothing(i) ? nothing : candidates[i]
        end,
    )
end

# Mantis' ordering of the components of a `k`-form in `n` dimensions, as tuples of the
# indices of the basis 1-forms: `(2, 3)` stands for dξ₂∧dξ₃. The components are sorted
# combinations, except for 2-forms in 3D, which are (dξ₂∧dξ₃, dξ₃∧dξ₁, dξ₁∧dξ₂).
function form_basis(n::Int, k::Int)
    (n, k) == (3, 2) && return [(2, 3), (3, 1), (1, 2)]
    k == 0 && return [()]
    k == 1 && return [(i,) for i in 1:n]
    k == n && return [Tuple(1:n)]

    return throw(ArgumentError("Unsupported combination n = $(n), k = $(k)."))
end

# Sign of the permutation that sorts `t`.
function permutation_sign(t::Tuple)
    num_inversions = count(t[i] > t[j] for i in eachindex(t), j in eachindex(t) if i < j)

    return iseven(num_inversions) ? 1 : -1
end

# The component `c` of an `n`-dimensional form whose basis form dξ_{basis[c]} spans the
# same indices as `t`, and the sign `s` such that dξ_{t₁}∧dξ_{t₂}∧… = s dξ_{basis[c]}.
function find_component(n::Int, t::Tuple)
    basis = form_basis(n, length(t))
    c = findfirst(b -> issetequal(b, t), basis)

    return c, permutation_sign(t) * permutation_sign(basis[c])
end

# The facet normal to `d` has coordinates (ξ₁, …, ξ_d-1, ξ_d+1, …, ξₙ), in that order.
to_parent(j::Int, d::Int) = j < d ? j : j + 1

# The tangential trace as a map from the parent components, see `recover_map`. The
# pullback to the facet maps dξ_{to_parent(f)} to the facet basis form f and every basis
# form containing dξ_d to zero.
function tangential_reference(n::Int, k::Int, d::Int)
    return Tuple(
        find_component(n, map(j -> to_parent(j, d), f)) for f in form_basis(n - 1, k)
    )
end

# The normal trace, see `recover_map`. With p = to_parent(f), the contraction with ∂ξ_d is
# ι(dξ_d∧dξ_p) = dξ_p; all other basis forms either vanish under ι or contain dξ_d after
# it, and so vanish under the pullback to the facet.
function normal_reference(n::Int, k::Int, d::Int)
    return Tuple(
        find_component(n, (d, map(j -> to_parent(j, d), f)...)) for
        f in form_basis(n - 1, k - 1)
    )
end

# The trace `trace` of `jump`, built from the evaluation of `jump` and `reference`.
function expected_trace(trace, jump::Forms.Jump, reference, facet_id::Int, xi)
    jump_eval, jump_indices = Forms.evaluate(jump, facet_id, xi)
    d = facet_direction(jump, facet_id)
    scaling = trace_scaling(trace, jump, facet_id)

    return [scaling * s * jump_eval[c] for (c, s) in reference(d)], jump_indices
end

function approx_eval(a, b)
    return a[2] == b[2] &&
           length(a[1]) == length(b[1]) &&
           all(isapprox(x, y; atol=atol) for (x, y) in zip(a[1], b[1]))
end

# Check that `trace` of `form` agrees with `reference` on all the facets.
function check_trace(trace_type, form, reference, xi)
    jump = Forms.Jump(form)
    trace = trace_type(jump)
    n = Forms.get_manifold_dim(form)
    k = Forms.get_form_rank(form)
    facets = 1:Forms.get_num_elements(jump)

    return @compare facets (f -> Forms.evaluate(trace, f, xi)) (
        f -> expected_trace(trace, jump, d -> reference(n, k, d), f, xi)
    ) op = approx_eval
end

############################################################################################
#                                    Hand-checked cases                                    #
############################################################################################

@testset "2D" begin
    # Discontinuous everywhere, so every component of every jump is non-zero.
    # Elements:      Facets normal to direction 1 (│) and to direction 2 (─):
    #   3 4               ─11─ ─12─
    #   1 2              4    5    6
    #                     ─9── ─10─
    #                    1    2    3
    #                     ─7── ─8──
    ω₀, ω₁, ω₂ = create_complex((2, 2), 2, (-1, -1))
    xi = Points.TensorProductPoints(([0.2, 0.7],))

    @testset "Label and type parameters" begin
        trace = Forms.PatchTrace(Forms.Jump(ω₁))
        normal_trace = Forms.NormalPatchTrace(Forms.Jump(ω₁))
        # The jump pulls `ω₁` back to the canonical domain.
        @test Forms.get_label(trace) == "γ[\$\\Phi^*\$(ω_1)]"
        @test Forms.get_label(normal_trace) == "γₙ[\$\\Phi^*\$(ω_1)]"
        @test Forms.γ === Forms.PatchTrace
        @test Forms.γₙ === Forms.NormalPatchTrace
        # Both live on the 1D facets; γ keeps the rank and γₙ lowers it by one.
        @test Forms.get_manifold_dim(trace) == 1
        @test Forms.get_form_rank(trace) == 1
        @test Forms.get_manifold_dim(normal_trace) == 1
        @test Forms.get_form_rank(normal_trace) == 0
        @test Forms.get_num_elements(trace) == 12
        @test Forms.get_num_elements(normal_trace) == 12
        for t in (trace, normal_trace)
            @test Forms.get_geometry(t) isa Geometry.PatchGeometry
            @test Forms.get_geometry(t, Forms.Parametric) isa Geometry.PatchGeometry
        end
    end

    @testset "Tangential trace" begin
        # Keys are facets 1, 2 (normal to ξ₁) and 7, 9 (normal to ξ₂).
        # 0-forms: the trace is the jump.
        expected_0 = Dict(f => ((1, 1),) for f in (1, 2, 7, 9))
        # 1-forms: the pullback keeps the tangential component, dξ₂ on facets normal to
        # ξ₁, and dξ₁ on facets normal to ξ₂.
        expected_1 = Dict(1 => ((2, 1),), 2 => ((2, 1),), 7 => ((1, 1),), 9 => ((1, 1),))
        for (form, expected) in ((ω₀, expected_0), (ω₁, expected_1))
            jump = Forms.Jump(form)
            trace = Forms.PatchTrace(jump)
            @test @expected expected f -> recover_map(trace, jump, f, xi)
        end
    end

    @testset "Normal trace" begin
        # The contraction with the unit normal is 1 / h_d = 2 times the contraction with
        # ∂ξ_d; `recover_map` divides this factor out (see `trace_scaling`).
        # 1-forms: ι_{∂ξ_d}(α₁dξ₁ + α₂dξ₂) = α_d.
        expected_1 = Dict(1 => ((1, 1),), 2 => ((1, 1),), 7 => ((2, 1),), 9 => ((2, 1),))
        # 2-forms: ι_{∂ξ₁}(α dξ₁∧dξ₂) = α dξ₂ and ι_{∂ξ₂}(α dξ₁∧dξ₂) = -α dξ₁.
        expected_2 = Dict(1 => ((1, 1),), 2 => ((1, 1),), 7 => ((1, -1),), 9 => ((1, -1),))
        for (form, expected) in ((ω₁, expected_1), (ω₂, expected_2))
            jump = Forms.Jump(form)
            trace = Forms.NormalPatchTrace(jump)
            @test @expected expected f -> recover_map(trace, jump, f, xi)
        end
    end

    @testset "Indices" begin
        # The traces only recombine components, so the basis indices are those of the jump.
        jump = Forms.Jump(ω₁)
        for trace in (Forms.PatchTrace(jump), Forms.NormalPatchTrace(jump))
            @test @compare 1:12 (f -> Forms.evaluate(trace, f, xi)[2]) (
                f -> Forms.evaluate(jump, f, xi)[2]
            )
        end
    end
end

@testset "3D" begin
    # Facets 1-6 are normal to ξ₁, 7-12 to ξ₂ and 13-20 to ξ₃ (see `JumpTests.jl`). We use
    # facets 2, 9 (interior) and 13 (boundary), one per direction.
    ω₀, ω₁, ω₂, ω₃ = create_complex((2, 2, 1), 2, (-1, -1, -1))
    xi = Points.TensorProductPoints(([0.2, 0.7], [0.4]))

    @testset "Type parameters" begin
        jump = Forms.Jump(ω₂)
        @test Forms.get_manifold_dim(Forms.PatchTrace(jump)) == 2
        @test Forms.get_form_rank(Forms.PatchTrace(jump)) == 2
        @test Forms.get_form_rank(Forms.NormalPatchTrace(jump)) == 1
    end

    @testset "Tangential trace" begin
        # 1-forms: the two tangential components, in increasing order.
        expected_1 = Dict(
            2 => ((2, 1), (3, 1)), 9 => ((1, 1), (3, 1)), 13 => ((1, 1), (2, 1))
        )
        # 2-forms, α₁dξ₂∧dξ₃ + α₂dξ₃∧dξ₁ + α₃dξ₁∧dξ₂: the component without dξ_d. On the
        # facet normal to ξ₂, dξ₃∧dξ₁ = -dξ₁∧dξ₃.
        expected_2 = Dict(2 => ((1, 1),), 9 => ((2, -1),), 13 => ((3, 1),))
        for (form, expected) in ((ω₁, expected_1), (ω₂, expected_2))
            jump = Forms.Jump(form)
            trace = Forms.PatchTrace(jump)
            @test @expected expected f -> recover_map(trace, jump, f, xi)
        end
    end

    @testset "Normal trace" begin
        # As in 2D, up to the factor 1 / h_d: 2 on facets 2 and 9, 1 on facet 13.
        # 1-forms: α_d.
        expected_1 = Dict(2 => ((1, 1),), 9 => ((2, 1),), 13 => ((3, 1),))
        # 2-forms:
        #   ι_{∂ξ₁}α = α₃dξ₂ - α₂dξ₃,
        #   ι_{∂ξ₂}α = -α₃dξ₁ + α₁dξ₃,
        #   ι_{∂ξ₃}α = α₂dξ₁ - α₁dξ₂.
        expected_2 = Dict(
            2 => ((3, 1), (2, -1)), 9 => ((3, -1), (1, 1)), 13 => ((2, 1), (1, -1))
        )
        # 3-forms, α dξ₁∧dξ₂∧dξ₃: ι_{∂ξ₂} gives -α dξ₁∧dξ₃, the other two a plus sign.
        expected_3 = Dict(2 => ((1, 1),), 9 => ((1, -1),), 13 => ((1, 1),))
        for (form, expected) in ((ω₁, expected_1), (ω₂, expected_2), (ω₃, expected_3))
            jump = Forms.Jump(form)
            trace = Forms.NormalPatchTrace(jump)
            @test @expected expected f -> recover_map(trace, jump, f, xi)
        end
    end
end

############################################################################################
#                                        Properties                                        #
############################################################################################

@testset "Properties" begin
    # (number of elements, degree, regularities, facet points)
    cases = (
        ((1, 1), 2, (-1, 1), Points.TensorProductPoints(([0.2, 0.7],))),
        ((2, 3), 3, (-1, 1), Points.TensorProductPoints(([0.2, 0.7],))),
        ((2, 2, 1), 2, (0, -1, 1), Points.TensorProductPoints(([0.2, 0.7], [0.4]))),
        ((1, 2, 2), 2, (0, -1, 1), Points.PointSet(([0.3, 0.6], [0.2, 0.7]))),
    )

    @testset "Traces on $(num_elements) elements" for (
            num_elements, degree, regularities, xi
        ) in cases

        complex = create_complex(num_elements, degree, regularities)
        n = length(num_elements)
        # Form spaces (expression rank 1), fields (expression rank 0) and wedges with a
        # 0-form space (expression rank 2).
        forms = map(complex) do ω
            coeffs = collect(1.0:Forms.get_num_basis(ω))
            return (ω, Forms.FormField(ω, coeffs, "f"), Forms.Wedge(complex[1], ω))
        end
        # The tangential trace of a top form and the normal trace of a 0-form are zero.
        for k in 0:(n - 1), form in forms[k + 1]
            @test check_trace(Forms.PatchTrace, form, tangential_reference, xi)
        end
        for k in 1:n, form in forms[k + 1]
            @test check_trace(Forms.NormalPatchTrace, form, normal_reference, xi)
        end
    end
end

############################################################################################
#                                          Errors                                          #
############################################################################################

@testset "Errors" begin
    ω₀, ω₁, ω₂ = create_complex((2, 2), 2, (-1, 0))
    xi_1D = Points.TensorProductPoints(([0.5],))
    xi_2D = Points.TensorProductPoints(([0.5], [0.5]))

    @testset "Not on a patch geometry" begin
        @test_throws ArgumentError Forms.PatchTrace(ω₁)
        @test_throws ArgumentError Forms.NormalPatchTrace(ω₁)
    end

    @testset "Zero traces" begin
        @test_throws ArgumentError Forms.PatchTrace(Forms.Jump(ω₂))
        @test_throws ArgumentError Forms.NormalPatchTrace(Forms.Jump(ω₀))
    end

    @testset "Evaluation" begin
        # 12 facets, which are 1D.
        for trace in
            (Forms.PatchTrace(Forms.Jump(ω₁)), Forms.NormalPatchTrace(Forms.Jump(ω₁)))
            @test_throws MethodError Forms.evaluate(trace, 2, xi_2D)
            @test_throws BoundsError Forms.evaluate(trace, 0, xi_1D)
            @test_throws BoundsError Forms.evaluate(trace, 13, xi_1D)
        end
    end
end

end
