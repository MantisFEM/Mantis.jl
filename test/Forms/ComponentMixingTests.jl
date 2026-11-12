module ComponentMixingTests

# Tests for the evaluation of forms whose components have different (and possibly
# overlapping) basis indices. Every component is evaluated on all the basis functions
# supported on the element, so operators that combine components can simply add them. The
# results are compared against a reference computed from the evaluation of the underlying
# function space.

using Mantis

using Test

# Pulls back dense component evaluations from the parametric to the canonical domain.
function pullback_dense(values, form, element_id, xi)
    J = Geometry.jacobian(Forms.get_geometry(form, Forms.Parametric), element_id, xi)
    k = Forms.get_form_rank(form)
    C = [Forms._cofactor_matrix(J[p], Val(k)) for p in eachindex(J)]
    return [
        sum(values[i] .* [C[p][j, i] for p in eachindex(C)] for i in eachindex(values)) for
        j in eachindex(values)
    ]
end

xi_2d = Points.TensorProductPoints(([0.1, 0.5, 0.9], [0.2, 0.7]))

@testset "Polar splines (overlapping component indices)" begin
    complex = Forms.create_polar_spline_de_rham_complex(
        (4, 3), FunctionSpaces.Bernstein.((2, 2)), (1, 1)
    )
    one_form_space = complex[2]
    fe_space = Forms.get_fe_space(one_form_space)
    geometry = Forms.get_geometry(one_form_space)
    der_idx_1 = FunctionSpaces.get_derivative_idx((1, 0))
    der_idx_2 = FunctionSpaces.get_derivative_idx((0, 1))

    # Elements 1 to 4 touch the pole, where the components share basis functions.
    for element_id in (1, 3, 5, 10)
        I_1 = collect(FunctionSpaces.get_basis_indices(fe_space, element_id, 1))
        I_2 = collect(FunctionSpaces.get_basis_indices(fe_space, element_id, 2))
        I = collect(FunctionSpaces.get_basis_indices(fe_space, element_id))
        if element_id <= 4
            @test !isempty(intersect(I_1, I_2))
        end

        # Reference of the 1-form and its first derivatives.
        fem_evals = FunctionSpaces.evaluate(fe_space, element_id, xi_2d, 1)
        α = [fem_evals[1][1][c] for c in 1:2]
        ∂₁α = [fem_evals[2][der_idx_1][c] for c in 1:2]
        ∂₂α = [fem_evals[2][der_idx_2][c] for c in 1:2]

        # Form space: all components are evaluated on all the basis functions.
        form_eval, form_indices = Forms.evaluate(one_form_space, element_id, xi_2d)
        @test form_indices == [I]
        for c in 1:2
            @test form_eval[c] == α[c]
        end

        # The operators act on the canonical components. Pulling back the derivatives is
        # valid since the pullback is constant on the element.
        α = pullback_dense(α, one_form_space, element_id, xi_2d)
        ∂₁α = pullback_dense(∂₁α, one_form_space, element_id, xi_2d)
        ∂₂α = pullback_dense(∂₂α, one_form_space, element_id, xi_2d)

        # Exterior derivative: (∂α₂/∂ξ₁ - ∂α₁/∂ξ₂) dξ₁∧dξ₂.
        d_eval, d_indices = Forms.evaluate(Forms.d(one_form_space), element_id, xi_2d)
        @test d_indices == [I]
        @test size(d_eval[1]) == (Points.get_num_points(xi_2d), length(I))
        @test isapprox(d_eval[1], ∂₁α[2] - ∂₂α[1]; atol=1e-12)

        # Hodge star: [-(α₁g²¹+α₂g²²)dξ₁ + (α₁g¹¹+α₂g¹²)dξ₂]√det(gᵢⱼ).
        inv_g, _, sqrt_g = Geometry.inv_metric(geometry, element_id, xi_2d)
        g_ij(i, j) = [inv_g[p][i, j] for p in eachindex(inv_g)]
        ★α = [
            -(α[1] .* g_ij(2, 1) .+ α[2] .* g_ij(2, 2)) .* sqrt_g,
            (α[1] .* g_ij(1, 1) .+ α[2] .* g_ij(1, 2)) .* sqrt_g,
        ]
        hodge_eval, hodge_indices = Forms.evaluate(
            Forms.★(one_form_space), element_id, xi_2d
        )
        @test hodge_indices == [I]
        for c in 1:2
            @test isapprox(hodge_eval[c], ★α[c]; atol=1e-12)
        end

        # Wedge: (α₁β₂ - α₂β₁)dξ₁∧dξ₂, with β = ★α.
        wedge = Forms.Wedge(one_form_space, Forms.★(one_form_space))
        wedge_eval, wedge_indices = Forms.evaluate(wedge, element_id, xi_2d)
        @test wedge_indices == [I, I]
        wedge_reference = zeros(Points.get_num_points(xi_2d), length(I), length(I))
        for a in axes(wedge_reference, 2), b in axes(wedge_reference, 3)
            wedge_reference[:, a, b] .=
                α[1][:, a] .* ★α[2][:, b] .- α[2][:, a] .* ★α[1][:, b]
        end
        @test isapprox(wedge_eval[1], wedge_reference; atol=1e-12)

        # Binary transformations. For 1-forms in 2D we have ★★α = -α.
        ★★α = Forms.★(Forms.★(one_form_space))
        _, hodge_hodge_indices = Forms.evaluate(★★α, element_id, xi_2d)
        @test hodge_hodge_indices == [I]
        sum_eval, sum_indices = Forms.evaluate(one_form_space + ★★α, element_id, xi_2d)
        diff_eval, diff_indices = Forms.evaluate(one_form_space - ★★α, element_id, xi_2d)
        @test sum_indices == [I]
        @test diff_indices == [I]
        for c in 1:2
            @test isapprox(sum_eval[c], zeros(size(sum_eval[c])); atol=1e-12)
            @test isapprox(diff_eval[c], 2 .* α[c]; atol=1e-12)
        end
    end
end

xi_3d = Points.TensorProductPoints(([0.1, 0.6], [0.3, 0.8], [0.25, 0.75]))

# The curvilinear mapping gives a non-diagonal metric, so every component of the Hodge-star
# depends on several components of the form.
@testset "Curvilinear 3D tensor-product splines (disjoint component indices)" begin
    complex = Forms.create_curvilinear_tensor_product_bspline_de_rham_complex(
        (0.0, 0.0, 0.0), (1.0, 1.0, 1.0), (2, 2, 2), (2, 2, 2), (1, 1, 1)
    )
    der_idxs = [FunctionSpaces.get_derivative_idx(ntuple(d -> Int(d == i), 3)) for i in 1:3]

    for form_rank in (1, 2), element_id in (1, 3, 8)
        form_space = complex[form_rank + 1]
        fe_space = Forms.get_fe_space(form_space)
        geometry = Forms.get_geometry(form_space)
        I = collect(FunctionSpaces.get_basis_indices(fe_space, element_id))

        # Reference of the form and its first derivatives, ∂α[i][c] = ∂αc/∂ξi.
        fem_evals = FunctionSpaces.evaluate(fe_space, element_id, xi_3d, 1)
        α = [fem_evals[1][1][c] for c in 1:3]
        ∂α = [[fem_evals[2][der_idxs[i]][c] for c in 1:3] for i in 1:3]
        α = pullback_dense(α, form_space, element_id, xi_3d)
        ∂α = [pullback_dense(∂α[i], form_space, element_id, xi_3d) for i in 1:3]

        # Exterior derivative.
        d_eval, d_indices = Forms.evaluate(Forms.d(form_space), element_id, xi_3d)
        if form_rank == 1
            # (∂α₃/∂ξ₂ - ∂α₂/∂ξ₃) dξ₂∧dξ₃ + (∂α₁/∂ξ₃ - ∂α₃/∂ξ₁) dξ₃∧dξ₁
            # + (∂α₂/∂ξ₁ - ∂α₁/∂ξ₂) dξ₁∧dξ₂
            dα = [∂α[2][3] - ∂α[3][2], ∂α[3][1] - ∂α[1][3], ∂α[1][2] - ∂α[2][1]]
        else
            # (∂α₁/∂ξ₁ + ∂α₂/∂ξ₂ + ∂α₃/∂ξ₃) dξ₁∧dξ₂∧dξ₃
            dα = [∂α[1][1] + ∂α[2][2] + ∂α[3][3]]
        end
        @test d_indices == [I]
        for i in eachindex(dα)
            @test isapprox(d_eval[i], dα[i]; atol=1e-12)
        end

        # Hodge star: component i is ∑ⱼ M[i, j] αⱼ s, with M = g⁻¹ and s = √det(gᵢⱼ) for
        # 1-forms, and M = g and s = 1/√det(gᵢⱼ) for 2-forms.
        if form_rank == 1
            M, _, s = Geometry.inv_metric(geometry, element_id, xi_3d)
        else
            M, sqrt_g = Geometry.metric(geometry, element_id, xi_3d)
            s = 1 ./ sqrt_g
        end
        M_ij = (i, j) -> [M[p][i, j] for p in eachindex(M)]
        ★α = [sum(α[j] .* M_ij(i, j) for j in 1:3) .* s for i in 1:3]
        @test !isapprox(★α[1], α[1] .* M_ij(1, 1) .* s; atol=1e-12)
        hodge_eval, hodge_indices = Forms.evaluate(Forms.★(form_space), element_id, xi_3d)
        @test hodge_indices == [I]
        for i in 1:3
            @test isapprox(hodge_eval[i], ★α[i]; atol=1e-12)
        end
    end
end

@testset "Unsupported combinations" begin
    @test_throws ArgumentError Forms._d_terms(Val(4), Val(1))
    @test_throws ArgumentError Forms._hodge_rows(Val(4), Val(1))
end

end
