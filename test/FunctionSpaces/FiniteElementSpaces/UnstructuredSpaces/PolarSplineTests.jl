module PolarSplineTests

using Mantis
import LinearAlgebra
import SparseArrays
using Test

speye(n) = SparseArrays.sparse(LinearAlgebra.I, n, n)
matrix_rank(A) = LinearAlgebra.rank(Matrix(A); rtol=1e-10)

"""
Returns the polar spline spaces of a polar de Rham complex on `polar_data`: the C¹ space,
the space of its parametric gradients, and the space vanishing at the poles on the tensor
product of the derivative spaces (as in `Forms.create_polar_spline_de_rham_complex`).
"""
function polar_spaces(polar_data)
    derivative_spaces = map(
        FunctionSpaces.get_derivative_space,
        FunctionSpaces.get_univariate_spaces(polar_data),
    )
    return (
        FunctionSpaces.PolarSplineSpace(polar_data, FunctionSpaces.C1AtPole()),
        FunctionSpaces.PolarSplineSpace(polar_data, FunctionSpaces.GradientAtPole()),
        FunctionSpaces.PolarSplineSpace(
            polar_data, derivative_spaces, FunctionSpaces.VanishingAtPole()
        ),
    )
end

"""
Returns the tensor-product gradient (scalars to stacked 2-component functions) and rotation
(stacked 2-component functions to scalars) of the univariate spaces of the polar data of a
polar spline space.
"""
function tensor_product_derivatives(space)
    polar_data = FunctionSpaces.get_polar_data(space)
    θ_space, ρ_space = FunctionSpaces.get_univariate_spaces(polar_data)
    D_θ = FunctionSpaces._univariate_derivative_matrix(
        θ_space, FunctionSpaces.get_derivative_space(θ_space)
    )
    D_ρ = FunctionSpaces._univariate_derivative_matrix(
        ρ_space, FunctionSpaces.get_derivative_space(ρ_space)
    )
    n_θ = FunctionSpaces.get_num_basis(θ_space)
    n_ρ = FunctionSpaces.get_num_basis(ρ_space)
    D_0 = vcat(kron(speye(n_ρ), D_θ), kron(D_ρ, speye(n_θ)))
    D_1 = hcat(-kron(D_ρ, speye(n_θ)), kron(speye(n_ρ - 1), D_θ))

    return D_0, D_1
end

"""
Returns the polar exterior derivative `D`, i.e. the solution of `E_nextᵀ D = D_tp Eᵀ` where
`E` and `E_next` are the extraction matrices of `space` and `next_space`, together with the
residual of that equation (which is zero if `d` maps `space` into `next_space`).
"""
function polar_derivative(space, next_space, D_tp)
    E = Matrix(FunctionSpaces.get_extraction_matrix(space))
    E_next = Matrix(FunctionSpaces.get_extraction_matrix(next_space))
    rhs = Matrix(D_tp * permutedims(E))
    D = permutedims(E_next) \ rhs

    return D, maximum(abs, permutedims(E_next) * D - rhs)
end

"""
Verify that, per component, the evaluation of a polar spline space is the evaluation of the
corresponding tensor-product space times the polar extraction. Every component is evaluated
on all basis functions of the element: the columns of the basis functions whose component
is non-zero on the element are given by `get_local_basis_indices`, and the other columns are
zero. Also verify that the basis indices of the space are the union of those of its
components.
"""
function test_polar_evaluation(space, element_id, xi, nderivatives)
    tp_spaces = FunctionSpaces.get_tensor_product_spaces(space)
    E = FunctionSpaces.get_extraction_matrix(space)
    offsets = cumsum([0; collect(map(FunctionSpaces.get_num_basis, tp_spaces))])
    space_eval = FunctionSpaces.evaluate(space, element_id, xi, nderivatives)
    basis_indices = FunctionSpaces.get_basis_indices(space, element_id)
    @test length(space_eval[1][1]) == length(tp_spaces)

    component_indices = Vector{Int}[]
    for (component_id, tp_space) in enumerate(tp_spaces)
        tp_eval = FunctionSpaces.evaluate(tp_space, element_id, xi, nderivatives)
        tp_indices =
            collect(FunctionSpaces.get_basis_indices(tp_space, element_id)) .+
            offsets[component_id]
        indices = FunctionSpaces.get_basis_indices(space, element_id, component_id)
        local_indices = FunctionSpaces.get_local_basis_indices(
            space, element_id, component_id
        )
        @test basis_indices[local_indices] == indices
        @test FunctionSpaces.get_num_basis(space, element_id, component_id) ==
            length(indices)
        # The extraction block of the component is the transposed extraction matrix.
        @test FunctionSpaces.get_extraction_coefficients(
            space, element_id, component_id, component_id
        ) ≈ permutedims(Matrix(E[indices, tp_indices]))
        # The rows of `E` of the basis functions without this component on the element are
        # zero on the tensor-product functions of the element, so their columns are zero.
        other_columns = setdiff(eachindex(basis_indices), local_indices)
        for der_order in eachindex(space_eval)
            for der_idx in eachindex(space_eval[der_order])
                evaluation = space_eval[der_order][der_idx][component_id]
                @test size(evaluation) == (Points.get_num_points(xi), length(basis_indices))
                @test isapprox(
                    evaluation,
                    tp_eval[der_order][der_idx][1] *
                    permutedims(Matrix(E[basis_indices, tp_indices]));
                    atol=1e-13,
                )
                @test all(iszero, view(evaluation, :, other_columns))
            end
        end
        push!(component_indices, indices)
    end
    @test basis_indices == sort(union(component_indices...))

    return nothing
end

"""
Test the polar spline spaces of a polar de Rham complex (see `polar_spaces`) built with the
given parameters: dimensions, partition of unity, the geometry being a C¹ polar spline, the
complex property and its cohomology, the element-wise extraction and evaluation, and the
d.o.f. partitions.
"""
function test_polar_spline_complex(num_elements, section_spaces, regularities, two_poles)
    polar_data = FunctionSpaces.create_polar_data(
        num_elements, section_spaces, regularities; two_poles=two_poles
    )
    P = polar_spaces(polar_data)
    θ_space, ρ_space = FunctionSpaces.get_univariate_spaces(polar_data)
    n_θ = FunctionSpaces.get_num_basis(θ_space)
    n_ρ = FunctionSpaces.get_num_basis(ρ_space)
    K = two_poles ? 2 : 1

    # Type-based getters and dimensions; see [Toshniwal2021, Eqs. (74)-(76)].
    @test FunctionSpaces.get_manifold_dim.(P) == (2, 2, 2)
    @test FunctionSpaces.get_num_components.(P) == (1, 2, 1)
    @test FunctionSpaces.get_num_patches.(P) == (1, 1, 1)
    @test FunctionSpaces.get_pole_condition.(P) == (
        FunctionSpaces.C1AtPole(),
        FunctionSpaces.GradientAtPole(),
        FunctionSpaces.VanishingAtPole(),
    )
    @test all(FunctionSpaces.has_two_poles.(P) .== two_poles)
    # All spaces share the polar data, and thus the geometry.
    @test all(space -> FunctionSpaces.get_polar_data(space) === polar_data, P)
    @test all(
        space ->
            FunctionSpaces.get_geometry(space) === FunctionSpaces.get_geometry(polar_data),
        P,
    )
    @test FunctionSpaces.get_num_elements.(P) == ntuple(_ -> prod(num_elements), 3)
    @test FunctionSpaces.get_num_basis.(P) == (
        n_θ * n_ρ - K * (2n_θ - 3),
        2n_θ * n_ρ - n_θ - K * (3n_θ - 2),
        n_θ * (n_ρ - 1) - K * n_θ,
    )
    for space in P
        @test matrix_rank(FunctionSpaces.get_extraction_matrix(space)) ==
            FunctionSpaces.get_num_basis(space)
    end
    @test FunctionSpaces.get_block_pattern.(P) == (((1, 1),), ((1, 1), (2, 2)), ((1, 1),))

    # Component spaces: the tensor-product spaces for 1-forms, and the space itself for
    # single-component spaces. (Spaces are compared by identity.)
    @test FunctionSpaces.get_component_spaces(P[1]) === (P[1],)
    @test FunctionSpaces.get_component_spaces(P[2]) ===
        FunctionSpaces.get_tensor_product_spaces(P[2])
    @test FunctionSpaces.get_component_spaces(P[3]) === (P[3],)

    # The 0-forms are nonnegative and a partition of unity.
    E_0 = FunctionSpaces.get_extraction_matrix(P[1])
    @test minimum(E_0) >= 0.0
    @test all(isapprox.(sum(E_0; dims=1), 1.0; atol=1e-14))
    xi = Points.TensorProductPoints(([0.0, 0.3, 0.7, 1.0], [0.0, 0.4, 1.0]))
    for element_id in 1:FunctionSpaces.get_num_elements(P[1])
        values = FunctionSpaces.evaluate(P[1], element_id, xi)[1][1][1]
        @test all(values .>= -1e-14)
        @test all(isapprox.(sum(values; dims=2), 1.0; atol=1e-13))
    end

    # The geometry is a C¹ polar spline, i.e. its control net is extracted from polar
    # coefficients. This is equivalent to the C¹ conditions at the poles.
    control_net = FunctionSpaces.get_control_net(P[1])
    coordinates = reshape(control_net, :, size(control_net, 3))
    polar_coordinates = permutedims(Matrix(E_0)) \ coordinates
    @test isapprox(permutedims(Matrix(E_0)) * polar_coordinates, coordinates; atol=1e-12)

    # The gradient maps the C¹ space into the gradient space, and the rotation maps that
    # into the vanishing space. The spaces form a complex with the cohomology of a disk (one
    # pole) or a sphere (two poles); see [Toshniwal2021, Theorem 5.10].
    D_tp_0, D_tp_1 = tensor_product_derivatives(P[1])
    D_0, residual_0 = polar_derivative(P[1], P[2], D_tp_0)
    D_1, residual_1 = polar_derivative(P[2], P[3], D_tp_1)
    @test residual_0 < 1e-12
    @test residual_1 < 1e-12
    @test maximum(abs, D_1 * D_0) < 1e-12
    r_0, r_1 = matrix_rank(D_0), matrix_rank(D_1)
    n_0, n_1, n_2 = FunctionSpaces.get_num_basis.(P)
    @test (n_0 - r_0, n_1 - r_1 - r_0, n_2 - r_1) == (1, 0, K - 1)
    # At a pole, the gradient maps the coefficients as gₛ = fₛ₊₁ - f₁; see
    # [Toshniwal2021, Eq. (84)].
    @test D_0[1:2, 1:3] ≈ [-1.0 1.0 0.0; -1.0 0.0 1.0]

    # Element-wise extraction and evaluation. Near the pole, the gradient functions at the
    # pole have both components.
    for space in P, element_id in 1:FunctionSpaces.get_num_elements(space)
        test_polar_evaluation(space, element_id, xi, 1)
    end
    for element_id in 1:num_elements[1]
        @test issubset(
            [1, 2],
            intersect(
                FunctionSpaces.get_basis_indices(P[2], element_id, 1),
                FunctionSpaces.get_basis_indices(P[2], element_id, 2),
            ),
        )
    end
    # The input component must be given explicitly for multi-component spaces.
    @test_throws MethodError FunctionSpaces.get_local_basis(P[2], 1, xi, 1)
    # Single-component spaces do not need an explicit component.
    @test FunctionSpaces.get_local_basis(P[1], 1, xi, 1) ==
        FunctionSpaces.get_local_basis(P[1], 1, xi, 1, 1)

    # D.o.f. partition: every basis function is in exactly one part. Only a single pole
    # leaves a boundary (at ρ = 1), which is traced by the C¹ functions and the u_θ
    # components of the gradient functions only.
    for space in P
        partition = only(FunctionSpaces.get_dof_partition(space))
        @test sort(vcat(partition...)) == 1:FunctionSpaces.get_num_basis(space)
        boundary = setdiff(vcat(partition...), partition[5])
        if two_poles ||
            FunctionSpaces.get_pole_condition(space) isa FunctionSpaces.VanishingAtPole
            @test isempty(boundary)
        else
            @test length(boundary) == n_θ
        end
    end

    return nothing
end

@testset "Polar spline complexes" begin
    # One pole.
    test_polar_spline_complex((5, 3), FunctionSpaces.Bernstein.((2, 3)), (1, 2), false)
    test_polar_spline_complex((6, 2), FunctionSpaces.Bernstein.((3, 2)), (2, 1), false)
    # Tchebycheffian section spaces are only used with degree at least 3: the derivative
    # spaces of degree-2 ones cannot be differentiated, so their 1-forms have no d.
    section_spaces = (
        FunctionSpaces.GeneralizedTrigonometric(3, 2π, 1 / 6),
        FunctionSpaces.GeneralizedExponential(3, 5.0, 1 / 3),
    )
    test_polar_spline_complex((6, 3), section_spaces, (2, 2), false)
    # Two poles, including the smallest number of radial basis functions (4).
    test_polar_spline_complex((4, 2), FunctionSpaces.Bernstein.((2, 2)), (1, 1), true)
    test_polar_spline_complex((6, 4), FunctionSpaces.Bernstein.((3, 2)), (2, 1), true)
end

@testset "Compatibility with Forms (canonical pullbacks)" begin
    xi = Points.TensorProductPoints(([0.0, 0.3, 0.7, 1.0], [0.0, 0.4, 1.0]))
    for two_poles in (false, true)
        complex = Forms.create_polar_spline_de_rham_complex(
            (6, 3), (2, 3), (1, 2); two_poles=two_poles
        )
        P = Forms.get_fe_space.(complex)
        D_tp_0, D_tp_1 = tensor_product_derivatives(P[1])
        D = (
            polar_derivative(P[1], P[2], D_tp_0)[1], polar_derivative(P[2], P[3], D_tp_1)[1]
        )

        # dω = (D ω) in the canonical domain: compare d of the k-forms with the (k+1)-forms
        # pulled back to the canonical domain, mapped with the polar exterior derivative.
        for k in 1:2, element_id in (1, 4, 7, FunctionSpaces.get_num_elements(P[1]))
            d_eval, d_indices = Forms.evaluate(Forms.d(complex[k]), element_id, xi)
            next_eval, next_indices = Forms.evaluate(
                Forms.FormPullback(complex[k + 1], Forms.Canonical), element_id, xi
            )
            # All components are evaluated on the same basis functions.
            for c in eachindex(d_eval)
                expected = next_eval[c] * D[k][next_indices[1], d_indices[1]]
                @test isapprox(d_eval[c], expected; atol=1e-11)
            end
        end
    end
end

@testset "Pole barycentric coordinates" begin
    # Standard control points around the pole: [Toshniwal2021, Eq. (66)].
    n = 7
    θ = 2π .+ (1 .- 2 .* (1:n)) .* π ./ n
    L = [1 / 3 0 1 / 3; -1 / 6 sqrt(3) / 6 1 / 3; -1 / 6 (-sqrt(3) / 6) 1 / 3]
    ring = hcat(0.5 .+ 0.2 .* cos.(θ), -1.0 .+ 0.2 .* sin.(θ))
    λ = FunctionSpaces._pole_barycentric_coordinates([0.5, -1.0], ring)
    @test λ ≈ L * [cos.(θ)'; sin.(θ)'; ones(1, n)]

    # In 3D, the coordinates are taken in the plane of the ring.
    ring = [cos.(θ) sin.(θ) zeros(n)] * [1 0 0; 0 0.6 0.8; 0 -0.8 0.6]
    λ_3d = FunctionSpaces._pole_barycentric_coordinates(zeros(3), ring)
    @test all(λ_3d .>= 0.0)
    @test all(isapprox.(sum(λ_3d; dims=1), 1.0))
    @test matrix_rank([fill(1 / 3, 3) λ_3d]) == 3

    # Invalid rings.
    @test_throws ArgumentError FunctionSpaces._pole_barycentric_coordinates(
        zeros(2), zeros(n, 2)
    )
    @test_throws ArgumentError FunctionSpaces._pole_barycentric_coordinates(zeros(2), [θ θ])
    ring[1, 3] += 0.1
    @test_throws ArgumentError FunctionSpaces._pole_barycentric_coordinates(zeros(3), ring)

    # The control net of a polar domain must be collapsed at the poles, the angular space
    # must be a periodic GTB-spline space, and the radial space must have interpolatory end
    # points.
    polar_data = FunctionSpaces.create_polar_data((5, 3), (2, 2), (1, 1))
    θ_space, ρ_space = FunctionSpaces.get_univariate_spaces(polar_data)
    control_net = copy(FunctionSpaces.get_control_net(polar_data))
    @test_throws ArgumentError FunctionSpaces.PolarData(
        θ_space, ρ_space, control_net; two_poles=true
    )
    @test_throws ArgumentError FunctionSpaces.PolarData(θ_space, θ_space, control_net)
    @test_throws MethodError FunctionSpaces.PolarData(ρ_space, ρ_space, control_net)
    non_periodic_θ_space = FunctionSpaces.GTBSplineSpace(
        FunctionSpaces.get_patch_spaces(θ_space), [-1]
    )
    @test_throws ArgumentError("The angular space must be periodic.") FunctionSpaces.PolarData(
        non_periodic_θ_space,
        ρ_space,
        zeros(
            FunctionSpaces.get_num_basis(non_periodic_θ_space),
            FunctionSpaces.get_num_basis(ρ_space),
            2,
        ),
    )
    control_net[2, 1, 1] = 0.1
    @test_throws ArgumentError FunctionSpaces.PolarData(θ_space, ρ_space, control_net)
end

@testset "Pole conditions" begin
    # The pole condition fixes the number of components: other combinations are not valid
    # types.
    @test FunctionSpaces.AbstractPoleCondition{1} >: FunctionSpaces.C1AtPole
    @test FunctionSpaces.AbstractPoleCondition{2} >: FunctionSpaces.GradientAtPole
    @test FunctionSpaces.AbstractPoleCondition{1} >: FunctionSpaces.VanishingAtPole
    @test_throws TypeError FunctionSpaces.PolarSplineSpace{
        2, FunctionSpaces.VanishingAtPole
    }
    @test_throws TypeError FunctionSpaces.PolarSplineSpace{2, FunctionSpaces.C1AtPole}
    @test_throws TypeError FunctionSpaces.PolarSplineSpace{1, FunctionSpaces.GradientAtPole}

    # Functions vanishing at the pole can be built on any suitable factor spaces, e.g. on
    # those of the polar data itself.
    xi = Points.TensorProductPoints(([0.0, 0.5, 1.0], [0.0]))
    for two_poles in (false, true)
        polar_data = FunctionSpaces.create_polar_data(
            (5, 3), (2, 2), (1, 1); two_poles=two_poles
        )
        θ_space, ρ_space = FunctionSpaces.get_univariate_spaces(polar_data)
        V = FunctionSpaces.PolarSplineSpace(
            polar_data, (θ_space, ρ_space), FunctionSpaces.VanishingAtPole()
        )
        n_θ, n_ρ = FunctionSpaces.get_num_basis(θ_space),
        FunctionSpaces.get_num_basis(ρ_space)
        @test FunctionSpaces.get_num_basis(V) == n_θ * (n_ρ - 1 - two_poles)
        for element_id in 1:5
            @test all(
                isapprox.(
                    FunctionSpaces.evaluate(V, element_id, xi)[1][1][1], 0.0; atol=1e-14
                ),
            )
        end
    end

    # The factor spaces must have the elements of the polar data, a periodic GTB-spline
    # first space, and a second space in which only the first function is non-zero at the
    # start.
    polar_data = FunctionSpaces.create_polar_data((5, 3), (2, 2), (1, 1))
    θ_space, ρ_space = FunctionSpaces.get_univariate_spaces(polar_data)
    other_θ_space, other_ρ_space = FunctionSpaces.get_univariate_spaces(
        FunctionSpaces.create_polar_data((6, 3), (2, 2), (1, 1))
    )
    @test_throws ArgumentError FunctionSpaces.PolarSplineSpace(
        polar_data, (other_θ_space, ρ_space), FunctionSpaces.VanishingAtPole()
    )
    @test_throws MethodError FunctionSpaces.PolarSplineSpace(
        polar_data, (ρ_space, ρ_space), FunctionSpaces.VanishingAtPole()
    )
    @test_throws ArgumentError("The angular space must be periodic.") FunctionSpaces.PolarSplineSpace(
        polar_data,
        (
            FunctionSpaces.GTBSplineSpace(FunctionSpaces.get_patch_spaces(θ_space), [-1]),
            ρ_space,
        ),
        FunctionSpaces.VanishingAtPole(),
    )
    @test_throws ArgumentError FunctionSpaces.PolarSplineSpace(
        polar_data, (θ_space, θ_space), FunctionSpaces.VanishingAtPole()
    )
end

@testset "Standard control nets" begin
    # One pole: the radial control points are the Greville abscissae (scaled by R), so the
    # radius is linear in ρ.
    p, num_elements, R = 3, (6, 4), 2.0
    polar_data = FunctionSpaces.create_polar_data(num_elements, (p, p), (p - 1, p - 1); R=R)
    control_net = FunctionSpaces.get_control_net(polar_data)
    knots = vcat(zeros(p + 1), (1:(num_elements[2] - 1)) ./ num_elements[2], ones(p + 1))
    greville = [sum(knots[(j + 1):(j + p)]) / p for j in 1:size(control_net, 2)]
    radii = sqrt.(sum(abs2, control_net; dims=3))
    @test all(isapprox.(radii, R .* permutedims(greville); atol=1e-12))

    # Two poles: collapsed rings at (0, 0, ∓R), with the neighbouring rings in the tangent
    # planes.
    polar_data = FunctionSpaces.create_polar_data(
        num_elements, (p, p), (p - 1, p - 1); R=R, two_poles=true
    )
    control_net = FunctionSpaces.get_control_net(polar_data)
    @test all(iszero, control_net[:, [1, end], 1:2])
    @test all(control_net[:, 1:2, 3] .≈ -R)
    @test all(control_net[:, (end - 1):end, 3] .≈ R)
end

"""
Verify that uniformly refining a polar spline space keeps its pole condition, and that its
scaling matrix maps polar coefficients consistently with the scaling of the tensor-product
coefficients, i.e. that the refined space contains the original one.
"""
function test_uniform_scaling(parent, num_subdivisions)
    scaling = FunctionSpaces.scaling_uniform(parent, num_subdivisions)
    child = Hierarchical.get_child(scaling)
    @test FunctionSpaces.get_num_elements(child) ==
        prod(num_subdivisions) * FunctionSpaces.get_num_elements(parent)
    @test FunctionSpaces.get_pole_condition(child) ==
        FunctionSpaces.get_pole_condition(parent)

    tp_scaling_matrices = map(
        FunctionSpaces.scaling_matrix_uniform,
        FunctionSpaces.get_tensor_product_spaces(parent),
        FunctionSpaces.get_tensor_product_spaces(child),
    )
    tp_scaling_matrix = SparseArrays.blockdiag(
        map(SparseArrays.sparse, tp_scaling_matrices)...
    )
    coeffs = rand(FunctionSpaces.get_num_basis(parent))
    @test isapprox(
        FunctionSpaces.assemble_global_extraction_matrix(child) *
        (Hierarchical.get_scaling_matrix(scaling) * coeffs),
        tp_scaling_matrix *
        (FunctionSpaces.assemble_global_extraction_matrix(parent) * coeffs);
        atol=1e-12,
    )

    return nothing
end

@testset "Uniform refinement" begin
    for two_poles in (false, true)
        polar_data = FunctionSpaces.create_polar_data(
            (5, 4), (2, 3), (1, 2); two_poles=two_poles
        )
        for parent in polar_spaces(polar_data)
            test_uniform_scaling(parent, (2, 3))
        end
    end
end

@testset "Univariate derivative matrices" begin
    # For polynomial B-splines, the derivative matrix is assembled from the knots; it must
    # agree with the matrix fitted from evaluations. Spaces with C⁻¹ interior breakpoints
    # use the fit.
    cases = (
        ([0.0, 0.5, 1.0], 1, [-1, 0, -1], true),
        (collect(LinRange(0.0, 1.0, 6)), 2, [-1; fill(1, 4); -1], true),
        (collect(LinRange(0.0, 2.5, 5)), 3, [-1, 2, 2, 2, -1], true),
        ([0.0, 0.1, 0.35, 0.4, 0.8, 1.0], 3, [-1, 2, 1, 0, 2, -1], true),
        ([-1.0, -0.2, 0.3, 2.0], 4, [-1, 3, 1, -1], true),
        ([0.0, 0.5, 1.0], 2, [-1, -1, -1], false),
    )
    for (breakpoints, degree, regularity, explicit) in cases
        space = FunctionSpaces.BSplineSpace(
            Geometry.CartesianGeometry(breakpoints), degree, regularity
        )
        derivative_space = FunctionSpaces.get_derivative_space(space)
        @test FunctionSpaces._is_bspline_derivative_space(space, derivative_space) ==
            explicit
        D = FunctionSpaces._univariate_derivative_matrix(space, derivative_space)
        D_fitted = FunctionSpaces._fitted_derivative_matrix(space, derivative_space)
        @test size(D) == (
            FunctionSpaces.get_num_basis(derivative_space),
            FunctionSpaces.get_num_basis(space),
        )
        @test isapprox(Matrix(D), Matrix(D_fitted); atol=1e-12 * maximum(abs, D))
    end
end

end
