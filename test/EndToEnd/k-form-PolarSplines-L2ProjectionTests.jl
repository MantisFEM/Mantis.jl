module KFormPolarSplinesProjectionTests

using Mantis

using Test
using LinearAlgebra
using SparseArrays
using DelimitedFiles

include("./AssemblerTestsHelpers.jl")

# PROBLEM PARAMETERS -------------------------------------------------------------------
# sub-directory for data
sub_dir = "k-form-PolarSplines-L2Projection"
# manifold dimensions
manifold_dim = 2
# number of elements in radial direction
num_el_r = 5
# number of elements in angular direction
num_el_θ = 15
num_elements = (num_el_θ, num_el_r)
# radius of the domain
R = 1.0
# polynomial degrees of the zero-form finite element spaces to be used
p⁰ = [2, 3]
# type of section spaces to use
θ = 2 * pi
α = 5.0
# FIX: The commented-out sections spaces below require methods for the corresponding types
# of the function `get_basis_integrals`.
section_space_type = [
    # FunctionSpaces.GeneralizedTrigonometric,
    # FunctionSpaces.GeneralizedExponential,
    FunctionSpaces.Bernstein,
]
# Polar spline complexes built from Tchebycheffian section spaces of degree 2 or lower are
# excluded: the derivative spaces of such section spaces cannot be differentiated, so their
# 1-forms have no exterior derivative. The errors of excluded combinations are kept at zero.
is_excluded(p, section_space) = p <= 2 && section_space != FunctionSpaces.Bernstein
# print info?
verbose = false

# exact solution for the problem
function sinusoidal_solution(
    form_rank::Int, geo::Geometry.AbstractGeometry{manifold_dim}
) where {manifold_dim}
    n_form_components = binomial(manifold_dim, form_rank)
    ω = 1.0
    function my_sol(x::Matrix{Float64})
        # ∀i ∈ {1, 2, ..., n}: uᵢ = sin(ωx¹)sin(ωx²)...sin(ωxⁿ)
        y = @. sin(ω * x)
        # return repeat([vec(prod(y; dims=2))], n_form_components)
        return [vec(prod(y; dims=2)) for i in 1:n_form_components]
    end
    return Forms.AnalyticalFormField(form_rank, my_sol, geo, "f")
end

# RUN L2 PROJECTION PROBLEM -------------------------------------------------------------------
errors = zeros(Float64, length(p⁰), length(section_space_type), 1 + manifold_dim)
for (p_idx, p) in enumerate(p⁰)
    for (ss_idx, section_space) in enumerate(section_space_type)
        if is_excluded(p, section_space)
            continue
        end
        if verbose
            @info("Running L2 projection tests for p = $p, section_space = $section_space")
        end

        # section space degrees
        degree = (p, p)

        # function space regularities
        regularities = degree .- 1

        # section spaces
        if section_space == FunctionSpaces.GeneralizedTrigonometric
            section_spaces = map(section_space, degree, (θ, θ), 1 ./ num_elements)
            dq⁰ = 2 .* degree
        elseif section_space == FunctionSpaces.GeneralizedExponential
            section_spaces = map(section_space, degree, (α, α), 1 ./ num_elements)
            dq⁰ = 3 .* degree
        else
            section_spaces = map(section_space, degree)
            dq⁰ = (2, 2)
        end

        # create polar spline complex
        X = Forms.create_polar_spline_de_rham_complex(
            num_elements, section_spaces, regularities
        )
        # retrieve geometry underlying the form spaces
        geometry = Forms.get_geometry(X[1])

        # quadrature rule
        canonical_qrule = Quadrature.tensor_product_rule(
            degree .+ dq⁰, Quadrature.gauss_legendre
        )
        # global quadrature rule
        dΩ = Quadrature.StandardQuadrature(
            canonical_qrule, Geometry.get_num_elements(geometry)
        )

        for form_rank in 0:manifold_dim
            n_dofs = Forms.get_num_basis(X[form_rank + 1])
            if verbose
                display("   Form rank = $form_rank, n_dofs = $n_dofs")
            end
            # exact solution for the problem
            fₑ = sinusoidal_solution(form_rank, geometry)

            # solve the problem
            fₕ = Assemblers.solve_L2_projection(X[form_rank + 1], fₑ, dΩ)
            ref_coeffs = read_data(sub_dir, "$p-$section_space-$form_rank.txt")

            @test all(
                isapprox.(fₕ.coefficients, ref_coeffs, atol=atol * 10, rtol=rtol * 10)
            )

            # compute error
            error = Analysis.L2_norm(fₕ - fₑ, dΩ)
            errors[p_idx, ss_idx, form_rank + 1] = error

            if verbose
                display("   Error: $error")
            end
        end
        if verbose
            println("...done!")
        end
    end
end

ref_errors = read_data(sub_dir, "errors.txt")
for i in eachindex(errors)
    @test isapprox(errors[i], ref_errors[i], atol=atol, rtol=rtol)
end

end
