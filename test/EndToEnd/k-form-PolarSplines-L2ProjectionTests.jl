module KFormPolarSplinesProjectionTests

using Mantis

using Test
using DelimitedFiles

include("./AssemblerTestsHelpers.jl")

const verbose = false

# PROBLEM PARAMETERS -------------------------------------------------------------------
# sub-directory for reference data
const sub_dir = "k-form-PolarSplines-L2Projection"
# number of elements in the angular and radial directions
const num_elements = (15, 5)
const θ = (2 * pi, 2 * pi)
const α = (5.0, 5.0)
# name, degree, section spaces, and additional quadrature degree of each test case.
# Tchebycheffian section spaces are only used with degree at least 3: the derivative spaces
# of those of lower degree cannot be differentiated, so their 1-forms have no exterior
# derivative.
const cases = (
    ("Bernstein", 2, map(FunctionSpaces.Bernstein, (2, 2)), 2),
    ("Bernstein", 3, map(FunctionSpaces.Bernstein, (3, 3)), 2),
    (
        "GeneralizedTrigonometric",
        3,
        map(FunctionSpaces.GeneralizedTrigonometric, (3, 3), θ, 1 ./ num_elements),
        6,
    ),
    (
        "GeneralizedExponential",
        3,
        map(FunctionSpaces.GeneralizedExponential, (3, 3), α, 1 ./ num_elements),
        9,
    ),
)

# exact solution for the problem
function sinusoidal_solution(form_rank::Int, geo::Geometry.AbstractGeometry)
    num_components = binomial(Geometry.get_manifold_dim(geo), form_rank)
    # uᵢ = sin(x¹)sin(x²)
    solution(x::Matrix{Float64}) = [vec(prod(sin.(x); dims=2)) for _ in 1:num_components]

    return Forms.AnalyticalFormField(form_rank, solution, geo, "f")
end

function solve_problem(X, dΩ)
    fₑ = sinusoidal_solution(Forms.get_form_rank(X), Forms.get_geometry(X))
    fₕ = Assemblers.solve_L2_projection(X, fₑ, dΩ)

    return fₕ, Analysis.L2_norm(fₕ - fₑ, dΩ)
end

function run_case(name, degree, section_spaces, dq, ref_errors)
    complex = Forms.create_polar_spline_de_rham_complex(
        num_elements, section_spaces, (degree - 1, degree - 1)
    )
    canonical_qrule = Quadrature.tensor_product_rule(
        (degree + dq, degree + dq), Quadrature.gauss_legendre
    )
    dΩ = Quadrature.StandardQuadrature(canonical_qrule, prod(num_elements))
    for (X, ref_error) in zip(complex, ref_errors)
        form_rank = Forms.get_form_rank(X)
        fₕ, error = solve_problem(X, dΩ)
        if verbose
            @show name, degree, form_rank, error
        end

        ref_coeffs = read_data(sub_dir, "$degree-$name-$form_rank.txt")
        @test all(isapprox.(fₕ.coefficients, ref_coeffs, atol=atol * 10, rtol=rtol * 10))
        @test isapprox(error, ref_error, atol=atol, rtol=rtol)
    end

    return nothing
end

function run_tests(cases)
    # num cases x num form ranks
    ref_errors = read_data(sub_dir, "errors.txt")
    for (case_id, (name, degree, section_spaces, dq)) in enumerate(cases)
        run_case(name, degree, section_spaces, dq, view(ref_errors, case_id, :))
    end

    return nothing
end

run_tests(cases)

end
