module NFormTensorProductMixedLaplacianTests

using Mantis

using Test
using LinearAlgebra
using SparseArrays
using DelimitedFiles

include("./AssemblerTestsHelpers.jl")

atol = 1e-12
const verbose = false

# PROBLEM PARAMETERS -------------------------------------------------------------------
# sub-directory for reference data
const sub_dir = "n-form-TensorProduct-MixedLaplacian"
const manifold_dim = 2
const origin = (0.0, 0.0)
const box_size = (1.0, 1.0)
const num_elements = (5, 5)
# polynomial degrees of the zero-form finite element spaces to be used
const degree = (3, 3)
const θ = (2 * pi, 2 * pi)
const α = (10.0, 10.0)
lagrange = let
    nodes = ntuple(manifold_dim) do i
        return only(
            Points.get_input_points(
                Quadrature.get_nodes(Quadrature.gauss_lobatto(degree[i] + 1))
            ),
        )
    end

    map(FunctionSpaces.Lagrange, nodes)
end
trigonometric = map(
    FunctionSpaces.GeneralizedTrigonometric, degree, θ, box_size ./ num_elements
)
exponential = map(
    FunctionSpaces.GeneralizedExponential, degree, α, box_size ./ num_elements
)
bernstein = map(FunctionSpaces.Bernstein, degree)
section_spaces = (bernstein, lagrange, trigonometric, exponential)
section_names = (
    "Bernstein", "Lagrange", "GeneralizedTrigonometric", "GeneralizedExponential"
)
regularities = ((2, 2), (0, 0), (2, 2), (2, 2))
dqs = ((2, 2), (2, 2), (6, 6), (9, 9))
complexes = (
    (sect, reg) -> Forms.create_tensor_product_bspline_de_rham_complex(
        origin, box_size, num_elements, sect, reg
    ),
    (sect, reg) -> Forms.create_curvilinear_tensor_product_bspline_de_rham_complex(
        origin, box_size, num_elements, sect, reg; c=0.1
    ),
)

# exact solution for the 0-form problem
function sinusoidal_solution(geo::Geometry.AbstractGeometry)
    ω = 2.0 * pi
    function my_sol(x::Matrix{Float64})
        # [u] = [sin(ωx¹)sin(ωx²)...sin(ωxⁿ)]
        y = @. sin(ω * x)
        return [vec(prod(y; dims=2))]
    end

    function grad_my_sol(x::Matrix{Float64})
        # [u₁, u₂, ...] = [ω*cos(ωx¹)sin(ωx²)...sin(ωxⁿ), ω*sin(ωx¹)cos(ωx²)...sin(ωxⁿ), ...]
        y = @. sin.(ω * x)
        z = @. ω * cos(ω * x)
        w = Vector{Vector{Float64}}(undef, size(x, 2))
        for i in 1:size(x, 2)
            w[i] = @views z[:, i] .* prod(y[:, setdiff(1:size(x, 2), i)]; dims=2)[:, 1]
        end

        return w
    end

    function flux_my_sol(x::Matrix{Float64})
        # [u₁, u₂, ...] = ⋆[ω*cos(ωx¹)sin(ωx²)...sin(ωxⁿ), ω*sin(ωx¹)cos(ωx²)...sin(ωxⁿ), ...]
        w = grad_my_sol(x)
        if size(x, 2) == 1
            # (a) -> (a)
            return [w[1]]
        elseif size(x, 2) == 2
            # (a, b) -> (b, -a)
            w = [w[2], -w[1]]
            return w
        elseif size(x, 2) == 3
            # (a, b, c) -> (a, b, c)
            return [w[1], w[2], w[3]]
        end

        return throw(ArgumentError("Dimension not supported."))
    end

    function laplace_my_sol(x::Matrix{Float64})
        # [-(u₁₁+u₂₂+...uₙₙ)] = [2ω²*sin(ωx¹)sin(ωx²)...sin(ωxⁿ)]
        y = prod(sin.(ω * x); dims=2)
        y = @. 2 * ω * ω * y
        return [vec(y)]
    end

    ϕ² = Forms.AnalyticalFormField(2, my_sol, geo, "ϕ")
    δϕ² = Forms.AnalyticalFormField(1, flux_my_sol, geo, "δϕ")
    f² = Forms.AnalyticalFormField(2, laplace_my_sol, geo, "f")

    return ϕ², δϕ², f²
end

function solve_problem(X₂, X₃, dΩ)
    geometry = Forms.get_geometry(X₂)
    ϕₑ, δϕₑ, fₑ = sinusoidal_solution(geometry)
    uₕ, ϕₕ = Assemblers.solve_volume_form_hodge_laplacian(X₂, X₃, fₑ, dΩ)
    error = Analysis.L2_norm(ϕₕ - ϕₑ, dΩ)
    δerror = Analysis.L2_norm(uₕ - δϕₑ, dΩ)

    return uₕ, ϕₕ, error, δerror
end

function run_tests(section_names, section_spaces, regularities, dqs, complexes, atol)
    # num section spaces x num meshes x num unknowns
    errors = zeros(length(section_spaces), 2, 2)
    for (section_id, (section_name, section_space, regularity, dq)) in
        enumerate(zip(section_names, section_spaces, regularities, dqs))
        if verbose
            @show section_name
        end

        canonical_qrule = Quadrature.tensor_product_rule(
            degree .+ dq, Quadrature.gauss_legendre
        )
        dΩ = Quadrature.StandardQuadrature(canonical_qrule, prod(num_elements))
        for (mesh_id, (complex, mesh_name)) in
            enumerate(zip(complexes, ("cartesian", "curvilinear")))
            if verbose
                @show mesh_name
            end

            _, X₂, X₃ = complex(section_space, regularity)
            uₕ, ϕₕ, error, δerror = solve_problem(X₂, X₃, dΩ)
            uₕ_ref = read_data(sub_dir, "$(first(degree))-$section_name-$mesh_name-uh.txt")
            ϕₕ_ref = read_data(
                sub_dir, "$(first(degree))-$section_name-$mesh_name-phih.txt"
            )
            @test all(isapprox.(uₕ.coefficients, uₕ_ref, atol=atol))
            @test all(isapprox.(ϕₕ.coefficients, ϕₕ_ref, atol=atol))
            errors[section_id, mesh_id, 1] = error
            errors[section_id, mesh_id, 2] = δerror
            if verbose
                @show error
                @show δerror
                println("")
            end
        end

        if verbose
            println("")
        end
    end

    ref_errors = read_data(sub_dir, "errors.txt")
    for i in eachindex(errors)
        @test isapprox(errors[i], ref_errors[i], atol=atol)
    end
end

run_tests(section_names, section_spaces, regularities, dqs, complexes, atol)

end
