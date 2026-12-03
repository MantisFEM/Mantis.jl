using Mantis

using Test, LinearAlgebra

EXPORT = true
VERBOSE = true

const num_elements = (4, 4)
const order = 7
const background_geometry = Geometry.create_cartesian_box(
    (0.0, 0.0), (1.0, 1.0), num_elements
)
# The ϵ parameter is used to degrade the condition number of the assembled matrix.
# Basis functions solely supported on the elements cut by x=0.5 + ϵ contribute to the
# assembled matrix with O(ϵ^(2p+1)) values, becoming nearly singular for small ϵ.
rate(ϵ, p) = 0.25 * 1 / ϵ^(2 * p + 1)
pow(v) = floor(log10(abs(v)))

function get_condition_number(ϵ, p)
    level_set(x) = x[1] - (0.5 + ϵ)
    active_elements, cut_elements = Geometry.level_set_identification(
        background_geometry, level_set
    )
    immersed_geometry = Geometry.create_immersed_geometry(
        background_geometry, active_elements
    )
    Q = Quadrature.ImmersedQuadrature(
        immersed_geometry,
        cut_elements,
        level_set,
        Quadrature.get_canonical_quadrature_rules(
            Quadrature.gauss_legendre, (p + 1, p + 1)
        )[1],
        order,
    )
    B = FunctionSpaces.create_bspline_space(
        (0.0, 0.0), (1.0, 1.0), num_elements, (p, p), (p - 1, p - 1)
    )
    H = FunctionSpaces.HierarchicalSpace(
        immersed_geometry,
        immersed_geometry,
        [
            Hierarchical.Scaling(
                B,
                B,
                Hierarchical.Relations(
                    Hierarchical.RelationExplicit{Hierarchical.PC}(i -> i),
                    Hierarchical.RelationExplicit{Hierarchical.CP}(i -> i),
                ),
            ),
        ],
        FunctionSpaces.SelectionStandard,
        FunctionSpaces.HB,
    )
    F = Forms.FormSpace(0, H, "H")
    wfi = Assemblers.WeakFormInputs(F)
    wf = Assemblers.WeakForm(((∫(F ∧ ★(F), Q),),), ((),), wfi)
    A, _ = Assemblers.assemble(wf)

    return LinearAlgebra.cond(Matrix(A))
end

# for ϵ in (0.2499, 0.2, 0.1, 0.05, 0.01, 0.005), p in 0:2
#     cond_num = get_condition_number(ϵ, p)
#     if VERBOSE
#         @show ϵ
#         @show p
#         @show println("$cond_num")
#     end
#
#     @test isapprox(pow(cond_num), pow(rate(ϵ, p)); atol=1.0)
# end

############################################################################################
#                                       Convergence                                        #
############################################################################################

const center, radius = (0.0, 0.0), 1.0
level_set(x) = (x[1] - center[1])^2 + (x[2] - center[2])^2 - radius^2
f_func(x) = [@. sin(pi * ((x[:, 1] - center[1])^2 + (x[:, 2] - center[2])^2))]

function solve_l2_projection(num_els, p)
    bgeo = Geometry.create_cartesian_box((-1.0, -1.0), (2.0, 2.0), (num_els, num_els))
    active_elements, cut_elements = Geometry.level_set_identification(bgeo, level_set)
    immersed_geometry = Geometry.create_immersed_geometry(bgeo, active_elements)
    Q = Quadrature.ImmersedQuadrature(
        immersed_geometry,
        cut_elements,
        level_set,
        Quadrature.get_canonical_quadrature_rules(
            Quadrature.gauss_legendre, (p + 1, p + 1)
        )[1],
        order,
    )
    B = FunctionSpaces.create_bspline_space(
        (-1.0, -1.0), (2.0, 2.0), (num_els, num_els), (p, p), (p - 1, p - 1)
    )
    H = FunctionSpaces.HierarchicalSpace(
        immersed_geometry,
        immersed_geometry,
        [
            Hierarchical.Scaling(
                B,
                B,
                Hierarchical.Relations(
                    Hierarchical.RelationExplicit{Hierarchical.PC}(i -> i),
                    Hierarchical.RelationExplicit{Hierarchical.CP}(i -> i),
                ),
            ),
        ],
        FunctionSpaces.SelectionStandard,
        FunctionSpaces.HB,
    )
    F = Forms.FormSpace(0, H, "H")
    f = Forms.AnalyticalFormField(0, x -> f_func(x), immersed_geometry, "f")
    fₕ = Assemblers.solve_L2_projection(F, f, Q)
    E = Quadrature.ImmersedQuadrature(
        immersed_geometry,
        cut_elements,
        level_set,
        Quadrature.get_canonical_quadrature_rules(
            Quadrature.gauss_legendre, (p + 3, p + 3)
        )[1],
        order,
    )

    return fₕ, Analysis.L2_norm((f - fₕ), E), Forms.get_num_basis(F), cut_elements
end

num_els = (4, 8, 16, 32, 64)

# for p in (0, 1, 2, 3)
#     VERBOSE ? (@show p) : nothing
#     errors = Vector{Float64}(undef, length(num_els))
#     dofs = Vector{Float64}(undef, length(num_els))
#     for (i, nels) in enumerate(num_els)
#         VERBOSE ? (@show nels) : nothing
#         fₕ, error, dof, cut_elements = solve_l2_projection(nels, p)
#         VERBOSE ? (@show dof) : nothing
#         VERBOSE ? (@show error) : nothing
#         errors[i] = error
#         dofs[i] = dof
#         if EXPORT && nels == last(num_els)
#             immersed_points = Plot.ImmersedPoints(
#                 Forms.get_geometry(fₕ), cut_elements, level_set; n_subcells=1, degree=1
#             )
#             Plot.export_form_fields_to_vtk(
#                 (fₕ,), immersed_points, "circle-f-n$(nels)-p$(p)"
#             )
#         end
#     end
#
#     rates = [
#         -log(errors[i] / errors[i + 1]) / (log(sqrt(dofs[i]) / sqrt(dofs[i + 1]))) for
#         i in eachindex(errors)[1:(end - 1)]
#     ]
#     if VERBOSE
#         @show rates
#         println("")
#     end
# end

p_func(x) = [@. sin(pi * ((x[:, 1] - center[1])^2 + (x[:, 2] - center[2])^2))]

function solve_n_form_hl(num_els, p)
    bgeo = Geometry.create_cartesian_box((-1.0, -1.0), (2.0, 2.0), (num_els, num_els))
    active_elements, cut_elements = Geometry.level_set_identification(bgeo, level_set)
    immersed_geometry = Geometry.create_immersed_geometry(bgeo, active_elements)
    Q = Quadrature.ImmersedQuadrature(
        immersed_geometry,
        cut_elements,
        level_set,
        Quadrature.get_canonical_quadrature_rules(
            Quadrature.gauss_legendre, (p + 1, p + 1)
        )[1],
        order,
    )
    B1x = FunctionSpaces.create_bspline_space(
        (-1.0, -1.0), (2.0, 2.0), (num_els, num_els), (p, p + 1), (p - 1, p)
    )
    B1y = FunctionSpaces.create_bspline_space(
        (-1.0, -1.0), (2.0, 2.0), (num_els, num_els), (p + 1, p), (p, p - 1)
    )
    B1 = FunctionSpaces.DirectSumSpace((B1x, B1y))
    Bn = FunctionSpaces.create_bspline_space(
        (-1.0, -1.0), (2.0, 2.0), (num_els, num_els), (p, p), (p - 1, p - 1)
    )
    H1 = FunctionSpaces.HierarchicalSpace(
        immersed_geometry,
        immersed_geometry,
        [
            Hierarchical.Scaling(
                B1,
                B1,
                Hierarchical.Relations(
                    Hierarchical.RelationExplicit{Hierarchical.PC}(i -> i),
                    Hierarchical.RelationExplicit{Hierarchical.CP}(i -> i),
                ),
            ),
        ],
        FunctionSpaces.SelectionStandard,
        FunctionSpaces.HB,
    )
    Hn = FunctionSpaces.HierarchicalSpace(
        immersed_geometry,
        immersed_geometry,
        [
            Hierarchical.Scaling(
                Bn,
                Bn,
                Hierarchical.Relations(
                    Hierarchical.RelationExplicit{Hierarchical.PC}(i -> i),
                    Hierarchical.RelationExplicit{Hierarchical.CP}(i -> i),
                ),
            ),
        ],
        FunctionSpaces.SelectionStandard,
        FunctionSpaces.HB,
    )
    F1 = Forms.FormSpace(1, H1, "H1")
    Fn = Forms.FormSpace(2, Hn, "Hn")
    f = Forms.AnalyticalFormField(2, x -> f_func(x), immersed_geometry, "f")
    p = Forms.AnalyticalFormField(2, x -> p_func(x), immersed_geometry, "p")
    _, fₕ = Assemblers.solve_volume_form_hodge_laplacian(F1, Fn, f, Q)
    E = Quadrature.ImmersedQuadrature(
        immersed_geometry,
        cut_elements,
        level_set,
        Quadrature.get_canonical_quadrature_rules(
            Quadrature.gauss_legendre, (p + 3, p + 3)
        )[1],
        order,
    )

    return fₕ, Analysis.L2_norm((p - fₕ), E), Forms.get_num_basis(Fn), cut_elements
end

for p in (0, 1, 2, 3)
    VERBOSE ? (@show p) : nothing
    errors = Vector{Float64}(undef, length(num_els))
    dofs = Vector{Float64}(undef, length(num_els))
    for (i, nels) in enumerate(num_els)
        VERBOSE ? (@show nels) : nothing
        fₕ, error, dof, cut_elements = solve_n_form_hl(nels, p)
        VERBOSE ? (@show dof) : nothing
        VERBOSE ? (@show error) : nothing
        errors[i] = error
        dofs[i] = dof
        if EXPORT && nels == last(num_els)
            immersed_points = Plot.ImmersedPoints(
                Forms.get_geometry(fₕ), cut_elements, level_set; n_subcells=1, degree=1
            )
            Plot.export_form_fields_to_vtk(
                (fₕ,), immersed_points, "circle-f-n$(nels)-p$(p)"
            )
        end
    end

    rates = [
        -log(errors[i] / errors[i + 1]) / (log(sqrt(dofs[i]) / sqrt(dofs[i + 1]))) for
        i in eachindex(errors)[1:(end - 1)]
    ]
    if VERBOSE
        @show rates
        println("")
    end
end
