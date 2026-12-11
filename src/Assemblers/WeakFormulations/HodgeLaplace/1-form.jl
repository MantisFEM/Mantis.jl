############################################################################################
#                                  1-form Hodge Laplacian                                  #
############################################################################################

"""
    one_form_hodge_laplacian(
        inputs::AbstractInputs, dΩ::Quadrature.AbstractGlobalQuadratureRule
    )

Set up the equations for the ``1``-form Hodge-Laplacian. Does not specify any boundary
conditions.

Weak form: for given ``f^1 \\in L^2\\Lambda^1(\\Omega)``, find
``\\sigma^0, u^1 \\in H^1\\Lambda^{0}(\\Omega) \\times H(\\text{curl})\\Lambda^1(\\Omega)`` such that
```math
\\begin{align}
    \\int \\tau^0 \\wedge \\star \\sigma^0 - \\int d \\tau^{0} \\wedge \\star u^1 &= 0 \\quad &&\\forall \\tau^{0} \\in H^1\\Lambda^{0}(\\Omega) \\\\
    \\int v^1 \\wedge \\star d \\sigma^0 + \\int d v^1 \\wedge \\star d u^1 &= \\int v^1 \\wedge \\star f^1 \\quad &&\\forall v^1 \\in H(\\text{curl})\\Lambda^1(\\Omega)
\\end{align}
```

# Arguments
- `inputs::AbstractInputs`: The inputs for the weak form assembly. See
    [`WeakFormInputs`](@ref) for the details.
- `dΩ::Quadrature.AbstractGlobalQuadratureRule`: The quadrature rule to use for the integral
    evaluation.

# Returns
- `lhs_expression<:NTuple{2, NTuple{2, Union{Int, AbstractRealValuedOperator}}}`: The
    left-hand side of the weak form.
- `rhs_expression<:NTuple{2, NTuple{1, Union{Int, AbstractRealValuedOperator}}}`: The
    right-hand side of the weak form.
Function for assembling the weak form of the 1-form Hodge Laplacian problem.
"""
function one_form_hodge_laplacian(
    inputs::AbstractInputs, dΩ::Quadrature.AbstractGlobalQuadratureRule
)
    τ⁰, v¹ = Assemblers.get_test_forms(inputs)
    σ⁰, u¹ = Assemblers.get_trial_forms(inputs)
    f¹ = Assemblers.get_forcing(inputs)
    A_11 = ∫(τ⁰ ∧ ★(σ⁰), dΩ)
    A_12 = -∫(d(τ⁰) ∧ ★(u¹), dΩ)
    A_21 = ∫(v¹ ∧ ★(d(σ⁰)), dΩ)
    A_22 = ∫(d(v¹) ∧ ★(d(u¹)), dΩ)
    lhs_expressions = ((A_11, A_12), (A_21, A_22))
    b_21 = ∫(v¹ ∧ ★(f¹), dΩ)
    rhs_expressions = ((0,), (b_21,))

    return lhs_expressions, rhs_expressions
end

"""
    solve_one_form_hodge_laplacian(X⁰, X¹, f¹, dΩ)

Returns the solution of the weak form of the 1-form Hodge Laplacian.

Weak form: for given ``f^1 \\in L^2\\Lambda^1(\\Omega)``, find
``\\sigma^0_h, u^1_h \\in X^0 \\times X^1`` such that
```math
\\begin{align}
    \\int \\tau^0_h \\wedge \\star \\sigma^0_h - \\int d \\tau^{0}_h \\wedge \\star u^1_h &= 0 \\quad &&\\forall \\tau^{0}_h \\in X^0 \\\\
    \\int v^1_h \\wedge \\star d \\sigma^0_h + \\int d v^1_h \\wedge \\star d u^1_h &= \\int v^1 \\wedge \\star f^1 \\quad &&\\forall v^1_h \\in X^1
\\end{align}
```

# Arguments
- `X⁰`: The 0-form space to use as trial and test space.
- `X¹`: The 1-form space to use as trial and test space.
- `f¹`: The forcing term to use for the right-hand side of the weak formulation.
- `dΩ`: The quadrature rule to use for the assembly.

# Returns
- `σ⁰ₕ::Forms.FormField`: The 0-form solution of the weak-formulation.
- `u¹ₕ::Forms.FormField`: The 1-form solution of the weak-formulation.
"""
function solve_one_form_hodge_laplacian(X⁰, X¹, f¹, dΩ, bc_type="")
    weak_form_inputs = Assemblers.WeakFormInputs((X⁰, X¹), (f¹,))
    lhs_expressions, rhs_expressions = one_form_hodge_laplacian(weak_form_inputs, dΩ)
    weak_form = WeakForm(lhs_expressions, rhs_expressions, weak_form_inputs)
    if isempty(bc_type)
        A, b = Assemblers.assemble(weak_form)
    elseif bc_type == "dirichlet"
        offset = Forms.get_num_basis(X⁰)
        # issue(blocking): this method no longer exists. Should have something similar to
        # `get_boundary_dofs` for function spaces
        trace_ids = Forms.trace_basis_idxs(X¹)
        bc = Dict{Int, Float64}(i + offset => 0.0 for i in trace_ids)
        A, b = Assemblers.assemble(weak_form, bc)
    end

    sol = vec(A \ b)
    δu¹ₕ, u¹ₕ = Forms.build_form_fields((X⁰, X¹), sol)

    return δu¹ₕ, u¹ₕ
end

"""
    solve_one_form_hodge_laplacian(
        complex::C,
        forcing_function::Function,
        dΩₐ::Quadrature.AbstractGlobalQuadratureRule{manifold_dim},
        num_steps::Int,
        dorfler_parameter::Float64,
        dΩₑ::Quadrature.AbstractGlobalQuadratureRule{manifold_dim},
        qbox_size::NTuple{manifold_dim, Int};
        verbose::Bool=false
    ) where {manifold_dim, num_forms, C <: NTuple{num_forms, Forms.AbstractFormSpace}}

Returns the solution of the weak form of the 1-form Hodge Laplacian from an adaptive loop.

# Arguments
- `complex::C`: The initial de Rham complex to use for the problem.
- `forcing_function::Function`: The function to use for the forcing term.
- `dΩₐ::Quadrature.AbstractGlobalQuadratureRule{manifold_dim}`: The quadrature rule to use
    for the assembly.
- `num_steps::Int`: The number of steps to use for the adaptive loop.
- `dorfler_parameter::Float64`: The parameter to use for the Dörfler marking.
- `dΩₑ::Quadrature.AbstractGlobalQuadratureRule{manifold_dim}`: The quadrature rule to use
    for the error estimation.
- `qbox_size::NTuple{manifold_dim, Int}`: The size of the qboxes, see
    [`FunctionSpaces.QBoxMarking`](@ref). Use ones to refine without qboxes.
- `verbose::Bool=false`: Whether to print the progress of the adaptive loop.
"""
function solve_one_form_hodge_laplacian(
    complex::C,
    problem_data::Function,
    dΩₐ::Quadrature.StandardQuadrature{manifold_dim},
    num_steps::Int,
    dorfler_parameter::Float64,
    dΩₑ::Quadrature.StandardQuadrature{manifold_dim},
    qbox_size::NTuple{manifold_dim, Int},
    bc_type="";
    VERBOSE::Bool=false,
    EXPORT::Bool=false,
    Plot::Module,
) where {manifold_dim, num_forms, C <: NTuple{num_forms, Forms.AbstractFormSpace}}
    if VERBOSE
        println("Solving the problem on initial step...")
    end

    # Exact solution on initial step
    δu¹, u¹, f¹ = problem_data(1, Forms.get_geometry(complex[1]))
    δu¹ₕ, u¹ₕ = solve_one_form_hodge_laplacian(complex[1], complex[2], f¹, dΩₐ, bc_type)
    err_per_element = Analysis.L2_norm_per_element(u¹ₕ - u¹, dΩₑ)
    if VERBOSE
        error_δu = Analysis.L2_norm(δu¹ - δu¹ₕ, dΩₑ)
        error_u = Analysis.L2_norm(u¹ - u¹ₕ, dΩₑ)
        @show error_δu, error_u
    end

    if EXPORT
        Plot.export_form_fields_to_vtk(
            (δu¹, δu¹ₕ, u¹, u¹ₕ), "Example-qbox-$(join(qbox_size, "x"))-step-0"
        )
    end

    for step in 1:num_steps
        if VERBOSE
            println("Solving the problem on step $step...")
        end

        # Mark the elements with the largest errors, extended by the supports of the
        # 0-forms on them and completed to whole qboxes.
        H⁰ = Forms.get_fe_space(complex[1])
        marking = FunctionSpaces.QBoxMarking(
            H⁰,
            qbox_size,
            FunctionSpaces.SupportMarking(
                H⁰,
                err_per_element,
                FunctionSpaces.DorflerMarking(err_per_element, dorfler_parameter),
            ),
        )
        marked_elements = marking(1:length(err_per_element))
        complex = Forms.update_hierarchical_de_rham_complex(complex, marked_elements)

        geo = Forms.get_geometry(complex[1])
        dΩₐ = Quadrature.StandardQuadrature(
            Quadrature.get_canonical_quadrature_rule(dΩₐ), Geometry.get_num_elements(geo)
        )
        dΩₑ = Quadrature.StandardQuadrature(
            Quadrature.get_canonical_quadrature_rule(dΩₑ), Geometry.get_num_elements(geo)
        )
        # Update exact solution
        δu¹, u¹, f¹ = problem_data(1, geo)
        # Solve problem on current step
        δu¹ₕ, u¹ₕ = solve_one_form_hodge_laplacian(complex[1], complex[2], f¹, dΩₐ, bc_type)
        err_per_element = Analysis.L2_norm_per_element(u¹ₕ - u¹, dΩₑ)
        if VERBOSE
            error_δu = Analysis.L2_norm(δu¹ - δu¹ₕ, dΩₑ)
            error_u = Analysis.L2_norm(u¹ - u¹ₕ, dΩₑ)
            @show error_δu, error_u
        end

        if EXPORT
            Plot.export_form_fields_to_vtk(
                (δu¹, δu¹ₕ, u¹, u¹ₕ), "Example-qbox-$(join(qbox_size, "x"))-step-$(step)"
            )
        end
    end

    return δu¹ₕ, u¹ₕ
end
