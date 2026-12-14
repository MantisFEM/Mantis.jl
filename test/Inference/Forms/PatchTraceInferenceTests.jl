module PatchTraceInferenceTests

const verbose = false

include("FormsInferenceTestSetup.jl")

# Facet points, one dimension lower than the forms they are used with.
const xi_facet_2D = xi_1D
const xi_facet_3D = xi_2D

for form in forms
    manifold_dim = Forms.get_manifold_dim(form)
    form_rank = Forms.get_form_rank(form)
    geometry = Forms.get_geometry(form)
    # Jumps, and so their traces, are only evaluated in 2D and 3D, on single-patch Cartesian
    # and tensor-product geometries.
    if !(manifold_dim in (2, 3)) ||
        !(geometry isa Union{Geometry.CartesianGeometry, Geometry.TensorProductGeometry})
        continue
    end

    if verbose
        @show nameof(typeof(form))
        @show manifold_dim
        @show form_rank
        @show Forms.get_expression_rank(form)
    end

    jump = Forms.Jump(form)
    xi_facet = manifold_dim == 2 ? xi_facet_2D : xi_facet_3D
    # The tangential trace of a top form and the normal trace of a 0-form are zero.
    zero_traces = (
        (Forms.PatchTrace, form_rank == manifold_dim),
        (Forms.NormalPatchTrace, form_rank == 0),
    )
    for (trace_type, is_zero) in zero_traces
        is_zero && continue
        @test_opt trace_type(jump)
        trace = trace_type(jump)
        @test_opt Forms.get_geometry(trace, Forms.Parametric)
        # Evaluate on a boundary (1) and an interior (2) facet; all the test geometries
        # have more than one element in the first direction.
        for facet_id in (1, 2)
            @test_opt Forms.evaluate(trace, facet_id, xi_facet)
        end
    end
end

end
