module JumpInferenceTests

const verbose = false

include("FormsInferenceTestSetup.jl")

# Facet points, one dimension lower than the forms they are used with.
const xi_facet_2D = xi_1D
const xi_facet_3D = xi_2D

for form in forms
    manifold_dim = Forms.get_manifold_dim(form)
    geometry = Forms.get_geometry(form)
    # Jumps are only evaluated in 2D and 3D, on single-patch Cartesian and tensor-product
    # geometries.
    if !(manifold_dim in (2, 3)) ||
        !(geometry isa Union{Geometry.CartesianGeometry, Geometry.TensorProductGeometry})
        continue
    end

    if verbose
        @show nameof(typeof(form))
        @show Forms.get_manifold_dim(form)
        @show Forms.get_form_rank(form)
        @show Forms.get_expression_rank(form)
    end

    # Construction
    @test_opt Forms.Jump(form)
    jump = Forms.Jump(form)

    @test_opt Forms.get_label(jump)

    # Evaluate on a boundary (1) and an interior (2) facet; all the test geometries have
    # more than one element in the first direction.
    xi_facet = manifold_dim == 2 ? xi_facet_2D : xi_facet_3D
    for facet_id in (1, 2)
        @test_opt Forms.evaluate(jump, facet_id, xi_facet)
    end
end

end
