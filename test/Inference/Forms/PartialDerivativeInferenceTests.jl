module PartialDerivativeInferenceTests

const verbose = false

include("FormsInferenceTestSetup.jl")

const element_ids = (
    element_id_1D, element_id_2D, element_id_3D, element_id_4D, element_id_5D
)
const xis = (xi_1D, xi_2D, xi_3D, xi_4D, xi_5D)

# A 0-form in the physical domain of a curved geometry, to cover the first derivatives on
# geometries that are not a `Geometry.AxisAlignedGeometry`.
const curved_space = FunctionSpaces.TensorProductSpace(
    (B1_1D, B1_1D),
    Geometry.CartesianGeometry,
    Geometry.create_curvilinear_mapping((0.0, 0.0), (1.0, 1.0), 0.2),
)
const curved_zero_form_space = Forms.FormSpace(0, curved_space, "0S-curved", Forms.Physical)
const curved_zero_form_field = Forms.FormField(
    curved_zero_form_space, ones(Forms.get_num_basis(curved_zero_form_space)), "0F-curved"
)

# Only `FormSpace`s and `FormField`s can be evaluated.
partial_forms = (
    filter(form -> form isa Union{Forms.FormSpace, Forms.FormField}, collect(forms))...,
    curved_zero_form_space,
    curved_zero_form_field,
)

for form in partial_forms
    manifold_dim = Forms.get_manifold_dim(form)
    source = Forms.get_source_location(form)
    source_dim = Forms.get_dim(form, source)
    geometry = Forms.get_geometry(form, source)
    all_orders = [ntuple(i -> Int(i == 1), source_dim)]
    if geometry isa Geometry.AxisAlignedGeometry
        push!(all_orders, ntuple(i -> 2 * Int(i == source_dim), source_dim))
    end

    if verbose
        @show nameof(typeof(form))
        @show Forms.get_manifold_dim(form)
        @show Forms.get_form_rank(form)
        @show all_orders
    end

    for orders in all_orders
        # Construction
        @test_opt Forms.PartialDerivative(form, orders)
        partial = Forms.PartialDerivative(form, orders)

        @test_opt Forms.get_label(partial)
        @test_opt Forms.get_geometry(partial)

        # Evaluate.
        @test_opt Forms.evaluate(partial, element_ids[manifold_dim], xis[manifold_dim])
    end
end

end
