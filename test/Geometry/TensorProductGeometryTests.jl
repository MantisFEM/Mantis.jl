module TensorProductGeometryTests

using Mantis

# Refer to the following file for method and variable definitions
include("GeometryTestsHelpers.jl")
include("../TestHelpers.jl")

import ReadVTK
using Test

# Comparisons ------------------------------------------------------------------------------
# A vector of Jacobian matrices, as returned by `Geometry.jacobian`. The length check avoids
# broadcasting a single expected matrix over all obtained points.
approx_jacobians(v, e) = length(v) == length(e) && all(isapprox.(v, e; atol=atol))
# A vector of Hessians, as returned by `Geometry.hessian`: per point, a tuple with one matrix
# per image dimension.
function approx_hessians(v, e)
    return length(v) == length(e) && all(
        length(vₚ) == length(eₚ) && all(isapprox.(vₚ, eₚ; atol=atol)) for
        (vₚ, eₚ) in zip(v, e)
    )
end
# Element vertices, given as a tuple of `(left, right)` pairs, one per dimension.
function approx_vertices(v, e)
    return length(v) == length(e) &&
           all(all(isapprox.(vᵢ, eᵢ; rtol=1e-14)) for (vᵢ, eᵢ) in zip(v, e))
end

approx_measure(v, e) = isapprox(v, e; rtol=1e-14)

# Geometries -------------------------------------------------------------------------------
# Square: two lines tensored.
line_1_geometry = Geometry.create_cartesian_box((0.0,), (1.0,), (10,))
line_2_geometry = Geometry.create_cartesian_box((2.0,), (1.0,), (10,))
tensor_prod_geometry = Geometry.TensorProductGeometry((line_1_geometry, line_2_geometry))

# Cylinder: unit circle tensored with a line.
deg = 2
nθ_elements = 4
Wt = 2.0 * pi / nθ_elements
b = FunctionSpaces.GeneralizedTrigonometric(deg, Wt)
breakpoints = collect(LinRange(0.0, nθ_elements, nθ_elements + 1))
patch = Geometry.CartesianGeometry(breakpoints)
B = FunctionSpaces.BSplineSpace(patch, b, [-1, 1, 1, 1, -1])
GB = FunctionSpaces.GTBSplineSpace((B,), [1])
# Control points for a circle of radius 1.0.
geom_coeffs_circle = [
    +1.0 -1.0
    +1.0 +1.0
    -1.0 +1.0
    -1.0 -1.0
]
cylinder_circle_geometry = FunctionSpaces.DiscreteGeometry(GB, geom_coeffs_circle)
dx_cylinder_line = 0.1
nz_elements = 10
cylinder_line_geometry = Geometry.create_cartesian_box((0.0,), (1.0,), (nz_elements,))
cylinder_tensor_prod_geometry = Geometry.TensorProductGeometry((
    cylinder_circle_geometry, cylinder_line_geometry
))

# Reduction case: single-patch, single element, single geometry, 1D.
cg1 = Geometry.CartesianGeometry(([-1, 1],))
tpgeometry1 = Geometry.TensorProductGeometry((cg1,))

# All Cartesian, 3D: 2D (2 patches) tensored with 1D (3 patches).
cg1d = Geometry.CartesianGeometry((
    (LinRange(0.0, 1.0, 2),), (LinRange(1.0, 2.0, 3),), (LinRange(2.0, 3.0, 4),)
))
cg2d = Geometry.CartesianGeometry((
    (LinRange(0.0, 1.0, 4), LinRange(0.0, 1.0, 5)), # First patch
    (LinRange(1.0, 2.0, 6), LinRange(0.0, 1.0, 7)), # Second patch
))
tpgeometry2 = Geometry.TensorProductGeometry((cg2d, cg1d))

getter_geometries = Dict("1D, 1 element" => tpgeometry1, "3D, 6 patches" => tpgeometry2)

# Curvilinear square (non-zero Hessian) tensored with a line, in both orders.
# Single-element square, so the reference coordinates are the parametric ones.
curvilinear_c = 0.2
curvilinear_square_1 = Geometry.create_curvilinear_square(
    (0.0, 0.0), (1.0, 1.0), (1, 1); c=curvilinear_c
)
line_2_elements = Geometry.create_cartesian_box((0.0,), (1.0,), (2,))
curvilinear_geometries_single = Dict(
    "square ⊗ line" =>
        Geometry.TensorProductGeometry((curvilinear_square_1, line_2_elements)),
    "line ⊗ square" =>
        Geometry.TensorProductGeometry((line_2_elements, curvilinear_square_1)),
)
# Several elements per factor, to check the element and point bookkeeping.
curvilinear_square_12 = Geometry.create_curvilinear_square(
    (0.0, 0.0), (1.0, 1.0), (3, 4); c=curvilinear_c
)
line_5_elements = Geometry.create_cartesian_box((0.0,), (1.0,), (5,))
curvilinear_geometries_multi = Dict(
    "square ⊗ line" =>
        Geometry.TensorProductGeometry((curvilinear_square_12, line_5_elements)),
    "line ⊗ square" =>
        Geometry.TensorProductGeometry((line_5_elements, curvilinear_square_12)),
)
# A different number of points per direction, so that mixing up point indices between
# factors does not go unnoticed.
square_ξ = ([0.1, 0.3, 0.8], [0.2, 0.5])
line_ξ = [0.4, 0.7, 0.9, 0.6]
curvilinear_points_multi = Dict(
    "square ⊗ line" => Points.TensorProductPoints((square_ξ..., line_ξ)),
    "line ⊗ square" => Points.TensorProductPoints((line_ξ, square_ξ...)),
)

# Tests ------------------------------------------------------------------------------------
# Plots `geometry` to `file_name` and compares the output with the reference file: the
# points coordinate-wise with `point_op`, the cell connectivity exactly.
function test_vtk_output(geometry, file_name, point_op)
    output_file_path = Mantis.GeneralHelpers.export_path(output_directory_tree, file_name)
    Plot.plot(
        geometry;
        vtk_filename=output_file_path[1:(end - 4)], # Remove the file extension
        n_subcells=1,
        degree=4,
        ascii=false,
        compress=false,
    )

    reference_points, reference_cells = get_point_cell_data(
        reference_directory_tree, file_name
    )
    output_points, output_cells = get_point_cell_data(output_file_path)

    # @compare only visits the reference indices, so check the sizes separately.
    @test size(output_points) == size(reference_points)
    @test @compare axes(reference_points, 2) (i -> view(reference_points, :, i)) (
        i -> view(output_points, :, i)
    ) op = point_op
    @test size(output_cells) == size(reference_cells)
    @test @compare eachindex(reference_cells) (i -> reference_cells[i]) (
        i -> output_cells[i]
    )

    return nothing
end

@testset "Plot" begin
    @testset "Square" begin
        test_vtk_output(
            tensor_prod_geometry,
            "tensor_product_geometry.vtu",
            (r, o) -> all(isapprox.(r, o; rtol=rtol)),
        )
    end

    @testset "Cylinder" begin
        test_vtk_output(
            cylinder_tensor_prod_geometry,
            "tensor_product_cylinder_geometry.vtu",
            (r, o) -> all(isapprox.(r, o; atol=atol)),
        )
    end
end

@testset "jacobian" begin
    @testset "Cylinder, single point" begin
        # The circle is split into 4 elements of angle π/2 each, so on each element
        # ∂x/∂ξ₁ = (π/2) (-sin θ, cos θ, 0). The line has 10 elements on [0, 1], so
        # ∂x/∂ξ₂ = (0, 0, 0.1). Neither depends on the height z.
        # Elements are numbered with the circle index fastest:
        #   element_id = (row - 1) * nθ_elements + col
        # Keys: (col, ξ₁) => unit tangent (-sin θ, cos θ) at that point.
        circle_tangents = Dict(
            (1, 0.0) => (0.0, 1.0),  # θ = 0,    x = (1, 0)
            (1, 1.0) => (-1.0, 0.0), # θ = π/2,  x = (0, 1)
            (2, 1.0) => (0.0, -1.0), # θ = π,    x = (-1, 0)
            (3, 1.0) => (1.0, 0.0),  # θ = 3π/2, x = (0, -1)
            (4, 1.0) => (0.0, 1.0),  # θ = 2π,   x = (1, 0)
        )
        expected_jacobians = Dict(
            ((row - 1) * nθ_elements + col, ξ₁) => [[
                0.5 * π * tx 0.0
                0.5 * π * ty 0.0
                0.0 dx_cylinder_line
            ]] for row in 1:nz_elements, ((col, ξ₁), (tx, ty)) in circle_tangents
        )
        @test @expected expected_jacobians (
            ((element_id, ξ₁),) -> Geometry.jacobian(
                cylinder_tensor_prod_geometry,
                element_id,
                Points.TensorProductPoints(([ξ₁], [0.0])),
            )
        ) op = approx_jacobians
        @test @expected expected_jacobians (
            ((element_id, ξ₁),) -> Geometry.jacobian(
                cylinder_tensor_prod_geometry,
                element_id,
                Points.PointSet(([ξ₁], [0.0])),
            )
        ) op = approx_jacobians
    end

    @testset "TensorProductPoints vs PointSet" begin
        # The same points, in the same order, must give the same Jacobians.
        @testset "$name" for (name, geometry) in curvilinear_geometries_multi
            ξ_tp = curvilinear_points_multi[name]
            ξ_set = Points.PointSet(collect(ξ_tp))
            @test @compare 1:Geometry.get_num_elements(geometry) (
                element_id -> Geometry.jacobian(geometry, element_id, ξ_tp)
            ) (element_id -> Geometry.jacobian(geometry, element_id, ξ_set)) op =
                approx_jacobians
        end
    end
end

@testset "hessian" begin
    @testset "Curvilinear square and line" begin
        # On the unit square, the curvilinear map is, for k = 1, 2,
        #   x_k = ξ_k + (c/2) s₁ s₂, with sᵢ = sin(π(2ξᵢ - 1)), cᵢ = cos(π(2ξᵢ - 1)),
        # so both components have the Hessian
        #   [-a s₁s₂   a c₁c₂
        #     a c₁c₂  -a s₁s₂], with a = 2π²c.
        # The line is Cartesian, so its Hessian is zero. The tensor-product Hessian of each
        # image component is that of its factor, placed in the factor's manifold block.
        a = 2 * π^2 * curvilinear_c
        Z = zeros(2, 2)
        # Points (ξ₁, ξ₂), first coordinate fastest.
        square_hessians = [
            -a * [1.0 0.0; 0.0 1.0], # (0.25, 0.25): s₁ = s₂ = -1, c₁ = c₂ = 0
            Z,                      # (0.50, 0.25): s₁ = 0, c₂ = 0
            Z,                      # (0.25, 0.50): c₁ = 0, s₂ = 0
            a * [0.0 1.0; 1.0 0.0],  # (0.50, 0.50): s₁ = s₂ = 0, c₁ = c₂ = 1
        ]
        # Square block in rows/columns 1:2 (square ⊗ line) or 2:3 (line ⊗ square).
        function embed(H, offset)
            H_full = zeros(3, 3)
            H_full[offset .+ (1:2), offset .+ (1:2)] .= H

            return H_full
        end

        expected_hessians = Dict(
            "square ⊗ line" =>
                [(embed(H, 0), embed(H, 0), zeros(3, 3)) for H in square_hessians],
            "line ⊗ square" =>
                [(zeros(3, 3), embed(H, 1), embed(H, 1)) for H in square_hessians],
        )
        # Element 2 is on the second line element in both orders; the Hessian does not
        # depend on it.
        points = Dict(
            "square ⊗ line" =>
                Points.TensorProductPoints(([0.25, 0.5], [0.25, 0.5], [0.3])),
            "line ⊗ square" =>
                Points.TensorProductPoints(([0.3], [0.25, 0.5], [0.25, 0.5])),
        )
        @test @expected expected_hessians (
            name -> Geometry.hessian(curvilinear_geometries_single[name], 2, points[name])
        ) op = approx_hessians
        @test @expected expected_hessians (
            name -> Geometry.hessian(
                curvilinear_geometries_single[name],
                2,
                Points.PointSet(collect(points[name])),
            )
        ) op = approx_hessians
    end

    @testset "TensorProductPoints vs PointSet" begin
        # The same points, in the same order, must give the same Hessians.
        @testset "$name" for (name, geometry) in curvilinear_geometries_multi
            ξ_tp = curvilinear_points_multi[name]
            ξ_set = Points.PointSet(collect(ξ_tp))
            @test @compare 1:Geometry.get_num_elements(geometry) (
                element_id -> Geometry.hessian(geometry, element_id, ξ_tp)
            ) (element_id -> Geometry.hessian(geometry, element_id, ξ_set)) op =
                approx_hessians
        end
    end
end

@testset "Getters" begin
    @testset "get_factor_num_elements" begin
        # 2D patches have 3 × 4 and 5 × 6 elements; 1D patches have 1, 2 and 3 elements.
        expected = Dict("1D, 1 element" => (1,), "3D, 6 patches" => (12 + 30, 1 + 2 + 3))
        @test @expected expected k -> Geometry.get_factor_num_elements(getter_geometries[k])
    end

    @testset "get_num_patches" begin
        # Product of the factor number of patches.
        expected = Dict("1D, 1 element" => 1, "3D, 6 patches" => 2 * 3)
        @test @expected expected k -> Geometry.get_num_patches(getter_geometries[k])
    end

    @testset "get_num_elements" begin
        # Product of the factor number of elements.
        expected = Dict("1D, 1 element" => 1, "3D, 6 patches" => 42 * 6)
        @test @expected expected k -> Geometry.get_num_elements(getter_geometries[k])
    end

    @testset "get_manifold_dim" begin
        expected = Dict("1D, 1 element" => 1, "3D, 6 patches" => 2 + 1)
        @test @expected expected k -> Geometry.get_manifold_dim(getter_geometries[k])
    end

    @testset "get_image_dim" begin
        expected = Dict("1D, 1 element" => 1, "3D, 6 patches" => 2 + 1)
        @test @expected expected k -> Geometry.get_image_dim(getter_geometries[k])
    end

    @testset "get_num_elements_per_patch" begin
        # Patches are numbered with the 2D factor patch fastest. The 2D patches have 12 and
        # 30 elements, the 1D patches 1, 2 and 3.
        expected = Dict(
            "1D, 1 element" => (1,),
            "3D, 6 patches" => (12 * 1, 30 * 1, 12 * 2, 30 * 2, 12 * 3, 30 * 3),
        )
        @test @expected expected (
            k -> Geometry.get_num_elements_per_patch(getter_geometries[k])
        )
    end

    @testset "get_num_elements (first patch)" begin
        # See get_num_elements_per_patch.
        expected = Dict("1D, 1 element" => 1, "3D, 6 patches" => 12)
        @test @expected expected k -> Geometry.get_num_elements(getter_geometries[k], 1)
    end

    @testset "get_element_lengths (first element)" begin
        # 1D: one element on [-1, 1]. 3D: first element of the first patches, with the
        # 2D patch on [0, 1]² split 3 × 4 and the 1D patch [0, 1] with one element.
        expected = Dict("1D, 1 element" => (2.0,), "3D, 6 patches" => (1.0 / 3, 0.25, 1.0))
        @test @expected expected k -> Geometry.get_element_lengths(getter_geometries[k], 1)
    end

    @testset "get_element_measure (first element)" begin
        # Product of the element lengths above.
        expected = Dict("1D, 1 element" => 2.0, "3D, 6 patches" => 1.0 / 12.0)
        @test @expected expected (
            k -> Geometry.get_element_measure(getter_geometries[k], 1)
        ) op = approx_measure
    end

    @testset "get_element_vertices (first element)" begin
        # Vertices of the elements in get_element_lengths.
        expected = Dict(
            "1D, 1 element" => ((-1, 1),),
            "3D, 6 patches" => ((0.0, 1.0 / 3.0), (0.0, 0.25), (0.0, 1.0)),
        )
        @test @expected expected (
            k -> Geometry.get_element_vertices(getter_geometries[k], 1)
        ) op = approx_vertices
    end

    @testset "get_patch_and_local_element_id" begin
        # 3D: patches 1 to 4 hold 12 + 30 + 24 + 60 = 126 elements, so element 162 is the
        # 36th element of patch 5.
        expected = Dict(("1D, 1 element", 1) => (1, 1), ("3D, 6 patches", 162) => (5, 36))
        @test @expected expected (
            ((k, element_id),) ->
                Geometry.get_patch_and_local_element_id(getter_geometries[k], element_id)
        )
    end

    @testset "get_global_element_id" begin
        # Inverse of get_patch_and_local_element_id, for every element.
        @testset "$k" for (k, geometry) in getter_geometries
            @test @compare 1:Geometry.get_num_elements(geometry) identity (
                element_id -> Geometry.get_global_element_id(
                    geometry,
                    Geometry.get_patch_and_local_element_id(geometry, element_id)...,
                )
            )
        end
    end
end

end
