using Mantis

using Test

EXPORT = true

function integrate_volume(
    geometry::Geometry.AbstractGeometry{manifold_dim}, quadrature
) where {manifold_dim}
    one = Forms.FormPullback(
        Forms.ConstantFormSpace(manifold_dim, geometry, "1"), Forms.Canonical
    )
    area = mapreduce(+, 1:Quadrature.get_num_base_elements(quadrature); init=0.0) do base_id
        element_rule = Quadrature.get_element_quadrature_rule(quadrature, base_id)
        element_id = only(Quadrature.get_element_idxs(quadrature, base_id))
        nodes = Quadrature.get_nodes(element_rule)
        weights = Quadrature.get_weights(element_rule)
        one_eval = Forms.evaluate(one, element_id, nodes)[1][1]
        element_area = mapreduce(
            pair -> pair[1] * pair[2], +, zip(one_eval, weights); init=0.0
        )

        return element_area
    end

    return area
end

function integrate_boundary(
    geometry::Geometry.AbstractGeometry{manifold_dim}, quadrature
) where {manifold_dim}
    one = Forms.FormPullback(
        Forms.ConstantFormSpace(manifold_dim, geometry, "1"), Forms.Canonical
    )
    area = mapreduce(+, 1:Quadrature.get_num_base_elements(quadrature); init=0.0) do base_id
        element_rule = Quadrature.get_element_quadrature_rule(quadrature, base_id)
        element_id = only(Quadrature.get_element_idxs(quadrature, base_id))
        nodes = Quadrature.get_nodes(element_rule)
        weights = Quadrature.get_weights(element_rule)
        one_eval = Forms.evaluate(one, element_id, nodes)[1][1]
        element_area = mapreduce(
            pair -> pair[1] * pair[2], +, zip(one_eval, weights); init=0.0
        )

        return element_area
    end

    return area
end

const num_elements_2d = (20, 20)
const num_elements_3d = (20, 20, 20)
const order = 7
const geometry_2d = Geometry.create_cartesian_box((-1.0, -1.0), (2.0, 2.0), num_elements_2d)
const geometry_3d = Geometry.create_cartesian_box(
    (-1.0, -1.0, -1.0), (2.0, 2.0, 2.0), num_elements_3d
)

# B²
const radius = 0.8
const center_2d = (0.0, 0.0)
level_set(x) = (x[1] - center_2d[1])^2 + (x[2] - center_2d[2])^2 - radius ^ 2
active_elements, cut_elements = Geometry.element_identification(geometry_2d, level_set)
Q = Quadrature.ImmersedQuadrature(
    geometry_2d,
    active_elements,
    cut_elements,
    level_set,
    Quadrature.get_canonical_quadrature_rules(
        Quadrature.gauss_legendre, (order + 1, order + 1)
    )[1],
    order,
    Quadrature.Volume,
)
@test isapprox(integrate_volume(geometry_2d, Q), π * radius^2; atol=1e-7)
S = Quadrature.ImmersedQuadrature(
    geometry_2d,
    active_elements,
    cut_elements,
    level_set,
    Quadrature.get_canonical_quadrature_rules(
        Quadrature.gauss_legendre, (order + 1, order + 1)
    )[1],
    order,
    Quadrature.Surface,
)
@test isapprox(integrate_boundary(geometry_2d, S), 2π * radius; atol=1e-7)
if EXPORT
    immersed_points = Plot.ImmersedPoints(
        geometry_2d, active_elements, cut_elements, level_set; n_subcells=1, degree=3
    )
    Plot.export_geometry_to_vtk(geometry_2d, immersed_points, "circle_geo")
end

# B³
const center_3d = (0.0, 0.0, 0.0, 0.0)
level_set(x) =
    (x[1] - center_3d[1])^2 + (x[2] - center_3d[2])^2 + (x[3] - center_3d[3])^2 - radius ^ 2
active_elements, cut_elements = Geometry.element_identification(geometry_3d, level_set)
Q = Quadrature.ImmersedQuadrature(
    geometry_3d,
    active_elements,
    cut_elements,
    level_set,
    Quadrature.get_canonical_quadrature_rules(
        Quadrature.gauss_legendre, (order + 1, order + 1, order + 1)
    )[1],
    order,
    Quadrature.Volume,
)
@test isapprox(integrate_volume(geometry_3d, Q), 4 / 3 * π * radius^3; atol=1e-7)
S = Quadrature.ImmersedQuadrature(
    geometry_3d,
    active_elements,
    cut_elements,
    level_set,
    Quadrature.get_canonical_quadrature_rules(
        Quadrature.gauss_legendre, (order + 1, order + 1, order + 1)
    )[1],
    order,
    Quadrature.Surface,
)
@test isapprox(integrate_boundary(geometry_3d, S), 4π * radius^2; atol=1e-6)
if EXPORT
    immersed_points = Plot.ImmersedPoints(
        geometry_3d, active_elements, cut_elements, level_set; n_subcells=2, degree=1
    )
    Plot.export_geometry_to_vtk(geometry_3d, immersed_points, "cassini_geo")
end

# Cassini Oval
const cassini_background = Geometry.create_cartesian_box(
    (-2.0, -2.0, -2.0), (4.0, 4.0, 4.0), num_elements_3d
)
p = [(-1.0, 0.0, -sqrt(3) / 2.0), (1.0, 0.0, -sqrt(3) / 2.0), (0.0, 0.0, sqrt(3) / 2.0)]
b = 1.6
level_set(x) = mapreduce(point -> sum((x .- point) .* (x .- point)), *, p) - b^2
active_elements, cut_elements = Geometry.element_identification(
    cassini_background, level_set
)
Q = Quadrature.ImmersedQuadrature(
    cassini_background,
    active_elements,
    cut_elements,
    level_set,
    Quadrature.get_canonical_quadrature_rules(
        Quadrature.gauss_legendre, (order + 1, order + 1, order + 1)
    )[1],
    order,
    Quadrature.Volume,
)
@test isapprox(integrate_volume(cassini_background, Q), 1.4603490821; atol=1e-6)
S = Quadrature.ImmersedQuadrature(
    cassini_background,
    active_elements,
    cut_elements,
    level_set,
    Quadrature.get_canonical_quadrature_rules(
        Quadrature.gauss_legendre, (order + 1, order + 1, order + 1)
    )[1],
    order,
    Quadrature.Surface,
)
@test isapprox(integrate_boundary(cassini_background, S), 9.2135653606; atol=1e-4)
if EXPORT
    immersed_points = Plot.ImmersedPoints(
        cassini_background, active_elements, cut_elements, level_set; n_subcells=2, degree=1
    )
    Plot.export_geometry_to_vtk(cassini_background, immersed_points, "cassini_geo")
end

# Non-matching dimensions between geometry and quadrature
@test_throws MethodError Quadrature.ImmersedQuadrature(
    geometry_2d,
    Int[],
    BitVector(),
    x -> x,
    Quadrature.get_canonical_quadrature_rules(Quadrature.gauss_legendre, (1, 1, 1))[1],
    order,
    Quadrature.Volume,
)
# Non-matching number of elements between geometry and cut_elements
@test_throws ArgumentError Quadrature.ImmersedQuadrature(
    geometry_3d,
    [1, 2, 3],
    BitVector(),
    x -> x,
    Quadrature.get_canonical_quadrature_rules(Quadrature.gauss_legendre, (1, 1, 1))[1],
    order,
    Quadrature.Volume,
)
