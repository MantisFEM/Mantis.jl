using Mantis

using Test
using JET

const radius = 0.6
const n_subcells = 2
const degree = 2

level_set(x::NTuple{1, Float64}) = abs(x[1]) - radius
level_set(x::NTuple{manifold_dim, Float64}) where {manifold_dim} = sum(abs2, x) - radius^2

# The interior elements of the boxes below are inside the ball, and the boundary elements
# are outside, so there are both cut and non-cut active elements in every dimension.
function create_setup(::Val{manifold_dim}, num_elements_per_dim::Int) where {manifold_dim}
    background_geometry = Geometry.create_cartesian_box(
        ntuple(_ -> -1.0, manifold_dim),
        ntuple(_ -> 2.0, manifold_dim),
        ntuple(_ -> num_elements_per_dim, manifold_dim),
    )
    active_elements, cut_elements = Geometry.element_identification(
        background_geometry, level_set
    )
    standard_points = Plot.StandardPoints(
        Val(manifold_dim),
        Geometry.get_num_elements(background_geometry),
        n_subcells,
        degree,
    )
    immersed_points = Plot.ImmersedPoints(
        background_geometry,
        active_elements,
        cut_elements,
        level_set;
        n_subcells=n_subcells,
        degree=degree,
    )

    # The cut and non-cut element ids are base ids of `immersed_points`.
    return (
        manifold_dim=manifold_dim,
        geometry=background_geometry,
        active_elements=active_elements,
        cut_elements=cut_elements,
        cut_element_id=findfirst(cut_elements),
        non_cut_element_id=findfirst(!, cut_elements),
        standard_points=standard_points,
        immersed_points=immersed_points,
    )
end

const setups = (create_setup(Val(1), 7), create_setup(Val(2), 6), create_setup(Val(3), 6))
