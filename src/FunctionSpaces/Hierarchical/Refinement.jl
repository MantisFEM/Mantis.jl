############################################################################################
#                                         Uniform                                          #
############################################################################################

"""
    refinement_uniform(
        parent::AbstractFESpace{manifold_dim},
        num_subdivisions::NTuple{manifold_dim, Int},
    ) where {manifold_dim}

Return a uniformly refined space of the same type as `parent`, subdividing each element
according to `num_subdivisions`.
"""
function refinement_uniform(
    parent::AbstractFESpace{manifold_dim}, num_subdivisions::NTuple{manifold_dim, Int}
) where {manifold_dim}
    return throw(MethodError(refinement_uniform, (parent, num_subdivisions)))
end

function refinement_uniform(parent::AbstractFESpace{1}, num_subdivisions::NTuple{1, Int})
    return refinement_uniform(parent, first(num_subdivisions))
end

function refinement_uniform(
    parent::BSplineSpace, num_subdivisions::Int, child_multiplicity::Int=1
)
    child_knot_vector = refinement_uniform(
        get_knot_vector(parent), num_subdivisions, child_multiplicity
    )
    child_parametric_geometry = get_geometry(child_knot_vector)
    child_geometry = Geometry.refinement_uniform(get_geometry(parent), num_subdivisions)
    child_polynomials = get_child_canonical_space(get_polynomials(parent), num_subdivisions)
    dof_partition = get_dof_partition(parent)
    n_dofs_left = length(dof_partition[1][1])
    n_dofs_right = length(dof_partition[1][3])
    p = get_polynomial_degree(parent)

    return BSplineSpace(
        child_geometry,
        child_parametric_geometry,
        child_polynomials,
        p .- get_multiplicity(child_knot_vector),
        n_dofs_left,
        n_dofs_right,
    )
end

function refinement_uniform(
    parent::KnotVector, num_subdivisions::Int, child_multiplicity::Int=1
)
    child_geometry = Geometry.refinement_uniform(get_geometry(parent), num_subdivisions)
    child_multiplicity_vector = refinement_uniform(
        get_multiplicity(parent), num_subdivisions, child_multiplicity
    )
    p = get_polynomial_degree(parent)

    return KnotVector(child_geometry, p, child_multiplicity_vector)
end

function refinement_uniform(
    parent::Vector{Int}, num_subdivisions::Int, child_multiplicity::Int=1
)
    mult_length = 1 + (length(parent) - 1) * num_subdivisions
    child_multiplicity_vector = fill(child_multiplicity, mult_length)
    for i in eachindex(parent)
        j = 1 + (i - 1) * num_subdivisions
        pj = parent[i]
        child_multiplicity_vector[j] = max(pj, child_multiplicity)
    end

    return child_multiplicity_vector
end

function refinement_uniform(
    parent::TensorProductSpace{manifold_dim}, num_subdivisions::NTuple{manifold_dim, Int}
) where {manifold_dim}
    return _refinement_uniform_tensor_product(parent, num_subdivisions)
end

# Resolves the ambiguity with the method for 1D spaces, which would otherwise refine the
# tensor-product space as if it were univariate.
function refinement_uniform(parent::TensorProductSpace{1}, num_subdivisions::NTuple{1, Int})
    return _refinement_uniform_tensor_product(parent, num_subdivisions)
end

function _refinement_uniform_tensor_product(
    parent::TensorProductSpace{manifold_dim}, num_subdivisions::NTuple{manifold_dim, Int}
) where {manifold_dim}
    parametric_geometry = Geometry.refinement_uniform(
        get_parametric_geometry(parent), num_subdivisions
    )
    geometry = Geometry.refinement_uniform(get_geometry(parent), num_subdivisions)
    factors = get_factor_spaces(parent)
    child_factors = map(refinement_uniform, factors, num_subdivisions)

    return TensorProductSpace(child_factors, geometry, parametric_geometry)
end

function refinement_uniform(
    parent::GTBSplineSpace{num_patches}, num_subdivisions::Int
) where {num_patches}
    child_patch_spaces = map(
        refinement_uniform,
        get_patch_spaces(parent),
        ntuple(_ -> num_subdivisions, num_patches),
    )
    child = GTBSplineSpace(
        child_patch_spaces,
        get_patch_interface_regularities(parent),
        get_constructor_num_dofs_left(parent),
        get_constructor_num_dofs_right(parent),
    )

    return child
end

function refinement_uniform(polar_data::PolarData, num_subdivisions::NTuple{2, Int})
    # Refine the univariate spaces, and the control net by knot insertion. The refined
    # control net describes the same polar geometry, so the refined polar spline spaces
    # contain the parent ones.
    scaling = scaling_uniform(
        TensorProductSpace(get_univariate_spaces(polar_data)), num_subdivisions
    )
    θ_child, ρ_child = get_factor_spaces(get_child(scaling))
    control_net = get_control_net(polar_data)
    image_dim = size(control_net, 3)
    child_control_net = reshape(
        Hierarchical.get_scaling_matrix(scaling) * reshape(control_net, :, image_dim),
        get_num_basis(θ_child),
        get_num_basis(ρ_child),
        image_dim,
    )

    return PolarData(
        θ_child, ρ_child, child_control_net; two_poles=has_two_poles(polar_data)
    )
end

function refinement_uniform(
    parent::PolarSplineSpace{1, C1AtPole}, num_subdivisions::NTuple{2, Int}
)
    return PolarSplineSpace(
        refinement_uniform(get_polar_data(parent), num_subdivisions), C1AtPole()
    )
end

function refinement_uniform(
    parent::PolarSplineSpace{2, GradientAtPole}, num_subdivisions::NTuple{2, Int}
)
    return PolarSplineSpace(
        refinement_uniform(get_polar_data(parent), num_subdivisions), GradientAtPole()
    )
end

function refinement_uniform(
    parent::PolarSplineSpace{1, VanishingAtPole}, num_subdivisions::NTuple{2, Int}
)
    factor_spaces = get_factor_spaces(only(get_tensor_product_spaces(parent)))
    child_factor_spaces = map(refinement_uniform, factor_spaces, num_subdivisions)

    return PolarSplineSpace(
        refinement_uniform(get_polar_data(parent), num_subdivisions),
        child_factor_spaces,
        VanishingAtPole(),
    )
end

function refinement_uniform(parent::PolarSplineSpace, num_subdivisions::Int)
    return refinement_uniform(parent, (num_subdivisions, num_subdivisions))
end

function refinement_uniform(
    parent::DirectSumSpace{manifold_dim, num_components},
    num_subdivions::NTuple{num_components, NTuple{manifold_dim, Int}},
) where {manifold_dim, num_components}
    child_components = map(refinement_uniform, get_component_spaces(parent), num_subdivions)

    return DirectSumSpace(child_components)
end

function refinement_uniform(
    parent::DirectSumSpace{manifold_dim, num_components},
    num_subdivions::NTuple{manifold_dim, Int},
) where {manifold_dim, num_components}
    return refinement_uniform(parent, ntuple(_ -> num_subdivions, num_components))
end

# Resolves the ambiguity with the univariate `AbstractFESpace` method.
function refinement_uniform(
    parent::DirectSumSpace{1, num_components}, num_subdivions::NTuple{1, Int}
) where {num_components}
    return refinement_uniform(parent, ntuple(_ -> num_subdivions, num_components))
end

############################################################################################
#                                     Degree-Elevation                                     #
############################################################################################

"""
    refinement_degree(
        parent::AbstractFESpace{manifold_dim}, degree_delta::NTuple{manifold_dim, Int}
    ) where {manifold_dim}

Return the space obtained by increasing the polynomial degree of `parent` by `degree_delta`.
"""
function refinement_degree(
    parent::AbstractFESpace{manifold_dim}, degree_delta::NTuple{manifold_dim, Int}
) where {manifold_dim}
    return throw(MethodError(refinement_degree, (parent, degree_delta)))
end

function refinement_degree(parent::AbstractFESpace{1}, degree_delta::NTuple{1, Int})
    return refinement_degree(parent, first(degree_delta))
end

function refinement_degree(parent::KnotVector, degree_delta::Int)
    # MUTABILITY: We return a deepcopy here to avoid having the output share state with the
    # input. Otherwise, it would lead to inconsistent behaviour, since `degree_delta!=0`
    # returns a new object.
    iszero(degree_delta) && return deepcopy(parent)

    child = KnotVector(
        get_geometry(parent),
        get_polynomial_degree(parent) + degree_delta,
        get_multiplicity(parent) .+ degree_delta,
    )

    return child
end

function refinement_degree(parent::BSplineSpace, degree_delta::Int)
    iszero(degree_delta) && return deepcopy(parent)

    child_knot_vector = refinement_degree(get_knot_vector(parent), degree_delta)
    child_polynomials = refinement_degree(get_polynomials(parent), degree_delta)
    child_degree = get_polynomial_degree(child_knot_vector)
    child_regularity = child_degree .- get_multiplicity(child_knot_vector)
    dof_partition = get_dof_partition(parent)
    n_dofs_left = length(dof_partition[1][1])
    n_dofs_right = length(dof_partition[1][3])

    return BSplineSpace(
        get_geometry(parent),
        get_geometry(child_knot_vector),
        child_polynomials,
        child_regularity,
        n_dofs_left,
        n_dofs_right,
    )
end

function refinement_degree(parent::Bernstein, degree_delta::Int)
    return Bernstein(get_polynomial_degree(parent) + degree_delta)
end

############################################################################################
#                                 Hierarchical.Refinement                                  #
############################################################################################

function Hierarchical.Refinement(
    parent::TensorProductSpace, methods::NTuple{num_methods, Function}
) where {num_methods}
    function refinement(parent)
        parent_tp = get_tensor_product(parent)
        child_tp = Hierarchical.Refinement(parent_tp, methods)()

        return TensorProductSpace(TensorProducts.get_factors(child_tp))
    end

    return Hierarchical.Refinement(parent, refinement)
end

function Hierarchical.Refinement(
    parent::TensorProductSpace,
    geometry::Geometry.AbstractGeometry,
    parametric_geometry::Geometry.AbstractGeometry,
    methods::NTuple{num_methods, Function},
) where {num_methods}
    function refinement(parent)
        parent_tp = get_tensor_product(parent)
        child_tp = Hierarchical.Refinement(parent_tp, methods)()
        return TensorProductSpace(
            TensorProducts.get_factors(child_tp), geometry, parametric_geometry
        )
    end

    return Hierarchical.Refinement(parent, refinement)
end
