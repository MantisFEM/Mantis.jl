```@meta
CurrentModule = Mantis.Forms
```
# Forms

As explained on the [differential form theory page](@ref TheoryForms), differential forms provide an elegant and general framework to deal with the discretisation of PDEs.
One of the most distinguishing features of `Mantis` is its ability to work with these differential forms.
The `Forms` module provides all the required tools to use differential forms in `Mantis`.

## What is a differential form in `Mantis`?
The top-level type within the `Forms` module is the [`AbstractForm`](@ref) type. 
Every expression involving forms (see [Creating Forms](@ref FormsCreation)) and operations on forms (see [Operations on Forms](@ref FormsOperations)) will be an `AbstractForm`. 
There are two exceptions to this rule. 
The first exception is an operation that returns a real value, such as an integral, see [Operators returning a real value](@ref FormsRealValuedOperators).
The second exception is an operation that returns a vector, such as the sharp, see [Operators returning a vector](@ref FormsOperationsToVectors).
```@docs
AbstractForm
```

There are two aliases for `AbstractForm`, which are `AbstractFormField` and `AbstractFormSpace`.
```@docs
AbstractFormField
AbstractFormSpace
```

The type parameters of `AbstractForm` say something about the form. 
You can always call the following methods on any `AbstractForm` to get these type parameters.
```@docs
get_manifold_dim
get_form_rank
get_expression_rank
get_source_location
```

The above abstract types are used in function signatures, but cannot be instantiated. 
The concrete types that can be instantiated are discussed next.


## [Creating Forms](@id FormsCreation)
You can create two main types of `Forms`: [FormSpaces](@ref FormsSpaces) (including [`ConstantFormSpace`](@ref)) and [FormFields](@ref FormsFields) (including [`AnalyticalFormField`](@ref)).

::: tip Component ordering for forms.

Differential forms can have multiple components in more than 1 dimension.
Consider a space with coordinates ``x, y, z``.
`Mantis` uses the following ordering.

```math
\begin{align*}
\alpha^0 &= \alpha(x,y,z) \\
\beta^1 &= \beta_1(x,y,z) dx + \beta_2(x,y,z) dy + \beta_3(x,y,z) dz \\
\gamma^2 &= \gamma_1(x,y,z) dy \wedge dz + \gamma_2(x,y,z) dz \wedge dx + \gamma_3(x,y,z) dx \wedge dy \\
\delta^3 &= \delta(x,y,z)
\end{align*}
```

Make sure to remember this ordering when creating forms and/or interpreting the components of a form.
Also, note the wedge product is skew-symmetric, so ``dz \wedge dx = -dx \wedge dz``.

:::

The number of components that a given form has can easily be found using the following function.
```@docs
get_num_components
```


### [FormSpaces](@id FormsSpaces)
A `FormSpace` allows you to distinguish between functions and forms. 
A `FormSpace` is build on top of a [`FunctionSpaces.AbstractFESpace`](@ref), which acts as its basis.
However, it is the `FormSpace` that dictates the behaviour of the form.
```@docs
FormSpace
```
As explained on the [differential form theory page](@ref TheoryForms), differential forms are more expressive than functions.
By using a `FormSpace`, this expressiveness becomes available within your code.
For example, if we start by creating a simple 2D [`FunctionSpaces.BSplineSpace`](@ref) using the helper [`FunctionSpaces.create_bspline_space`](@ref) (on a unit square with ``4 \times 4`` elements, degree ``3`` and regularity ``2``),
```@repl CreatingFormSpaces
using Mantis
B = FunctionSpaces.create_bspline_space((0.0, 0.0), (1.0, 1.0), (4, 4), (3, 3), (2, 2))
```
we can use this function space to create two different spaces: one for a ``0``-form ``\Lambda^0_h`` and one for a ``2``-form ``\Lambda^2_h`` (a top form in 2D).
```@repl CreatingFormSpaces
Λ⁰ₕ = Forms.FormSpace(0, B, "0-form")
Λ²ₕ = Forms.FormSpace(2, B, "2-form")
```
These two forms have the same basis `B`, but have different transformation properties. 
This will result in the use of different [pullbacks](@ref FormsPullbacks) (dictated by the form rank), and on the operations that you can apply to these forms (see [Operations on Forms](@ref FormsOperations)).

### [ConstantFormSpaces](@id FormsConstantSpaces)
Next to the conventional `FormSpace`, `Mantis` also provides a `ConstantFormSpace`. 
A `ConstantFormSpace` can be instantiated as a ``0``- or `manifold_dim`-form (so a top form), and will always evaluate to ``1`` (on its source domain). 
This is often useful as Lagrange multiplier, where a `ConstantFormSpace` can act as the form basis for the real numbers ``\mathbb{R}``. 
Note that, compared to the [FormSpaces](@ref FormsSpaces), the `ConstantFormSpace` does not require a function space but only the geometry.
```@docs
ConstantFormSpace
```

### [FormFields](@id FormsFields)
A `FormField` can be used to represent a differential form field (a combination of a basis with coefficients) or forms without an underlying basis. 
The former is, for example, useful to represent solution fields or right hand sides, while the latter can be used with analytical expressions to, for example, represent exact solutions or forcings.
```@docs
FormField
AnalyticalFormField
```

Since a `FormField` has coefficients and an `AnalyticalFormField` has an analytical expression, you can inspect them using the following functions.
```@docs
get_coefficients
get_num_coefficients
get_expression
```

## [Pullbacks](@id FormsPullbacks)
In the docstrings of the above spaces and fields, the source location already briefly appeared.
This source location dictates where the [`evaluate`](@ref) of a form is defined, and can be specified using the following types. 
Forms that require an input geometry can never be build in the [`Canonical`](@ref) domain, as that domain is always a single unit element which cannot be built.
```@docs
AbstractPullbackLocation
Physical
Parametric
Canonical
```
The embedding dimension of any [`AbstractPullbackLocation`](@ref) can be obtained using the following function.
```@docs
get_dim
```

While you define a form in one location, you (or `Mantis`) will often want to work with this form in another location. 
This can be achieved using a pullback. 
```@docs
AbstractPullback
```
Note that the embedding dimension, and thus the number of components a form has (see [`get_num_components`](@ref)), can differ in the different [`AbstractPullbackLocation`](@ref)s.

Since we work with differential forms, a pullback is readily available.
In `Mantis`, this pullback is represented by the following pullback.
```@docs
FormPullback
```
Note that some operators expect a form to be evaluated in a specific location. 
If so, they may pullback the input form first.
Consult their documentation to see this behaviour.

::: details Advanced usage: different pullbacks.

It is possible to use a different pullback than the [`FormPullback`](@ref).
This should always be done with care. 
Changing the pullback means that the form you are using is no longer a true differential form.
As a result, many [operations](@ref FormsOperations) may no longer work out-of-the-box.
Additionally, some operations will try to pull back a form using the standard [`FormPullback`](@ref).
You can prevent this by ensuring that the source location is already compatible with the used form.

Currently, `Mantis` provides one other pullback. 
Note that operator support using this pullback may be limited.
```@docs
ComponentWisePullback
```

:::

## [Evaluating Forms](@id FormsEvaluateFormSpace)
As with any object in `Mantis`, evaluating a form is a matter of calling the `evaluate`-function:
```@docs
evaluate(::AbstractForm{manifold_dim}, ::Int, ::Points.AbstractPoints{manifold_dim}) where {manifold_dim}
```

## [Operations on Forms](@id FormsOperations)
Now that we know how to create forms, we can look into the operators that we can use on these form objects. 
We first look at operators that map forms to forms.

### [Exterior Derivative](@id FormsExteriorDerivative)
The exterior derivative is a generalised derivative, which maps `k`-forms to `k+1` forms, and is known by its alias `d`. 
The exterior derivative is a metric-independent operation.
In ``\mathbb{R}^3``, the exterior derivative embodies the well-known gradient (when applied to ``0``-forms), curl (when applied to ``1``-forms), and divergence (when applied to ``2``-forms).
```@docs
ExteriorDerivative
d
```
Each component of the exterior derivative of a form with multiple components is a signed sum of first derivatives of its components. These terms are given by `_d_terms`, and the exterior derivative of a `FormSpace` with multiple components is evaluated by a single generic method.
```@docs
_d_terms
_first_derivative_idx
```

### [Partial Derivative](@id FormsPartialDerivative)
The partial derivative differentiates each component of a form separately, with respect to
the coordinates of the domain in which the form is evaluated. Unlike the exterior
derivative, it depends on the coordinates, and so on the geometry.
```@docs
PartialDerivative
∂
```

### [Wedge](@id FormsWedge)
The wedge-operator is a generalisation of products. 
It takes in two forms (say a `k`-form and an `l`-form) and produces another form (a `k+l`-form). 
As mentioned before, this operator is skew-symmetric, that is, ``\alpha^k \wedge \beta^l = - \beta^l \wedge \alpha^k``.
```@docs
Wedge
∧
```

:::: details Internals: Wedge evaluation

Each component of the wedge is a signed sum of products of one component of each form. These
terms are given by `_wedge_terms`, and the wedge is evaluated by a single generic method.
```@docs
_wedge_terms
_evaluate_wedge
```

::::

### [Hodge](@id FormsHodge)
The Hodge-star operator is a metric-dependent operator, which maps `k`-forms to `manifold_dim-k` forms.
```@docs
Hodge
★
```

:::: details Internals: Hodge evaluation

Each component of the Hodge-star of a form with multiple components is a weighted sum of all
its components, with weights given by a row of the (inverse) metric tensor. The rows, signs,
and metric terms are given by `_hodge_rows`, `_hodge_signs`, and `_hodge_metric_terms`, and
the Hodge-star is evaluated by a single generic method.
```@docs
_hodge_rows
_hodge_signs
_hodge_metric_terms
```

::::

### [Codifferential](@id FormsCodifferential)
The codifferential, often denoted ``d^{\star}`` or ``\delta``, is a differential operator mapping ``k``-forms to ``k-1``-forms. 
```@docs
CoDifferential
dstar
δ
```

### [Jump](@id FormsJump)
The jump measures how much a form changes across the facets between elements. Therefore,
this operator is only defined on facets, and as a consequence is evaluated on a
lower-dimensional set of points – unlike most operators.
```@docs
Jump
evaluate(::Jump{manifold_dim}, ::Int, ::Points.AbstractPoints{facet_dim}) where {manifold_dim, facet_dim}
```

### [Traces](@id FormsTraces)
The traces restrict a form defined on the facets of a patch, such as a [`Jump`](@ref), to
the facets themselves. The result is a form on a manifold of one dimension less.
```@docs
PatchTrace
γ
NormalPatchTrace
γₙ
```

### [Algebraic](@id FormsAlgebraic)
The algebraic operators allow you to use operators like addition, subtraction, and multiplication by a scalar on any form. 
These operations are implemented as `UnaryFormTransformation` or `BinaryFormTransformation`, depending on whether the operator is a unary or binary operator, respectively.
```@docs
UnaryFormTransformation
BinaryFormTransformation
```

:::: details Internals: Combining components

Every component of a form is evaluated on all the basis functions supported on the element,
so all components share the same basis indices (per expression). The evaluation of a basis
function whose component is zero on the element is simply zero.
For example, if the components of a ``1``-form in 3D have the (non-zero) basis indices `[1,
2]`, `[2, 3, 4]`, and `[5, 6]`, then every component is evaluated on the indices `[1, 2, 3,
4, 5, 6]`. Operators that combine several components into one (such as the exterior
derivative, the Hodge-star, the wedge, or the sum of two forms) can therefore simply add the
(weighted) evaluations of the combined components.
The term generators (`_d_terms`, `_wedge_terms`, `_hodge_signs`) take the element type `T`
of the evaluation points, so that their weights match the evaluations. Per-point weights
(e.g. cofactors of the jacobian or metric terms) are first collected for all component pairs
in a single pass over the points (`_point_weights`), and then added column by column
(`_add_weighted!`), so that the inner loop over the points reads contiguous memory.
The following internal functions implement this.
```@docs
_allocate_component_matrix
_add_weighted!
_point_weights
_add_outer_product!
_wedge_indices
_combine_codifferential_terms
```

::::

## [Operators returning a vector](@id FormsOperationsToVectors)
Next to operators that map forms to forms, there are operators that map forms to vectors.
At the moment, `Mantis` does not have a type for vectors like it does for forms.
The result of the operators in this section are thus **not** a subtype of `AbstractForm`.

### [Sharp](@id FormsSharp)
The sharp operator takes a ``1``-form and returns the proxy vector field.
```@docs
Sharp
♯
```
The sharp operator also has its own evaluate function, which, like the [`evaluate`](@ref) on forms, evaluates in the canonical domain.
```@docs
evaluate(::Sharp{manifold_dim}, ::Int, ::Points.AbstractPoints{manifold_dim}) where {manifold_dim}
```

### [Pushforward](@id FormsPushforward)
As explained above, the [`Sharp`](@ref) turns a ``1``-form into a vector field, but its evaluate still returns values in the canonical domain. 
To get values in the physical domain, the vector has to be pushforwarded. 
Note that this is not a structure in `Mantis`, just a function.
```@docs
evaluate_pushforward
```
Because the [`Sharp`](@ref) and pushforward are often used in combination, there is a convenience function to call both operators directly.
```@docs
evaluate_sharp_pushforward
```

## [Operators returning a real value](@id FormsRealValuedOperators)
Another main class of operators are operators that return a value. These are all grouped under the `AbstractRealValuedOperator`-type.
```@docs
AbstractRealValuedOperator
```

### [Integrals](@id FormsIntegrals)
The most important `AbstractRealValuedOperator` is the integral.
```@docs
Integral
∫
```
The integral has its own evaluate function, which only takes the integral and an `element_id` as input, since the integral operator already stores a quadrature rule and thus the evaluation points.
```@docs
evaluate(::Integral{manifold_dim, F, Q}, ::Int) where {manifold_dim, form_rank, expression_rank, F <: AbstractForm{manifold_dim, form_rank, expression_rank}, Q <: Quadrature.AbstractGlobalQuadratureRule{manifold_dim}}
```

You can retrieve the underlying quadrature rule and the underlying number of evaluation elements (see the docs page of [`Quadrature`](@ref) for this terminology) with the following functions.
```@docs
get_quadrature_rule
```

### [Algebraic Operations on Integrals](@id FormsAlgebraicReals)
```@docs
UnaryOperatorTransformation
BinaryOperatorTransformation
```

## [Basic Operations](@id FormsBasicOperations)
Next to the operators described in the previous section, you can also interact and inspect form objects using the following methods.

Every form in `Mantis` has a label.
You can retrieve this label using the following function.
```@docs
get_label
```

Most forms or form operators in `Mantis` are structs that contain another form.
For example, the [`ExteriorDerivative`](@ref) stores the form to which it is applied. 
To retrieve the underlying form, you can use one of the following functions.
```@docs
get_form
get_forms
get_form_space_tree
get_basis_form
```

Additionally, every form is defined on some geometry.
While this geometry is not stored in every form explicitly, it can always be retrieved using the following getter.
```@docs
get_geometry
```
It is also possible to immediately obtain the number of elements in the underlying geometry using the following method.
```@docs
get_num_elements
```

Most forms also have an underlying [`FunctionSpaces.AbstractFESpace`](@ref).
To obtain this function space, use the following getter.
```@docs
get_fe_space
```
It is also possible to directly obtain some useful information about the underlying function space using the following functions.
```@docs
get_estimated_nnz_per_elem
get_max_local_dim
get_num_basis
get_num_basis_per_expression
```

## [Helper Functions](@id FormsHelpers)

### [De Rham Complexes](@id FormsComplexes)
The De Rham complex (or any other complex for that matter) is an important construct which structure-preserving methods utilise. 
As such, there are some (well-)known sequences of [Form Spaces](@ref FormsSpaces) that form a finite-dimensional De Rham complex.
`Mantis` provides some helper functions to easily create the spaces in such a complex.
```@docs
create_tensor_product_bspline_de_rham_complex
create_curvilinear_tensor_product_bspline_de_rham_complex
create_hierarchical_de_rham_complex
update_hierarchical_de_rham_complex
create_polar_spline_de_rham_complex
```

### [Boundary Conditions](@id FormsBCs)
In `Mantis`, boundary conditions are set during assembly (see the [assembly page](@ref DocAssemblyModule) for the details), but the following functions can help in specifying boundary conditions.
```@docs
set_dirichlet_boundary_conditions
trace_basis_idxs
```

### [Other Helper Functions](@id FormsOtherHelpers)
```@docs
get_basis_index_combinations
```
