```@meta
CurrentModule = Mantis.TimeIntegrators
```
# TimeIntegrators

The time integration module implemented in `Mantis` is based on the framework developed by [Vos2011](@cite).
This framework allows for an easy implementation of a variety of explicit, implicit, and implicit-explicit (IMEX) time stepping schemes, and is based on the concept of general linear methods (GLMs). 
See, for example, [Butcher2006](@cite), for more details.
These methods are applicable to both ODEs and PDEs, so that both are available in `Mantis`. 

The following examples show the module in use:
- [Getting Started with Time Integrators](@ref): explicit, diagonally implicit, fully
  implicit, and IMEX schemes applied to a simple ODE;
- [Lorenz Attractor](@ref): a nonlinear system solved with an implicit scheme and the
  Newton–Raphson method;
- [Three-body problem](@ref): a system of ODEs from celestial mechanics.

## GLMs: Notation and Theory
General linear methods can be characterised as follows (see [Butcher2006](@cite), [Vos2011](@cite)). 
Consider the initial value problem defined as the ODE
```math
\frac{d\mathbf{y}}{dt} = \mathbf{f}(\mathbf{y}), \quad \mathbf{y}(t_0) = \mathbf{y}_0\;,
```
where ``\mathbf{f}: \mathbb{R}^N \to \mathbb{R}^N``. 
The ``n``-th (time) step of the GLM comprised of ``r`` (integrator) steps and ``s`` stages is then formulated as
```math
\begin{align}
    \mathbf{Y}_i &= \Delta t \sum_{j=1}^{s} a_{ij} \mathbf{F}_j + \sum_{j=1}^{r} u_{ij} \mathbf{y}_j^{n-1}, \quad i = 1, \dots, s\;, \\
    \mathbf{y}_i^n &= \Delta t \sum_{j=1}^{s} b_{ij} \mathbf{F}_j + \sum_{j=1}^{r} v_{ij} \mathbf{y}_j^{n-1}, \quad i = 1, \dots, r\;,
\end{align}
```
where ``\mathbf{Y}_i`` are called the stage values and ``\mathbf{F}_i`` are called the stage derivatives.
These two quantities are related by the differential equation
```math
\mathbf{F}_i = \mathbf{f}(\mathbf{Y}_i)\;.
```
The above formulation can be cast into the following matrix form
```math
\begin{bmatrix}
\mathbf{Y} \\
\mathbf{y}^n
\end{bmatrix} = 
\begin{bmatrix}
A \otimes I & U \otimes I \\
B \otimes I & V \otimes I
\end{bmatrix}
\begin{bmatrix}
\Delta t \mathbf{Y} \\
\mathbf{y}^{n-1}
\end{bmatrix} \;,
```
which is often simplified (with some abuse of notation) to
```math
\begin{bmatrix}
\mathbf{Y} \\
\mathbf{y}^n
\end{bmatrix} = 
\begin{bmatrix}
A & U \\
B & V 
\end{bmatrix}
\begin{bmatrix}
\Delta t \mathbf{Y} \\
\mathbf{y}^{n-1}
\end{bmatrix} \;.
```
Either way, the vectors ``\mathbf{y}`` (in/output approximations), ``\mathbf{Y}`` (stage values), and ``\mathbf{F}`` (stage derivatives) are defined as
```math
\mathbf{y}^{n-1} = \begin{bmatrix}
y_1^{n-1} \\
y_2^{n-1} \\
\vdots \\
y_r^{n-1}
\end{bmatrix}\;, \quad 
\mathbf{y}^n = \begin{bmatrix}
y_1^{n} \\
y_2^{n} \\
\vdots \\
y_r^{n}
\end{bmatrix}\;, \quad
\mathbf{Y} = \begin{bmatrix}
Y_1 \\
Y_2 \\
\vdots \\
Y_s
\end{bmatrix}\;, \quad
\mathbf{F} = \begin{bmatrix}
F_1 \\
F_2 \\
\vdots \\
F_s
\end{bmatrix}\;.
```
It is important to note that the in/output vectors can contain more than just the solution. 
The exact content depends on the specific method, but often includes previously computed 
stage derivatives. This is particularly important when creating and/or initialising new 
methods.

### [GLMs: Characterising a GLM](@id TIGLMCharacter)
Any time integrator that fits in the above framework can thus be characterised by the four matrices ``A``, ``B``, ``U``, ``V``, and the layout of the in- and output vectors ``\mathbf{y}``. 
In addition, every time integrator will also need a vector ``C``, which keeps track of the time at which the stages are evaluated.
In `Mantis`, ``A``, ``B``, ``U``, ``V``, and ``C`` are stored in the time integrator structs (see [this section below](@ref TIwhatareTIs)).
The matrices have the following sizes:

| Matrix        | Size          |
| :-----------: | :-----------: |
| ``A``         | `num_stages` x `num_stages` |
| ``B``         | `num_steps` x `num_stages`  |
| ``U``         | `num_stages` x `num_steps`  |
| ``V``         | `num_steps` x `num_steps`   |
| ``C``         | `num_stages` x `1` |


### GLMs: Extension to IMEX Schemes
The framework introduced by [Vos2011](@cite) extends the GLM idea to IMEX integrators.
The ODE from the previous section is now split into
```math
\frac{d\mathbf{y}}{dt} = \mathbf{f}(\mathbf{y}) + \mathbf{g}(\mathbf{y}), \quad \mathbf{y}(t_0) = \mathbf{y}_0\;,
```
where ``\mathbf{f}: \mathbb{R}^N \to \mathbb{R}^N`` and ``\mathbf{g}: \mathbb{R}^N \to \mathbb{R}^N``. 
The ``\mathbf{f}``-part represent the part of the ODE that is treated explicitly, while the ``\mathbf{g}``-part is treated implicitly.
The ``n``-th (time) step of the IMEX-GLM comprised of ``r`` (integrator) steps and ``s`` stages is then formulated as
```math
\begin{align}
    \mathbf{Y}_i &= \Delta t \sum_{j=1}^{s} a^{IM}_{ij} \mathbf{G}_j + \Delta t \sum_{j=1}^{s} a^{EX}_{ij} \mathbf{F}_j + \sum_{j=1}^{r} u_{ij} \mathbf{y}_j^{n-1}, \quad i = 1, \dots, s\;, \\
    \mathbf{y}_i^n &= \Delta t \sum_{j=1}^{s} b^{IM}_{ij} \mathbf{G}_j + \Delta t \sum_{j=1}^{s} b^{EX}_{ij} \mathbf{F}_j + \sum_{j=1}^{r} v_{ij} \mathbf{y}_j^{n-1}, \quad i = 1, \dots, r\;,
\end{align}
```
where ``\mathbf{Y}_i`` are called the stage values and ``\mathbf{F}_i`` and ``\mathbf{G}_i`` are called the (explicit and implicit) stage derivatives.
These quantities are related by the differential equation
```math
\mathbf{F}_i = \mathbf{f}(\mathbf{Y}_i), \quad \mathbf{G}_i = \mathbf{g}(\mathbf{Y}_i)\;.
```
The matrix form is obtained in the same way as in the previous section.

IMEX GLMs are characterised in the same way as described in [GLMs: Characterising a GLM](@ref TIGLMCharacter). 
The only difference is that an IMEX GLM will have two ``A`` and ``B`` matrices, and two ``C`` vectors : one for the explicit part and one for the implicit part.


### [GLMs: Example Runge-Kutta method](@id TIRKexample)
As an example, we now show how to use `TimeIntegrators` with a Runge-Kutta method.
`TimeIntegrators` separates two ingredients:
   - the **ODE**, i.e. the problem, described by problem-specific functions (see
     [Adding problem-specific information](@ref TIprobleminfo));
   - the **time integration scheme**, described by its GLM matrices (see
     [GLMs: Characterising a GLM](@ref TIGLMCharacter)).

The same description of the ODE can be combined with any scheme of the right class. We
first explain the class of schemes we use, then what the ODE description must contain,
and only then choose the scheme.

#### Diagonally implicit Runge–Kutta methods
We treat the whole right-hand side of the ODE implicitly, so, in the notation of
[GLMs: Extension to IMEX Schemes](@ref), the explicit part is zero, ``\mathbf{f} = 0``, and
the ODE reads
```math
\frac{d\mathbf{y}}{dt} = \mathbf{g}(\mathbf{y}, t), \quad \mathbf{y}(t_0) = \mathbf{y}_0\;.
```
Here we also allow ``\mathbf{g}`` to depend on time, as do the functions that describe
the ODE in `TimeIntegrators`.
An ``s``-stage Runge–Kutta method with Butcher tableau ``(a_{ij}, b_i, c_i)`` advances the
solution from ``t^{n-1}`` to ``t^{n} = t^{n-1} + \Delta t`` by first computing the ``s``
stage values ``\mathbf{Y}_1, \dots, \mathbf{Y}_s``, at the stage times
``t_i = t^{n-1} + c_i\,\Delta t``, and then the new solution:
```math
\mathbf{Y}_i = \mathbf{y}^{n-1} + \Delta t\sum_{j=1}^{s} a_{ij}\,\mathbf{g}(\mathbf{Y}_j, t_j)\,,
\quad i = 1, \dots, s\,, \qquad
\mathbf{y}^{n} = \mathbf{y}^{n-1} + \Delta t\sum_{i=1}^{s} b_i\,\mathbf{g}(\mathbf{Y}_i, t_i)\,.
```
With the (implicit) stage derivatives ``\mathbf{G}_i = \mathbf{g}(\mathbf{Y}_i, t_i)``,
this is the IMEX-GLM of [GLMs: Extension to IMEX Schemes](@ref) with one step (``r = 1``),
``\mathbf{F}_i = 0``, and
```math
A^{IM} = [a_{ij}]\,, \quad B^{IM} = [b_1 \ \cdots \ b_s]\,, \quad
U = [1 \ \cdots \ 1]^{\mathsf{T}}\,, \quad V = 1\,, \quad C = [c_1 \ \cdots \ c_s]^{\mathsf{T}}\,.
```
The function [`butcher_tableau_to_glm`](@ref) performs this conversion.

Many texts write the method instead directly in terms of the stage derivatives:
```math
\mathbf{G}_i = \mathbf{g}\Big(\mathbf{y}^{n-1} + \Delta t\sum_{j=1}^{s}
a_{ij}\,\mathbf{G}_j,\ t^{n-1} + c_i\,\Delta t\Big)\,, \qquad
\mathbf{y}^{n} = \mathbf{y}^{n-1} + \Delta t\sum_{i=1}^{s} b_i\,\mathbf{G}_i\,.
```
Both forms are equivalent: inserting ``\mathbf{G}_j = \mathbf{g}(\mathbf{Y}_j, t_j)`` into
the first form gives ``\mathbf{Y}_i = \mathbf{y}^{n-1} + \Delta t\sum_j a_{ij}\,\mathbf{G}_j``,
and applying ``\mathbf{g}(\cdot, t_i)`` to both sides gives the second. Like the GLM
framework above, `TimeIntegrators` works with the stage values ``\mathbf{Y}_i``, so we use
the first form.

The method is *diagonally implicit* if ``a_{ij} = 0`` for ``j > i``. Then stage ``i``
involves only ``\mathbf{Y}_i`` itself and the stages before it, and can be written as
```math
\mathbf{Y}_i = \mathbf{y}^{n-1} + \Delta t\sum_{j=1}^{s} a_{ij}\,\mathbf{g}(\mathbf{Y}_j, t_j) =
\mathbf{y}^{n-1} + \Delta t\sum_{j=1}^{i-1}a_{ij}\,\mathbf{g}(\mathbf{Y}_j, t_j) + \Delta t\, a_{ii}\,\mathbf{g}(\mathbf{Y}_i, t_i)\,,
\quad i = 1, \dots, s\,,
```
since the method is *diagonally implicit* (``a_{ij} = 0`` for ``j > i``). If we now introduce
```math
\mathbf{x}_i = \mathbf{y}^{n-1} + \Delta t\sum_{j=1}^{i-1} a_{ij}\,\mathbf{g}(\mathbf{Y}_j,
t_j)\,,
```
we can rewrite the stages as
```math
\mathbf{Y}_i = \mathbf{x}_i + \Delta t\, a_{ii}\,\mathbf{g}(\mathbf{Y}_i, t_i)\,.
```
When stage ``i`` is computed, ``\mathbf{x}_i`` is known. So a step consists
of solving ``s`` equations of the same form, one after the other. We call them *stage
equations*.

#### [Describing the ODE: `define_diagonally_implicit_ode`](@id TIRKdescribe)
In the algorithm above, everything is generic except one operation: solving a stage
equation ``\mathbf{Y}_{i} - \Delta t\, a_{ii}\,\mathbf{g}(\mathbf{Y}_{i}, t_{i}) = \mathbf{x}_{i}``
for given ``\mathbf{x}_{i}``, ``a_{ii}``, ``\Delta t``, and stage time ``t_{i}``. Note that
for each stage we must solve an equation for ``\mathbf{Y}`` of the form
```math
\mathbf{Y} - h\,\mathbf{g}(\mathbf{Y}, t) = \mathbf{x}\,,
```
given ``h``, ``t``, and ``\mathbf{x}``. For stage ``i``, these are ``h = h_i = a_{ii}\,\Delta t``,
``t = t_i``, and ``\mathbf{x} = \mathbf{x}_i``. The scheme provides ``h``, ``t``, and
``\mathbf{x}``; how to solve this equation depends on ``\mathbf{g}``, which only we know.
So we must provide a function that, given ``h``, ``t``, and ``\mathbf{x}``, returns the
solution ``\mathbf{Y}`` of the stage equation.
[`define_diagonally_implicit_ode(implicit_solve!, implicit_evaluate!)`](@ref define_diagonally_implicit_ode)
collects the problem-specific functions into a [`TimeIntegrationOperators`](@ref) object
describing the ODE. Its inputs are:
- `implicit_solve!(Y, x, h, t)` (required): overwrites `Y` with the solution of the stage
  equation ``\mathbf{Y} - h\,\mathbf{g}(\mathbf{Y}, t) = \mathbf{x}``, where ``t`` is the
  stage time. ``\mathbf{g}`` is not an argument: ``\mathbf{g}`` is directly included
  inside the function. For a nonlinear ``\mathbf{g}``, `implicit_solve!(Y, x, h, t)`
  implements, for example, Newton's method applied to the residual
  ```math
  \mathbf{R}(\mathbf{Y}) = \mathbf{Y} - h\,\mathbf{g}(\mathbf{Y}, t) - \mathbf{x}\,, \qquad
  \frac{\partial\mathbf{R}}{\partial\mathbf{Y}} = I - h\,\frac{\partial\mathbf{g}}{\partial\mathbf{Y}}\,,
  ```
  starting from the initial guess ``\mathbf{Y} = \mathbf{x}``.
- `implicit_evaluate!(G, y, t)` (optional): overwrites `G` with
  ``\mathbf{g}(\mathbf{y}, t)``. The algorithm needs the stage derivatives
  ``\mathbf{G}_i = \mathbf{g}(\mathbf{Y}_i, t_i)`` twice: in ``\mathbf{x}_j`` of the later
  stages ``j > i``, and in the update of ``\mathbf{y}^{n}``. If ``a_{ii} \neq 0``, these
  values can be obtained without evaluating ``\mathbf{g}``. The solution ``\mathbf{Y}_i``
  returned by `implicit_solve!` satisfies the stage equation
  ``\mathbf{Y}_i = \mathbf{x}_i + h_i\,\mathbf{G}_i``, with ``h_i \neq 0``, so
  ```math
  \mathbf{G}_i = \frac{\mathbf{Y}_i - \mathbf{x}_i}{h_i}\,.
  ```
  This costs one vector subtraction, while evaluating ``\mathbf{g}`` may be expensive.
  If ``a_{ii} = 0``, the stage equation reduces to ``\mathbf{Y}_i = \mathbf{x}_i``: stage
  ``i`` is explicit, its equation does not contain ``\mathbf{G}_i``, and the division
  above is not possible. Then ``\mathbf{G}_i`` must be evaluated directly, and the user
  must provide `implicit_evaluate!`. The same holds for multi-step schemes, which
  evaluate ``\mathbf{g}`` at the initial condition during their initialisation (see
  [Initialisation](@ref TIinitialisation)). For schemes with ``a_{ii} \neq 0`` in all
  stages, `implicit_evaluate!` is never called.

Note that the ODE object contains no information about the scheme: the GLM matrices
only determine *which* ``\mathbf{x}``, ``h``, and ``t`` are passed to `implicit_solve!`.
Every implicit time integrator in `TimeIntegrators` needs to implement a Julia function that
solves the stage equation.

#### Choosing the scheme: the implicit midpoint rule
The scheme is chosen when the solution is initialised, with
[`initialise_scheme(y₀, scheme)`](@ref initialise_scheme). This returns a
[`TimeIntegrationSolution`](@ref) object holding the initial condition ``\mathbf{y}_0`` and
the scheme. Here we use the implicit midpoint rule, [`IMPLICIT_MIDPOINT`](@ref): the
one-stage method with ``a_{11} = \tfrac{1}{2}``, ``b_1 = 1``, ``c_1 = \tfrac{1}{2}``. Any
other diagonally implicit scheme of `TimeIntegrators`, such as [`DIRK2`](@ref), could be
used instead with the same ODE object.

For the implicit midpoint rule, the general algorithm reduces to:
   - one stage equation, with ``\mathbf{x} = \mathbf{y}^{n-1}``,
     ``h = \tfrac{\Delta t}{2}``, and stage time ``t_1 = t^{n-1} + \tfrac{\Delta t}{2}``:
     ``\mathbf{Y} - \tfrac{\Delta t}{2}\,\mathbf{g}(\mathbf{Y}, t_1) = \mathbf{y}^{n-1}``;
   - the update ``\mathbf{y}^{n} = \mathbf{y}^{n-1} + \Delta t\,\mathbf{g}(\mathbf{Y}, t_1)``.
     With ``\mathbf{g}(\mathbf{Y}, t_1) = (\mathbf{Y} - \mathbf{y}^{n-1})/h``, this is
     ``\mathbf{y}^{n} = 2\mathbf{Y} - \mathbf{y}^{n-1}``.

The last relation shows that ``\mathbf{Y} = \tfrac{1}{2}(\mathbf{y}^{n-1} + \mathbf{y}^{n})``
is the midpoint value. Inserted into the update, it gives the familiar form of the rule,
``\mathbf{y}^{n} = \mathbf{y}^{n-1} + \Delta t\,\mathbf{g}\big(\tfrac{1}{2}(\mathbf{y}^{n-1} +
\mathbf{y}^{n}),\ t^{n-1} + \tfrac{\Delta t}{2}\big)``. Since ``a_{11} \neq 0``, `implicit_evaluate!` is never called.

#### Integrating in time
Each call [`time_integrate!(solution, ode, t, Δt)`](@ref time_integrate!) advances the
solution object by one time step, from ``t^{n-1} = t`` to ``t^{n} = t + \Delta t``: for
every stage it forms ``\mathbf{x}_i`` and ``h_i``, calls `implicit_solve!`, and finally
computes ``\mathbf{y}^{n}``. For the implicit midpoint rule this is one call
`implicit_solve!(Y, yⁿ⁻¹, Δt/2, t + Δt/2)` followed by
``\mathbf{y}^{n} = 2\mathbf{Y} - \mathbf{y}^{n-1}``.
[`get_solution(solution)`](@ref get_solution) returns the current in/output vector
``\mathbf{y}^{n}`` as a matrix with one column per step; for a Runge–Kutta method
(``r = 1``), its only column is the solution.

Put together, a schematic implementation for a general ``\mathbf{g}`` reads as follows.
Outside the module, the functions are accessed as `TimeIntegrators.name`.
```julia
# Describing the ODE: the right-hand side and Newton's method for Y - h g(Y, t) = x.
function implicit_evaluate!(G, y, t)
    G .= g(y, t)
end

function implicit_solve!(Y, x, h, t)
    Y .= x # initial guess
    for iteration in 1:max_iterations
        R = Y - h * g(Y, t) - x
        if norm(R) < tolerance
            break
        end
        Y .-= (I - h * dg_dy(Y, t)) \ R
    end
end

ode = TimeIntegrators.define_diagonally_implicit_ode(implicit_solve!, implicit_evaluate!)

# Choosing the scheme and integrating in time.
solution = TimeIntegrators.initialise_scheme(y₀, TimeIntegrators.IMPLICIT_MIDPOINT)

t = t₀
for step in 1:num_steps
    TimeIntegrators.time_integrate!(solution, ode, t, Δt) # yⁿ⁻¹ → yⁿ
    t += Δt
end

y = TimeIntegrators.get_solution(solution)[:, 1] # the solution at the final time
```
The function `g(y, t)` and its Jacobian `dg_dy(y, t)` must be defined to represent the specific problem to be solved.

For a complete, runnable example, see
[Changing the time integration scheme](@ref LorenzChangingScheme) in the
[Lorenz Attractor](@ref) example. There, the same description of the Lorenz system is used
with the implicit midpoint rule, [`DIRK3`](@ref), and [`DIRK4`](@ref).

## [What are time integrators in `Mantis`?](@id TIwhatareTIs)
The top-level type within the `TimeIntegrators` module is the `AbstractTimeIntegrator{num_stages, num_steps}` type. 
```@docs
AbstractTimeIntegrator
```

Note that you can always obtain the number of stages and steps using the following functions.
```@docs
get_num_stages
get_num_steps
```

The `AbstractTimeIntegrator{num_stages, num_steps}` type has four concrete subtypes, each 
representing a specific class of time integrators.
```@docs
Explicit
DiagonallyImplicit
Implicit
IMEX
```

The ``A``-matrix (see above) in the GLM framework dictates whether a scheme is implicit or not.
When initialising one of the above structs, this is checked using the following function.
You can also use this to check what to expect.
```@docs
check_implicit
```

Since all schemes store the order of the scheme, you can always retrieve that information using the following getter.
```@docs
get_order
```

### [The solution objects](@id TIsolutions)
The time integrators themselves do not store the solution. 
This is instead handled by the `TimeIntegrationSolution`-object. 
```@docs
TimeIntegrationSolution
```

The `TimeIntegrationSolution` stores the information about the state of the time integration problem.
You can inspect such objects through the following getters.
```@docs
get_num_variables
get_solution
get_scheme
get_startup_scheme
get_remaining_startup_steps
```

::: details Internals: solution objects

We explain some internals related to the solution objects. 
However, this is considered an implementation detail.

Next to the information just mentioned, a `TimeIntegrationSolution` also stores the pre-allocated arrays and the solution object for the startup scheme (if present), which can be obtained with the following getters.

```@docs
get_solution_allocated
get_F_allocated
get_G_allocated
get_startup_solution
get_stage_allocated
get_temp_var
```

> [!CAUTION]
> Do not manually modify the pre-allocated arrays.
> 
> Modifying the pre-allocated arrays may lead to incorrect results or unexpected behaviour.

The above getters are internally used to access the pre-allocated arrays and to overwrite their values.
You should not need these functions unless you are extending the integrate functionality to new types.

:::

## [Adding problem-specific information](@id TIprobleminfo)
To use the `TimeIntegrators`-module, you have to specify which problem you want to solve. 
Information about the problem is collected in `TimeIntegrationOperators`. 
See [GLMs: Notation and Theory](@ref) and [GLMs: Extension to IMEX Schemes](@ref) for the notation.

Which functions you must write depends on the class of the scheme. The table below lists
them. It uses the following notation:
- ``\mathbf{f}`` and ``\mathbf{g}`` are the explicitly and implicitly treated parts of the
  right-hand side, ``\frac{d\mathbf{y}}{dt} = \mathbf{f}(\mathbf{y}, t) + \mathbf{g}(\mathbf{y}, t)``,
  see [GLMs: Extension to IMEX Schemes](@ref);
- ``\mathbf{Y}_i`` are the stage values, and ``\mathbf{F}_i = \mathbf{f}(\mathbf{Y}_i, t_i)``
  and ``\mathbf{G}_i = \mathbf{g}(\mathbf{Y}_i, t_i)`` the explicit and implicit stage
  derivatives, see [GLMs: Notation and Theory](@ref) and
  [GLMs: Extension to IMEX Schemes](@ref);
- ``\mathbf{x}`` and ``h`` are the known right-hand side and the step of the stage equation
  ``\mathbf{Y} - h\,\mathbf{g}(\mathbf{Y}, t) = \mathbf{x}``, see
  [Describing the ODE](@ref TIRKdescribe);
- ``N`` is the number of variables and ``s`` the number of stages.

| Class | Describe the ODE with | Functions to write | What they must do |
| :--- | :--- | :--- | :--- |
| [`Explicit`](@ref) | [`define_explicit_ode`](@ref) | `explicit_evaluate!(F, y, t)` | overwrite `F` with ``\mathbf{f}(\mathbf{y}, t)`` |
| [`DiagonallyImplicit`](@ref) | [`define_diagonally_implicit_ode`](@ref) | `implicit_solve!(Y, x, h, t)` (required) | overwrite `Y` (length ``N``) with the solution of ``\mathbf{Y} - h\,\mathbf{g}(\mathbf{Y}, t) = \mathbf{x}``; ``h = a_{ii}\,\Delta t`` is a number and ``t = t_i`` the stage time |
| | | `implicit_evaluate!(G, y, t)` (only for some schemes, see [Pre-implemented schemes](@ref TIschemes)) | overwrite `G` with ``\mathbf{g}(\mathbf{y}, t)`` |
| [`Implicit`](@ref) | [`define_implicit_ode`](@ref) | `implicit_solve!(Y, x, h, t)` (required) | `Y` and `x` hold all stages, ``[\mathbf{Y}_1; \dots; \mathbf{Y}_s]`` (length ``N s``); ``h = A\,\Delta t`` is an ``s \times s`` matrix and ``t`` the vector of stage times; overwrite `Y` with the solution of ``\mathbf{Y}_i - \sum_{j} h_{ij}\,\mathbf{g}(\mathbf{Y}_j, t_j) = \mathbf{x}_i``, ``i = 1, \dots, s`` |
| | | `implicit_evaluate!(G, Y, t)` (required) | overwrite `G` with ``[\mathbf{G}_1; \dots; \mathbf{G}_s]`` for the stages in `Y` and the stage times in `t` |
| [`IMEX`](@ref) | [`define_imex_ode`](@ref) | `explicit_evaluate!(F, y, t)` | as for `Explicit`, for ``\mathbf{f}`` |
| | | `implicit_solve!(Y, x, h, t)` and `implicit_evaluate!(G, y, t)` | as for `DiagonallyImplicit`, for ``\mathbf{g}`` |
```@docs
TimeIntegrationOperators
```

There are various ways in which you can construct the above object, using the following functions.

::: tip The input functions are generic

This means that within these functions, you can choose how to treat your problem. For example, you can solve a non-linear system via the Newton–Raphson method, as done in the [Lorenz Attractor](@ref) example.

:::

```@docs
define_explicit_ode
define_diagonally_implicit_ode
define_implicit_ode
define_imex_ode
```

## [Time Integration](@id TIintegration)
Now that the scheme, solution object, and the problem are all defined, we can perform the actual time integration.

### [Time Integrate](@id TIintegrate)
The integration happens by calling one of the following two methods.
```@docs
time_integrate
time_integrate!
```

::: details Internals: time integration

We explain how the time integration is performed. 
However, this is considered an implementation detail.

The integration functions from [Time Integrate](@ref TIintegrate) end up calling the following internal integrator.
This integrator function is specialised for different integrators and encodes how the time stepping is actually performed.
```@docs
_time_integrate!
```

:::

### [Initialisation](@id TIinitialisation)
All integrators must be initialised. 
For multi-stage schemes, this is often just a matter of adding the initial condition. 
For multi-step schemes, this requires a startup scheme and more computation.
To handle these different initialisation requirements, `Mantis` has a `TimeLevels` struct, as introduced in [Vos2011](@cite), to keep track of what needs to be initialised. 
Every time integrator has a `TimeLevels` struct to define what information is needed from previous steps.
```@docs
TimeLevels
```

In general, the length of the arrays in the `TimeLevels` object is required.
These lengths can be easily obtained using the following getters.
```@docs
get_num_step_values
get_num_implicit_derivatives
get_num_explicit_derivatives
```

The actual initialisation step(s) can be performed by calling the following function.
```@docs
initialise_scheme
```

::: tip Other initialisation procedures

`Mantis` does not provide an exhaustive set of initialisation procedures. 
Some GLM schemes may require a different quantity to be initialised than what the `initialise_scheme`-method provides.
If this is the case, you can always perform the initialisation manually.
See [Adding your own scheme](@ref TimeIntegratorsAddYourOwn) for the details.

:::

## [Pre-implemented schemes](@id TIschemes)
`Mantis` provides a few pre-implemented schemes for convenience. 
The table below summarises their properties. The columns mean:
- **Class**: the type of the scheme: [`Explicit`](@ref), [`DiagonallyImplicit`](@ref),
  [`Implicit`](@ref), or [`IMEX`](@ref). Depending on the type of scheme, different
  functions need to be implemented to describe the ODE, see
  [Adding problem-specific information](@ref TIprobleminfo).
- **Stages**: the number of stages ``s``, see [`get_num_stages`](@ref).
- **Order**: the order of accuracy, see [`get_order`](@ref).
- **Start-up scheme**: whether the scheme needs values from previous time steps. If so, it
  must be initialised with a single-step start-up scheme,
  `initialise_scheme(y₀, scheme, startup_scheme)`, see [`initialise_scheme`](@ref).
- **`implicit_evaluate!` needed**: whether the scheme calls the function that evaluates the
  implicit part ``\mathbf{g}``, so that it must be given when describing the ODE. Schemes
  with a zero on the diagonal of ``A`` (``A^{IM}`` for IMEX schemes) call it in *every
  step*, because ``\mathbf{G}_i`` cannot be recovered from the stage equation (see
  [Describing the ODE](@ref TIRKdescribe)). Schemes that store implicit stage derivatives
  of previous steps call it during the *start-up*. Fully implicit schemes always require
  it. For explicit schemes it does not apply.

| Scheme | Class | Stages | Order | Start-up scheme | `implicit_evaluate!` needed |
| :--- | :--- | :---: | :---: | :---: | :---: |
| [`FORWARD_EULER`](@ref) | [`Explicit`](@ref) | 1 | 1 | no | — |
| [`EXPLICIT_MIDPOINT`](@ref) | [`Explicit`](@ref) | 2 | 2 | no | — |
| [`HEUN2`](@ref) | [`Explicit`](@ref) | 2 | 2 | no | — |
| [`RALSTON2`](@ref) | [`Explicit`](@ref) | 2 | 2 | no | — |
| [`HEUN3`](@ref) | [`Explicit`](@ref) | 3 | 3 | no | — |
| [`RK3`](@ref) | [`Explicit`](@ref) | 3 | 3 | no | — |
| [`RALSTON3`](@ref) | [`Explicit`](@ref) | 3 | 3 | no | — |
| [`VDHW3`](@ref) | [`Explicit`](@ref) | 3 | 3 | no | — |
| [`SSPRK3`](@ref) | [`Explicit`](@ref) | 3 | 3 | no | — |
| [`RK4`](@ref) | [`Explicit`](@ref) | 4 | 4 | no | — |
| [`RK4_3_8`](@ref) | [`Explicit`](@ref) | 4 | 4 | no | — |
| [`RALSTON4`](@ref) | [`Explicit`](@ref) | 4 | 4 | no | — |
| [`BACKWARD_EULER`](@ref) | [`DiagonallyImplicit`](@ref) | 1 | 1 | no | no |
| [`RADAU_IA_1`](@ref) | [`DiagonallyImplicit`](@ref) | 1 | 1 | no | no |
| [`IMPLICIT_MIDPOINT`](@ref) | [`DiagonallyImplicit`](@ref) | 1 | 2 | no | no |
| [`CRANK_NICOLSON`](@ref) | [`DiagonallyImplicit`](@ref) | 2 | 2 | no | every step |
| [`DIRK2`](@ref) | [`DiagonallyImplicit`](@ref) | 2 | 2 | no | no |
| [`DIRK3`](@ref) | [`DiagonallyImplicit`](@ref) | 2 | 3 | no | no |
| [`ESDIRK32`](@ref) | [`DiagonallyImplicit`](@ref) | 4 | 3 | no | every step |
| [`DIRK4`](@ref) | [`DiagonallyImplicit`](@ref) | 3 | 4 | no | no |
| [`RADAU_IA_3`](@ref) | [`Implicit`](@ref) | 2 | 3 | no | every step |
| [`GAUSS_LEGENDRE_4`](@ref) | [`Implicit`](@ref) | 2 | 4 | no | every step |
| [`GAUSS_LEGENDRE_6`](@ref) | [`Implicit`](@ref) | 3 | 6 | no | every step |
| [`AB1`](@ref) | [`Explicit`](@ref) | 1 | 1 | no | — |
| [`AB2`](@ref) | [`Explicit`](@ref) | 1 | 2 | yes | — |
| [`AB3`](@ref) | [`Explicit`](@ref) | 1 | 3 | yes | — |
| [`AB4`](@ref) | [`Explicit`](@ref) | 1 | 4 | yes | — |
| [`AM0`](@ref) | [`DiagonallyImplicit`](@ref) | 1 | 1 | no | no |
| [`AM1`](@ref) | [`DiagonallyImplicit`](@ref) | 1 | 2 | yes¹ | start-up |
| [`AM2`](@ref) | [`DiagonallyImplicit`](@ref) | 1 | 3 | yes | start-up |
| [`AM3`](@ref) | [`DiagonallyImplicit`](@ref) | 1 | 4 | yes | start-up |
| [`AM4`](@ref) | [`DiagonallyImplicit`](@ref) | 1 | 5 | yes | start-up |
| [`BDF1`](@ref) | [`DiagonallyImplicit`](@ref) | 1 | 1 | no | no |
| [`BDF2`](@ref) | [`DiagonallyImplicit`](@ref) | 1 | 2 | yes | no |
| [`BDF3`](@ref) | [`DiagonallyImplicit`](@ref) | 1 | 3 | yes | no |
| [`BDF4`](@ref) | [`DiagonallyImplicit`](@ref) | 1 | 4 | yes | no |
| [`BACKWARD_FORWARD_EULER`](@ref) | [`IMEX`](@ref) | 1 | 1 | yes¹ | no² |
| [`MIDPOINT_IMEX`](@ref) | [`IMEX`](@ref) | 2 | 2 | no | every step |
| [`RK3_IMEX`](@ref) | [`IMEX`](@ref) | 3 | 3 | no | every step |
| [`IMEX331`](@ref) | [`IMEX`](@ref) | 3 | 3 | no | every step |
| [`CNAB2`](@ref) | [`IMEX`](@ref) | 1 | 2 | yes | start-up |
| [`SSSS2`](@ref) | [`IMEX`](@ref) | 1 | 2 | yes | no² |

¹ `initialise_scheme(y₀, scheme)` without a start-up scheme is accepted for this scheme, but
it then starts from a zero stage derivative, which reduces the accuracy. Use a start-up
scheme.

² The scheme itself does not call `implicit_evaluate!`, but every single-step IMEX scheme
available as a start-up scheme does.

The schemes and their references are documented below.

::: details Pre-implemented explicit integrators in the Runge-Kutta family.
```@docs
FORWARD_EULER
EXPLICIT_MIDPOINT
HEUN2
RALSTON2
HEUN3
RK3
RALSTON3
VDHW3
SSPRK3
RK4
RK4_3_8
RALSTON4
```
:::

::: details Pre-implemented (diagonally) implicit integrators in the Runge-Kutta family.
```@docs
BACKWARD_EULER
RADAU_IA_1
IMPLICIT_MIDPOINT
CRANK_NICOLSON
DIRK2
DIRK3
ESDIRK32
RADAU_IA_3
DIRK4
GAUSS_LEGENDRE_4
GAUSS_LEGENDRE_6
```
:::

::: details Pre-implemented explicit multi-step integrators.
```@docs
AB1
AB2
AB3
AB4
```
:::

::: details Pre-implemented (diagonally) implicit multi-step integrators.
```@docs
AM0
AM1
AM2
AM3
AM4
BDF1
BDF2
BDF3
BDF4
```
:::

::: details Pre-implemented IMEX integrators.
```@docs
BACKWARD_FORWARD_EULER
MIDPOINT_IMEX
RK3_IMEX
IMEX331
CNAB2
SSSS2
```
:::

You can, of course, always initialise a new scheme yourself (see the concrete types in [this section](@ref TIwhatareTIs) or [Adding your own scheme](@ref TimeIntegratorsAddYourOwn)).

Next to the pre-implemented schemes, `Mantis` also provides the following convenience function to take a Butcher-Tableau and turn it into a GLM-based time integrator.
```@docs
butcher_tableau_to_glm
```

## [Adding your own scheme](@id TimeIntegratorsAddYourOwn)
As an example of how to add your own time integrator, we look at how to implement an Almost Runge-Kutta (ARK) scheme.
We use a specific scheme introduced in [Rattenbury2005](@cite).

This scheme requires a specialised initialisation, since it needs an estimate of the second derivative which is not accounted for in the available initialisations. 
As a result, this scheme is not part of Mantis.

::: details Example: solving a simple ODE with an ARK scheme.

Consider the ODE:
```math
\frac{dy}{dt} = \lambda y,\quad  y(t=0) = 1.0
```
which has exact solution 
```math
y(t) = \exp(\lambda t)\;.
```
We can encode this in code as
```@example arkexample
using Mantis
import StaticArrays

const lambda = -4
const t_final = 1

y_0 = 1.0
function exact_sol(t)
    return exp(lambda * t)
end

function test_ode_explicit_func!(output, yn, t)
    for n in eachindex(output)
        output[n] = lambda * yn[n]
    end
    return nothing
end
test_ode_explicit = TimeIntegrators.define_explicit_ode(test_ode_explicit_func!)
```
:::

The ARK3 scheme that we use here has a known GLM-representation (see [Rattenbury2005](@cite), page 50). 
This method, however, requires its own initialisation, see [Rattenbury2005](@cite), pages 37-38. 
This initialisation, can be easily implemented as shown below. 
Note that the `TimeLevels` struct has more entries for the explicit forcing step. 
No other changes are required. 
```@example arkexample
const ARK3 = TimeIntegrators.Explicit(
    StaticArrays.SMatrix{3, 3}(0.0, 1/2, 0.0, 0.0, 0.0, 3/4, 0.0, 0.0, 0.0), # A
    StaticArrays.SMatrix{3, 3}(0.0, 0.0, 3.0, 3/4, 0.0, -3.0, 0.0, 1.0, 2.0), # B
    StaticArrays.SMatrix{3, 3}(1.0, 1.0, 1.0, 1/3, 1/6, 1/4, 1/18, 1/18, 0.0), # U
    StaticArrays.SMatrix{3, 3}(1.0, 0.0, 0.0, 1/4, 0, -2.0, 0.0, 0.0, 0.0), # V
    StaticArrays.SVector(1 / 3, 2 / 3, 1.0),
    TimeIntegrators.TimeLevels(
        [0], # y
        Int[], # Δt G
        [0, 1],  # Δt F and Δt^2 F'
    ),
    3,
)

dt = 0.1 
yn = zeros(Float64, 1, 3)
yn[:, 1] .= [y_0]
yn[:, 2] .= lambda .* [y_0] .* dt
yn[:, 3] .= lambda^2 .* [y_0] .* dt^2
y_n = TimeIntegrators.TimeIntegrationSolution(yn, ARK3, nothing, 0)

for t in 0.0:dt:(t_final - dt)
    TimeIntegrators.time_integrate!(y_n, test_ode_explicit, t, dt)
end
```
