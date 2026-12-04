````@raw html
---
# https://vitepress.dev/reference/default-theme-home-page
layout: home

hero:
  name: Mantis
  text: 
  tagline: High-order, structure-preserving finite element methods written in Julia.
  image:
    src: logo.svg
    alt: Mantis logo
  actions:
    - theme: brand
      text: Getting Started
      link: /GettingStarted
    - theme: alt
      text: View on Github
      link: https://github.com/MantisFEM/Mantis.jl
    - theme: alt
      text: Examples
      link: /Examples/Introduction
---
````

This package is designed based on the Finite Element Exterior Calculus (FEEC) framework
[Arnold2006](@cite), which provides a rigorous foundation for designing structure-preserving
discretisations for partial differential equations (PDEs). Notable examples include PDEs
arising in electromagnetism, fluid flows, and elasticity. Such discretisations require
finite element spaces which discretise the Hilbert complexes associated to the PDEs, such as
the de Rham complex for Maxwell's equations.

One of the main goals of `Mantis` is giving researchers a tool with which they can test
novel numerical methods using the natural language of FEEC: differential forms.
To that end, `Mantis` provides users with a flexible, extensible environment where they can
focus on the novelty of their approach, while letting the abstractions in the codebase take
care of the rest.

An important part of the flexibility we provide comes from the ease of enlarging the class
of discrete function spaces we support.
We do this by expressing (almost) every function space in terms of a canonical basis that is
linearly combined at every element.
This makes defining new spaces that fit-in with the rest of the code relatively quick and
simple.
Out of the box, `Mantis` supports classical piecewise polynomial spaces; high-regularity
spaces, such as the ones used in isogeometric analysis; non-polynomial spaces, for instance
trigonometric, exponential, and Tchebycheffian B-splines. Moreover, all of these can be
adaptively refined with a hierarchical construction.

For more information, we encourage you to read about the design of `Mantis`
[here](@ref DesignIntroduction).

## Installation

`Mantis` is a registered Julia package, so you can install it as usual. After entering the
Julia REPL, run
```julia
import Pkg

Pkg.add("Mantis")
```
More information on Julia's package and environment management can be found [here](https://docs.julialang.org/en/v1/stdlib/Pkg/).

## Examples

A collection of examples on how `Mantis` is used can be found in the
[Examples Overview](@ref) section of the documentation.
We recommend starting with the [Hodge Laplacian](@ref) example.

## Community Guidelines

We welcome all well-intended feedback, questions, or contributions. 
Take a look [here](@ref "Getting Help") on how you can get in touch.

## LICENSE

`Mantis` is free, open-source, and available under the
[EUPL v. 1.2 license](https://github.com/MantisFEM/Mantis.jl/blob/main/LICENSE).

## References on this page

```@bibliography
Pages = ["index.md"]
Canonical = false
```
