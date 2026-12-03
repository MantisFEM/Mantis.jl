<div align="center">

<img src="docs/src/assets/logo.svg" alt="Mantis logo" width="300">

# **Mantis**

High-order, structure-preserving finite element methods written in Julia.

[![docs:stable](https://img.shields.io/badge/docs-stable-purple)](https://mantisfem.github.io/Mantis.jl/stable/)
[![docs:dev](https://img.shields.io/badge/docs-dev-purple)](https://mantisfem.github.io/Mantis.jl/dev/)
[![Build Status](https://github.com/MantisFEM/Mantis.jl/actions/workflows/CIlts.yml/badge.svg?branch=main)](https://github.com/MantisFEM/Mantis.jl/actions/workflows/CIlts.yml?query=branch%3Amain)
[![Build Status](https://github.com/MantisFEM/Mantis.jl/actions/workflows/CIv1withcov.yml/badge.svg?branch=main)](https://github.com/MantisFEM/Mantis.jl/actions/workflows/CIv1withcov.yml?query=branch%3Amain)
[![Build Status](https://github.com/MantisFEM/Mantis.jl/actions/workflows/CIpre.yml/badge.svg?branch=main)](https://github.com/MantisFEM/Mantis.jl/actions/workflows/CIpre.yml?query=branch%3Amain)
[![codecov](https://codecov.io/gh/MantisFEM/Mantis.jl/graph/badge.svg?token=ZWA3YV3IB6)](https://codecov.io/gh/MantisFEM/Mantis.jl)
[![Code Style: Blue](https://img.shields.io/badge/code%20style-blue-4495d1.svg)](https://github.com/JuliaDiff/BlueStyle)

</div>

## Introduction

This package is designed based on the Finite Element Exterior Calculus (FEEC) framework,
which provides a rigorous foundation for designing structure-preserving discretisations for
partial differential equations (PDEs).
Notable examples include PDEs arising in electromagnetism, fluid flow, and elasticity.
Such discretisations require finite element spaces which discretise the Hilbert complexes
associated to the PDEs, such as the de Rham complex for Maxwell's equations.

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
[here](https://mantisfem.github.io/Mantis.jl/stable/Design/DesignIntroduction).

## Installation

`Mantis` is a registered Julia package, so you can install it as usual. After entering the
Julia REPL, run
```julia
import Pkg

Pkg.add("Mantis")
```
More information on Julia's package and environment management can be found [here](https://docs.julialang.org/en/v1/stdlib/Pkg/).

## Examples

A collection of examples on how `Mantis` is used can be found in the [Examples
Overview](https://mantisfem.github.io/Mantis.jl/stable/Examples/Introduction) section of the
documentation.
We recommend starting with the [Hodge
Laplacian](https://mantisfem.github.io/Mantis.jl/stable/Examples/HodgeLaplacian#Hodge-Laplacian)
example.

## Documentation

You can find the documentation for the latest stable release
[here](https://mantisfem.github.io/Mantis.jl/stable/).

## Community Guidelines

We welcome all well-intended feedback, questions, or contributions. 
Take a look [here](https://mantisfem.github.io/Mantis.jl/stable/Support/GettingHelp) on how
you can get in touch.

## Current Maintainers

`Mantis` is currently maintained by
- Diogo C. Cabanas,
- Joey Dekker,
- Artur Palha,
- Deepesh Toshniwal.

## Creators

The `Mantis` package was created by
- Diogo C. Cabanas,
- Joey Dekker,
- Artur Palha,
- Deepesh Toshniwal,

from TU Delft's Institute of Applied Mathematics (DIAM).

## LICENSE

`Mantis` is free, open-source, and available under the
[EUPL v. 1.2 license](https://github.com/MantisFEM/Mantis.jl/blob/main/LICENSE).
