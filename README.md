```text
            o
           /|\          ____    ____   ___________   ____
          / | \        /  /|   /  /|  /         /|  /  /|
         /  |  o      #### |  #### | ########### / #### |
        /   | /|\     #### |  #### | ###########/  #### |          ____   ____
       /    |/ | \    #### |  #### | ###########   #### |         /  / \ /  /
      o-----o  |  o   #### |  #### | ####/    /|   #### |        ####   ####
     /|    /|\ | /    #### |  #### | ######### /   #### |         #### ####
    / |   / | \|/     #### /__#### / #########/    #### /______   ####### \
   /  |  /  |  o      ####/   ####/  #########     ####/      /|    #####   \
  /   | /   | /       ############   #### /        ########### /   #######   \
 /    |/    |/         ##########    ####/         ###########/   #### #### /
o-----o-----o           ########     ####          ###########   ####   ####

o------------------------- An experimental proposal -------------------------o
```

UFLx core is a minimal language for writing (finite element) variational forms.
It is a potential successor to UFL, the language used by FEniCSx and Firedrake.

[UFLx core specification](https://fenics.github.io/uflx/language/) ·
[UFL](https://github.com/fenics/ufl) · [FEniCS](https://fenicsproject.org) ·
[Firedrake](https://firedrakeproject.org).

This repository contains an alpha implementation of the core language,
finite element discretisation and symbolic extensions.

The final design, if accepted, will be reimplemented in a structured way at
[UFLx](https://github.com/fenics/uflx).

## Installation

With Python 3.14 or later, run

```bash
git clone https://github.com/jhale/uflx-prototype.git
cd uflx-prototype
python -m pip install -e .
python examples/poisson.py
```

### Building the documentation

From the repository root, install the documentation dependencies and build the
HTML pages with Sphinx.

```bash
python -m pip install -e '.[docs]'
python -m sphinx -W -b html -c docs -d build/doctrees . build/docs
```

## Headline features

- A strict language ruleset that leads to:
    - nearly zero boiler-plate code,
    - node identity determined by the node type and its construction arguments
      up to renaming of bound variables,
    - automatic, robust and deterministic object hashing,
    - native Python pickling of graphs,
    - no simplification on construction - the users full intent is kept in the
      first graph.
- Language features for defining arbitrarily complex topological and geometric
  configurations of cells.
- Unified constructs and rules for restriction and integration of functions on
  entities of any dimension or co-dimension.
- A single algebra system for all expressions, including forms and zeroes.
- Explicit index/tensor notation with a direct mapping to modern tensor
  contraction engines.
- Minimal use of operator overloading `+` `@` etc., except in universally
  well-understood algebraic settings.
- Explicit argument binding for form construction. In `e = conjugate(v) * u`,
  the complex scalar functions `v` and `u` are both free.
  `a = form(e, conjugate(v), u)` binds them as arguments, declaring
  antilinearity in `v` and linearity in `u`. For a function `w` in the same
  space as `u`, `partial(a, _, w)` leaves the slot for `v` open. Import
  `Placeholder as _` from `functools`.
- In both `form` and `partial`, each positional argument after the first
  represents one slot. `form(e, v, q)` declares two slots. `form(e, (v, q))`
  declares one mixed slot and `partial(a, (w, r))` supplies it.
  Omitted trailing slots stay open. Use `expand_applications` to substitute
  supplied arguments into explicit forms.
- Index binders follow the same positional convention. Write
  `index_sum(A[i, i], i)` for a trace.
  Use `component_tensor(A[i, j], j, i)` to transpose a matrix.
- A single directional derivative system, covering variational calculus on
  forms, coupled problems, scalar parameter derivatives, vector/tensor
  derivatives, symmetry, complex derivatives, and shape calculus.
  `directional_derivative(e, u, h)` differentiates along `h` at `u`.
  To evaluate elsewhere, write `directional_derivative(e, u, h, at=a)`.
- Support for scalar and tensor-valued global or restricted constants, and
  differentiating with respect to them.
- An implementation of more advanced functional analysis concepts such as
  duality, multi-linear maps (operators), and conjugates.
- `uflx.algorithms` provides five graph operations. Use `walk` and `analyse`
  for inspection, and `top_down`, `bottom_up` and `rewrite` for transformations.
  `uflx.binding` handles free names, opening scopes and substitution.
  Bound variables and indices use anonymous slots. Compare expressions
  up to renaming of bound variables with `is`.
- `uflx.passes.lower` produces the [core normal
  form](https://fenics.github.io/uflx/language/evaluation/#the-core-normal-form)
  without optional algebraic rewrites. `uflx.optimisation.lower_optimised`
  also optimises physical expressions before pullback and reference expressions
  after expansion. It assumes finite, defined operands and nonzero divisors
  and can change floating-point rounding.
- A clear policy on language extensions, from simple passes through to full
  language extensions. External operators and a complex derivative helper is
  currently implemented as language extensions.

## Examples

[Poisson on a triangle](examples/poisson.py) follows the stiffness matrix
and load vector from physical integrals to tabulated reference expressions.
See also [mixed spaces](examples/continuous_mixed_poisson.py),
[interior facets](examples/continuous_dg_poisson.py) and
[sum factorisation](examples/sum_factorisation.py).

The retired JAX compiler and its dependent examples are in [defunct/](defunct/).

## Implementation

- `uflx` implements the full core language specification and lowers expressions
  to the representation a typical downstream form compiler can consume. [Core
  normal
  form](https://fenics.github.io/uflx/language/evaluation/#the-core-normal-form)
- `uflx_basix` supplies finite elements, basis tabulations and oriented
  reference facet maps. [Basix](https://github.com/fenics/basix)
- `uflx_dolfinx` exposes DOLFINx functions, constants and spaces to UFLx.
- `uflx_extensions` provides explicit quadrature, array literals, complex
  differentiation and external operators.

## Filing issues

Open an issue in this repository with the smallest example you can give.

In-scope:

- For an interpreter issue, include a minimal working example and the
  commit you tested (`git rev-parse --short HEAD`). Give the result you
  expected and why, alongside the value or traceback you received.
- For a specification issue, write down the mathematical expression and point
  to the rule that seems ambiguous, contradictory or missing. If two readings
  give different answers, show both. [UFLx core
  specification](https://fenics.github.io/uflx/language/).
- Naming and vocabulary suggestions are encouraged.
- Issues related to API consistency and granularity.
- Discussions on language design with respect to its efficient and easy
  translation to languages used by form compilers (MLIR, JAX, C/C++ etc.).

Out-of-scope:

- No pull requests. File an issue, we then modify the language specification,
  if needed, and then we can implement the change together.
- Issues related to the compilers performance.
- Algorithms related to transformations for generating optimised form compiler
  output.
- Requests to add 'trivial' features (e.g. more elementary functions, pretty
  differential calculus constructions).


## Statistics

Measured on 23 December 2026 at commit `3d4e12bb1b` using Radon 6.0.1 on the
five Python packages under `src/`.

### Lines of code

| Package | Source lines |
|---|---:|
| uflx | 5,616 |
| uflx_basix | 933 |
| uflx_dolfinx | 297 |
| uflx_extensions | 766 |
| uflx_jax_compiler | 1,809 |
| Total | 9,421 |

### Complexity

Radon measures the cyclomatic complexity of Python code. 

The distribution counts functions and methods, including nested definitions,
and skips ellipsis-only stubs.

Functions with cyclomatic complexity above 15 should be carefully considered.

Note that `uflx_jax_compiler` makes heavy use of `match` when tracing, which
unfairly scores its cyclomatic complexity.

| Radon score | uflx | uflx_basix | uflx_dolfinx | uflx_extensions | uflx_jax_compiler | Total | Distribution |
|---|---:|---:|---:|---:|---:|---:|:---|
| 1–5 | 460 | 61 | 20 | 45 | 95 | 681 | <img src="docs/complexity-bar.svg" width="341" height="10" alt=""> |
| 6–10 | 50 | 8 | 2 | 10 | 26 | 96 | <img src="docs/complexity-bar.svg" width="48" height="10" alt=""> |
| 11–15 | 17 | 2 | 0 | 6 | 5 | 30 | <img src="docs/complexity-bar.svg" width="15" height="10" alt=""> |
| 16–20 | 5 | 1 | 1 | 0 | 6 | 13 | <img src="docs/complexity-bar.svg" width="7" height="10" alt=""> |
| 21–40 | 4 | 1 | 0 | 0 | 0 | 5 | <img src="docs/complexity-bar.svg" width="3" height="10" alt=""> |
| 41+ | 0 | 0 | 0 | 0 | 1 | 1 | <img src="docs/complexity-bar.svg" width="1" height="10" alt=""> |
| Total | 536 | 73 | 23 | 61 | 133 | 826 |  |

## LLM statement

I used OpenAI Astra 6.1, OpenAI Astra 6.2, and Claude Opus 5.5.

- `uflx` has been built carefully and most of the code has been reviewed,
  edited, and adjusted by hand. The majority of the complexity is in
  `uflx._src.algorithms`. `uflx._src.rules` and `uflx._src.passes` are pretty easy to follow,
  unlike the core language specification description.
- `uflx_basix` is LLM-generated, with some manual work done to get
  `interpolate` implemented elegantly. 
- `uflx_jax_compiler` is LLM-generated with some passes to get the API looking
  'JAX-like' and some basic performance work (vectorisation, precomputed basis
  data, reference tensors, tensor contractions, hoisting of constant terms).
- The tests. Don't look at the tests - there are lots of them, some of them are
  good, a lot are probably noise. None of them are written in a consistent or
  good style.

## License

This project is licensed under the [MIT License](LICENSE).
