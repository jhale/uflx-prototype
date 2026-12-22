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

This repository contains an alpha version of the core language and a basic JAX
tracer/compiler. The implementation is feature complete with respect to the
specification. The five packages under `src/` contain about 9,300 Python source lines,
excluding tests.

The final design, if accepted, will be reimplemented in a structured way at
[UFLx](https://github.com/fenics/uflx).

## Installation

With Python 3.11 or later, run

```bash
git clone https://github.com/jhale/uflx-prototype.git
cd uflx-prototype
python -m pip install -e .
python examples/poisson.py
```

### Building the LLVM/MLIR tools

This builds the MLIR tools for EmitC with the NVIDIA and AMD code generators.
For GPU binaries, CUDA supplies `ptxas` to assemble NVIDIA PTX, and ROCm
supplies `ld.lld` to link AMD GPU code objects.

You need CMake, Ninja, a C++ toolchain and an LLVM 23 or newer source checkout.
Open a shell at the root of your LLVM checkout (the directory containing
`llvm/CMakeLists.txt`). The commands below create build and installation
directories under that checkout. Edit the first two lines to use other locations.

```sh
build_dir="$PWD/build/uflx"
install_dir="$PWD/build/uflx-install"
cmake -S llvm -B "$build_dir" -G Ninja \
  -DCMAKE_BUILD_TYPE=MinSizeRel \
  -DCMAKE_INSTALL_PREFIX="$install_dir" \
  -DLLVM_ENABLE_PROJECTS=mlir \
  -DLLVM_TARGETS_TO_BUILD='NVPTX;AMDGPU' \
  -DLLVM_DISTRIBUTION_COMPONENTS='mlir-opt;mlir-translate' \
  -DLLVM_INCLUDE_TESTS=OFF -DLLVM_INCLUDE_EXAMPLES=OFF \
  -DLLVM_INCLUDE_BENCHMARKS=OFF -DLLVM_INCLUDE_DOCS=OFF \
  -DLLVM_ENABLE_ZLIB=OFF -DLLVM_ENABLE_ZSTD=OFF -DLLVM_ENABLE_LIBXML2=OFF
cmake --build "$build_dir" --target install-distribution-stripped --parallel 8
```

In the same shell, activate your UFLx Python environment, add the LLVM tools to
your path and check their versions.

```sh
export PATH="$install_dir/bin:$PATH"
mlir-opt --version
mlir-translate --version
```

On Apple Silicon, a tar archive of the two stripped LLVM 24 executables
compressed to 34.2 MiB with bzip2.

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
    - node identity determined entirely by the node type and its construction
      arguments,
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
  `a = form(e, (conjugate(v), u))` binds them as arguments, declaring
  antilinearity in `v` and linearity in `u`. For a function `w` in the same
  space as `u`, `partial(a, {u: w})` leaves an antilinear form in `v`.
- Mixed forms can bind a nested tuple such as `((velocity, pressure), control)`
  as one argument. There is no separate mixed space to construct.
- A single directional derivative system, covering variational calculus on
  forms, coupled problems, scalar parameter derivatives, vector/tensor
  derivatives, symmetry, complex derivatives, and shape calculus.
- Support for scalar and tensor-valued global or restricted constants, and
  differentiating with respect to them.
- An implementation of more advanced functional analysis concepts such as
  duality, multi-linear maps (operators), and conjugates.
- Lambda-calculus inspired features for bound objects, including full (`apply`)
  and partial (`partial`) application, and rebinding (`rebind`).
- `uflx.algorithms` provides four graph operations. Use `walk` and `analyse`
  for inspection, and `bottom_up` and `rewrite` for transformations.
  `uflx.binding` handles free names, substitution and alpha equivalence.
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

### Form language focused

- [Poisson on a triangle](examples/poisson.py) builds the cell stiffness matrix
  and load vector for Poisson’s equation with a unit source.
- [Mixed Poisson](examples/mixed_poisson.py) couples a Raviart–Thomas flux with
  a discontinuous scalar on a curved triangle.
- [Tensor-product mass on a physical prism](examples/tensor_product_cell.py)
  pulls the RT–DG mass integrand back to a triangle times an interval and
  applies a separate quadrature rule on each factor.
- [Q4 mass on a physical quadrilateral](examples/sum_factorisation.py)
  pulls the mass integrand back to the reference square and integrates it
  with the varying area factor using one quadrature index per direction.
- [Discontinuous Galerkin Poisson](examples/dg_poisson.py) generates nine cell
  and facet kernels for a mesh with differing cell types and geometric maps.
- [A scalar unknown on the mesh skeleton](examples/skeleton.py) couples a P1
  triangle field to an independent P1 field on an assembler-selected edge.
- [Diffusion at a Y-junction](examples/branching.py) couples three interval
  traces to one point unknown and checks conservation of outward flux.
- [Surface H(curl) mass matrix](examples/surface_hcurl.py) assembles Nédélec
  edge degrees of freedom across a fold in three dimensions.
- [PDE-constrained optimisation](examples/pde_constrained.py) differentiates a
  reaction–diffusion Lagrangian to build tangent, adjoint and Hessian forms.
- [Durán–Liberman shear reduction](examples/duran_liberman.py) interpolates the
  rotation from vector-valued $H^1$ to $H(curl)$ to assemble the mixed
  Reissner–Mindlin shear stiffness matrix on a triangle.

### Compiler focused

- [Expression at reference points](examples/expression_at_points.py) evaluates a squared
  P1 field at fixed points, and then at points supplied at runtime.
- [Runtime quadrature](examples/runtime_quadrature.py) builds a P2 Poisson
  stiffness kernel that can accept runtime quadrature and basis evaluations.
- [Mixed-precision Poisson](examples/poisson_bfloat16.py) assembles a P2
  stiffness matrix on a triangle using BF16 storage and FP32 accumulation.
- [Precomputed geometry](examples/precomputed_geometry.py) extracts symbolic
  geometry terms from the Poisson integral, evaluates them at quadrature points
  and separately assembles a curved triangle's stiffness matrix in one
  JIT-compiled function.
- [Poisson to C pipeline](examples/poisson_emitc.py) JAX's StableHLO is lowered
  to MLIR dialects, which are then lowered to C (C99) using EmitC. Requires
  `mlir-opt` and `mlir-translate` from LLVM 23 or newer. See the [tool
  installation instructions](#building-the-llvmmlir-tools).
- [External operator](examples/external_operator.py) uses a user-defined square
  in a residual. UFLx differentiates the residual, and then JAX supplies the
  square’s vector-transpose Jacobian (adjoint) and Jacobian vector (tangent)
  actions. The example emits the complete tangent kernel as C.
- [Poisson with DOLFINx](examples/poisson_dolfinx.py) compiles the emitted C
  stiffness and load kernels with CFFI and assembles them with DOLFINx.

### Hello world - Poisson on a triangle

The quadratic basis functions and quadrature are defined on the reference
triangle. At runtime, the three vertices passed to the kernels determine the
physical triangle.

```python
import basix
import jax
import numpy as np

from uflx.calculus import gradient, integral
from uflx.forms import form, function
from uflx.geometry import create_mesh, euclidean_space
from uflx.passes import lower
from uflx_basix.cells import create_topology
from uflx_basix.spaces import function_space, tensor_product
from uflx_extensions.quadrature import apply_quadrature
from uflx_jax_compiler.interpreter import trace

# A linear (P1) coordinate map places the reference triangle in the physical plane.
triangle = basix.CellType.triangle
topology = create_topology(triangle)

p1 = basix.create_element(basix.ElementFamily.P, triangle, 1)
plane = euclidean_space((2,))
V1 = function_space(topology, p1)
X = tensor_product(V1, plane)
x = function(X, "x")
mesh = create_mesh(x, plane)

# Declare the quadratic (P2) test and trial fields on the physical triangle.
p2 = basix.create_element(basix.ElementFamily.P, triangle, 2)
V = function_space(mesh, p2)
u, v = function(V, "u"), function(V, "v")

# Map the stiffness and load integrals to the reference triangle.
stiffness_integral = lower(integral(gradient(u, mesh) @ gradient(v, mesh), mesh))
load_integral = lower(integral(v, mesh))

rule = basix.make_quadrature(triangle, degree=2)
points, weights = rule

# Fix the load rule on the reference integral.
L = form(apply_quadrature(load_integral, points, weights), (v,))
load = jax.jit(trace(L, x))

a = form(apply_quadrature(stiffness_integral, points, weights), (v, u))
stiffness = jax.jit(trace(a, x))

vertices = np.array([(1.0, 1.0), (4.0, 2.0), (2.0, 5.0)])
b = load(vertices)
A = stiffness(vertices)

print("Cell load vector", b)
print("Cell stiffness matrix", A)
```

The six entries of the load vector sum to the area of this triangle, 5.5,
and the stiffness matrix is symmetric and 6 × 6. The same kernels can be
called with new vertex coordinates to evaluate another triangle.

## Implementation

- `uflx` implements the full core language specification and lowers expressions
  to the representation a typical downstream form compiler can consume. [Core
  normal
  form](https://fenics.github.io/uflx/language/evaluation/#the-core-normal-form)
- `uflx_basix` supplies finite elements, basis tabulations and oriented
  reference facet maps. [Basix](https://github.com/fenics/basix)
- `uflx_jax_compiler` traces UFLx forms to JAX callables for JIT compilation,
  differentiation and export. The UFCx cell compiler exports the
  traced kernel as StableHLO, uses stock MLIR passes to lower it to Linalg
  and loops, and emits C99 through EmitC. DOLFINx uses this path for cell assembly.
- `uflx_extensions` provides explicit quadrature, array literals, complex
  differentiation and external operators.

### Finding a graph operation

The public modules for graph operations import their implementations
from matching folders under `src/uflx/_src`.

- `algorithms/` handles graph traversal. Start with `traversal.py` for
  `walk`, `analyse` and `bottom_up`, or `rewriting.py` for `rewrite`.
  The dependency scheduler in `scheduler.py` works with any hashable keys.
- `binding/` tracks which names are in scope, finds free occurrences,
  substitutes expressions and compares expressions up to renaming of
  bound variables.
- `passes/` applies the language rules and lowers expressions.
  Forward and reverse differentiation share the geometry preparation
  code in `_src/derivative_geometry.py`.
- `optimisation/` contains optional algebraic rewrites, tensor contractions
  and the optimised lowering sequence.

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

Measured on 14 December 2026 at commit `8811fc72cd` using Radon 6.0.1 on the
five Python packages under `src/`.

### Lines of code

| Package | Source lines |
|---|---:|
| uflx | 5,543 |
| uflx_basix | 925 |
| uflx_dolfinx | 296 |
| uflx_extensions | 726 |
| uflx_jax_compiler | 1,769 |
| Total | 9,259 |

### Complexity

Radon measures the cyclomatic complexity of Python code. 

The distribution counts functions and methods, including nested definitions,
and skips ellipsis-only stubs.

Functions with cyclomatic complexity above 15 should be carefully considered.

Note that `uflx_jax_compiler` makes heavy use of `match` when tracing, which
unfairly scores its cyclomatic complexity.

| Radon score | uflx | uflx_basix | uflx_dolfinx | uflx_extensions | uflx_jax_compiler | Total | Distribution |
|---|---:|---:|---:|---:|---:|---:|:---|
| 1–5 | 467 | 63 | 20 | 44 | 94 | 688 | <img src="docs/complexity-bar.svg" width="344" height="10" alt=""> |
| 6–10 | 45 | 6 | 2 | 11 | 24 | 88 | <img src="docs/complexity-bar.svg" width="44" height="10" alt=""> |
| 11–15 | 19 | 2 | 0 | 4 | 7 | 32 | <img src="docs/complexity-bar.svg" width="16" height="10" alt=""> |
| 16–20 | 6 | 1 | 1 | 0 | 5 | 13 | <img src="docs/complexity-bar.svg" width="7" height="10" alt=""> |
| 21–40 | 2 | 1 | 0 | 0 | 0 | 3 | <img src="docs/complexity-bar.svg" width="2" height="10" alt=""> |
| 41+ | 0 | 0 | 0 | 0 | 1 | 1 | <img src="docs/complexity-bar.svg" width="1" height="10" alt=""> |
| Total | 539 | 73 | 23 | 59 | 131 | 825 |  |

## LLM statement

I used OpenAI Astra 6.1, OpenAI Astra 6.2, and Claude Opus 5.5.

- `uflx` has been built carefully and most of the code has been reviewed,
  edited, and adjusted by hand. The majority of the complexity is in
  `uflx._src.algorithms`, `uflx._src.binding` and `uflx._src.optimisation`.
  `uflx._src.rules` and `uflx._src.passes` are pretty easy to follow,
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

The hashing modulo alpha-equivalence algorithm is based on Krzysztof Maziarz et
al. [*Hashing Modulo Alpha-Equivalence* (PLDI
2021)](https://doi.org/10.1145/3453483.3454088).

This repository uses a direct LLM-generated Python port of the code in
`AlphaHashOptimizedHash.hs` from the [Haskell
implementation](https://github.com/microsoft/hash-modulo-alpha). The Copyright
remains with Microsoft under the MIT license.
