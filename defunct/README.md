# Retired packages and examples

These files are outside the installed packages and active test suite.

- `src/uflx_dolfinx/` contains the adapter for DOLFINx functions, constants
  and spaces. Its tests are in `test/uflx_dolfinx/`.
- `src/uflx_jax_compiler/` contains the JAX compiler. Its standalone export
  tests and examples used JAX and LLVM 23 for C export.
- `examples/basix/` preserves the reference-field and deferred-trace
  variants of Poisson and the prism tensor-product example.
- `examples/unfinished/` contains the exploratory scripts and design notes.
