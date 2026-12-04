# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

# %% [markdown]
"""# Poisson assembly with BF16 storage and FP32 accumulation

Assemble a P2 stiffness matrix on an affine triangle with unit diffusion.
This is the Poisson bilinear form in Algorithm 1 of
[Croci and Wells](https://arxiv.org/html/2410.12614v1), using the BF16 storage
and FP32 accumulation from Section 5.4. Here the reference basis is tabulated
once in FP64 so the same table can also be used for an all-FP64 comparison.
The paper uses hardware-specific dot-product instructions.

At higher polynomial degree, each weighted gradient contributes to more test
functions. If the backend rounds it once, those uses share the rounding cost.
The contraction can benefit when the backend uses
instructions that multiply low-precision operands and accumulate the products
in higher precision.
"""

# %%
import basix
import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np

from uflx.tensors import component_tensor, determinant, index, index_sum, inverse, transpose
from uflx_extensions.precision import convert_format
from uflx_extensions.runtime_arrays import runtime_array
from uflx_jax_compiler.interpreter import trace

triangle = basix.CellType.triangle
points, weights = basix.make_quadrature(triangle, degree=2)
p2 = basix.create_element(basix.ElementFamily.P, triangle, 2, dtype=np.float64)
# B[s, q, i] is the reference derivative in direction s of basis i at point q.
basis_gradients = p2.tabulate(1, points)[1:, :, :, 0]


# %% [markdown]
# Let {math}`J = [x_1-x_0,\;x_2-x_0]` be the Jacobian of the affine map from
# the reference triangle to the physical triangle, with edge vectors as columns.
# The Poisson geometry tensor {math}`G = |\det J| J^{-1} J^{-T}` is constant on
# this cell. Write {math}`B_{sqi} = \partial_{\hat x_s}\hat\phi_i(\hat x_q)`
# for the reference derivative of basis function {math}`i` at quadrature point
# {math}`q`. In exact arithmetic the local stiffness entry is
# {math}`A_{ij} = \sum_{s,t}\sum_q B_{sqi}\, w_q G_{st}\, B_{tqj}`.
#
# Basix tabulates the reference basis gradients in FP64. During setup,
# `stiffness_kernel(ml_dtypes.bfloat16)` casts that table to BF16 and returns it alongside the
# compiled function. Each cell call takes FP32 vertices and the same BF16
# table {math}`\bar B` as inputs.
#
# 1. Compute {math}`G` from the vertices. For each {math}`s,t,q`, multiply
#    the FP32 weight by the computed {math}`G_{st}` in FP32, then round the
#    product to BF16 to obtain {math}`C_{stq}`.
# 2. For each fixed {math}`s,t,q,j`, widen {math}`C_{stq}` and
#    {math}`\bar B_{tqj}` to FP32, multiply them, and round the product
#    to BF16 to obtain {math}`H_{stqj}`. Each entry uses a single quadrature point.
# 3. Widen {math}`\bar B_{sqi}` and {math}`H_{stqj}` to FP32 and multiply.
#    For each test/trial pair {math}`i,j`, sum over {math}`q` for each
#    direction pair {math}`s,t`, then sum those partial results over {math}`s,t`.
#    Both reductions and the output matrix use FP32.


# %%
def stiffness_kernel(storage_dtype):
    compute_dtype = jnp.promote_types(storage_dtype, np.float32)
    gradients = basis_gradients.astype(storage_dtype, copy=False)

    B = runtime_array("B", gradients.shape, dtype=storage_dtype)
    J = runtime_array("J", (2, 2), dtype=compute_dtype)
    w = runtime_array("weights", weights.shape, dtype=compute_dtype)
    K = inverse(J)
    G = abs(determinant(J)) * (K @ transpose(K))

    s, t, q, i, j = map(index, "stqij")
    C = convert_format(w[q] * G[s, t], storage_dtype)
    B_compute = convert_format(B, compute_dtype)
    H = convert_format(C * B_compute[t, q, j], storage_dtype)
    product = B_compute[s, q, i] * H
    A = component_tensor(index_sum(index_sum(product, (q,)), (s, t)), (i, j))

    assemble = trace(A, J, w, B)
    rule_weights = weights.astype(compute_dtype, copy=False)

    @jax.jit
    def stiffness(vertices, B_values):
        return assemble((vertices[1:] - vertices[0]).T, rule_weights, B_values)

    return stiffness, gradients


# %% [markdown]
# Compare BF16, FP32 and FP64 storage against an FP64 assembly using
# physical basis gradients. Report the largest entrywise error divided by the
# largest absolute entry of the reference matrix. Section 5.4 also divides
# this ratio by the storage format's unit roundoff.


# %%
def reference_matrix(vertices):
    J = (vertices[1:] - vertices[0]).T
    gradients = np.einsum("sqi,sa->aqi", basis_gradients, np.linalg.inv(J))
    return abs(np.linalg.det(J)) * np.einsum("aqi,aqj,q->ij", gradients, gradients, weights)


def compare(label, kernel_and_basis, dtype, tolerance):
    kernel, B = kernel_and_basis
    for height in (1.0, 0.125, 0.015625):
        vertices = np.array([(0.0, 0.0), (1.0, 0.5), (0.5, 0.25 + height)])
        reference = reference_matrix(vertices)
        matrix = np.asarray(kernel(vertices.astype(dtype), B))
        error = np.max(np.abs(matrix - reference)) / np.max(np.abs(reference))
        assert matrix.dtype == dtype and error < tolerance
        print(f"height {height:g}, {label}: relative max-entry error {error:.3g}")


mixed = stiffness_kernel(ml_dtypes.bfloat16)
single = stiffness_kernel(np.float32)
compare("BF16/FP32", mixed, np.float32, 0.02)
compare("FP32", single, np.float32, 2e-6)
with jax.enable_x64():
    double = stiffness_kernel(np.float64)
    compare("FP64", double, np.float64, 2e-14)
