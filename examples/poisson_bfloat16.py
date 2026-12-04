# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

# %% [markdown]
"""# Poisson assembly with BF16 storage and FP32 accumulation

Assemble a P2 stiffness matrix on an affine triangle with unit diffusion.
This is the Poisson bilinear form in Algorithm 1 of
[Croci and Wells](https://arxiv.org/html/2410.12614v1), using the BF16/FP32
formats from Section 5.4. The example expresses the rounding steps in UFLx.
The paper uses hardware-specific dot-product instructions.
"""

# %%
import basix
import jax
import ml_dtypes
import numpy as np

from uflx.tensors import component_tensor, determinant, index, index_sum, inverse, transpose
from uflx_extensions.precision import convert_format
from uflx_extensions.runtime_arrays import runtime_array
from uflx_jax_compiler import trace

triangle = basix.CellType.triangle
points, weights = basix.make_quadrature(triangle, degree=2)


def basis_gradients(dtype):
    p2 = basix.create_element(basix.ElementFamily.P, triangle, 2, dtype=dtype)
    # B[s, q, i] is the reference derivative in direction s of basis i at point q.
    return p2.tabulate(1, points.astype(dtype))[1:, :, :, 0]


# %% [markdown]
# With affine geometry the metric factor {math}`G = |\det J| J^{-1} J^{-T}` is
# constant on the cell. Tabulate the basis gradients in FP32, then store them
# in BF16. Compute {math}`C_{stq} = w_q G_{st}` in FP32 and round it to BF16.
# The diagonal quadrature weighting makes {math}`H_{stqj} = C_{stq} B_{tqj}` an
# entrywise product. FP32 represents the product of these BF16 values exactly.
# Round it once to obtain {math}`H` in BF16. Widen both operands of
# {math}`A_{ij} = \sum_{stq} B_{sqi} H_{stqj}` before multiplying and summing.


# %%
def stiffness_kernel(storage_dtype):
    gradients = basis_gradients(np.float32).astype(storage_dtype)
    B = runtime_array("B", gradients.shape, dtype=storage_dtype)
    J = runtime_array("J", (2, 2), dtype=np.float32)
    w = runtime_array("weights", weights.shape, dtype=np.float32)
    K = inverse(J)
    G = abs(determinant(J)) * (K @ transpose(K))

    s, t, q, i, j = map(index, "stqij")
    C = convert_format(w[q] * G[s, t], storage_dtype)
    B32 = convert_format(B, np.float32)
    H = convert_format(C * B32[t, q, j], storage_dtype)
    product = B32[s, q, i] * H
    A = component_tensor(index_sum(index_sum(product, (q,)), (s, t)), (i, j))

    assemble = trace(A, J, w, B)
    rule_weights = weights.astype(np.float32)

    @jax.jit
    def stiffness(vertices, B_values):
        return assemble((vertices[1:] - vertices[0]).T, rule_weights, B_values)

    return stiffness, gradients


# %% [markdown]
# Compare BF16 and FP32 storage against an independent FP64 calculation using
# physical basis gradients. Report the largest entrywise error divided by the
# largest absolute entry of the reference matrix. Section 5.4 also divides
# this ratio by the storage format's unit roundoff.


# %%
def reference_matrix(vertices):
    J = (vertices[1:] - vertices[0]).T
    gradients = np.einsum("sqi,sa->aqi", basis_gradients(np.float64), np.linalg.inv(J))
    return abs(np.linalg.det(J)) * np.einsum("aqi,aqj,q->ij", gradients, gradients, weights)


mixed = stiffness_kernel(ml_dtypes.bfloat16)
single = stiffness_kernel(np.float32)
for height in (1.0, 0.125, 0.015625):
    vertices = np.array([(0.0, 0.0), (1.0, 0.5), (0.5, 0.25 + height)])
    reference = reference_matrix(vertices)
    for label, (kernel, B), tolerance in (("BF16/FP32", mixed, 0.02), ("FP32", single, 2e-6)):
        matrix = np.asarray(kernel(vertices.astype(np.float32), B))
        error = np.max(np.abs(matrix - reference)) / np.max(np.abs(reference))
        assert matrix.dtype == np.float32 and error < tolerance
        print(f"height {height:g}, {label}: relative max-entry error {error:.3g}")
