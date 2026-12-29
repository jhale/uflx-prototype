# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

# %% [markdown]
"""# Poisson on a triangle

Build a cell stiffness matrix and load vector for Poisson's equation with a
unit source. Define the quadratic basis functions and quadrature on the
reference triangle, then pass the physical vertices to the compiled kernels.
"""

# %%
import basix
import jax
import numpy as np

from uflx.calculus import gradient, integral
from uflx.forms import form, function, tensor_product, value_space
from uflx.geometry import domain
from uflx_basix.cells import cell
from uflx_basix.reconstruction import pull_back
from uflx_basix.spaces import function_space
from uflx_extensions.quadrature import apply_quadrature
from uflx_jax_compiler.interpreter import trace

triangle = basix.CellType.triangle
K = cell(triangle)

p1 = basix.create_element(basix.ElementFamily.P, triangle, 1)
plane = value_space((2,))
V1 = function_space(K, p1)
X = tensor_product(V1, plane)
x = function(X, "x")
D = domain("Ω", 2, 2)

p2 = basix.create_element(basix.ElementFamily.P, triangle, 2)
V = function_space(D, p2)
u, v = function(V, "u"), function(V, "v")

# %% [markdown]
# Write the stiffness and load integrals on the physical mesh.

# %%
a = form(integral(gradient(u) @ gradient(v), D), v, u)
L = form(integral(v, D), v)

# Use the same chart for both forms.
a_ref = pull_back(a, x)
L_ref = pull_back(L, x)

# Degree-two quadrature is exact on an affine triangle.
rule = basix.make_quadrature(triangle, degree=2)
a = apply_quadrature(a_ref, rule)
L = apply_quadrature(L_ref, rule)

# The resulting kernels support JAX transforms such as jit, grad and vmap.
# Performance is one-order of magnitude slower than FFCx.
load = jax.jit(trace(L, x))
stiffness = jax.jit(trace(a, x))

# %% [markdown]
# Evaluate both kernels on a physical triangle. For a unit source, the six load
# entries sum to its area, 5.5.

# %%
vertices = np.array([(1.0, 1.0), (4.0, 2.0), (2.0, 5.0)])
b = load(vertices)  # cell load vector
A = stiffness(vertices)  # cell stiffness matrix

print("Cell load vector", b)
print("Cell stiffness matrix", A)
