# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

# %% [markdown]
"""# Poisson on a triangle

Build a cell stiffness matrix and load vector for Poisson's equation with a
unit source. Define the quadratic basis functions and quadrature on the
reference triangle, keeping the physical vertices as symbolic inputs.
"""

# %%
import basix

from uflx import binding, forms
from uflx.calculus import gradient, integral
from uflx.forms import form, function, tensor_product, value_space
from uflx.geometry import domain
from uflx_basix.cells import cell
from uflx_basix.discretisation import discretise, tabulate
from uflx_basix.reconstruction import pull_back
from uflx_basix.spaces import function_space
from uflx_extensions import quadrature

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
W = forms.function_space("W", D, ())
dx = integral(forms.dual_space(W))

a = form(forms.partial(dx, gradient(u) @ gradient(v)), v, u)
L = form(forms.partial(dx, v), v)

# Use the same chart for both forms.
a_ref = pull_back(a, x)
L_ref = pull_back(L, x)

# Expand the fields in the reference basis.
a_local = discretise(a_ref)
L_local = discretise(L_ref)

# Degree-two quadrature is exact on an affine triangle.
data = basix.make_quadrature(triangle, degree=2)
W_ref = binding.replace(W, {D: K})
Q = quadrature.discrete_integral(forms.dual_space(W_ref), data)
a_q = quadrature.apply_quadrature(a_local, Q)
L_q = quadrature.apply_quadrature(L_local, Q)

matrices, _ = tabulate(a_q)
print(matrices)
vectors, _ = tabulate(L_q)
(A,) = matrices.values()
(b,) = vectors.values()
print(A.value_shape, b.value_shape)
