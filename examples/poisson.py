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

from uflx import binding, calculus, forms, geometry
from uflx_basix import cells, discretisation, spaces
from uflx_extensions import quadrature

# Write the weak problem on the physical domain.
D = geometry.domain("Ω", 2, 2)
V = forms.function_space("V", D, ())
u = forms.function(V, "u")
v = forms.function(V, "v")

energy = calculus.gradient(u) @ calculus.gradient(v)
a = forms.form(calculus.integral(energy, D), v, u)
L = forms.form(calculus.integral(v, D), v)

# %% [markdown]
# Choose the same affine chart and quadratic space for both forms.

# %%
triangle = basix.CellType.triangle
K = cells.cell(triangle)
p1 = basix.create_element(basix.ElementFamily.P, triangle, 1)
p2 = basix.create_element(basix.ElementFamily.P, triangle, 2)

X = forms.tensor_product(spaces.function_space(K, p1), forms.value_space((2,)))
x = forms.function(X, "x")
M = geometry.coordinate_chart(x, D)
Vh = spaces.function_space(M, p2)

substitutions = {D: M, V: Vh}
a_h = binding.replace(a, substitutions)
L_h = binding.replace(L, substitutions)

# Change variables and expand the fields in the reference basis.
a_local = discretisation.discretise(a_h)
L_local = discretisation.discretise(L_h)

# Degree-two quadrature is exact on an affine triangle.
rule = basix.make_quadrature(triangle, degree=2)
W = forms.function_space("W", K, ())
Q = quadrature.discrete_integral(forms.dual_space(W), rule)
a_q = quadrature.apply_quadrature(a_local, Q)
L_q = quadrature.apply_quadrature(L_local, Q)

matrices, _ = discretisation.tabulate(a_q)
vectors, _ = discretisation.tabulate(L_q)
A = matrices[a_q.bound()]
b = vectors[L_q.bound()]
print(A.value_shape, b.value_shape)
