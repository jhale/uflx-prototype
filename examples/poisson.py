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

from uflx import binding, calculus, forms, geometry, optimisation, passes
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

# Change variables while the arguments are still fields.
a_ref = passes.lower(a_h)
L_ref = passes.lower(L_h)

# Expand the reference fields in their finite element bases.
a_local = discretisation.discretise(a_ref)
L_local = discretisation.discretise(L_ref)

# Simplify the scalar arithmetic after inserting the basis functions.
a_optimised = optimisation.optimise(a_local)
L_optimised = optimisation.optimise(L_local)

# Degree-two quadrature is exact on an affine triangle.
rule = basix.make_quadrature(triangle, degree=2)
W = forms.function_space("W", K, ())
Q = quadrature.discrete_integral(forms.dual_space(W), rule)
a_q = quadrature.apply_quadrature(a_optimised, Q)
L_q = quadrature.apply_quadrature(L_optimised, Q)

matrices, _ = discretisation.tabulate(a_q)
vectors, _ = discretisation.tabulate(L_q)
A = matrices[a_q.bound()]
b = vectors[L_q.bound()]
print("Cell stiffness matrix", A.value_shape)
print("Cell load vector", b.value_shape)
