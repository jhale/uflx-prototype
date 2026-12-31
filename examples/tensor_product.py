# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

# %% [markdown]
"""# Tensor-product mass matrix on a physical quadrilateral

Use a bilinear geometry map and a Q4 basis with 25 functions. The two
interval factors determine the local basis ordering on the quadrilateral.
"""

# %%
import basix

from uflx import binding, calculus, forms, geometry, optimisation, passes
from uflx_basix import cells, discretisation, spaces
from uflx_extensions import quadrature

D = geometry.domain("Ω", 2, 2)
A, B = geometry.domain("A", 1, 1), geometry.domain("B", 1, 1)
U = forms.function_space("U", A, ())
W = forms.function_space("W", B, ())
V = forms.mapped_space(forms.tensor_product(U, W), D, geometry.composition)

u, v = forms.function(V, "u"), forms.function(V, "v")
mass = forms.form(calculus.integral(v * u, D), v, u)

# %% [markdown]
# Choose a basis for each factor independently. The coordinate field x
# supplies the map from the product cell to the physical domain.

# %%
quad = cells.cell(basix.CellType.quadrilateral)
Ix, Iy = quad.factors
q1 = basix.create_element(basix.ElementFamily.P, quad.cell_type, 1)
plane = forms.value_space((2,))
X = forms.tensor_product(spaces.function_space(quad, q1), plane)
x = forms.function(X, "x")

p4 = basix.create_element(basix.ElementFamily.P, Ix.cell_type, 4, basix.LagrangeVariant.gll_warped)

M = geometry.coordinate_chart(x, D)
Uh = spaces.function_space(Ix, p4)
Wh = spaces.function_space(Iy, p4)
mass_h = binding.replace(mass, {D: M, U: Uh, W: Wh})
mass_ref = passes.lower(mass_h)
local = discretisation.discretise(mass_ref)
optimised = optimisation.optimise(local)

# %% [markdown]
# The basis product has degree eight in each direction and the determinant
# adds at most one. Reuse the same rule on two independent interval axes.

# %%
rule = basix.make_quadrature(Ix.cell_type, degree=9)
W_ref = forms.function_space("W_ref", quad, ())
Q = quadrature.discrete_integral(forms.dual_space(W_ref), rule, rule)
sampled = quadrature.apply_quadrature(optimised, Q)
blocks, tables = discretisation.tabulate(sampled)

# Each argument keeps one DOF axis per interval. The four axes of the
# mass matrix are the two test axes followed by the two trial axes.
test, trial = sampled.bound()
print("Test DOFs", test.value_shape)
print("Trial DOFs", trial.value_shape)
print("Mass matrix", blocks[test, trial].value_shape)
