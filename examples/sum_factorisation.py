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

from uflx import forms
from uflx.binding import replace
from uflx.calculus import integral
from uflx.forms import form, function, function_space, mapped_space, tensor_product, value_space
from uflx.geometry import composition, domain
from uflx_basix.cells import cell
from uflx_basix.discretisation import discretise, tabulate
from uflx_basix.reconstruction import pull_back
from uflx_basix.spaces import function_space as basis_space
from uflx_extensions import quadrature

D = domain("Ω", 2, 2)
A, B = domain("A", 1, 1), domain("B", 1, 1)
U = function_space("U", A, ())
W = function_space("W", B, ())
V = mapped_space(tensor_product(U, W), D, composition)

u, v = function(V, "u"), function(V, "v")
integrands = function_space("integrands", D, ())
dx = integral(forms.dual_space(integrands))
mass = form(forms.partial(dx, v * u), v, u)

# %% [markdown]
# Choose a basis for each factor independently. The coordinate field x
# supplies the map from the product cell to the physical domain.

# %%
quad = cell(basix.CellType.quadrilateral)
Ix, _ = quad.factors
q1 = basix.create_element(basix.ElementFamily.P, quad.cell_type, 1)
plane = value_space((2,))
X = tensor_product(basis_space(quad, q1), plane)
x = function(X, "x")

p4 = basix.create_element(basix.ElementFamily.P, Ix.cell_type, 4, basix.LagrangeVariant.gll_warped)

mass_h = replace(mass, {U: basis_space(A, p4), W: basis_space(B, p4)})
mass_ref = pull_back(mass_h, x)
local = discretise(mass_ref)

# %% [markdown]
# The basis product has degree eight in each direction and the determinant
# adds at most one. Reuse the same rule on two independent interval axes.

# %%
rule = basix.make_quadrature(Ix.cell_type, degree=9)
W_ref = replace(integrands, {D: quad})
Q = quadrature.discrete_integral(forms.dual_space(W_ref), rule, rule)
sampled = quadrature.apply_quadrature(local, Q)
blocks, tables = tabulate(sampled)
(expr,) = blocks.values()
print(expr.value_shape)
