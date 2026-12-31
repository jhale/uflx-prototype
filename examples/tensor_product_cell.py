# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

# %% [markdown]
"""# Tensor-product mass matrix on a physical prism

Combine a triangular Raviart-Thomas basis with a discontinuous linear
basis on an interval. Treat the two components as a pair of L² fields
transported by composition. A three-dimensional H(div) flux would also
require an embedding into three components and a Piola transformation.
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

D = domain("Ω", 3, 3)
A, B = domain("A", 2, 2), domain("B", 1, 1)
U = function_space("U", A, (2,))
W = function_space("W", B, ())
V = mapped_space(tensor_product(U, W), D, composition)

u, v = function(V, "u"), function(V, "v")
integrands = function_space("integrands", D, ())
dx = integral(forms.dual_space(integrands))
mass = form(forms.partial(dx, v @ u), v, u)

# %% [markdown]
# Choose a basis for each factor independently. The coordinate field x
# supplies the map from the product cell to the physical domain.

# %%
prism = cell(basix.CellType.prism)
triangle, interval = prism.factors
p1 = basix.create_element(basix.ElementFamily.P, prism.cell_type, 1)
space = value_space((3,))
X = tensor_product(basis_space(prism, p1), space)
x = function(X, "x")

rt = basix.create_element(basix.ElementFamily.RT, triangle.cell_type, 1)
dg = basix.create_element(basix.ElementFamily.P, interval.cell_type, 1, discontinuous=True)

mass_h = replace(mass, {U: basis_space(A, rt), W: basis_space(B, dg)})
mass_ref = pull_back(mass_h, x)
local = discretise(mass_ref)

# %% [markdown]
# On this affine prism, degree two on each factor integrates the products
# of the linear basis functions. Supply the rules in prism factor order.

# %%
triangle_rule = basix.make_quadrature(triangle.cell_type, degree=2)
interval_rule = basix.make_quadrature(interval.cell_type, degree=2)
W_ref = replace(integrands, {D: prism})
Q = quadrature.discrete_integral(forms.dual_space(W_ref), triangle_rule, interval_rule)
sampled = quadrature.apply_quadrature(local, Q)
blocks, tables = tabulate(sampled)
(expr,) = blocks.values()
print(expr.value_shape)
