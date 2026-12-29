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
import numpy as np

from uflx.binding import replace
from uflx.calculus import integral
from uflx.forms import form, function, function_space, mapped_space, tensor_product, value_space
from uflx.geometry import domain, transformation_law
from uflx_basix.cells import cell
from uflx_basix.discretisation import discretise, dofs, tabulate
from uflx_basix.reconstruction import pull_back
from uflx_basix.spaces import function_space as basis_space
from uflx_extensions.quadrature import apply_quadrature
from uflx_jax_compiler.interpreter import trace

D = domain("Ω", 2, 2)
A, B = domain("A", 1, 1), domain("B", 1, 1)
U = function_space("U", A, ())
W = function_space("W", B, ())
V = mapped_space(tensor_product(U, W), D, transformation_law((), 0))

u, v = function(V, "u"), function(V, "v")
mass = form(integral(v * u, D), v, u)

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
sampled = apply_quadrature(local, (rule, rule))
expr, tables = tabulate(sampled)
assemble = trace(expr, dofs(x), *tables)

# The trapezoid has area 7.5. The entries sum to its area by partition of unity.
vertices = np.array([[0.0, 0.0], [2.0, 0.0], [0.0, 3.0], [3.0, 3.0]])
n = p4.dim**2
M = assemble(vertices, *tables.values()).reshape(n, n)
print(M)
