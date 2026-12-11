# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

# %% [markdown]
"""# Tensor-product mass matrix on a reference square

Assemble the mass matrix for Q4 (P4 in each direction). The 25 basis
functions give 25 test rows and 25 trial columns.
"""

# %%
import basix

from uflx.calculus import integral
from uflx.forms import form, function, tensor_product
from uflx_basix.cells import cell
from uflx_basix.spaces import function_space
from uflx_extensions.quadrature import apply_quadrature
from uflx_jax_compiler.interpreter import trace

interval = basix.CellType.interval
Ix = cell(interval, label="x")
Iy = cell(interval, label="y")

p4 = basix.create_element(basix.ElementFamily.P, interval, 4, basix.LagrangeVariant.gll_warped)
Vx = function_space(Ix, p4)
Vy = function_space(Iy, p4)
V = tensor_product(Vx, Vy)

# %%
u = function(V, "u")
v = function(V, "v")

# The integrand has degree eight in each direction, so both integrals use this rule.
rule = basix.make_quadrature(interval, degree=8)
inner = apply_quadrature(integral(v * u, Iy), *rule)
outer = apply_quadrature(integral(inner, Ix), *rule)

mass = form(outer, (v, u))
assemble = trace(mass)
M = assemble()
print(M)
