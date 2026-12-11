# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

# %% [markdown]
"""# Sum factorisation on a reference prism

Assemble the RT-DG mass matrix on a triangle times an interval, using a
separate quadrature rule on each factor.
"""

# %%
import basix

from uflx.calculus import integral
from uflx.forms import form, function, tensor_product
from uflx_basix.cells import cell
from uflx_basix.spaces import function_space
from uflx_extensions.quadrature import apply_quadrature
from uflx_jax_compiler.interpreter import trace

triangle = cell(basix.CellType.triangle)
interval = cell(basix.CellType.interval)
rt = basix.create_element(basix.ElementFamily.RT, triangle.cell_type, 1)
dg = basix.create_element(basix.ElementFamily.P, interval.cell_type, 1, discontinuous=True)
S = tensor_product(function_space(triangle, rt), function_space(interval, dg))
v, u = function(S, "v"), function(S, "u")

interval_rule = basix.make_quadrature(interval.cell_type, degree=2)
triangle_rule = basix.make_quadrature(triangle.cell_type, degree=2)
g = apply_quadrature(integral(v @ u, interval), *interval_rule)
a = apply_quadrature(integral(g, triangle), *triangle_rule)

mass = form(a, (v, u))
M = trace(mass)()
print(M)
