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
from uflx_basix.cells import create_topology
from uflx_basix.spaces import function_space
from uflx_extensions.quadrature import apply_quadrature
from uflx_jax_compiler.interpreter import trace

triangle, interval = basix.CellType.triangle, basix.CellType.interval
rt = basix.create_element(basix.ElementFamily.RT, triangle, 1)
dg = basix.create_element(basix.ElementFamily.P, interval, 1, discontinuous=True)
V = function_space(create_topology(triangle), rt)[0]
W = function_space(create_topology(interval), dg)[0]
S = tensor_product(V, W)

T, I = S.domain
v, u = function(S, "v"), function(S, "u")
interval_rule = basix.make_quadrature(interval, degree=2)
triangle_rule = basix.make_quadrature(triangle, degree=2)

g = apply_quadrature(integral(v @ u, I), *interval_rule)  # a field on the triangle
mass = form(apply_quadrature(integral(g, T), *triangle_rule), (v, u))
M = trace(mass)()
print(M)
