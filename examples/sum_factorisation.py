# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

# %% [markdown]
"""# Sum factorisation on a reference prism

Assemble the RT-DG mass form on a triangle times an interval. On this reference
prism, its local matrix is the Kronecker product of the two factor mass matrices.
"""

# %%
import basix
import numpy as np

from uflx.calculus import integral
from uflx.forms import form, function, tensor_product
from uflx_basix.cells import create_topology
from uflx_basix.spaces import function_space
from uflx_jax_compiler.interpreter import trace

triangle, interval = basix.CellType.triangle, basix.CellType.interval
rt = basix.create_element(basix.ElementFamily.RT, triangle, 1)
dg = basix.create_element(basix.ElementFamily.P, interval, 1, discontinuous=True)
V = function_space(create_topology(triangle), rt)[0]
W = function_space(create_topology(interval), dg)[0]
S = tensor_product(V, W)

u, v = function(S, "u"), function(S, "v")
a = integral(v @ u, S.domain)
mass = form(a, (v, u))

# %% [markdown]
# Degree-two quadrature in each factor integrates the mass form exactly.

# %%
x, wx = basix.make_quadrature(triangle, degree=2)
z, wz = basix.make_quadrature(interval, degree=2)
points = np.array([(*xi, *zj) for xi in x for zj in z])
weights = np.kron(wx, wz)
M = trace(mass, a)((points, weights))
print(M)

# %% [markdown]
# Check the assembled matrix using the fixed Basix tables on each factor.

# %%
R = rt.tabulate(0, x)[0]
D = dg.tabulate(0, z)[0, :, :, 0]
M_rt = np.einsum("a,aic,ajc->ij", wx, R, R)
M_dg = D.T @ (wz[:, None] * D)
np.testing.assert_allclose(M, np.kron(M_rt, M_dg), rtol=1e-6, atol=1e-7)
