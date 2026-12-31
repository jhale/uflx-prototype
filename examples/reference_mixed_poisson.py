# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

# %% [markdown]
"""# Mixed Poisson on a curved triangle using only reference-cell fields"""

# %%

import basix

from uflx import calculus, forms
from uflx.forms import form, function, tensor_product, value_space
from uflx_basix.cells import cell
from uflx_basix.discretisation import discretise, tabulate
from uflx_basix.spaces import function_space
from uflx_extensions import quadrature
from uflx_extensions.reference_geometry import div_flux, flux, integrate

triangle = basix.CellType.triangle
K = cell(triangle)
P2 = basix.create_element(basix.ElementFamily.P, triangle, 2)
RT = basix.create_element(basix.ElementFamily.RT, triangle, 2)
DG = basix.create_element(basix.ElementFamily.P, triangle, 1, discontinuous=True)

x = function(tensor_product(function_space(K, P2), value_space((2,))), "x")
V = function_space(K, RT)
Q = function_space(K, DG)
tau, v = function(V, "tau"), function(Q, "v")
sigma, u = function(V, "sigma"), function(Q, "u")

# The scalar fields are unchanged. Only the fluxes need a Piola transform.
W = forms.function_space("W", K, ())
dx = calculus.integral(forms.dual_space(W))
body = integrate(
    dx,
    flux(tau, x) @ flux(sigma, x) + div_flux(tau, x) * u + v * div_flux(sigma, x),
    x,
)

a = form(body, (tau, v), (sigma, u))
local = discretise(a)
data = basix.make_quadrature(triangle, degree=8)
rule = quadrature.discrete_integral(forms.dual_space(W), data)
sampled = quadrature.apply_quadrature(local, rule)
blocks, tables = tabulate(sampled)
print([block.value_shape for block in blocks.values()])
