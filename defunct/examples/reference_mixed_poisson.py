# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

"""Mixed Poisson on a curved triangle using only reference-cell fields."""

import basix
import numpy as np

from uflx.forms import form, function, tensor_product, value_space
from uflx_basix.cells import cell
from uflx_basix.discretisation import discretise, dofs, tabulate_blocks
from uflx_basix.spaces import function_space
from uflx_extensions.reference_geometry import div_flux, flux, integrate
from uflx_jax_compiler.interpreter import trace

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
body = integrate(
    flux(tau, x) @ flux(sigma, x) + div_flux(tau, x) * u + v * div_flux(sigma, x),
    x,
)

a = form(body, (tau, v), (sigma, u))
local = discretise(a)
rule = basix.make_quadrature(triangle, degree=8)
blocks, tables = tabulate_blocks(local, rule=rule)

s, t = P2.points.T
coordinates = np.column_stack((s, t + 0.4 * s * t))

# Only three blocks survive. The scalar-scalar block vanishes.
(tau_dofs, v_dofs), (sigma_dofs, u_dofs) = local.opened.arguments
values = {
    key: trace(block, dofs(x), *tables)(coordinates, *tables.values())
    for key, block in blocks.items()
}
A = np.block(
    [
        [values[tau_dofs, sigma_dofs], values[tau_dofs, u_dofs]],
        [values[v_dofs, sigma_dofs], np.zeros((DG.dim, DG.dim))],
    ]
)
print(A)
