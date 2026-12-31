# SPDX-License-Identifier: MIT
# %% [markdown]
"""# Discretise one mixed Poisson form with two different flux elements"""

# %%

import basix

from uflx import forms
from uflx.binding import replace
from uflx.calculus import divergence, integral
from uflx.forms import form, function, function_space, tensor_product, value_space
from uflx.geometry import domain
from uflx_basix.cells import cell
from uflx_basix.discretisation import discretise, tabulate
from uflx_basix.reconstruction import pull_back
from uflx_basix.spaces import function_space as basis_space
from uflx_extensions import quadrature

D = domain("Ω", 2, 2)
V = function_space("V", D, (2,))
Q = function_space("Q", D, ())

tau, v = function(V, "tau"), function(Q, "v")
sigma, u = function(V, "sigma"), function(Q, "u")

body = tau @ sigma + divergence(tau) * u + v * divergence(sigma)
W = function_space("W", D, ())
dx = integral(forms.dual_space(W))
a = form(forms.partial(dx, body), (tau, v), (sigma, u))

triangle = basix.CellType.triangle
P2 = basix.create_element(basix.ElementFamily.P, triangle, 2)
DG = basix.create_element(basix.ElementFamily.P, triangle, 1, discontinuous=True)
X = tensor_product(basis_space(cell(triangle), P2), value_space((2,)))
x = function(X, "x")
W_ref = replace(W, {D: x.domain})
data = basix.make_quadrature(triangle, degree=8)
rule = quadrature.discrete_integral(forms.dual_space(W_ref), data)

Qh = basis_space(D, DG)

for family in (basix.ElementFamily.RT, basix.ElementFamily.BDM):
    element = basix.create_element(family, triangle, 2)
    Vh = basis_space(D, element)

    a_h = replace(a, {V: Vh, Q: Qh})
    a_ref = pull_back(a_h, x)
    local = discretise(a_ref)
    sampled = quadrature.apply_quadrature(local, rule)
    blocks, tables = tabulate(sampled)

    print(family.name, [block.value_shape for block in blocks.values()])
