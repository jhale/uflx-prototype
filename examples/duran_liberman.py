# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

# %% [markdown]
r"""# Durán-Liberman shear reduction

Cell-local Durán-Liberman shear reduction on an affine physical triangle.

We use the FEniCS-Shells convention $\nabla w - \theta$. The lowest-order Basix
Nédélec element samples the tangential component at each edge midpoint. This
uses midpoint quadrature for the edge integrals of a quadratic rotation.

Tabulate the mixed cell stiffness blocks induced by the reduced Reissner-Mindlin
shear energy.
"""

# %%
import basix

from uflx import forms, optimisation, passes
from uflx.binding import replace
from uflx.calculus import gradient, integral
from uflx.forms import form, function, function_space, tensor_product, value_space
from uflx.geometry import coordinate_chart, domain
from uflx_basix.cells import cell
from uflx_basix.discretisation import discretise, tabulate
from uflx_basix.interpolation import interpolate
from uflx_basix.spaces import function_space as basis_space
from uflx_extensions import quadrature

D = domain("Ω", 2, 2)
plane = value_space((2,))
W = function_space("W", D, ())
V = function_space("V", D, ())
R = tensor_product(V, plane)
S = function_space("S", D, (2,))

w, theta = function(W, "w"), function(R, "theta")
v, eta = function(W, "v"), function(R, "eta")

# %% [markdown]
# Write $\gamma(w,\theta) = \nabla w - I_{N1E}\theta$. Since $\gamma$ is linear,
# the second variation of $E = \tfrac12 \int |\gamma|^2$ pairs the reduced
# shears of the test and trial fields.


# %%
def reduced_shear(w, theta):
    return gradient(w) - interpolate(theta, S)


shear = reduced_shear(v, eta) @ reduced_shear(w, theta)
a = form(integral(shear, D), (v, eta), (w, theta))

# %% [markdown]
# Choose P1 displacements, vector P2 rotations and a Nédélec interpolant.
# The interpolation points belong to the element. The cell quadrature
# integrates the product of the resulting affine shears.

# %%
triangle = basix.CellType.triangle
P1 = basix.create_element(basix.ElementFamily.P, triangle, 1)
P2 = basix.create_element(basix.ElementFamily.P, triangle, 2)
N1E = basix.create_element(basix.ElementFamily.N1E, triangle, 1)
x_ref = function(tensor_product(basis_space(cell(triangle), P1), plane), "x")
M = coordinate_chart(x_ref, D)
Wh = basis_space(M, P1)
Vh = basis_space(M, P2)
Sh = basis_space(M, N1E)

a_h = replace(a, {D: M, W: Wh, V: Vh, S: Sh})
a_ref = passes.lower(a_h)
local = discretise(a_ref)
optimised = optimisation.optimise(local)
W_ref = forms.function_space("W_ref", x_ref.domain, ())
rule = basix.make_quadrature(triangle, degree=2)
Q = quadrature.discrete_integral(forms.dual_space(W_ref), rule)
sampled = quadrature.apply_quadrature(optimised, Q)
blocks, tables = tabulate(sampled)
print([block.value_shape for block in blocks.values()])
