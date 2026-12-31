# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

# %% [markdown]
r"""# Durán-Liberman shear reduction

We use the FEniCS-Shells convention $\nabla w - \theta$. The lowest-order Basix
Nédélec element samples the tangential component at each edge midpoint. This
uses midpoint quadrature for the edge integrals of a quadratic rotation.

Tabulate the mixed cell stiffness blocks induced by the reduced Reissner-Mindlin
shear energy.
"""

# %%
import basix

from uflx import binding, calculus, forms, geometry, optimisation, passes
from uflx_basix import cells, discretisation, interpolation, spaces
from uflx_extensions import quadrature

D = geometry.domain("Ω", 2, 2)
plane = forms.value_space((2,))
W = forms.function_space("W", D, ())
V = forms.function_space("V", D, ())
R = forms.tensor_product(V, plane)
S = forms.function_space("S", D, (2,))

w, theta = forms.function(W, "w"), forms.function(R, "theta")
v, eta = forms.function(W, "v"), forms.function(R, "eta")

# %% [markdown]
# Write $\gamma(w,\theta) = \nabla w - I_{N1E}\theta$. Since $\gamma$ is linear,
# the second variation of $E = \tfrac12 \int |\gamma|^2$ pairs the reduced
# shears of the test and trial fields.


# %%
def reduced_shear(w, theta):
    return calculus.gradient(w) - interpolation.interpolate(theta, S)


shear = reduced_shear(v, eta) @ reduced_shear(w, theta)
a = forms.form(calculus.integral(shear, D), (v, eta), (w, theta))

# %% [markdown]
# Choose P1 displacements, vector P2 rotations and a Nédélec interpolant.
# The interpolation points belong to the element. The cell quadrature
# integrates the product of the resulting affine shears.

# %%
triangle = basix.CellType.triangle
P1 = basix.create_element(basix.ElementFamily.P, triangle, 1)
P2 = basix.create_element(basix.ElementFamily.P, triangle, 2)
N1E = basix.create_element(basix.ElementFamily.N1E, triangle, 1)
X = forms.tensor_product(spaces.function_space(cells.cell(triangle), P1), plane)
x_ref = forms.function(X, "x")
M = geometry.coordinate_chart(x_ref, D)
Wh = spaces.function_space(M, P1)
Vh = spaces.function_space(M, P2)
Sh = spaces.function_space(M, N1E)

a_h = binding.replace(a, {D: M, W: Wh, V: Vh, S: Sh})
a_ref = passes.lower(a_h)
local = discretisation.discretise(a_ref)
optimised = optimisation.optimise(local)

W_ref = forms.function_space("W_ref", x_ref.domain, ())
rule = basix.make_quadrature(triangle, degree=2)
Q = quadrature.discrete_integral(forms.dual_space(W_ref), rule)
sampled = quadrature.apply_quadrature(optimised, Q)
blocks, tables = discretisation.tabulate(sampled)

# Interpolation changes the shear inside the integral. Each rotation
# still has six P2 nodes with two components per node.
(v_h, eta_h), (w_h, theta_h) = sampled.opened.arguments
print("Displacement DOFs", w_h.value_shape)
print("Rotation DOFs", theta_h.value_shape)
print("Displacement-rotation block", blocks[v_h, theta_h].value_shape)
print("Rotation-rotation block", blocks[eta_h, theta_h].value_shape)
