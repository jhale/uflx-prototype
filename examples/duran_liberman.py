# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

# %% [markdown]
r"""# Durán-Liberman shear reduction

For a Reissner-Mindlin plate, interpolate the rotation into the lowest-order
Nédélec space. Basix samples its tangential component at each edge midpoint.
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

w, v = forms.function(W, "w"), forms.function(W, "v")
theta, eta = forms.function(R, "theta"), forms.function(R, "eta")

# %% [markdown]
# Pair the reduced shears of the test and trial fields, using the
# FEniCS-Shells convention $\gamma(w,\theta) = \nabla w - I_{N1E}\theta$.

# %%
test_shear = calculus.gradient(v) - interpolation.interpolate(eta, S)
trial_shear = calculus.gradient(w) - interpolation.interpolate(theta, S)
a = forms.form(calculus.integral(test_shear @ trial_shear, D), (v, eta), (w, theta))

# %% [markdown]
# Use P1 displacements and vector P2 rotations. The interpolation points
# belong to the Nédélec element. Cell quadrature integrates the shear product.

# %%
triangle = basix.CellType.triangle
K = cells.cell(triangle)
p1 = basix.create_element(basix.ElementFamily.P, triangle, 1)
p2 = basix.create_element(basix.ElementFamily.P, triangle, 2)
n1e = basix.create_element(basix.ElementFamily.N1E, triangle, 1)

X = forms.tensor_product(spaces.function_space(K, p1), plane)
x = forms.function(X, "x")
M = geometry.parametrised_domain(x, D)
substitutions = {
    D: M,
    W: spaces.function_space(M, p1),
    V: spaces.function_space(M, p2),
    S: spaces.function_space(M, n1e),
}

a_h = binding.replace(a, substitutions)
a_ref = passes.lower(a_h)
local = discretisation.discretise(a_ref)
optimised = optimisation.optimise(local)

W_ref = forms.function_space("W_ref", K, ())
rule = basix.make_quadrature(triangle, degree=2)
Q = quadrature.discrete_integral(forms.dual_space(W_ref), rule)
sampled = quadrature.apply_quadrature(optimised, Q)
blocks, _ = discretisation.tabulate(sampled)

# Interpolation changes the shear inside the integral. Each rotation
# still has six P2 nodes with two components per node.
(v_h, eta_h), (w_h, theta_h) = sampled.opened.arguments
print("Displacement DOFs", w_h.value_shape)
print("Rotation DOFs", theta_h.value_shape)
print("Displacement-rotation block", blocks[v_h, theta_h].value_shape)
print("Rotation-rotation block", blocks[eta_h, theta_h].value_shape)
