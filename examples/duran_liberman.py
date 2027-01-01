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

from uflx import binding, calculus, domains, forms, geometry, optimisation, spaces
from uflx_basix import cells, discretisation, interpolation, sampling
from uflx_basix import spaces as basix_spaces
from uflx_extensions import quadrature

plane = spaces.euclidean_space(2)
D = domains.domain("Ω", 2, plane)
W = spaces.function_space("W", D, spaces.euclidean_space())
V = spaces.function_space("V", D, spaces.euclidean_space())
R = spaces.tensor_product_space(V, plane)
S = spaces.function_space("S", D, plane)
I = forms.variable("I", spaces.linear_map_space(R, S))

w, v = forms.variable("w", W), forms.variable("v", W)
theta, eta = forms.variable("theta", R), forms.variable("eta", R)

# %% [markdown]
# Pair the reduced shears of the test and trial fields, using the
# FEniCS-Shells convention $\gamma(w,\theta) = \nabla w - I_{N1E}\theta$.

# %%
test_shear = calculus.gradient(v) - forms.apply(I, eta)
trial_shear = calculus.gradient(w) - forms.apply(I, theta)
a = forms.operator(calculus.integral(test_shear @ trial_shear, D), (v, eta), (w, theta))

# %% [markdown]
# Use P1 displacements and vector P2 rotations. The interpolation points
# belong to the Nédélec element. Cell quadrature integrates the shear product.

# %%
triangle = basix.CellType.triangle
K = cells.cell(triangle)
p1 = basix.create_element(basix.ElementFamily.P, triangle, 1)
p2 = basix.create_element(basix.ElementFamily.P, triangle, 2)
n1e = basix.create_element(basix.ElementFamily.N1E, triangle, 1)

X = spaces.tensor_product_space(basix_spaces.function_space(K, p1), plane)
x = forms.variable("x", X)
Wh = basix_spaces.function_space(D, p1)
Vh = basix_spaces.function_space(D, p2)
Rh = spaces.tensor_product_space(Vh, plane)
Sh = basix_spaces.function_space(D, n1e)
Ih = interpolation.operator(Rh, Sh, geometry.cell_map(D, 0, x))

a_h = binding.replace(a, {W: Wh, V: Vh, I: Ih})
P = (spaces.expansion(Wh), spaces.expansion(Rh))
transported = forms.compose(a_h, P, P)
a_ref = optimisation.lower_optimised(geometry.change_variables(transported, x))
local = discretisation.discretise(a_ref)
optimised = optimisation.optimise(local)

W_ref = spaces.function_space("W_ref", K, spaces.euclidean_space())
rule = basix.make_quadrature(triangle, degree=2)
Q = quadrature.discrete_integral(spaces.dual_space(W_ref), rule)
sampled = quadrature.apply_quadrature(optimised, Q)
evaluated, _ = sampling.sample(sampled)
blocks = optimisation.extract_blocks(evaluated)

# Interpolation changes the shear inside the integral. Each rotation
# still has six P2 nodes with two components per node.
(v_h, eta_h), (w_h, theta_h) = evaluated.opened.arguments
print("Displacement DOFs", w_h.value_shape)
print("Rotation DOFs", theta_h.value_shape)
print("Displacement-rotation block", blocks[v_h, theta_h].value_shape)
print("Rotation-rotation block", blocks[eta_h, theta_h].value_shape)
