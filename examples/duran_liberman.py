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

from uflx import binding, calculus, domains, forms, optimisation
from uflx_basix import cells, discretisation, interpolation, sampling, spaces
from uflx_extensions import quadrature

D = domains.domain("Ω", 2, 2)
plane = forms.value_space((2,))
W = forms.function_space("W", D, forms.value_space())
V = forms.function_space("V", D, forms.value_space())
R = forms.tensor_product(V, plane)
S = forms.function_space("S", D, forms.value_space((2,)))
I = forms.function(forms.tensor_product(S, forms.dual_space(R)), "I")

w, v = forms.function(W, "w"), forms.function(W, "v")
theta, eta = forms.function(R, "theta"), forms.function(R, "eta")

# %% [markdown]
# Pair the reduced shears of the test and trial fields, using the
# FEniCS-Shells convention $\gamma(w,\theta) = \nabla w - I_{N1E}\theta$.

# %%
test_shear = calculus.gradient(v) - forms.partial(I, eta)
trial_shear = calculus.gradient(w) - forms.partial(I, theta)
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
M = domains.parametrised_domain(x, D)
Wh = spaces.function_space(M, p1)
Vh = spaces.function_space(M, p2)
Rh = forms.tensor_product(Vh, plane)
Sh = spaces.function_space(M, n1e)
Ih = interpolation.operator(Rh, Sh)

a_h = binding.replace(a, {D: M, W: Wh, V: Vh, I: Ih})
local = discretisation.discretise(a_h)
optimised = optimisation.optimise(local)

W_ref = forms.function_space("W_ref", K, forms.value_space())
rule = basix.make_quadrature(triangle, degree=2)
Q = quadrature.discrete_integral(forms.dual_space(W_ref), rule)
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
