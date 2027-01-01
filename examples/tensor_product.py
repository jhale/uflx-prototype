# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

# %% [markdown]
"""# Tensor-product mass matrix on a physical quadrilateral

Use the same degree-four space on each interval. Its tensor square gives
25 basis functions on the reference quadrilateral.
"""

# %%
import basix

from uflx import binding, calculus, domains, forms, geometry, optimisation, spaces
from uflx_basix import cells, discretisation, sampling
from uflx_basix import spaces as basix_spaces
from uflx_extensions import quadrature

plane = spaces.euclidean_space(2)
D = domains.domain("Ω", 2, plane)
I = domains.domain("I", 1, spaces.euclidean_space(1))
U = spaces.function_space("U", I, spaces.euclidean_space())
w = forms.variable("w", spaces.tensor_product_space(U, U))
T = forms.operator(geometry.pull_back(w, geometry.inverse(D), geometry.composition), w)
V = spaces.image(T)

u, v = forms.variable("u", V), forms.variable("v", V)
mass = forms.operator(calculus.integral(v * u, D), v, u)

# %% [markdown]
# The bilinear coordinate field maps the square to the physical cell.

# %%
interval = cells.cell(basix.CellType.interval)
K = cells.cell((interval, interval))
q1 = basix.create_element(basix.ElementFamily.P, K.cell_type, 1)
p4 = basix.create_element(
    basix.ElementFamily.P, interval.cell_type, 4, basix.LagrangeVariant.gll_warped
)

X = spaces.tensor_product_space(basix_spaces.function_space(K, q1), plane)
x = forms.variable("x", X)
substitutions = {U: basix_spaces.function_space(interval, p4)}
mass_h = binding.replace(mass, substitutions)

P = binding.replace(T, substitutions)
transported = forms.compose(mass_h, P, P)
mass_ref = optimisation.lower_optimised(geometry.change_variables(transported, x))
local = discretisation.discretise(mass_ref)
optimised = optimisation.optimise(local)

# %% [markdown]
# The basis product has degree eight in each direction and the determinant
# adds at most one. Reuse the same rule on two independent interval axes.

# %%
rule = basix.make_quadrature(interval.cell_type, degree=9)
W = spaces.function_space("W", K, spaces.euclidean_space())
Q = quadrature.discrete_integral(spaces.dual_space(W), rule, rule)
sampled = quadrature.apply_quadrature(optimised, Q)
evaluated, _ = sampling.sample(sampled)
blocks = optimisation.extract_blocks(evaluated)

# Each argument keeps one DOF axis per interval. The four axes of the
# mass matrix are the two test axes followed by the two trial axes.
test, trial = evaluated.bound()
print("Test DOFs", test.value_shape)
print("Trial DOFs", trial.value_shape)
print("Mass matrix", blocks[test, trial].value_shape)
