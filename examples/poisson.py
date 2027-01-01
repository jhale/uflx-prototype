# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

# %% [markdown]
"""# Poisson on a triangle

Use linear coordinates and quadratic Lagrange elements for Poisson's
equation with a unit source.
"""

# %%
import basix

from uflx import domains, forms, geometry, spaces
from uflx.calculus import gradient, integral
from uflx_basix import cells
from uflx_basix import spaces as basix_spaces

triangle = basix.CellType.triangle
p2 = basix.create_element(basix.ElementFamily.P, triangle, 2)

plane = spaces.euclidean_space(2)
D = domains.domain("Ω", 2, plane)

# %% [markdown]
# The order of the arguments to `forms.operator` makes `v` the test function
# and `u` the trial function.

# %%
V = basix_spaces.function_space(D, p2)
u = forms.variable("u", V)
v = forms.variable("v", V)

a = forms.operator(integral(gradient(u) @ gradient(v), D), v, u)
L = forms.operator(integral(v, D), v)

# %% [markdown]
# Supply the cell geometry only when changing variables.

# %%
K = cells.cell(triangle)
p1 = basix.create_element(basix.ElementFamily.P, triangle, 1)
X = spaces.tensor_product_space(basix_spaces.function_space(K, p1), plane)
x = forms.variable("x", X)

P = spaces.expansion(V)
a_ref = geometry.change_variables(forms.compose(a, P, P), x)
L_ref = geometry.change_variables(forms.compose(L, P), x)

if __name__ == "__main__":
    print(a)
    print(L)
