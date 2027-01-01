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

from uflx import domains, forms
from uflx.calculus import gradient, integral
from uflx_basix import cells, spaces

triangle = basix.CellType.triangle
p1 = basix.create_element(basix.ElementFamily.P, triangle, 1)
p2 = basix.create_element(basix.ElementFamily.P, triangle, 2)

K = cells.cell(triangle)
X = forms.tensor_product(spaces.function_space(K, p1), forms.euclidean_space(2))
x = forms.variable(X, "x")
domain = domains.parametrised_domain(x)

# %% [markdown]
# The order of the arguments to `forms.operator` makes `v` the test function
# and `u` the trial function.

# %%
V = spaces.function_space(domain, p2)
u = forms.variable(V, "u")
v = forms.variable(V, "v")

a = forms.operator(integral(gradient(u) @ gradient(v), domain), v, u)
L = forms.operator(integral(v, domain), v)

if __name__ == "__main__":
    print(a)
    print(L)
