# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

# %% [markdown]
"""# Poisson on a triangle

Build the stiffness matrix and load vector for Poisson's equation with a
unit source. The physical vertices remain symbolic inputs.
"""

# %%
import basix

from uflx import binding, calculus, forms, geometry, optimisation, passes
from uflx_basix import cells, discretisation, spaces
from uflx_extensions import quadrature

D = geometry.domain("Ω", 2, 2)
V = forms.function_space("V", D, ())
u = forms.function(V, "u")
v = forms.function(V, "v")

energy = calculus.gradient(u) @ calculus.gradient(v)
a = forms.form(calculus.integral(energy, D), v, u)
L = forms.form(calculus.integral(v, D), v)

# %% [markdown]
# The P1 coordinate field maps the reference triangle to a physical cell.
# Use P2 for the solution and test fields.

# %%
triangle = basix.CellType.triangle
K = cells.cell(triangle)
p1 = basix.create_element(basix.ElementFamily.P, triangle, 1)
p2 = basix.create_element(basix.ElementFamily.P, triangle, 2)

X = forms.tensor_product(spaces.function_space(K, p1), forms.value_space((2,)))
x = forms.function(X, "x")
M = geometry.coordinate_chart(x, D)
substitutions = {D: M, V: spaces.function_space(M, p2)}

# Both integrands have degree two on an affine triangle.
rule = basix.make_quadrature(triangle, degree=2)
W = forms.function_space("W", K, ())
Q = quadrature.discrete_integral(forms.dual_space(W), rule)

# %% [markdown]
# Change variables before expanding the fields in their bases. Each form
# has one field per argument, so tabulation gives a single tensor block.


# %%
def cell_tensor(weak_form, substitutions, Q):
    physical = binding.replace(weak_form, substitutions)
    reference = passes.lower(physical)
    local = discretisation.discretise(reference)
    optimised = optimisation.optimise(local)
    sampled = quadrature.apply_quadrature(optimised, Q)
    blocks, tables = discretisation.tabulate(sampled)
    return blocks[sampled.bound()], tables


A, A_tables = cell_tensor(a, substitutions, Q)
b, b_tables = cell_tensor(L, substitutions, Q)
print("Cell stiffness matrix", A.value_shape)
print("Cell load vector", b.value_shape)
