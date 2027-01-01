# SPDX-License-Identifier: MIT

# %% [markdown]
"""# A symbolic basis for Poisson

Declare the basis as a field on the reference triangle. Choose the P2
element only when tabulating the sampled form.
"""

# %%

import basix

from uflx import calculus, forms, optimisation, spaces
from uflx_basix import cells, discretisation, sampling
from uflx_extensions import quadrature

K = cells.cell(basix.CellType.triangle)

# %% [markdown]
# B is a field of six numbers. Its values and derivatives are still unknown.
# %%
C = spaces.euclidean_space(6)
W = spaces.function_space("W", K, C)
B = forms.variable("B", W)
d = forms.variable("d", C)

E = forms.operator(B @ d, d)
V = spaces.function_space("V", K, E)
u = forms.variable("u", V)
v = forms.variable("v", V)

energy = calculus.gradient(v) @ calculus.gradient(u)
a = forms.operator(calculus.integral(energy, K), v, u)

# %% [markdown]
# Expanding each argument introduces its own coefficient vector and shares B.
# %%
local = discretisation.discretise(a)
assert local.argument_spaces == (C, C)
assert local.free_variables == (B,)

rule = basix.make_quadrature(K.cell_type, 4)
Q = quadrature.discrete_integral(spaces.dual_space(V), rule)
sampled = quadrature.apply_quadrature(optimisation.lower_optimised(local), Q)
assert sampled.free_variables == (B,)

# %% [markdown]
# Only now choose the numerical meaning of B.
# %%
P2 = basix.create_element(basix.ElementFamily.P, K.cell_type, 2)
evaluated, tables = sampling.sample(sampled, {B: P2})
blocks = optimisation.extract_blocks(evaluated)
A = blocks[evaluated.bound()]

if __name__ == "__main__":
    print("Expansion", E)
    print("Free fields before tabulation", [f.label for f in sampled.free_variables])
    print("Array inputs after tabulation", [(t.label, t.value_shape) for t in tables])
    print("Element matrix", A.value_shape)
