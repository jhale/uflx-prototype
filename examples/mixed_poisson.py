# SPDX-License-Identifier: MIT
# %% [markdown]
"""# Mixed Poisson with two flux elements

Keep the scalar space fixed while switching the flux between Raviart-Thomas
and Brezzi-Douglas-Marini elements. The scalar test and trial fields never
multiply each other, so their block is zero for either choice.
"""

# %%
import basix

from uflx import binding, calculus, domains, forms, optimisation
from uflx_basix import cells, discretisation, sampling, spaces
from uflx_extensions import quadrature

D = domains.domain("Ω", 2, 2)
V = forms.function_space("V", D, forms.euclidean_space(2))
Q = forms.function_space("Q", D, forms.euclidean_space())

tau, sigma = forms.variable(V, "tau"), forms.variable(V, "sigma")
v, u = forms.variable(Q, "v"), forms.variable(Q, "u")

body = tau @ sigma + calculus.divergence(tau) * u + v * calculus.divergence(sigma)
a = forms.operator(calculus.integral(body, D), (tau, v), (sigma, u))

# %% [markdown]
# Use the same curved triangle, discontinuous linear scalar space and
# quadrature rule for both flux elements.

# %%
triangle = basix.CellType.triangle
K = cells.cell(triangle)
p2 = basix.create_element(basix.ElementFamily.P, triangle, 2)
dg1 = basix.create_element(basix.ElementFamily.P, triangle, 1, discontinuous=True)

X = forms.tensor_product(spaces.function_space(K, p2), forms.euclidean_space(2))
x = forms.variable(X, "x")
M = domains.parametrised_domain(x, D)
Qh = spaces.function_space(M, dg1)

W = forms.function_space("W", K, forms.euclidean_space())
rule = basix.make_quadrature(triangle, degree=8)
dx = quadrature.discrete_integral(forms.dual_space(W), rule)

# %% [markdown]
# The test field selects the block row and the trial field selects the column.

# %%
for family in (basix.ElementFamily.RT, basix.ElementFamily.BDM):
    element = basix.create_element(family, triangle, 2)
    Vh = spaces.function_space(M, element)
    a_h = binding.replace(a, {D: M, V: Vh, Q: Qh})

    local = discretisation.discretise(a_h)
    optimised = optimisation.optimise(local)
    sampled = quadrature.apply_quadrature(optimised, dx)
    evaluated, _ = sampling.sample(sampled)
    blocks = optimisation.extract_blocks(evaluated)

    (tau_h, v_h), (sigma_h, u_h) = evaluated.opened.arguments
    scalar = blocks[v_h, u_h]
    print(family.name)
    print("  Flux mass", blocks[tau_h, sigma_h].value_shape)
    print("  Divergence", blocks[v_h, sigma_h].value_shape)
    print("  Transposed divergence", blocks[tau_h, u_h].value_shape)
    print("  Scalar block", type(scalar).__name__, scalar.value_shape)
