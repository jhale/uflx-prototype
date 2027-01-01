# SPDX-License-Identifier: MIT
# %% [markdown]
"""# Mixed Poisson with two flux elements

Keep the scalar space fixed while switching the flux between Raviart-Thomas
and Brezzi-Douglas-Marini elements. The scalar test and trial fields never
multiply each other, so their block is zero for either choice.
"""

# %%
import basix

from uflx import binding, calculus, domains, forms, geometry, optimisation, spaces
from uflx_basix import cells, discretisation, sampling
from uflx_basix import spaces as basix_spaces
from uflx_extensions import quadrature

plane = spaces.euclidean_space(2)
D = domains.domain("Ω", 2, plane)
V = spaces.function_space("V", D, plane)
Q = spaces.function_space("Q", D, spaces.euclidean_space())

tau, sigma = forms.variable("tau", V), forms.variable("sigma", V)
v, u = forms.variable("v", Q), forms.variable("u", Q)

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

X = spaces.tensor_product_space(basix_spaces.function_space(K, p2), plane)
x = forms.variable("x", X)
Qh = basix_spaces.function_space(D, dg1)

W = spaces.function_space("W", K, spaces.euclidean_space())
rule = basix.make_quadrature(triangle, degree=8)
dx = quadrature.discrete_integral(spaces.dual_space(W), rule)

# %% [markdown]
# The test field selects the block row and the trial field selects the column.

# %%
for family in (basix.ElementFamily.RT, basix.ElementFamily.BDM):
    element = basix.create_element(family, triangle, 2)
    Vh = basix_spaces.function_space(D, element)
    a_h = binding.replace(a, {V: Vh, Q: Qh})

    # Transport both mixed slots from the reference triangle.
    P = (spaces.expansion(Vh), spaces.expansion(Qh))
    transported = forms.compose(a_h, P, P)
    a_ref = optimisation.lower_optimised(geometry.change_variables(transported, x))
    local = discretisation.discretise(a_ref)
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
