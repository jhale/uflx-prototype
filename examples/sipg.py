# SPDX-License-Identifier: MIT
# %% [markdown]
"""# Interior penalty on a shared edge

The symmetric interior penalty method couples two triangles through
their traces. Each triangle has three independent linear basis functions.
The test and trial sides select four blocks of the facet matrix.
"""

# %%
import basix
import numpy as np

from uflx import (
    arithmetic,
    binding,
    calculus,
    domains,
    forms,
    geometry,
    optimisation,
    spaces,
)
from uflx_basix import cells, discretisation, facets, sampling
from uflx_basix import spaces as basix_spaces
from uflx_extensions import quadrature, runtime_arrays

plane = spaces.euclidean_space(2)
D = domains.domain("Ω", 2, plane)
F = domains.facet("F", D, D)
V = spaces.function_space("V", D, spaces.euclidean_space())
u = forms.variable("u", V)
v = forms.variable("v", V)
n_plus, n_minus = geometry.normals(F)


def traces(w):
    w_plus, w_minus = geometry.traces(w, F)
    g_plus, g_minus = geometry.traces(calculus.gradient(w), F)

    jump = w_plus * n_plus + w_minus * n_minus
    average = (g_plus + g_minus) / arithmetic.num(2)
    return jump, average


jump_u, avg_u = traces(u)
jump_v, avg_v = traces(v)

# Scale the penalty by the reciprocal of the physical edge length.
length = calculus.integral(arithmetic.num(1), F)
penalty = arithmetic.num(10) / length
integrand = penalty * (jump_u @ jump_v) - avg_u @ jump_v - avg_v @ jump_u
a = forms.operator(calculus.integral(integrand, F), v, u)

# %% [markdown]
# The two triangles have independent coordinates, local edge numbers and
# orientations. A local topology holds the two cells in trace order.

# %%
triangle = basix.CellType.triangle
K = cells.cell(triangle)
T = domains.disjoint_union(K, K)
p1 = basix.create_element(basix.ElementFamily.P, triangle, 1)
dg1 = basix.create_element(basix.ElementFamily.P, triangle, 1, discontinuous=True)

X = spaces.tensor_product_space(basix_spaces.function_space(T, p1, p1), plane)
x = forms.variable("x", X)

edges = runtime_arrays.runtime_array("facets", (2,), dtype=np.int32)
flips = runtime_arrays.runtime_array("orientations", (2,), dtype=np.uint8)
sides = tuple(
    facets.subentity(
        geometry.cell_map(D, i, x), dimension=1, local_entity=edges[i], permutation=flips[i]
    )
    for i in range(2)
)

substitutions = facets.trace_substitutions(F, sides)
Vh = basix_spaces.function_space(D, dg1, dg1)
substitutions[V] = Vh
substitutions[n_plus], substitutions[n_minus] = (
    geometry.conormal(*side, domain=F) for side in sides
)
a_h = binding.replace(a, substitutions)

# %% [markdown]
# Expand the integrals first so the edge measure can reuse the length
# computed when normalising the plus conormal.

# %%
P = spaces.expansion(Vh)
edge = facets.interface_coordinates(sides)
integrals = geometry.change_variables(forms.compose(a_h, P, P), edge)
integrals = binding.replace(integrals, facets.measure_substitution(sides))
a_ref = optimisation.lower_optimised(integrals)
local = discretisation.discretise(a_ref)
optimised = optimisation.optimise(local)

# %% [markdown]
# Each point on the reference interval selects matching points on both
# triangles. Use the same rule for the outer integral and the edge length.

# %%
interval = edge.domain
W = spaces.function_space("W", interval, spaces.euclidean_space())
rule = basix.make_quadrature(interval.cell_type, degree=4)
Q = quadrature.discrete_integral(spaces.dual_space(W), rule)
sampled = quadrature.apply_quadrature(optimised, Q)
evaluated, _ = sampling.sample(sampled)
blocks = optimisation.extract_blocks(evaluated)

(vp, vm), (up, um) = evaluated.opened.arguments
print("Test side / trial side")
print("  + / +", blocks[vp, up].value_shape)
print("  + / -", blocks[vp, um].value_shape)
print("  - / +", blocks[vm, up].value_shape)
print("  - / -", blocks[vm, um].value_shape)
