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

from uflx import arithmetic, binding, calculus, forms, geometry, optimisation, passes
from uflx_basix import cells, discretisation, facets, spaces
from uflx_extensions import quadrature, runtime_arrays

D = geometry.domain("Ω", 2, 2)
F = geometry.facet("F", D, D)
V = forms.function_space("V", D, ())
u = forms.function(V, "u")
v = forms.function(V, "v")
n_plus, n_minus = geometry.normals(F)


def traces(w):
    w_plus, w_minus = geometry.traces(w, F)
    g_plus, g_minus = geometry.traces(calculus.gradient(w), F)

    jump = w_plus * n_plus + w_minus * n_minus
    average = (g_plus + g_minus) / arithmetic.num(2)
    return jump, average


jump_u, avg_u = traces(u)
jump_v, avg_v = traces(v)

# %% [markdown]
# Scale the penalty by the reciprocal of the physical edge length.

# %%
length = calculus.integral(arithmetic.num(1), F)
penalty = arithmetic.num(10) / length

integrand = penalty * (jump_u @ jump_v) - avg_u @ jump_v - avg_v @ jump_u
a = forms.form(calculus.integral(integrand, F), v, u)

# %% [markdown]
# The two triangles have independent coordinates, local edge numbers and
# orientations. A local topology holds the two cells in trace order.

# %%
triangle = basix.CellType.triangle
P1 = basix.create_element(basix.ElementFamily.P, triangle, 1)
DG1 = basix.create_element(basix.ElementFamily.P, triangle, 1, discontinuous=True)
T = cells.create_topology(triangle, triangle)
X = forms.tensor_product(spaces.function_space(T, P1, P1), forms.value_space((2,)))
x = forms.function(X, "x")
M = geometry.coordinate_chart(x, D)
Vh = spaces.function_space(M, DG1, DG1)

edges = runtime_arrays.runtime_array("facets", (2,), dtype=np.int32)
flips = runtime_arrays.runtime_array("orientations", (2,), dtype=np.uint8)
sides = tuple(
    facets.subentity(M[i], dimension=1, local_entity=edges[i], permutation=flips[i])
    for i in range(2)
)

# %% [markdown]
# Supply the finite element space, the two traces and the outward normals.

# %%
substitutions = facets.trace_substitutions(F, sides)
substitutions[V] = Vh
substitutions[n_plus], substitutions[n_minus] = facets.interface_normals(sides)
a_h = binding.replace(a, substitutions)

# %% [markdown]
# Change variables in both integrals. The optional measure substitution
# reuses the length computed when normalising the plus conormal.

# %%
integrals = passes.expand_integrals(a_h)
integrals = binding.replace(integrals, facets.measure_substitution(sides))
a_ref = passes.expand_pull_backs(integrals)

# Expand the reference fields in their finite element bases.
local = discretisation.discretise(a_ref)
optimised = optimisation.optimise(local)

# %% [markdown]
# One point on the reference interval selects corresponding points on both
# triangles. The same quadrature integrates the penalty and the edge length.

# %%
interval = substitutions[F].source
W_ref = forms.function_space("W_ref", interval, ())
rule = basix.make_quadrature(interval.cell_type, degree=4)
Q = quadrature.discrete_integral(forms.dual_space(W_ref), rule)

sampled = quadrature.apply_quadrature(optimised, Q)
blocks, tables = discretisation.tabulate(sampled)
(vp, vm), (up, um) = sampled.opened.arguments
print("Test side / trial side")
print("  + / +", blocks[vp, up].value_shape)
print("  + / -", blocks[vp, um].value_shape)
print("  - / +", blocks[vm, up].value_shape)
print("  - / -", blocks[vm, um].value_shape)
