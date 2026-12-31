# SPDX-License-Identifier: MIT
# %% [markdown]
"""# Symmetric interior penalty on an edge shared by two DG1 triangles

The two incidences of the same domain supply separate traces and normals.
One integration functional measures the common edge and integrates the
penalty and consistency terms.
"""

# %%

import basix
import numpy as np

from uflx import arithmetic, binding, calculus, forms, geometry
from uflx_basix import cells, discretisation, facets, spaces
from uflx_extensions import quadrature, reference_geometry, runtime_arrays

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
# One functional measures the physical facet and integrates the penalty.
# The length in the denominator makes A nonlinear in ds.

# %%
W = forms.function_space("W", F, ())
ds = forms.function(forms.dual_space(W), "ds")
length = forms.partial(ds, arithmetic.num(1))
penalty = arithmetic.num(10) / length

integrand = penalty * (jump_u @ jump_v) - avg_u @ jump_v - avg_v @ jump_u
a = forms.form(forms.partial(ds, integrand), v, u)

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

choices = facets.trace_bindings(F, sides)
choices[V] = Vh
edge = choices[F]

# %% [markdown]
# Transport the reference area vectors. Their directions give the two
# outward normals. The plus side supplies the common integration measure.

# %%
for i, normal in enumerate((n_plus, n_minus)):
    parent, inclusion, _ = sides[i]
    area = facets.reference_facet_area_vector(parent.source, edges[i])
    direction, scale = reference_geometry.conormal_density(geometry.cell_coordinates(parent), area)
    n = geometry.pull_back(direction, inclusion)
    choices[normal] = geometry.push_forward(n, edge, geometry.composition)

    if i == 0:
        density = geometry.pull_back(scale, inclusion)

g = forms.function(forms.function_space("W", edge, ()), "g")
weighted = geometry.pull_back(g, edge[0]) * density
choices[ds] = forms.form(calculus.integral(weighted, edge.source), g)

a_h = binding.replace(a, choices)
local = discretisation.discretise(a_h)

# %% [markdown]
# One point on the reference interval selects corresponding points on both
# triangles. The same quadrature integrates the penalty and the edge length.

# %%
interval = basix.CellType.interval
W_ref = forms.function_space("W_ref", edge.source, ())
rule = basix.make_quadrature(interval, degree=4)
Q = quadrature.discrete_integral(forms.dual_space(W_ref), rule)

sampled = quadrature.apply_quadrature(local, Q)
blocks, tables = discretisation.tabulate(sampled)
print([block.value_shape for block in blocks.values()])
