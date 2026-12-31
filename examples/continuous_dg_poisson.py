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

from uflx import arithmetic, binding, calculus, forms, geometry, passes
from uflx_basix import cells, discretisation, reconstruction, spaces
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
# One functional measures the physical facet and integrates the penalty.
# The length in the denominator makes A nonlinear in ds.

# %%
W = forms.function_space("W", F, ())
ds = forms.function(forms.dual_space(W), "ds")
length = forms.partial(ds, arithmetic.num(1))
penalty = arithmetic.num(10) / length

integrand = penalty * (jump_u @ jump_v) - avg_u @ jump_v - avg_v @ jump_u
A = forms.form(forms.partial(ds, integrand), ds, v, u)

# Supply exact integration on F. The remaining slots are the test and trial fields.
g = forms.function(W, "g")
I = forms.form(calculus.integral(g, F), g)
a = passes.expand_applications(forms.partial(A, I))

# %% [markdown]
# The two triangles have independent coordinates, local edge numbers and
# orientations. The pullback creates one copy of each field on each side.

# %%
triangle = basix.CellType.triangle
P1 = basix.create_element(basix.ElementFamily.P, triangle, 1)
DG1 = basix.create_element(basix.ElementFamily.P, triangle, 1, discontinuous=True)
X = forms.tensor_product(spaces.function_space(cells.cell(triangle), P1), forms.value_space((2,)))
x = forms.function(X, "x+"), forms.function(X, "x-")
edges = runtime_arrays.runtime_array("facets", (2,), dtype=np.int32)
flips = runtime_arrays.runtime_array("orientations", (2,), dtype=np.uint8)
sides = tuple(reconstruction.Side(x[i], edges[i], flips[i]) for i in range(2))

a_h = binding.replace(a, {V: spaces.function_space(D, DG1)})
a_ref = reconstruction.pull_back(a_h, sides)
local = discretisation.discretise(a_ref)

# %% [markdown]
# One point on the reference interval selects corresponding points on both
# triangles. The pullback has already supplied the physical edge length factor.

# %%
interval = basix.CellType.interval
edge = cells.cell(interval)
W_ref = forms.function_space("W_ref", edge, ())
rule = basix.make_quadrature(interval, degree=4)
Q = quadrature.discrete_integral(forms.dual_space(W_ref), rule)

sampled = quadrature.apply_quadrature(local, Q)
blocks, tables = discretisation.tabulate(sampled)
print([block.value_shape for block in blocks.values()])
