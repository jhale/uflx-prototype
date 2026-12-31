# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

# %% [markdown]
"""# Symmetric interior penalty on two triangles with independently oriented traces"""

# %%

import basix
import numpy as np

from uflx.arithmetic import num
from uflx.forms import form, function, partial, tensor_product, value_space
from uflx.tensors import index, index_sum
from uflx_basix.cells import cell
from uflx_basix.discretisation import dofs, tabulate
from uflx_basix.facets import facet_values, reference_facet_area_vector
from uflx_basix.spaces import function_space
from uflx_extensions.literals import table
from uflx_extensions.reference_geometry import conormal_density, grad
from uflx_extensions.runtime_arrays import runtime_array

triangle = basix.CellType.triangle
P1 = basix.create_element(basix.ElementFamily.P, triangle, 1)
K = cell(triangle)
V = function_space(K, P1)
X = tensor_product(V, value_space((2,)))
x = (function(X, "x+"), function(X, "x-"))
u = (function(V, "u+"), function(V, "u-"))
v = (function(V, "v+"), function(V, "v-"))

facets = runtime_array("facets", shape=(2,), dtype=np.int32)
orientations = runtime_array("orientations", shape=(2,), dtype=np.uint8)
points, weights = basix.make_quadrature(basix.CellType.interval, 4)
q = index("q")


def side(i, field):
    return facet_values(field, points, q, local_facet=facets[i], permutation=orientations[i])


n0, density = conormal_density(x[0], reference_facet_area_vector(K, facets[0]))
n1, _ = conormal_density(x[1], reference_facet_area_vector(K, facets[1]))
normals = side(0, n0), side(1, n1)
ds = side(0, density)


# Build the two restriction operators once for each side. The physical
# gradient uses that side's geometry, which remains a free coefficient.
w = function(V, "w")
T = tuple(side(i, form(w, w)) for i in range(2))
G = tuple(side(i, form(grad(w, x[i]), w)) for i in range(2))


def traces(fields):
    plus, minus = map(dofs, fields)
    jump = partial(T[0], plus) * normals[0] + partial(T[1], minus) * normals[1]
    average = (partial(G[0], plus) + partial(G[1], minus)) / num(2)
    return jump, average


jump_u, avg_u = traces(u)
jump_v, avg_v = traces(v)
w = table(weights)
length = index_sum(w[q] * ds, q)
penalty = num(10) / length
integrand = penalty * (jump_u @ jump_v) - avg_u @ jump_v - avg_v @ jump_u
contribution = index_sum(w[q] * (integrand * ds), q)
a = form(contribution, tuple(map(dofs, v)), tuple(map(dofs, u)))
blocks, tables = tabulate(a)
print([block.value_shape for block in blocks.values()])
