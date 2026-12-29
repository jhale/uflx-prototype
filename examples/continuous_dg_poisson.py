# SPDX-License-Identifier: MIT
# %% [markdown]
"""# Interior penalty Poisson using a two-sided scalar trace on a named facet"""

# %%

import basix
import numpy as np

from uflx.arithmetic import num
from uflx.binding import replace
from uflx.calculus import gradient, integral
from uflx.forms import (
    form,
    function,
    function_space,
    tensor_product,
    value_space,
)
from uflx.geometry import domain, facet, normals, traces
from uflx_basix.cells import cell
from uflx_basix.discretisation import discretise, tabulate_blocks
from uflx_basix.reconstruction import Side, pull_back
from uflx_basix.spaces import function_space as basis_space
from uflx_extensions.quadrature import apply_quadrature
from uflx_extensions.runtime_arrays import runtime_array

D = domain("Ω", 2, 2)
F = facet("F", D, D)
V = function_space("V", D, ())
u, v = function(V, "u"), function(V, "v")


def jump(w):
    p, m = traces(w, F)
    n_plus, n_minus = normals(F)
    return p * n_plus + m * n_minus


def average(w):
    p, m = traces(w, F)
    return (p + m) / num(2)


penalty = num(10) / integral(num(1), F)
body = (
    penalty * (jump(u) @ jump(v)) - average(gradient(u)) @ jump(v) - average(gradient(v)) @ jump(u)
)
a = form(integral(body, F), v, u)


triangle = basix.CellType.triangle
P1 = basix.create_element(basix.ElementFamily.P, triangle, 1)
DG = basix.create_element(basix.ElementFamily.P, triangle, 1, discontinuous=True)
X = tensor_product(basis_space(cell(triangle), P1), value_space((2,)))
x = (function(X, "x+"), function(X, "x-"))
facets = runtime_array("facets", shape=(2,), dtype=np.int32)
orientations = runtime_array("orientations", shape=(2,), dtype=np.uint8)
sides = tuple(Side(x[i], facets[i], orientations[i]) for i in range(2))
rule = basix.make_quadrature(basix.CellType.interval, 4)

a_h = replace(a, {V: basis_space(D, DG)})
a_ref = pull_back(a_h, sides)
local = discretise(a_ref)
sampled = apply_quadrature(local, rule)
blocks, tables = tabulate_blocks(sampled)
print([block.value_shape for block in blocks.values()])
