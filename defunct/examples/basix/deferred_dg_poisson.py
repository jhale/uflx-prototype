# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

# %% [markdown]
"""# Delay trace evaluation by binding the linear functionals of each DG side"""

# %%

import basix
import numpy as np

from uflx import forms, optimisation
from uflx.arithmetic import num
from uflx.calculus import integral
from uflx.forms import form, function, tensor_product, value_space
from uflx_basix.cells import cell
from uflx_basix.discretisation import discretise, tabulate
from uflx_basix.facets import facet_trace, reference_facet_area_vector
from uflx_basix.spaces import function_space
from uflx_extensions import quadrature
from uflx_extensions.reference_geometry import conormal_density, grad
from uflx_extensions.runtime_arrays import runtime_array


def restrict(f, side):
    _, number, orientation = side
    return facet_trace(f, local_facet=number, permutation=orientation)


def geometry(side):
    x, number, _ = side
    N = reference_facet_area_vector(x.domain, number)
    n, ds = conormal_density(x, N)
    return restrict(n, side), restrict(ds, side)


def jump(w, F):
    plus, minus = F
    n0, _ = geometry(plus)
    n1, _ = geometry(minus)
    return restrict(w[0], plus) * n0 + restrict(w[1], minus) * n1


def average(fields, F):
    plus, minus = F
    return (restrict(fields[0], plus) + restrict(fields[1], minus)) / num(2)


def integrate(f, F):
    _, ds = geometry(F[0])
    return integral(f * ds, cell(basix.CellType.interval))


def sipg(v, u, F):
    def gradients(w):
        return tuple(grad(wi, x) for wi, (x, _, _) in zip(w, F, strict=True))

    jump_u, jump_v = jump(u, F), jump(v, F)
    avg_u = average(gradients(u), F)
    avg_v = average(gradients(v), F)
    penalty = num(10) / integrate(num(1), F)
    integrand = penalty * (jump_u @ jump_v) - avg_u @ jump_v - avg_v @ jump_u

    return form(integrate(integrand, F), v, u)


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

F = tuple((x[i], facets[i], orientations[i]) for i in range(2))
a = sipg(v, u, F)
local = discretise(a)
optimised = optimisation.optimise(local)

edge = cell(basix.CellType.interval)
W = forms.function_space("W", edge, ())
rule = basix.make_quadrature(edge.cell_type, 4)
Q = quadrature.discrete_integral(forms.dual_space(W), rule)
sampled = quadrature.apply_quadrature(optimised, Q)
blocks, tables = tabulate(sampled)
print([block.value_shape for block in blocks.values()])
