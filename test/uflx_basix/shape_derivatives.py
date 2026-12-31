# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

import basix

from uflx.arithmetic import num
from uflx.calculus import coordinate, gradient
from uflx.forms import function
from uflx.geometry import coordinate_chart, induced_chart
from uflx.tensors import tensor
from uflx_basix.cells import cell
from uflx_basix.spaces import function_space

from ..testutil import integrate
from .meshes import grouped_topology, push_forward, restrictions

P, RT = basix.ElementFamily.P, basix.ElementFamily.RT
K, I = cell(basix.CellType.triangle), cell(basix.CellType.interval)
T = grouped_topology((K,), (((0, 1, 2), (0, 2, 3)),), ())
BOUNDARY = grouped_topology((I,), (((0, 1), (1, 2), (2, 3), (0, 3)),), ((("inside", T, 0),),))
p1 = basix.create_element(P, K.cell_type, 1)
X = function_space(T, p1, p1)
x0, x1 = function(X, "x0"), function(X, "x1")
v0, v1 = function(X, "v0"), function(X, "v1")
D = coordinate_chart(tensor((x0, x1)))


def functionals():
    p2 = basix.create_element(P, K.cell_type, 2)
    rt = basix.create_element(RT, K.cell_type, 1)
    u = push_forward(function(function_space(T, p2, p2), "u"), D)
    w = push_forward(function(function_space(T, rt, rt), "w"), D)
    g, y = gradient(u, D), coordinate(D)
    return {
        "area": integrate(num(1), D),
        "energy": integrate(g[0] * g[0] + g[1] * g[1], D),
        "field in the coordinates": integrate(y[0] * y[0] * y[1], D),
        "perimeter": sum(
            integrate(num(1), induced_chart(c, chart)) for c, chart, _ in restrictions(D, BOUNDARY)
        ),
        "mass of a Raviart-Thomas function": integrate(w[0] * w[0] + w[1] * w[1], D),
    }
