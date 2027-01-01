# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

import basix

from uflx.arithmetic import num
from uflx.calculus import coordinate, gradient, reference_integral
from uflx.domains import disjoint_union
from uflx.forms import variable
from uflx.geometry import (
    composition,
    contravariant_piola,
    induced_map,
    inverse,
    parametrisation,
    pull_back,
)
from uflx.tensors import tensor
from uflx_basix.cells import cell
from uflx_basix.spaces import function_space

from .meshes import boundary, restrictions

P, RT = basix.ElementFamily.P, basix.ElementFamily.RT
K, I = cell(basix.CellType.triangle), cell(basix.CellType.interval)
T = disjoint_union(K, K)
BOUNDARY = boundary(T, I)
p1 = basix.create_element(P, K.cell_type, 1)
X = function_space(T, p1, p1)
x0, x1 = variable("x0", X), variable("x1", X)
v0, v1 = variable("v0", X), variable("v1", X)
D = parametrisation(tensor((x0, x1)))


def functionals():
    p2 = basix.create_element(P, K.cell_type, 2)
    rt = basix.create_element(RT, K.cell_type, 1)
    u = pull_back(variable("u", function_space(T, p2, p2)), inverse(D.target), composition)
    w = pull_back(variable("w", function_space(T, rt, rt)), inverse(D.target), contravariant_piola)
    g, y = gradient(u, D.target), coordinate(D.target)
    return {
        "area": reference_integral(num(1), D),
        "energy": reference_integral(g[0] * g[0] + g[1] * g[1], D),
        "field in the coordinates": reference_integral(y[0] * y[0] * y[1], D),
        "perimeter": sum(
            reference_integral(num(1), induced_map(c, inclusion))
            for c, inclusion, _ in restrictions(D, BOUNDARY, "inside")
        ),
        "mass of a Raviart-Thomas function": reference_integral(w[0] * w[0] + w[1] * w[1], D),
    }
