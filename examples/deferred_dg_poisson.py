# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

"""Delay trace evaluation by binding the linear functionals of each DG side."""

from dataclasses import dataclass

import basix
import numpy as np

from uflx import nodes
from uflx.arithmetic import num
from uflx.calculus import integral
from uflx.forms import form, function, tensor_product, value_space
from uflx_basix.cells import cell
from uflx_basix.discretisation import discretise, dofs, tabulate_blocks
from uflx_basix.facets import facet_trace, reference_facet_area_vector
from uflx_basix.spaces import function_space
from uflx_extensions.reference_geometry import conormal_density, grad
from uflx_extensions.runtime_arrays import runtime_array
from uflx_jax_compiler.interpreter import trace


@dataclass(frozen=True, slots=True)
class Side:
    x: nodes.Function
    number: nodes.AbstractExpression
    orientation: nodes.AbstractExpression


def restrict(f, S):
    return facet_trace(f, local_facet=S.number, permutation=S.orientation)


def geometry(S):
    N = reference_facet_area_vector(S.x.domain, S.number)
    n, ds = conormal_density(S.x, N)
    return restrict(n, S), restrict(ds, S)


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
        return tuple(grad(wi, S.x) for wi, S in zip(w, F, strict=True))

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

F = tuple(Side(x[i], facets[i], orientations[i]) for i in range(2))
a = sipg(v, u, F)
local = discretise(a)

rule = basix.make_quadrature(basix.CellType.interval, 4)
blocks, tables = tabulate_blocks(local, rule=rule)
(vp, vm), (up, um) = local.opened.arguments
kernels = {
    key: trace(block, *map(dofs, x), facets, orientations, *tables) for key, block in blocks.items()
}


def matrix(plus, minus, local_facets, permutations):
    values = {
        key: kernel(plus, minus, local_facets, permutations, *tables.values())
        for key, kernel in kernels.items()
    }
    return np.block([[values[vp, up], values[vp, um]], [values[vm, up], values[vm, um]]])


# The shared diagonal runs in opposite directions on the two reference edges.
plus = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
minus = np.array([[1.0, 1.0], [0.0, 1.0], [1.0, 0.0]])
A = matrix(plus, minus, np.array([0, 0], np.int32), np.array([0, 1], np.uint8))
print(A)
