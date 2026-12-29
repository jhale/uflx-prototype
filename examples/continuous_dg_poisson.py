# SPDX-License-Identifier: MIT
"""Interior penalty Poisson using a two-sided scalar trace on a named facet."""

import basix
import numpy as np

from uflx.arithmetic import num
from uflx.binding import open_scope, replace
from uflx.calculus import gradient, integral
from uflx.forms import (
    dual_space,
    form,
    function,
    function_space,
    partial,
    tensor_product,
    value_space,
)
from uflx.geometry import domain
from uflx.tensors import component_tensor, index
from uflx_basix.cells import cell
from uflx_basix.discretisation import discretise, dofs, tabulate_blocks
from uflx_basix.reconstruction import Side
from uflx_basix.reconstruction import pull_back as pull_back_form
from uflx_basix.spaces import function_space as basis_space
from uflx_extensions.quadrature import apply_quadrature
from uflx_extensions.runtime_arrays import runtime_array
from uflx_jax_compiler.interpreter import trace


def pull_back(A, sides):
    """Open the outer trace and normal slots before pulling back the bilinear form."""
    a, (T, n) = open_scope(A)
    return pull_back_form(a, sides, trace=T, normal=n)


D = domain("Ω", 2, 2)
F = domain("F", 1, 2)
V = function_space("V", D, ())
W = function_space("W", F, (2,))
N = function_space("N", F, (2, 2))
T = function(tensor_product(dual_space(V), W), "T")
n = function(N, "n")
u, v = function(V, "u"), function(V, "v")


def jump(w):
    t = partial(T, w)
    return t[0] * n[0] + t[1] * n[1]


def average_gradient(w):
    i = index("i")
    g = component_tensor(partial(T, gradient(w)[i]), i)
    return (g[0] + g[1]) / num(2)


penalty = num(10) / integral(num(1), F)
body = penalty * (jump(u) @ jump(v)) - average_gradient(u) @ jump(v) - average_gradient(v) @ jump(u)
a = form(integral(body, F), v, u)
family = form(a, T, n)

triangle = basix.CellType.triangle
P1 = basix.create_element(basix.ElementFamily.P, triangle, 1)
DG = basix.create_element(basix.ElementFamily.P, triangle, 1, discontinuous=True)
X = tensor_product(basis_space(cell(triangle), P1), value_space((2,)))
x = (function(X, "x+"), function(X, "x-"))
facets = runtime_array("facets", shape=(2,), dtype=np.int32)
orientations = runtime_array("orientations", shape=(2,), dtype=np.uint8)
sides = tuple(Side(x[i], facets[i], orientations[i]) for i in range(2))
rule = basix.make_quadrature(basix.CellType.interval, 4)

family_h = replace(family, {V: basis_space(D, DG)})
a_ref = pull_back(family_h, sides)
local = discretise(a_ref)
sampled = apply_quadrature(local, rule)
blocks, tables = tabulate_blocks(sampled)
(vp, vm), (up, um) = sampled.opened.arguments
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
