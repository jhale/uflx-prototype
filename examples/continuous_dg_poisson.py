# SPDX-License-Identifier: MIT
"""Interior penalty Poisson using a two-sided scalar trace on a named facet."""

from dataclasses import dataclass

import basix
import numpy as np

from uflx import nodes
from uflx.arithmetic import num
from uflx.binding import replace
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


@dataclass(frozen=True, slots=True)
class Facet:
    domain: nodes.Domain
    trace: nodes.Function
    normal: nodes.Function


def facet(label, parent, count):
    """Declare symbols independently of the spaces used to approximate fields."""
    dim = parent.geometric_dimension
    F = domain(label, parent.dimension - 1, dim)
    S = function_space(("scalar", F), parent, ())
    W = function_space("traces", F, (count,))
    N = function_space("normals", F, (count, dim))
    return Facet(F, function(tensor_product(dual_space(S), W), "T"), function(N, "n"))


def traces(w, F):
    axes = tuple(index(("component", w, i)) for i in range(len(w.value_shape)))
    values = component_tensor(partial(F.trace, w[axes]), *axes)
    return tuple(values[s] for s in range(F.trace.value_shape[0]))


def pull_back(a, F, sides):
    return pull_back_form(a, sides, trace=F.trace, normal=F.normal)


D = domain("Ω", 2, 2)
F = facet("F", D, 2)
V = function_space("V", D, ())
u, v = function(V, "u"), function(V, "v")


def jump(w):
    p, m = traces(w, F)
    return p * F.normal[0] + m * F.normal[1]


def average(w):
    p, m = traces(w, F)
    return (p + m) / num(2)


penalty = num(10) / integral(num(1), F.domain)
body = (
    penalty * (jump(u) @ jump(v)) - average(gradient(u)) @ jump(v) - average(gradient(v)) @ jump(u)
)
a = form(integral(body, F.domain), v, u)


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
a_ref = pull_back(a_h, F, sides)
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
