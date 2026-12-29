# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

"""Symmetric interior penalty on two triangles with independently oriented traces."""

import basix
import numpy as np

from uflx.arithmetic import num
from uflx.forms import form, function, tensor_product, value_space
from uflx.tensors import index
from uflx_basix.cells import cell
from uflx_basix.discretisation import dofs, tabulate_blocks
from uflx_basix.facets import facet_values, reference_facet_area_vector
from uflx_basix.spaces import function_space
from uflx_extensions.quadrature import weighted_sum
from uflx_extensions.reference_geometry import conormal_density, grad
from uflx_extensions.runtime_arrays import runtime_array
from uflx_jax_compiler.interpreter import trace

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


def traces(w):
    jump = side(0, w[0]) * normals[0] + side(1, w[1]) * normals[1]
    average = (side(0, grad(w[0], x[0])) + side(1, grad(w[1], x[1]))) / num(2)
    return jump, average


jump_u, avg_u = traces(u)
jump_v, avg_v = traces(v)
length = weighted_sum(ds, weights, q)
penalty = num(10) / length
integrand = penalty * (jump_u @ jump_v) - avg_u @ jump_v - avg_v @ jump_u
a = form(weighted_sum(integrand * ds, weights, q), tuple(map(dofs, v)), tuple(map(dofs, u)))
blocks, tables = tabulate_blocks(a)
(vp, vm), (up, um) = a.opened.arguments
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
