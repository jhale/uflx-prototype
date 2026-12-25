# SPDX-License-Identifier: MIT
"""Physical meshes parameterised directly on one reference cell."""

import basix
import numpy as np

from uflx.arithmetic import num
from uflx.calculus import coordinate, directional_derivative, gradient, integral
from uflx.forms import form, function, tensor_product, value_space
from uflx.geometry import create_mesh, induced_side, pull_back
from uflx.passes import lower
from uflx.tensors import tensor
from uflx_basix.cells import cell, create_topology
from uflx_basix.facets import subentity
from uflx_basix.spaces import function_space
from uflx_extensions.quadrature import apply_quadrature
from uflx_jax_compiler.interpreter import trace

edge = basix.CellType.interval


def test_reference_cell_topology_and_restriction():
    K = cell(edge)
    assert K != create_topology(edge)
    assert K.topology is K and K.cell_types == (K,)
    t = coordinate(K)[0]
    assert lower(pull_back(t * t, K[0])) is lower(t * t)
    x = tensor((t, t * t))
    D = create_mesh(x)
    assert D.topology is K and D[0].parameterisation is x
    # The whole interval, viewed as a topology, can induce both endpoint slots.
    points = create_topology(basix.CellType.point, basix.CellType.point)
    ends = induced_side(points, *(subentity(D[0], dimension=0, local_entity=i) for i in range(2)))
    for i in range(2):
        val = lower(ends.source[i].parameterisation)
        assert val is lower(pull_back(x, ends.entries[i][1]))


def test_embedded_stiffness_and_shape_derivative():
    K = cell(edge)
    p1 = basix.create_element(basix.ElementFamily.P, edge, 1)
    X = tensor_product(function_space(K, p1), value_space((2,)))
    x, w = function(X, "x"), function(X, "w")
    E = create_mesh(x)
    V = function_space(E, p1)
    u, v = function(V, "u"), function(V, "v")
    a = integral(gradient(u, E) @ gradient(v, E), E)
    rule = basix.make_quadrature(edge, 2)

    def integrate(a):
        return apply_quadrature(lower(a), *rule)

    coords = np.array([[0.0, 0.0], [3.0, 4.0]])
    stiffness = trace(form(integrate(a), v, u), x)(coords)
    np.testing.assert_allclose(stiffness, np.array([[1.0, -1.0], [-1.0, 1.0]]) / 5, atol=1.0e-6)
    length = integral(num(1), E)
    dl = directional_derivative(length, x, w, at=x)
    np.testing.assert_allclose(trace(integrate(dl), x, w)(coords, coords), 5.0, atol=1.0e-6)
