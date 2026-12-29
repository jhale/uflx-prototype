# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

import basix
import numpy as np
import pytest

from uflx._src.passes import integrals
from uflx._src.passes.contracts import in_core_normal_form
from uflx._src.passes.lowering import lower_spatial
from uflx.arithmetic import num
from uflx.calculus import gradient, integral
from uflx.forms import function, tensor_product, value_space
from uflx.geometry import pull_back
from uflx.passes import expand_arithmetic
from uflx_basix.cells import cell, create_topology
from uflx_basix.facets import interface_chart, interface_values
from uflx_basix.spaces import function_space
from uflx_jax_compiler.interpreter import trace

from ..uflx_basix.meshes import mixed, push_forward, restrictions, square
from .components import symmetric
from .quadrature import integrate_at

P = basix.ElementFamily.P
# The vertex coordinates of the square of test_basix and of its mixed mesh.
SQUARE = [(0, 0), (1, 0), (1, 1), (0, 1)]
MIXED = [(0, 0), (0.5, 0), (1, 0), (0, 1), (0.5, 1), (1, 1)]


def interpolate(V, f, coordinates):
    # The coefficients of the interpolant of f, at the points of the element in each cell.
    U = np.zeros(V.num_dofs)
    T = V.domain
    for j, vertices in enumerate(T.cells):
        E, cell_type = V.elements[j], T.cell_types[j].cell_type
        shapes = basix.create_element(P, cell_type, 1).tabulate(0, E.points)[0, :, :, 0]
        x = shapes @ np.array([coordinates[v] for v in vertices], dtype=float)
        U[list(V.cell_dofs[j])] = [f(p) for p in x]
    return U


def value(e, env):
    out = lower_spatial(integrals.expand_integrals(e))
    out = expand_arithmetic(out)
    assert in_core_normal_form(out)
    before, after = integrate_at(e, env, degree=12), integrate_at(out, env, degree=12)
    assert np.isclose(before, after, rtol=1e-6, atol=1e-9), (before, after)
    return np.real(after)


def jump_squared(u, D, E):
    plus, minus = restrictions(D, E, "+"), restrictions(D, E, "-")

    def energy(interface):
        up, um = interface_values(u, interface)
        return integral((up - um) ** num(2), interface_chart(interface))

    return sum(energy(pair) for pair in zip(plus, minus, strict=True))


@pytest.mark.parametrize("degree", [1, 2])
def test_an_interpolated_polynomial_integrates_exactly(degree):
    D, _, _, geometry = square(cell(basix.CellType.triangle))
    element = basix.create_element(P, basix.CellType.triangle, degree)
    V = function_space(D.topology, element, element)
    uT = function(V, "u")
    u = push_forward(uT, D)
    f = (lambda x: 1 + x[0] + 2 * x[1]) if degree == 1 else (lambda x: x[0] ** 2 + x[0] * x[1])
    env = geometry | {uT: interpolate(V, f, SQUARE)}
    expected = 2.5 if degree == 1 else 1 / 3 + 1 / 4
    assert np.isclose(value(integral(u, D), env), expected)
    assert np.isclose(value(integral(gradient(u, D)[1], D), env), 2 if degree == 1 else 0.5)


def test_matching_cell_local_coefficients_make_traces_continuous():
    D, E, _, geometry = square(cell(basix.CellType.triangle))
    rng = np.random.default_rng(3)
    for degree in (1, 2):
        element = basix.create_element(P, basix.CellType.triangle, degree)
        V = function_space(D.topology, element, element)
        uT = function(V, "u")
        coefficients = geometry | {uT: interpolate(V, lambda x: np.cos(x[0] + 2 * x[1]), SQUARE)}
        assert np.isclose(
            value(jump_squared(push_forward(uT, D), D, E), coefficients), 0, atol=1e-10
        )
    element = basix.create_element(P, basix.CellType.triangle, 1, discontinuous=True)
    W = function_space(D.topology, element, element)
    wT = function(W, "w")
    w = push_forward(wT, D)
    assert value(jump_squared(w, D, E), geometry | {wT: rng.normal(size=W.num_dofs)}) > 1e-3
    # A discontinuous space that interpolates a continuous function has no jump either.
    env = geometry | {wT: interpolate(W, lambda x: 1 + x[0] - x[1], SQUARE)}
    assert np.isclose(value(jump_squared(w, D, E), env), 0, atol=1e-10)


def test_a_continuous_space_on_triangles_and_a_quadrilateral():
    D, E, _, geometry = mixed()
    elements = tuple(basix.create_element(P, K.cell_type, 2) for K in D.topology.cell_types)
    V = function_space(D.topology, *elements)
    uT = function(V, "u")
    u = push_forward(uT, D)
    env = geometry | {uT: interpolate(V, lambda x: x[0] ** 2 + x[0] * x[1] - x[1], MIXED)}
    assert np.isclose(value(integral(u, D), env), 1 / 3 + 1 / 4 - 1 / 2)
    assert np.isclose(value(jump_squared(u, D, E), env), 0, atol=1e-10)


@pytest.mark.parametrize("shape", [(2,), (2, 2)])
def test_product_coefficients_accept_one_value_per_scalar_dof(shape):
    triangle = basix.CellType.triangle
    T = create_topology(triangle, triangle)
    p1 = basix.create_element(P, triangle, 1)
    V = tensor_product(function_space(T, p1, p1), value_space(shape))
    u = function(V, "u")
    values = np.arange(2 * p1.dim * np.prod(shape), dtype=float).reshape(-1, *shape)
    sample = trace(pull_back(u, T[1]), u, T[1].source)

    for coefficients in (values, values.ravel()):
        result = sample(coefficients, p1.points[1])
        np.testing.assert_allclose(result, values[p1.dim + 1])

    with pytest.raises(ValueError, match="expected coefficient shape"):
        sample(values.swapaxes(0, 1), p1.points[1])


def test_symmetric_coefficients_and_gradient_on_second_cell():
    triangle = basix.CellType.triangle
    T = create_topology(triangle, triangle)
    p1 = basix.create_element(P, triangle, 1)
    V = tensor_product(function_space(T, p1, p1), value_space((3,)))
    u = function(V, "stress")
    K = T.cell_types[1]
    field = pull_back(u, T[1])
    point = np.array([0.3, 0.4])
    packed = np.arange(2 * p1.dim * 3, dtype=float).reshape(-1, 3) ** 2
    full = packed[p1.dim :, [[0, 1], [1, 2]]]
    rows = p1.tabulate(1, point[None, :])[:, 0, :, 0]

    sample = trace(symmetric(field), u, K)
    for coefficients in (packed, packed.ravel()):
        np.testing.assert_allclose(
            sample(coefficients, point), np.einsum("a,aij->ij", rows[0], full)
        )
    deriv = trace(lower_spatial(gradient(symmetric(field), K)), u, K)
    np.testing.assert_allclose(deriv(packed, point), np.einsum("ka,aij->ijk", rows[1:], full))
