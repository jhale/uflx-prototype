# SPDX-License-Identifier: MIT
"""Tangential derivatives, independent parents and fields on the facet itself."""

import basix
import numpy as np
import pytest

from uflx.calculus import divergence, gradient, integral
from uflx.forms import form, function, tensor_product, value_space
from uflx.geometry import domain, facet, normals, traces
from uflx_basix.cells import cell
from uflx_basix.discretisation import discretise, dofs, tabulate
from uflx_basix.reconstruction import Side, pull_back
from uflx_basix.spaces import function_space
from uflx_extensions.quadrature import apply_quadrature
from uflx_jax_compiler.interpreter import trace


def triangle(label, ambient):
    K = cell(basix.CellType.triangle)
    P = basix.create_element(basix.ElementFamily.P, K.cell_type, 1)
    D = domain(label, 2, ambient)
    X = tensor_product(function_space(K, P), value_space((ambient,)))
    x = function(X, ("x", label))
    return D, x, function_space(D, P)


def evaluate(a, sides, *coords, entity=basix.CellType.interval):
    local = discretise(pull_back(a, sides))
    rule = basix.make_quadrature(entity, 3)

    def run(expr, tables):
        kernel = trace(expr, *(dofs(s.x) for s in sides), *tables)
        return np.asarray(kernel(*coords, *tables.values()))

    explicit = run(*tabulate(apply_quadrature(local, rule)))
    direct = run(*tabulate(local, rule=rule))
    np.testing.assert_allclose(direct, explicit, atol=1e-6)
    return explicit


@pytest.mark.parametrize("ambient", [2, 3])
def test_tangential_and_parent_derivatives(ambient):
    D, x, V = triangle("D", ambient)
    F = facet("edge", D)
    u = function(V, "u")
    side = Side(x, 0, 1)
    coords = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 1.0, 1.0]])[:, :ambient]
    tangent = coords[2] - coords[1]
    length = np.linalg.norm(tangent)
    # u is the first physical coordinate. The parent gradient is e_0.
    (field,) = traces(u, F)
    (full,) = traces(gradient(u), F)
    for g, expected in [
        (full, np.eye(ambient)[0]),
        (gradient(field), tangent[0] * tangent / length**2),
    ]:
        values = evaluate(form(integral(g[0], F), u), (side,), coords)
        np.testing.assert_allclose(values @ coords[:, 0] / length, expected[0], atol=1e-6)


def test_distinct_parent_traces():
    D, x, V = triangle("D", 2)
    E, y, W = triangle("E", 2)
    F = facet("shared", D, E)
    u, v = function(V, "u"), function(W, "v")
    p, m = traces((u, v), F)
    sides = Side(x, 0, 0), Side(y, 0, 1)
    X = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    Y = np.array([[1.0, 1.0], [0.0, 1.0], [1.0, 0.0]])
    a = form(integral(gradient(p) @ gradient(m), F), u, v)
    K = evaluate(a, sides, X, Y)
    expected = np.outer([0, -1, 1], [0, 1, -1]) / np.sqrt(2)
    np.testing.assert_allclose(K, expected, atol=1e-6)


@pytest.mark.parametrize("permutation", [0, 1])
def test_intrinsic_field(permutation):
    D, x, V = triangle("D", 2)
    F = facet("edge", D)
    interval = basix.CellType.interval
    P = basix.create_element(basix.ElementFamily.P, interval, 1)
    u = function(V, "u")
    v = function(function_space(F, P), "v")
    (p,) = traces(u, F)
    X = np.array([[0.0, 0.0], [2.0, 0.0], [0.0, 1.0]])
    sides = (Side(x, 0, permutation),)
    a = form(integral(gradient(p) @ gradient(v), F), u, v)
    K = evaluate(a, sides, X)
    expected = np.outer([0, -1, 1], [-1, 1]) * (-1) ** permutation / np.sqrt(5)
    np.testing.assert_allclose(K, expected, atol=1e-6)


@pytest.mark.parametrize("orientation", [0, 1])
def test_intrinsic_piola(orientation):
    K = cell(basix.CellType.tetrahedron)
    D = domain("solid", 3, 3)
    F = facet("face", D)
    P = basix.create_element(basix.ElementFamily.P, K.cell_type, 1)
    x = function(tensor_product(function_space(K, P), value_space((3,))), "x")
    triangle = basix.CellType.triangle
    RT = basix.create_element(basix.ElementFamily.RT, triangle, 1)
    v = function(function_space(F, RT), "v")
    X = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 1.0]])
    sides = (Side(x, 3, orientation),)
    a = form(integral(v[0], F), v)
    result = evaluate(a, sides, X, entity=triangle)
    # The surface density cancels the Piola denominator on the oriented face.
    points, weights = basix.make_quadrature(triangle, 3)
    basis = RT.tabulate(0, points)[0]
    expected = 2 * weights @ basis[:, :, orientation]
    np.testing.assert_allclose(result, expected, atol=1e-6)


def test_curved_face_piola_gradient():
    K = cell(basix.CellType.tetrahedron)
    D = domain("solid", 3, 3)
    F = facet("face", D)
    P = basix.create_element(basix.ElementFamily.P, K.cell_type, 2)
    x = function(tensor_product(function_space(K, P), value_space((3,))), "x")
    triangle = basix.CellType.triangle
    RT = basix.create_element(basix.ElementFamily.RT, triangle, 1)
    v = function(function_space(F, RT), "v")
    X = P.points.copy()
    X[:, 0] += 0.5 * X[:, 0] ** 2
    a = form(integral(gradient(v)[1, 0], F), v)
    result = evaluate(a, (Side(x, 3, 0),), X, entity=triangle)

    # x = s + s²/2, y = t. The y component is q_y/(1+s).
    points, weights = basix.make_quadrature(triangle, 3)
    basis = RT.tabulate(1, points)
    scale = 1 + points[:, :1]
    expected = weights @ (basis[1, :, :, 1] / scale - basis[0, :, :, 1] / scale**2)
    np.testing.assert_allclose(result, expected, atol=1e-6)


def test_curved_edge_normal_derivative():
    D, _, V = triangle("D", 2)
    K = cell(basix.CellType.triangle)
    P = basix.create_element(basix.ElementFamily.P, K.cell_type, 2)
    x = function(tensor_product(function_space(K, P), value_space((2,))), "x")
    X = P.points.copy()
    X[:, 1] += 0.5 * X[:, 0] ** 2
    F = facet("edge", D)
    (n,) = normals(F)
    u = function(V, "u")
    (p,) = traces(u, F)
    a = form(integral(gradient(n)[0, 0] * p, F), u)
    result = evaluate(a, (Side(x, 2, 0),), X)

    # The outward normal along (s, s²/2) is (s, -1)/sqrt(1+s²).
    points, weights = basix.make_quadrature(basix.CellType.interval, 3)
    s = points[:, 0]
    expected = (weights / (1 + s**2) ** 2) @ np.column_stack((1 - s, s, 0 * s))
    np.testing.assert_allclose(result, expected, atol=1e-6)


def test_intrinsic_divergence_on_curved_face():
    K = cell(basix.CellType.tetrahedron)
    D = domain("solid", 3, 3)
    F = facet("face", D)
    P = basix.create_element(basix.ElementFamily.P, K.cell_type, 2)
    x = function(tensor_product(function_space(K, P), value_space((3,))), "x")
    triangle = basix.CellType.triangle
    RT = basix.create_element(basix.ElementFamily.RT, triangle, 1)
    v = function(function_space(F, RT), "v")
    X = P.points.copy()
    X[:, 2] += 0.5 * X[:, 0] ** 2
    a = form(integral(divergence(v), F), v)
    result = evaluate(a, (Side(x, 3, 1),), X, entity=triangle)

    # The Piola divergence commutes with integration on the oriented face.
    points, weights = basix.make_quadrature(triangle, 3)
    basis = RT.tabulate(1, points)
    expected = weights @ (basis[1, :, :, 0] + basis[2, :, :, 1])
    np.testing.assert_allclose(result, expected, atol=1e-6)
