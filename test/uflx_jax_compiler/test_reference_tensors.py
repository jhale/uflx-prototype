# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Reference contractions through the public form tracing interface."""

import basix
import jax
import numpy as np
import pytest

from uflx.arithmetic import logarithm, num
from uflx.calculus import coordinate, curl, divergence, gradient, integral
from uflx.forms import form, function
from uflx.geometry import euclidean_space, push_forward
from uflx.nodes import EuclideanSpace, Mesh
from uflx.passes import lower
from uflx.tensors import tensor
from uflx_basix.cells import create_topology
from uflx_basix.spaces import function_space, tensor_product
from uflx_extensions.quadrature import apply_quadrature
from uflx_jax_compiler._evaluation.finite_elements import fields
from uflx_jax_compiler.interpreter import trace


def _constant_shapes(kernel, *data):
    return [np.shape(c) for c in jax.make_jaxpr(kernel)(*data).consts]


def test_shared_reference_form_is_computed_once():
    T = create_topology(basix.CellType.interval)
    (K,) = T.cell_types
    p1 = basix.create_element(basix.ElementFamily.P, K.cell_type, 1)
    (U,) = function_space(T, p1)
    u = function(U, "u")
    sampled = apply_quadrature(integral(u, K), *basix.make_quadrature(K.cell_type, 2))
    load = form(sampled, (u,))
    expr = load
    for _ in range(6):
        expr = expr + expr
    kernel = trace(expr)
    single = jax.make_jaxpr(trace(load))().jaxpr.eqns
    combined = jax.make_jaxpr(kernel)().jaxpr.eqns
    assert len(combined) == len(single) + 6
    np.testing.assert_allclose(jax.jit(kernel)(), [32.0, 32.0])


@pytest.mark.parametrize("cell_type", [basix.CellType.triangle, basix.CellType.tetrahedron])
@pytest.mark.parametrize("symmetric", [True, False], ids=["poisson", "mixed-partial"])
@pytest.mark.parametrize("degree", [1, 2])
def test_affine_reference_matrices(cell_type, symmetric, degree):
    T = create_topology(cell_type)
    dim = T.dimension
    p1 = basix.create_element(basix.ElementFamily.P, cell_type, 1)
    element = basix.create_element(basix.ElementFamily.P, cell_type, degree)
    x = function(tensor_product(function_space(T, p1), euclidean_space((dim,))), "x")
    mesh = Mesh(x, EuclideanSpace((dim,), "real"))
    V = function_space(T, element)
    v, u = function(V, "v"), function(V, "u")
    gv, gu = (gradient(push_forward(f, mesh, V.law), mesh) for f in (v, u))
    a = lower(integral(gv @ gu if symmetric else gv[0] * gu[1], mesh))
    rule = basix.make_quadrature(cell_type, 2)
    kernel = trace(form(apply_quadrature(a, *rule), (v, u)), x)
    reference_form = form(a, (v, u))
    inputs = (x, reference_form.opened.body)
    ordinary = trace(reference_form, *inputs)

    coord = p1.points.copy()
    coord[:, 0] += 0.15 * coord[:, 1]
    coords = np.stack([coord, coord[::-1]])
    # The first call is inside jit/vmap. Only concrete reference arrays may be cached.
    with jax.checking_leaks():
        result = jax.jit(jax.vmap(kernel))(coords)
    reference = jax.vmap(lambda t: ordinary(t, rule))
    np.testing.assert_allclose(result, reference(coords), atol=2e-13)
    direction = np.cos(coords)
    tangent = jax.jvp(jax.vmap(kernel), (coords,), (direction,))[1]
    expected = jax.jvp(reference, (coords,), (direction,))[1]
    np.testing.assert_allclose(tangent, expected, atol=2e-13)
    n = dim * (dim + 1) // 2 if symmetric else dim**2
    assert (n, element.dim, element.dim) not in _constant_shapes(kernel, coord)


@pytest.mark.parametrize("degree", [0, 1])
def test_nonlinear_coefficient_with_two_rules(degree):
    T = create_topology(basix.CellType.triangle)
    (K,) = T.cell_types
    P = basix.ElementFamily.P
    E = basix.create_element(P, K.cell_type, degree, discontinuous=degree == 0)
    p2 = basix.create_element(P, K.cell_type, 2)
    (C,) = function_space(T, E)
    c = function(C, "c")
    (V,) = function_space(T, p2)
    v, u = [function(V, name) for name in ("v", "u")]
    mass = integral(v * u * logarithm(num(1) + c * c), K)
    weight = integral(v * u, K)
    rule = (np.array([[0.12, 0.23], [0.41, 0.17]]), np.array([0.31, 0.29]))
    user_rule = basix.make_quadrature(K.cell_type, 4)
    a = apply_quadrature(mass, *rule)
    sampled = form(a + weight, (v, u))
    reference = form(mass + weight, (v, u))
    combined = trace(sampled, c, sampled.opened.body.second)
    ordinary = trace(reference, c, reference.opened.body.first, reference.opened.body.second)
    dofs = np.linspace(0.5, 1.3, E.dim)
    np.testing.assert_allclose(
        jax.jit(combined)(dofs, user_rule),
        ordinary(dofs, rule, user_rule),
        atol=1e-13,
    )

    if degree == 0:
        # The very same kernel can be given a field function. Its point dependence
        # is determined by the caller, even in a space with constant basis functions.
        field = lambda p: 0.5 + p[0]
        np.testing.assert_allclose(
            combined(field, user_rule),
            ordinary(field, rule, user_rule),
            atol=1e-13,
        )


def test_repeated_common_coefficient_in_different_monomials():
    T = create_topology(basix.CellType.interval)
    (K,) = T.cell_types
    element = basix.create_element(basix.ElementFamily.P, K.cell_type, 1)
    (V,) = function_space(T, element)
    v, u = function(V, "v"), function(V, "u")
    p0 = basix.create_element(basix.ElementFamily.P, K.cell_type, 0, discontinuous=True)
    (C,) = function_space(T, p0)
    c = function(C, "c")
    body = integral(c * c * v * u + c * c * c * gradient(v, K)[0] * u, K)
    rule = basix.make_quadrature(K.cell_type, 2)
    evaluate = jax.jit(trace(form(apply_quadrature(body, *rule), (v, u)), c))
    mass = np.array([[2, 1], [1, 2]]) / 6
    derivative = np.array([[-1, -1], [1, 1]]) / 2
    for value in (-2.0, 0.0, 3.0):
        np.testing.assert_allclose(
            evaluate(np.array([value])), value**2 * mass + value**3 * derivative
        )


def test_fixed_basis_table_precision(monkeypatch):
    T = create_topology(basix.CellType.triangle)
    (K,) = T.cell_types
    p2 = basix.create_element(basix.ElementFamily.P, K.cell_type, 2)
    (V,) = function_space(T, p2)
    v = function(V, "v")
    rule = basix.make_quadrature(K.cell_type, 2)
    integral_v = integral(v, K)
    L = form(apply_quadrature(integral_v, *rule), (v,))
    kernel = trace(L)
    reference = form(integral_v, (v,))
    ordinary = trace(reference, reference.opened.body)

    def traced_basis(*args):
        pytest.fail("Fixed scalar basis values should be tabulated by Basix at quadrature points")

    for x64 in (False, True):
        jax.config.update("jax_enable_x64", x64)
        expected = ordinary(rule)
        with monkeypatch.context() as patch:
            patch.setattr(fields, "tabulate_rows", traced_basis)
            result = kernel()
        assert result.dtype == expected.dtype == (np.float64 if x64 else np.float32)
        np.testing.assert_allclose(result, expected, atol=1e-7 if not x64 else 1e-14)


def test_explicit_point_measure_in_a_sampled_form():
    T = create_topology(basix.CellType.triangle)
    (K,) = T.cell_types
    p2 = basix.create_element(basix.ElementFamily.P, K.cell_type, 2)
    (V,) = function_space(T, p2)
    v = function(V, "v")
    rule = basix.make_quadrature(K.cell_type, 2)
    sampled = apply_quadrature(integral(v, K), *rule)
    L = form(sampled, (v,))
    original = sampled.opened.body.second
    with pytest.raises(ValueError, match="bound expression"):
        trace(L, (original, original.integration_domain))
    point_integral = L.opened.body.opened.body.second
    reweighted = trace(L, (point_integral, point_integral.integration_domain))
    actual = reweighted((np.empty((2, 0)), [0.2, 0.3]))
    np.testing.assert_allclose(actual, 0.5 * trace(L)(), atol=1e-14)


def test_affine_rt_divergence_reference_matrix():
    triangle = basix.CellType.triangle
    T = create_topology(triangle)
    p1 = basix.create_element(basix.ElementFamily.P, triangle, 1)
    x = function(tensor_product(function_space(T, p1), euclidean_space((2,))), "x")
    mesh = Mesh(x, EuclideanSpace((2,), "real"))
    rt = basix.create_element(basix.ElementFamily.RT, triangle, 2)
    V = function_space(T, rt)
    u, v = (function(V, label) for label in ("u", "v"))
    du, dv = (divergence(push_forward(f, mesh, V.law), mesh) for f in (u, v))
    points, weights = basix.make_quadrature(triangle, 2)
    sampled = apply_quadrature(lower(integral(du * dv, mesh)), points, weights)
    kernel = trace(form(sampled, (v, u)), x)

    derivatives = rt.tabulate(1, points)
    div = derivatives[1, :, :, 0] + derivatives[2, :, :, 1]
    reference = (div.T * weights) @ div
    vertices = np.array([[0.2, -0.1], [1.3, 0.4], [-0.3, 1.2]])
    for coords in (vertices, vertices[::-1]):
        det = np.linalg.det(coords[1:] - coords[0])
        np.testing.assert_allclose(jax.jit(kernel)(coords), reference / abs(det), atol=1e-13)


def test_surface_curl_orientation():
    triangle = basix.CellType.triangle
    T = create_topology(triangle)
    p1 = basix.create_element(basix.ElementFamily.P, triangle, 1)
    ambient = euclidean_space((3,))
    x = function(tensor_product(function_space(T, p1), ambient), "x")
    mesh = Mesh(x, ambient)
    rule = basix.make_quadrature(triangle, 2)

    # A fixed ambient field with curl (0, 0, 1). Its flux through the
    # triangle changes sign when the local parametrisation is reversed.
    field = tensor((num(0), coordinate(mesh)[0], num(0)))
    flux = integral(curl(field, mesh), mesh)
    evaluate = trace(apply_quadrature(lower(flux), *rule), x)
    vertices = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 1.0], [0.0, 3.0, 2.0]])
    np.testing.assert_allclose(evaluate(vertices), 3.0)
    np.testing.assert_allclose(evaluate(vertices[::-1]), -3.0)

    # For covariant basis functions the integrated curl is invariant
    # under the cell map, including a change of local orientation.
    element = basix.create_element(basix.ElementFamily.N1E, triangle, 2)
    u = function(function_space(mesh, element), "u")
    sampled = apply_quadrature(lower(integral(curl(u, mesh), mesh)), *rule)
    kernel = trace(form(sampled, (u,)), x)
    points, weights = rule
    _, dr, ds = element.tabulate(1, points)
    expected = weights @ (dr[..., 1] - ds[..., 0])
    for coords in (vertices, vertices[::-1]):
        np.testing.assert_allclose(kernel(coords), expected, atol=1e-13)


@pytest.mark.parametrize("family", [basix.ElementFamily.RT, basix.ElementFamily.N1E])
def test_piola_product_rule_on_curved_surface(family):
    cell = basix.CellType.triangle
    geometry = basix.create_element(basix.ElementFamily.P, cell, 2)
    ambient = euclidean_space((3,))
    x = function(tensor_product(function_space(create_topology(cell), geometry), ambient), "x")
    mesh = Mesh(x, ambient)
    element = basix.create_element(family, cell, 2)
    u = function(function_space(mesh, element), "u")
    op = divergence if family == basix.ElementFamily.RT else curl
    h = coordinate(mesh)[0]
    field = h * u + u / num(2)
    points, weights = basix.make_quadrature(cell, 5)
    body = lower(integral(op(field, mesh), mesh))
    sampled = apply_quadrature(body, points, weights)
    kernel = trace(form(sampled, (u,)), x)

    r, s = geometry.points.T
    coords = np.column_stack((r + r * s, s, r * r - s * s))
    H, Hr, Hs = geometry.tabulate(1, points)[..., 0] @ coords[:, 0]
    B, Dr, Ds = element.tabulate(1, points)
    # Differentiate both the varying scalar and the reference basis.
    dr = Hr[:, None, None] * B + (H + 0.5)[:, None, None] * Dr
    ds = Hs[:, None, None] * B + (H + 0.5)[:, None, None] * Ds
    expected = dr[..., 0] + ds[..., 1] if op is divergence else dr[..., 1] - ds[..., 0]
    np.testing.assert_allclose(kernel(coords), weights @ expected, atol=1e-12)
