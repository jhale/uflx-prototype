# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Compiler basis-table inputs for reference-cell kernels."""

import basix
import jax
import numpy as np
import pytest

from uflx.arithmetic import num
from uflx.calculus import coordinate, gradient, integral
from uflx.forms import form, function
from uflx.geometry import domain_map, euclidean_space, pull_back, push_forward
from uflx.nodes import EuclideanSpace, Mesh
from uflx.passes import lower
from uflx_basix.basis import BasixBasis
from uflx_basix.cells import cell, create_topology
from uflx_basix.spaces import function_space, tensor_product
from uflx_basix.tabulation import basis_table_requests as discover_table_requests
from uflx_extensions.external_operators import external_operator
from uflx_extensions.quadrature import apply_quadrature
from uflx_extensions.runtime_arrays import runtime_array, runtime_extent
from uflx_jax_compiler._evaluation.finite_elements import tabulation
from uflx_jax_compiler.interpreter import basis_table_requests, trace

from ..uflx_extensions.operations import Energy


def test_runtime_interpolation_reuses_host_table(monkeypatch):
    T = create_topology(basix.CellType.triangle)
    (triangle,) = T.cell_types
    element = basix.create_element(basix.ElementFamily.P, triangle.cell_type, 2)
    (space,) = function_space(T, element)
    u, v = (function(space, label) for label in ("u", "v"))
    tabulate = type(element).tabulate
    calls = []

    def count(self, order, points):
        calls.append(order)
        return tabulate(self, order, points)

    tabulation._interpolation_data.cache_clear()
    monkeypatch.setattr(type(element), "tabulate", count)
    kernel = trace(u + v, u, v, triangle)
    coefficients = np.ones(element.dim)
    points = np.array([[0.2, 0.3], [0.1, 0.4]])
    with jax.checking_leaks():
        np.testing.assert_allclose(jax.jit(kernel)(coefficients, coefficients, points[0]), 2)
        batch = jax.jit(jax.vmap(kernel, in_axes=(None, None, 0)))
        np.testing.assert_allclose(batch(coefficients, coefficients, points), [2, 2])
    assert calls == [0]


def test_mass_matrix_and_action_use_native_arrays(monkeypatch):
    T = create_topology(basix.CellType.interval)
    (interval,) = T.cell_types
    p2 = basix.create_element(basix.ElementFamily.P, interval.cell_type, 2)
    (space,) = function_space(T, p2)
    trial, test = (function(space, name) for name in ("u", "v"))
    mass = integral(trial * test, interval)
    matrix, action = form(mass, (test, trial)), form(mass, (test,))
    (table,) = basis_table_requests(matrix)
    assert (
        table.element == p2 and table.order == 0 and table.point_source is matrix.opened.expression
    )
    points, weights = basix.make_quadrature(interval.cell_type, 4)
    values = p2.tabulate(0, points)
    # Deliberately different rows detect any resampling or reconstruction of local DOFs.
    values = values + 0.3
    basis = values[0, :, :, 0]
    expected = basis.T @ (weights[:, None] * basis)

    def unexpected(*args):
        pytest.fail("the supplied basis table should suffice")

    monkeypatch.setattr(type(p2), "tabulate", unexpected)
    compiled = trace(matrix, matrix.opened.expression, table)
    np.testing.assert_allclose(jax.jit(compiled)((points, weights), values), expected)
    coeffs = np.array([2.0, -1.0, 3.0])
    (action_table,) = basis_table_requests(action)
    kernel = trace(action, trial, action.opened.expression, action_table)
    fixed_basis = jax.jit(lambda coeffs, rule: kernel(coeffs, rule, values))
    np.testing.assert_allclose(fixed_basis(coeffs, (points, weights)), expected @ coeffs)
    with pytest.raises(ValueError, match="floating Basix table with shape"):
        compiled((points, weights), values[:, :-1])
    with pytest.raises(ValueError, match="floating Basix table with shape"):
        compiled((points, weights), values.astype(int))


def test_form_inside_integral_uses_the_quadrature_derivative_table():
    topology = create_topology(basix.CellType.pyramid)
    (pyramid,) = topology.cell_types
    element = basix.create_element(basix.ElementFamily.P, pyramid.cell_type, 1)
    (space,) = function_space(topology, element)
    u = function(space, "u")
    derivative = gradient(u, pyramid)[0]
    points, weights = basix.make_quadrature(pyramid.cell_type, 2)
    values = element.tabulate(1, points)
    expected = weights @ values[basix.index(1, 0, 0), :, :, 0]

    load = integral(derivative, pyramid)
    integrated_form = integral(form(derivative, (u,)), pyramid)
    linear = form(load, (u,))
    for expression, rule in (
        (linear, linear.opened.expression),
        (integrated_form, integrated_form),
    ):
        (table,) = basis_table_requests(expression)
        assert (table.point_source, table.element, table.order) == (rule, element, 1)
        kernel = jax.jit(trace(expression, rule, table))
        np.testing.assert_allclose(kernel((points, weights), values), expected, atol=1e-14)


def test_curved_poisson_uses_one_table_for_fields_and_geometry():
    triangle = basix.CellType.triangle
    topology_ = create_topology(triangle)
    p2 = basix.create_element(basix.ElementFamily.P, triangle, 2)
    coords = function(tensor_product(function_space(topology_, p2), euclidean_space((2,))), "x")
    mesh = Mesh(coords, EuclideanSpace((2,), "real"))
    space = function_space(topology_, p2)
    trial, test = (function(space, name) for name in ("u", "v"))
    gu, gv = (gradient(push_forward(f, mesh, space.law), mesh) for f in (trial, test))
    stiffness = lower(integral(gu @ gv, mesh))
    matrix = form(stiffness, (test, trial))
    (table,) = basis_table_requests(matrix)
    assert table.element == p2 and table.order == 1
    s, t = p2.points.T
    vertices = np.column_stack((s, t + 0.4 * s * t))
    points, weights = basix.make_quadrature(triangle, 2)
    ordinary = trace(matrix, coords, matrix.opened.expression)
    kernel = trace(matrix, coords, matrix.opened.expression, table)
    compiled = jax.jit(kernel).lower(vertices, (points, weights), p2.tabulate(1, points)).compile()
    for p, w in ((points, weights), (points * 0.8, weights[::-1] * 0.7)):
        values = p2.tabulate(1, p)
        np.testing.assert_allclose(
            compiled(vertices, (p, w), values), ordinary(vertices, (p, w)), atol=2e-13
        )
    direction = np.cos(vertices)
    actual = jax.jvp(
        lambda x: kernel(x, (points, weights), p2.tabulate(1, points)), (vertices,), (direction,)
    )[1]
    expected = jax.jvp(lambda x: ordinary(x, (points, weights)), (vertices,), (direction,))[1]
    np.testing.assert_allclose(actual, expected, atol=2e-13)


def test_independent_integrals_can_start_with_identical_rules():
    T = create_topology(basix.CellType.triangle)
    (triangle,) = T.cell_types
    element = basix.create_element(basix.ElementFamily.P, triangle.cell_type, 2)
    (V,) = function_space(T, element)
    v = function(V, "v")
    load = integral(v, triangle)
    mixed = integral(v + gradient(gradient(v, triangle), triangle)[0, 1], triangle)
    linear = form(load + mixed, (v,))
    first, second = discover_table_requests(linear)
    assert basis_table_requests(linear) == (first, second)
    assert (first.point_source, first.order, second.point_source, second.order) == (
        linear.opened.expression.first,
        0,
        linear.opened.expression.second,
        2,
    )
    points, weights = basix.make_quadrature(triangle.cell_type, 2)
    values = element.tabulate(2, points)
    left, right = 2 * values[:1], 3 * values
    kernel = jax.jit(trace(linear, first.point_source, second.point_source, first, second))
    for lw, rw in ((weights, weights), (weights * 2, weights[::-1])):
        actual = kernel((points, lw), (points, rw), left, right)
        expected = lw @ left[0, :, :, 0] + rw @ (
            right[0, :, :, 0] + right[basix.index(1, 1), :, :, 0]
        )
        np.testing.assert_allclose(actual, expected, atol=1e-13)
    derivative = jax.grad(lambda a: kernel((points, weights), (points, weights), a, right).sum())(
        left
    )
    np.testing.assert_allclose(derivative[0, :, :, 0], np.tile(weights[:, None], (1, element.dim)))
    single = form(load, (v,))
    (table,) = discover_table_requests(single)
    empty = trace(single, table.point_source, table)
    np.testing.assert_allclose(empty((points[:0], weights[:0]), left[:, :0]), np.zeros(element.dim))


def test_whole_field_operator_and_callable_keep_their_sampling_semantics():
    T = create_topology(basix.CellType.interval)
    (interval,) = T.cell_types
    p1 = basix.create_element(basix.ElementFamily.P, interval.cell_type, 1)
    (U,) = function_space(T, p1)
    u = function(U, "u")
    energy = external_operator(Energy(), (u, num(1)))
    assert basis_table_requests(integral(energy, interval)) == ()
    total = integral(u + energy, interval)
    (table,) = basis_table_requests(total)
    points, weights = basix.make_quadrature(interval.cell_type, 2)
    rule = (points, weights)
    basis = 2 * p1.tabulate(0, points)
    take_sample = lambda field, scale: field(np.array([0.25])) * scale
    evaluate = trace(total, total, table, u, Energy())
    np.testing.assert_allclose(evaluate(rule, basis, np.array([0.0, 1.0]), take_sample), 1.25)
    np.testing.assert_allclose(
        evaluate(rule, basis, lambda p: p[0] ** 2, take_sample), 1 / 3 + 0.25**2
    )


def test_tabulations_are_local_to_slot_and_sampling_coordinate():
    triangle = cell(basix.CellType.triangle)
    topology_ = create_topology(triangle.cell_type, triangle.cell_type)
    first, second = (
        basix.create_element(basix.ElementFamily.P, triangle.cell_type, 1, discontinuous=flag)
        for flag in (False, True)
    )
    space = function_space(topology_, first, second)
    v = function(space, "v")
    load = integral(pull_back(v, topology_[0]) + pull_back(v, topology_[1]), triangle)
    linear = form(load, (v,))
    ltab, rtab = basis_table_requests(linear)
    assert (ltab.element, rtab.element) == (first, second)
    points, weights = basix.make_quadrature(triangle.cell_type, 2)
    left, right = 2 * first.tabulate(0, points), 3 * second.tabulate(0, points)
    actual = jax.jit(trace(linear, linear.opened.expression, ltab, rtab))(
        (points, weights), left, right
    )
    expected = np.concatenate([weights @ data[0, :, :, 0] for data in (left, right)])
    np.testing.assert_allclose(actual, expected, atol=1e-14)

    rt = basix.create_element(basix.ElementFamily.RT, triangle.cell_type, 1)
    f = function(function_space(topology_, rt, rt)[0], "f")
    mapped = pull_back(f, domain_map(triangle, coordinate(triangle) * num(0.5), triangle))
    total = integral(f + mapped, triangle)
    (operand,) = basis_table_requests(total)
    coeffs = np.arange(1, rt.dim + 1)
    modified = 2 * rt.tabulate(0, points)
    result = jax.jit(trace(total, f, total, operand))(coeffs, (points, weights), modified)
    np.testing.assert_allclose(
        result,
        np.einsum("q,d,qdc->c", weights, coeffs, modified[0] + rt.tabulate(0, points / 2)[0]),
        atol=1e-14,
    )


def test_explicit_basis_and_fixed_tables(monkeypatch):
    T = create_topology(basix.CellType.interval)
    (interval,) = T.cell_types
    element = basix.create_element(basix.ElementFamily.Hermite, interval.cell_type, 3)
    (V,) = function_space(T, element)
    ref = integral(gradient(BasixBasis(V, 0), interval), interval)
    (operand,) = basis_table_requests(ref)
    points, weights = basix.make_quadrature(interval.cell_type, 4)
    tabulate = type(element).tabulate
    values = tabulate(element, 1, points)
    calls = []

    def counted(self, order, coords):
        calls.append(order)
        return tabulate(self, order, coords)

    monkeypatch.setattr(type(element), "tabulate", counted)
    kernel = trace(ref, ref, operand)
    evaluate = jax.jit(lambda weights: kernel((points, weights), values))
    for w in (weights, weights[::-1] * 2):
        np.testing.assert_allclose(evaluate(w)[:, 0], w @ values[1, :, :, 0], atol=1e-13)
    assert calls == []
    with pytest.raises(ValueError, match="not requested"):
        trace(integral(num(1), interval), operand, integral(num(1), interval))


def test_table_for_a_point_integral_uses_its_declared_rule():
    T = create_topology(basix.CellType.point)
    (point,) = T.cell_types
    element = basix.create_element(basix.ElementFamily.P, point.cell_type, 0)
    (V,) = function_space(T, element)
    expr = integral(BasixBasis(V, 0), point)
    (table,) = basis_table_requests(expr)
    with pytest.raises(ValueError, match="explicit quadrature rule"):
        trace(expr, table)
    points, weights = basix.make_quadrature(point.cell_type, 0)
    result = trace(expr, expr, table)((points, weights), 2 * element.tabulate(0, points))
    np.testing.assert_allclose(result, [2.0])


def test_symbolic_rule_uses_caller_arrays_and_infers_point_count():
    T = create_topology(basix.CellType.triangle)
    (triangle,) = T.cell_types
    element = basix.create_element(basix.ElementFamily.P, triangle.cell_type, 2)
    (space,) = function_space(T, element)
    u, v = (function(space, label) for label in ("u", "v"))
    reference = integral(gradient(u, triangle) @ gradient(v, triangle), triangle)
    count = runtime_extent("n")
    points = runtime_array("points", (count, 2), dtype=np.float64)
    weights = runtime_array("weights", (count,), dtype=np.float64)
    a = form(apply_quadrature(reference, points, weights), (v, u))
    (table,) = basis_table_requests(a)
    assert table.point_source == points and table.order == 1
    kernel = jax.jit(trace(a, points, weights, table))
    rng = np.random.default_rng(42)
    for n in (3, 5, 3, 0):
        data, w = rng.uniform(0.0, 0.45, size=(n, 2)), rng.uniform(-1, 1, size=n)
        values = rng.normal(size=(3, n, element.dim, 1))
        expected = np.einsum("q,dqi,dqj->ij", w, values[1:, :, :, 0], values[1:, :, :, 0])
        np.testing.assert_allclose(kernel(data, w, values), expected, atol=1e-13)
    with pytest.raises(ValueError, match="inconsistent array extent"):
        kernel(np.ones((3, 2)), np.ones(4), np.zeros((3, 3, element.dim, 1)))
    with pytest.raises(ValueError, match="shape"):
        apply_quadrature(
            reference,
            points,
            runtime_array("other weights", (runtime_extent("other count"),), dtype=np.float64),
        )
    with pytest.raises(ValueError, match="domain-independent"):
        apply_quadrature(reference, coordinate(triangle), weights)


def test_symbolic_quadrature_mixed_fixed_operands_and_vector_integrands():
    T = create_topology(basix.CellType.interval)
    (interval,) = T.cell_types
    element = basix.create_element(basix.ElementFamily.P, interval.cell_type, 1)
    (V,) = function_space(T, element)
    vec = BasixBasis(V, 0)
    expr = integral(vec, interval)
    points, weights = basix.make_quadrature(interval.cell_type, 2)
    p = runtime_array("p", points.shape, dtype=np.float64)
    w = runtime_array("w", weights.shape, dtype=np.float64)
    values = 3 * element.tabulate(0, points)
    for points_operand, weights_operand, key, data in (
        (p, weights, p, points),
        (points, w, w, weights),
    ):
        g = apply_quadrature(expr, points_operand, weights_operand)
        (table,) = basis_table_requests(g)
        np.testing.assert_allclose(
            jax.jit(trace(g, key, table))(data, values),
            weights @ values[0, :, :, 0],
        )

    combined = apply_quadrature(expr, p, w) + apply_quadrature(expr, p, w + w)
    (shared_table,) = basis_table_requests(combined)
    kernel = jax.jit(trace(combined, p, w, shared_table))
    np.testing.assert_allclose(kernel(points, weights, values), 3 * weights @ values[0, :, :, 0])


def test_supplied_linear_derivatives_can_vary_at_fixed_points():
    topology = create_topology(basix.CellType.triangle)
    (cell,) = topology.cell_types
    element = basix.create_element(basix.ElementFamily.P, cell.cell_type, 1)
    (space,) = function_space(topology, element)
    v = function(space, "v")
    points, weights = basix.make_quadrature(cell.cell_type, 4)
    expr = form(apply_quadrature(integral(gradient(v, cell)[0], cell), points, weights), (v,))
    (table,) = basis_table_requests(expr)
    rows = element.tabulate(1, points)
    dx = basix.index(1, 0)
    rows[dx, :, :, 0] *= 1 + points[:, :1]
    expected = weights @ rows[dx, :, :, 0]
    np.testing.assert_allclose(jax.jit(trace(expr, table))(rows), expected, atol=1e-14)
