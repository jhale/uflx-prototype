# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

import basix
import jax
import numpy as np
import pytest

from uflx.algorithms import walk
from uflx.arithmetic import num
from uflx.calculus import coordinate, directional_derivative, gradient, integral
from uflx.forms import (
    form,
    function,
    tensor_product,
    value_space,
)
from uflx.geometry import create_mesh, domain_map, pull_back
from uflx.nodes import Integral
from uflx.passes import apply_gradients, lower
from uflx.tensors import component_tensor, index, index_sum, tensor
from uflx_basix.cells import cell, create_topology
from uflx_basix.evaluation import evaluate_reference_field
from uflx_basix.spaces import function_space
from uflx_basix.tabulation import basis_table_requests
from uflx_extensions.literals import table
from uflx_extensions.quadrature import apply_quadrature, evaluate_at_points, weighted_sum
from uflx_extensions.runtime_arrays import runtime_array
from uflx_jax_compiler.interpreter import trace

from ..uflx_basix.meshes import single_cell_mesh


def test_repeated_interval_factor_keeps_two_coordinates_and_four_basis_columns():
    interval = basix.CellType.interval
    t = cell(interval)
    p1 = basix.create_element(basix.ElementFamily.P, interval, 1)
    v = function_space(t, p1)
    space = tensor_product(v, v)
    u = function(space, "u")
    domain = (v.domain, v.domain)
    assert u.domain == domain
    assert u.value_shape == ()
    point = ([0.25], [0.75])
    np.testing.assert_allclose(trace(coordinate(domain), domain)(point), [0.25, 0.75])
    weights = np.outer([0.75, 0.25], [0.25, 0.75]).ravel()
    assert trace(form(u, u), domain)(point) == pytest.approx(weights)
    assert trace(u, domain, u)(point, np.arange(4)) == pytest.approx(weights @ np.arange(4))
    mass = form(integral(u, domain), u)
    assert trace(mass, mass.opened.body)(([[0.5, 0.5]], [1.0])) == pytest.approx([0.25] * 4)


@pytest.mark.parametrize("x_first", [False, True])
def test_labelled_intervals_in_a_tensor_product_mass_form(x_first):
    interval = basix.CellType.interval
    Ix, Iy = cell(interval, label="x"), cell(interval, label="y")
    p1 = basix.create_element(basix.ElementFamily.P, interval, 1)
    V = tensor_product(function_space(Ix, p1), function_space(Iy, p1))
    u, v = function(V, "u"), function(V, "v")
    first, second = (Ix, Iy) if x_first else (Iy, Ix)
    g = integral(u * v, first)
    a = integral(g, second)
    assert cell(interval, label="x") is Ix
    assert create_topology(Ix, Iy).cell_types == (Ix, Iy)
    assert V.domain == (Ix, Iy) and g.domain is second and a.domain is None

    gauss = basix.make_quadrature(interval, 2)
    mass = np.array([[2, 1], [1, 2]]) / 6
    bilinear = form(a, v, u)
    assemble = trace(bilinear, bilinear.opened.body.expression, bilinear.opened.body)
    np.testing.assert_allclose(assemble(gauss, gauss), np.kron(mass, mass))

    # A vertex rule lumps only the y mass matrix, so a swapped axis is observable.
    rules = {Ix: gauss, Iy: (np.array([[0.0], [1.0]]), np.array([0.5, 0.5]))}
    expected = np.kron(mass, np.eye(2) / 2)
    np.testing.assert_allclose(assemble(rules[first], rules[second]), expected, atol=1e-14)
    sampled = apply_quadrature(g, *rules[first])
    fixed = apply_quadrature(integral(sampled, second), *rules[second])
    np.testing.assert_allclose(trace(form(fixed, v, u))(), expected, atol=1e-14)


def test_factor_quadrature_with_runtime_weight_and_table():
    interval = basix.CellType.interval
    x, y = (cell(interval, label=name) for name in ("x", "y"))
    p1, p2 = (basix.create_element(basix.ElementFamily.P, interval, n) for n in (1, 2))
    V = tensor_product(function_space(x, p1), function_space(y, p2))
    U = tensor_product(function_space(x, p2), function_space(y, p2))
    v, u = function(V, "v"), function(U, "u")

    px, wx = basix.make_quadrature(interval, degree=4)
    py, wy = basix.make_quadrature(interval, degree=6)
    weight = runtime_array("wx", wx.shape, dtype=wx.dtype)
    inner = apply_quadrature(integral(u * v, x), px, weight)
    mass = form(apply_quadrature(integral(inner, y), py, wy), v, u)
    (table,) = [t for t in basis_table_requests(mass) if t.element == p1]
    kernel = trace(mass, weight, table)

    bx = p1.tabulate(0, px) + 0.125
    ux = p2.tabulate(0, px)[0, :, :, 0]
    by = p2.tabulate(0, py)[0, :, :, 0]
    expected = np.kron(bx[0, :, :, 0].T @ (wx[:, None] * ux), by.T @ (wy[:, None] * by))
    np.testing.assert_allclose(jax.jit(kernel)(wx, bx), expected, atol=1e-14)


def test_product_mesh_uses_each_geometry_and_cell_density():
    interval = basix.CellType.interval
    mesh = single_cell_mesh(interval)
    p1 = basix.create_element(basix.ElementFamily.P, interval, 1)
    v = function_space(mesh, p1)
    domain = (mesh, mesh)
    u = function(tensor_product(v, v), "u")
    point = ([0.25], [0.75])
    coordinates = mesh.coordinate_function
    vertices = [1.0, 3.0]
    locations = (mesh[0], mesh[0])
    np.testing.assert_allclose(
        trace(coordinate(domain), locations, coordinates)(point, vertices), [1.5, 2.5]
    )
    weights = np.outer([0.75, 0.25], [0.25, 0.75]).ravel()
    assert trace(form(u, u), locations, coordinates)(point, vertices) == pytest.approx(weights)
    area = form(integral(u, domain), u)
    assert trace(area, area.opened.body, coordinates)(
        ([[0.5, 0.5]], [1.0]), vertices
    ) == pytest.approx(np.ones(4))
    derivative = gradient(u, domain)
    # The last basis function is xi * eta on the cell [1, 3] squared.
    value = trace(derivative, locations, coordinates, u)(point, vertices, [0.0, 0.0, 0.0, 1.0])
    assert value == pytest.approx([0.75 / 2.0, 0.25 / 2.0])


def test_repeated_two_cell_mesh_visits_all_ordered_cell_pairs():
    interval = basix.CellType.interval
    t = create_topology(interval, interval)
    p1 = basix.create_element(basix.ElementFamily.P, interval, 1)
    reference = function_space(t, p1, p1)
    line = value_space((1,))
    x = function(tensor_product(reference, line), "x")
    mesh = create_mesh(x)
    v = function_space(mesh, p1, p1)
    u = function(tensor_product(v, v), "u")
    measure = integral(u, (mesh, mesh))
    test = form(measure, u)
    values = trace(test, test.opened.body, x)(([[0.5, 0.5]], [1.0]), [0.0, 1.0, 1.0, 3.0])
    # Each P1 basis integrates to half the length of its own interval.
    expected = np.outer([0.5, 0.5, 1.0, 1.0], [0.5, 0.5, 1.0, 1.0])
    assert values.reshape(4, 4) == pytest.approx(expected)


def test_shape_derivative_expands_physical_gradient_before_sampling_product():
    mesh = single_cell_mesh(basix.CellType.interval)
    x = mesh.coordinate_function
    h = function(x.space, "h")
    domain = (mesh, mesh)
    z = coordinate(domain)
    g = gradient(z[0] * z[1], domain)

    def variation(f):
        return lower(directional_derivative(integral(f, domain), x, h))

    result = variation(g)
    assert result is variation(apply_gradients(g))
    (piece,) = (e for e in walk(result) if isinstance(e, Integral))
    rule = ([[0.25, 0.75]], [1.0])
    # At (s,t) the weighted physical gradient is L³(t,s) on [0,L]².
    value = trace(result, x, h, piece)([0.0, 2.0], [0.0, 1.0], rule)
    np.testing.assert_allclose(value, [9.0, 3.0], rtol=1e-6)


@pytest.mark.parametrize("length", [2.0, -2.0])
def test_product_shape_derivative_rotates_embedded_gradient(length):
    interval = basix.CellType.interval
    ref = cell(interval)
    linear = function_space(ref, basix.create_element(basix.ElementFamily.P, interval, 1))
    x = function(tensor_product(linear, value_space((2,))), "x")
    h = function(x.space, "h")
    domain = (create_mesh(x), ref)
    z = coordinate(domain)
    energy = integral(gradient(z[0] * z[2], domain), domain)
    result = lower(directional_derivative(energy, x, h))
    (piece,) = (e for e in walk(result) if isinstance(e, Integral))
    rule = ([[0.25, 0.75]], [1.0])
    # Rotating the horizontal edge changes its tangent projector but not its length.
    vertices = [[0.0, 0.0], [length, 0.0]]
    direction = [[0.0, 0.0], [0.0, 1.0]]
    value = trace(result, x, h, piece)(vertices, direction, rule)
    np.testing.assert_allclose(value, [0.0, np.sign(length) * 0.75, 0.0], atol=1e-6)


@pytest.mark.parametrize("middle", [(), (value_space((0,)),)])
def test_nested_product_shape_derivatives_preserve_factor_positions(middle):
    mesh = single_cell_mesh(basix.CellType.interval)
    x = mesh.coordinate_function
    h = function(x.space, "h")
    ref = mesh[0].source
    domain = ((mesh, *middle, mesh), ref)
    z = coordinate(domain)
    energy = integral(z[0] + num(2) * z[1] + num(3) * z[2], domain)
    first = directional_derivative(energy, x, h)
    second = directional_derivative(first, x, h)

    def evaluate(expr):
        result = lower(expr)
        (piece,) = (e for e in walk(result) if isinstance(e, Integral))
        assert piece.integration_domain == ((ref, *middle, ref), ref)
        rule = ([[0.25, 0.75, 0.5]], [1.0])
        return trace(result, x, h, piece)([0.0, 2.0], [0.0, 1.0], rule)

    # At this sample the energy is (1.75 L + 1.5) L² for interval length L.
    assert evaluate(first) == pytest.approx(27)
    assert evaluate(second) == pytest.approx(24)


def test_three_interval_factors():
    interval = basix.CellType.interval
    t = cell(interval)
    p1 = basix.create_element(basix.ElementFamily.P, interval, 1)
    v = function_space(t, p1)
    space = tensor_product(v, v, v)
    u = function(space, "u")
    domain = (v.domain,) * 3
    assert space.factors == (v, v, v)
    assert space.domain == domain
    assert tensor_product(tensor_product(v, v), v).domain == ((v.domain, v.domain), v.domain)

    point = (0.25, 0.5, 0.75)
    weights = np.einsum("i,j,k->ijk", *([1 - p, p] for p in point))
    basis = trace(form(u, u), domain)(point)
    assert basis == pytest.approx(weights.ravel())

    coefficients = np.zeros((2, 2, 2))
    coefficients[-1, -1, -1] = 1.0
    assert trace(u, domain, u)(point, coefficients) == pytest.approx(np.prod(point))
    assert trace(gradient(u, domain), domain, u)(point, coefficients) == pytest.approx(
        [point[1] * point[2], point[0] * point[2], point[0] * point[1]]
    )


def test_domain_independent_middle_factor_keeps_value_axis():
    interval = basix.CellType.interval
    p1 = basix.create_element(basix.ElementFamily.P, interval, 1)
    v = function_space(cell(interval), p1)
    space = tensor_product(v, value_space((3,)), v)
    assert space.domain == (v.domain, v.domain)
    assert space.value_shape == (3,)
    u = function(space, "u")
    coefficients = np.zeros((2, 3, 2))
    coefficients[1, 2, 1] = 1.0
    value = trace(gradient(u, space.domain), space.domain, u)((0.25, 0.75), coefficients)
    assert value == pytest.approx(np.array([[0.0, 0.0], [0.0, 0.0], [0.75, 0.25]]))


@pytest.mark.parametrize("flat", [False, True])
def test_nested_field_uses_the_same_coefficients_for_point_and_grid(flat):
    interval = basix.CellType.interval
    p1 = basix.create_element(basix.ElementFamily.P, interval, 1)
    v = function_space(cell(interval), p1)
    space = tensor_product(tensor_product(v, v), v)
    u = function(space, "u")
    coeffs = np.arange(8.0).reshape(2, 2, 2)
    if flat:
        coeffs = coeffs.ravel()
    c = runtime_array("c", coeffs.shape, dtype=np.float64)
    x, y, z = (np.array([[a]]) for a in (0.25, 0.6, 0.9))
    samples = evaluate_reference_field(space, c, (x, y, z))
    expected = 4 * x.item() + 2 * y.item() + z.item()
    assert trace(samples, c)(coeffs).item() == pytest.approx(expected)
    assert trace(u, space.domain, u)(((x[0], y[0]), z[0]), coeffs) == pytest.approx(expected)


@pytest.mark.parametrize("packed", [False, True])
def test_matrix_component_selection_in_grid_values_and_point_gradients(packed):
    interval = basix.CellType.interval
    p1 = basix.create_element(basix.ElementFamily.P, interval, 1)
    v = function_space(cell(interval), p1)
    matrix = value_space((2, 2))
    factor = value_space((3,)) if packed else matrix
    space = tensor_product(factor, v)
    u = function(space, "u")
    count = 3 if packed else 4
    c = np.arange(count * 2.0).reshape(count, 2) ** 2
    slots = np.arange(3) if packed else np.arange(4).reshape(2, 2)
    z = np.array([[0.2], [0.8]])
    weights = z.reshape((-1,) + (1,) * slots.ndim)
    expected = (1 - weights) * c[slots, 0] + weights * c[slots, 1]
    samples = evaluate_reference_field(space, c, (z,))
    np.testing.assert_allclose(trace(samples)(), expected)
    np.testing.assert_allclose(trace(u, v.domain, u)(z[0], c), expected[0])
    grad = trace(gradient(u, v.domain), v.domain, u)(z[0], c)
    np.testing.assert_allclose(grad[..., 0], c[slots, 1] - c[slots, 0])


def test_partial_integral_binds_a_unique_occurrence_and_preserves_grouping():
    A, B, C = map(cell, (basix.CellType.interval, basix.CellType.triangle, basix.CellType.point))
    X = coordinate(((A, B), (C, A)))
    with pytest.raises(ValueError, match="more than once"):
        integral(X, A)
    with pytest.raises(ValueError, match="valid pair"):
        integral(X, cell(basix.CellType.tetrahedron))

    g = integral(X, B)
    assert g.domain == (A, (C, A))
    point = ([0.2], ([], [0.8]))
    tri_rule = ([[0.25, 0.5]], [0.5])
    assert trace(g, g.domain, g)(point, tri_rule) == pytest.approx([0.1, 0.125, 0.25, 0.4])
    h = integral(X, (C, A))
    assert h.domain == (A, B)
    assert trace(h, h.domain, h)(([0.2], [0.1, 0.7]), ([[0.4]], [2.0])) == pytest.approx(
        [0.4, 0.2, 1.4, 0.8]
    )

    derivative = lower(gradient(h, h.domain))
    rules = {n: ([[0.4]], [2.0]) for n in walk(derivative) if isinstance(n, Integral)}
    actual = trace(derivative, h.domain, *rules)(([0.2], [0.1, 0.7]), *rules.values())
    np.testing.assert_allclose(actual, 2 * np.eye(4, 3))


@pytest.mark.parametrize("interval_first", [False, True])
def test_iterated_mass_uses_the_two_factor_tables(interval_first, monkeypatch):
    from uflx_jax_compiler._evaluation.finite_elements import fields

    triangle, interval = basix.CellType.triangle, basix.CellType.interval
    rt = basix.create_element(basix.ElementFamily.RT, triangle, 1)
    dg = basix.create_element(basix.ElementFamily.P, interval, 1, discontinuous=True)
    V = function_space(cell(triangle), rt)
    W = function_space(cell(interval), dg)
    S = tensor_product(V, W)
    u, v = function(S, "u"), function(S, "v")
    whole = form(integral(v @ u, S.domain), v, u)
    expected = trace(whole, whole.opened.body)(basix.make_quadrature(basix.CellType.prism, 2))

    first, second = reversed(S.domain) if interval_first else S.domain
    inner = integral(v @ u, first)
    outer = integral(inner, second)
    assert inner.domain == second and outer.domain is None
    bilinear = form(outer, v, u)
    rules = {
        i: basix.make_quadrature(i.integration_domain.cell_type, 2)
        for i in (bilinear.opened.body.expression, bilinear.opened.body)
    }
    reqs = basis_table_requests(bilinear)
    assert {(r.element, r.point_source.integration_domain) for r in reqs} == {
        (rt, V.domain),
        (dg, W.domain),
    }
    tables = {r: r.element.tabulate(0, rules[r.point_source][0]) for r in reqs}
    inputs = rules | tables
    monkeypatch.setattr(fields, "tabulate_rows", lambda *args: pytest.fail("expected fixed table"))
    actual = trace(bilinear, *inputs)(*inputs.values())
    np.testing.assert_allclose(actual, expected, atol=1e-12)
    sampled = apply_quadrature(inner, *rules[bilinear.opened.body.expression])
    assert sampled.domain == second
    fixed = form(apply_quadrature(integral(sampled, second), *rules[bilinear.opened.body]), v, u)
    for expression in (fixed, lower(fixed)):
        requests = basis_table_requests(expression)
        assert {r.element for r in requests} == {rt, dg}
        supplied = {r: r.element.tabulate(0, trace(r.point_source)()) for r in requests}
        np.testing.assert_allclose(
            trace(expression, *supplied)(*supplied.values()), expected, atol=1e-12
        )


def test_partial_mesh_integral_samples_physical_coordinates_and_density():
    T, I = map(single_cell_mesh, (basix.CellType.triangle, basix.CellType.interval))
    X = coordinate((T, I))
    g = integral(X[0] + X[2], I)
    a = lower(integral(g, T))
    # Triangle of area 2 and mean x = 2/3, interval [2, 5] with mean z = 7/2.
    value = trace(a, a, g, T.coordinate_function, I.coordinate_function)(
        basix.make_quadrature(basix.CellType.triangle, 2),
        basix.make_quadrature(basix.CellType.interval, 2),
        np.array([[0.0, 0.0], [2.0, 0.0], [0.0, 2.0]]),
        np.array([2.0, 5.0]),
    )
    assert value == pytest.approx(25.0)


def test_gradient_of_partial_integral_selects_only_unbound_coordinates():
    A, B = cell(basix.CellType.interval), cell(basix.CellType.triangle)
    X = coordinate((A, B))
    k = index("component")
    g = integral(X[k] * X[0], A)
    assert g.free_indices == ((k, 3),)
    # Integrate t * (t, x, y) on [0, 1], then take the gradient on the triangle.
    derivative = lower(gradient(component_tensor(g, k), B))

    rules = {
        node: basix.make_quadrature(basix.CellType.interval, 2)
        for node in walk(derivative)
        if isinstance(node, Integral)
    }
    value = trace(derivative, B, *rules)([0.2, 0.3], *rules.values())
    np.testing.assert_allclose(value, [[0, 0], [0.5, 0], [0, 0.5]], atol=1e-12)


def test_sample_one_factor_at_runtime_points_leaves_other_coordinates_free():
    T, I = cell(basix.CellType.triangle), cell(basix.CellType.interval)
    X = coordinate((T, I))
    q = index("q")
    z = runtime_array("z", (2, 1), dtype=np.float64)
    coordinates = np.array([[0.1], [0.8]])
    x = np.array([0.3, 0.6])
    values = np.array([[*x, p] for (p,) in coordinates])
    sampled = evaluate_at_points(X, domain_map(value_space((0,)), z[q], I))
    assert sampled.domain == T
    assert sampled.free_indices == ((q, 2),)
    np.testing.assert_allclose(trace(sampled, T, z)(x, coordinates), values)
    weights = np.array([0.25, 0.75])
    for result in (weighted_sum(sampled, weights, q), apply_quadrature(integral(X, I), z, weights)):
        np.testing.assert_allclose(trace(result, T, z)(x, coordinates), weights @ values)


@pytest.mark.parametrize("sample_x", [True, False])
def test_gradient_after_sampling_a_labelled_factor(sample_x):
    Ix = cell(basix.CellType.interval, label="x")
    Iy = cell(basix.CellType.interval, label="y")
    sampled, remaining = (Ix, Iy) if sample_x else (Iy, Ix)
    p1 = basix.create_element(basix.ElementFamily.P, Ix.cell_type, 1)
    u = function(tensor_product(function_space(Ix, p1), function_space(Iy, p1)), "u")
    # u(x, y) = x + 3y + 2xy in product DOF order.
    dofs = [0.0, 3.0, 1.0, 6.0]
    rows = runtime_array("rows", (2, 1), dtype=np.float64)
    q = index("q")
    xq = domain_map(value_space((0,)), rows[q], sampled)
    coordinates = np.array([[0.25], [0.5]])
    values = evaluate_at_points(u, xq)
    slope = lower(gradient(values, remaining))
    expected = (3 if sample_x else 1) + 2 * coordinates
    np.testing.assert_allclose(trace(slope, remaining, rows, u)([0.4], coordinates, dofs), expected)
    weights = [0.25, 0.75]
    moment = apply_quadrature(integral(u, sampled), xq, weights)
    tangent = lower(gradient(moment, remaining))
    np.testing.assert_allclose(
        trace(tangent, remaining, rows, u)([0.4], coordinates, dofs), weights @ expected
    )
    with pytest.raises(ValueError, match="point map target"):
        apply_quadrature(integral(u, remaining), xq, weights)


def test_complex_scalar_extension_of_value_factors():
    line = cell(basix.CellType.interval)
    p1 = basix.create_element(basix.ElementFamily.P, line.cell_type, 1)
    V = function_space(line, p1)
    Vc = function_space(line, p1, scalar_type="complex")
    C2 = value_space((2,), scalar_type="complex")
    z = function(C2, "z")
    value = np.array([1 + 2j, 3 - 4j])
    np.testing.assert_array_equal(trace(z, z)(value), value)
    assert np.iscomplexobj(trace(z, z)(value.real))
    assert tensor_product(V, value_space(scalar_type="complex")).scalar_type == Vc.scalar_type
    assert tensor_product(V, C2).factors == (V, C2)

    C = value_space((3,), scalar_type="complex")
    # The trailing value factor interleaves components. Reversing the factors
    # puts the three vector components on the leading coefficient axis.
    coefficients = np.arange(6).reshape(2, 3) + 1j
    midpoint = coefficients.mean(axis=0)
    for S, data in (
        (tensor_product(V, C), coefficients),
        (tensor_product(C, V), coefficients.T),
    ):
        u = function(S, "u")
        np.testing.assert_allclose(trace(u, line, u)([0.5], data), midpoint)
        samples = evaluate_reference_field(S, data.ravel(), ([[0.5]],))
        assert samples.scalar_type == "complex"
        np.testing.assert_allclose(trace(samples)()[0], midpoint)


@pytest.mark.parametrize("product_source", [False, True])
def test_projection_to_fewer_coordinates(product_source):
    R = value_space((1,))
    source = (R, R) if product_source else value_space((2,))
    x = coordinate(source)
    projection = domain_map(source, tensor((x[0],)), R)
    t = coordinate(R)[0]
    value = pull_back(t * t, projection)
    assert trace(lower(value), source)([3.0, 5.0]) == pytest.approx(9.0)
    np.testing.assert_allclose(
        trace(lower(gradient(value, source)), source)([3.0, 5.0]), [6.0, 0.0]
    )


def test_factor_projection_keeps_the_other_copy_of_its_source():
    line = value_space((1,))
    plane = value_space((2,))
    projection = domain_map(plane, tensor((coordinate(plane)[0],)), line)
    value = pull_back(coordinate((line, plane)), projection)
    assert value.domain == (plane, plane)
    point = ([3.0, 5.0], [7.0, 11.0])
    np.testing.assert_allclose(trace(lower(value), value.domain)(point), [3.0, 7.0, 11.0])
    jac = lower(gradient(value, value.domain))
    np.testing.assert_allclose(trace(jac, value.domain)(point), np.eye(4)[[0, 2, 3]])


@pytest.mark.parametrize("nested", [False, True])
def test_factor_pullback_uses_the_chain_rule_and_preserves_siblings(nested):
    A, B, P = (cell(basix.CellType.interval, label=n) for n in ("A", "B", "P"))
    target = (B, (A, B)) if nested else (A, B)
    source = (B, (P, B)) if nested else (P, B)
    X = coordinate(target)
    p = coordinate(P)[0]
    phi = domain_map(P, tensor((p * p,)), A)
    f = X[0] * X[1] + X[2] if nested else X[0] * X[1]
    g = pull_back(f, phi)
    assert g.domain == source
    point = ([0.8], ([0.5], [0.1])) if nested else ([0.5], [0.8])
    expected = 0.3 if nested else 0.2
    for expr in (g, lower(g)):
        assert trace(expr, source)(point) == pytest.approx(expected)
    dg = lower(gradient(g, source))
    assert trace(dg, source)(point) == pytest.approx([0.25, 0.8, 1] if nested else [0.8, 0.25])

    with pytest.raises(ValueError, match="more than once"):
        pull_back(coordinate((A, A)), phi)
    with pytest.raises(ValueError, match="valid pair"):
        pull_back(coordinate((P, B)), phi)


def test_factor_map_can_depend_on_a_finite_element_field():
    A, B, P = (cell(basix.CellType.interval, label=n) for n in ("A", "B", "P"))
    p1 = basix.create_element(basix.ElementFamily.P, P.cell_type, 1)
    w = function(function_space(P, p1), "w")
    phi = domain_map(P, tensor((w,)), A)
    X = coordinate((A, B))
    g = pull_back(X[0] * X[1], phi)
    # w(p) = 1 - p, so g(p,b) = (1 - p)*b.
    derivative = lower(gradient(g, g.domain))
    assert trace(derivative, g.domain, w)(([0.25], [0.6]), [1.0, 0.0]) == pytest.approx(
        [-0.6, 0.75]
    )


@pytest.mark.parametrize("nested", [False, True])
def test_moving_factor_evaluates_velocity_on_its_own_source(nested):
    A, B, P = (cell(basix.CellType.interval, label=n) for n in ("A", "B", "P"))
    p1 = basix.create_element(basix.ElementFamily.P, P.cell_type, 1)
    V, W, T = (function_space(c, p1) for c in (A, B, P))
    w, h = (function(T, name) for name in ("w", "h"))
    f = function(tensor_product(W, tensor_product(V, W) if nested else V), "f")
    g = pull_back(f, domain_map(P, tensor((w,)), A))
    dg = lower(directional_derivative(g, w, h))
    # The last basis function is the product of all coordinates. Replace w(p)
    # by its variation h(p) = 1 - p, leaving each sibling coordinate intact.
    point = ([0.6], ([0.25], [0.4])) if nested else ([0.6], [0.25])
    values = [0.0] * (7 if nested else 3) + [1.0]
    evaluate = trace(dg, g.domain, w, h, f)
    expected = 0.6 * (1 - 0.25) * (0.4 if nested else 1)
    assert evaluate(point, [0.0, 1.0], [1.0, 0.0], values) == pytest.approx(expected)


def test_labelled_point_source_distinguishes_an_existing_point_factor():
    I = cell(basix.CellType.interval)
    P = cell(basix.CellType.point, label="sample")
    other = value_space((0,))
    mapping = domain_map(P, table([0.75]), I)
    sampled = evaluate_at_points(coordinate((I, other)), mapping)
    assert sampled.domain == other
    np.testing.assert_allclose(trace(lower(sampled), other)([]), [0.75])


def test_symmetric_energy_counts_both_off_diagonal_entries():
    from uflx_extensions.literals import array
    from uflx_extensions.symmetry import symmetry_basis

    C = value_space((3,))
    c, h = function(C, "c"), function(C, "h")
    B = array(symmetry_basis((2, 2), [((1, 0), 1)]))
    a = index("a")
    A = index_sum(c[a] * B[a], a)
    i, j = index("i"), index("j")
    energy = index_sum(A[i, j] * A[i, j], i, j)
    derivative = lower(directional_derivative(energy, c, h))
    evaluate = trace(derivative, c, h)
    point = np.array([1.0, 3.0, 4.0])
    np.testing.assert_allclose([evaluate(point, v) for v in np.eye(3)], [2, 12, 8])
