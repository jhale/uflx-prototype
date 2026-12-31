# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

import basix
import numpy as np
import pytest

from uflx import forms, nodes
from uflx.arithmetic import num, zero
from uflx.binding import value_substitution
from uflx.calculus import coordinate, evaluate_at, gradient, integral
from uflx.forms import dual_space, form, function, partial, tensor_product, value_space
from uflx.geometry import domain_map, pull_back
from uflx.optimisation import extract_blocks, lower_optimised
from uflx.passes import expand_applications
from uflx.tensors import index, tensor
from uflx_basix.basis import BasixBasis
from uflx_basix.cells import cell
from uflx_basix.discretisation import (
    BasisTables,
    discretise,
    dofs,
    tabulate,
    tabulate_form,
)
from uflx_basix.facets import facet_values, subentity_inclusion
from uflx_basix.spaces import function_space
from uflx_basix.tabulation import basis_table_requests, tabulate_grid
from uflx_extensions.literals import table
from uflx_extensions.quadrature import apply_quadrature, evaluate_at_points
from uflx_extensions.reference_geometry import grad


def test_form_rule_samples_each_reference_integral():
    K = cell(basix.CellType.interval)
    x = coordinate(K)[0]
    a, b = integral(x, K), integral(x * x, K)
    rule = basix.make_quadrature(K.cell_type, 2)
    sampled = apply_quadrature(form(a + b), rule)
    assert sampled.opened.body == apply_quadrature(a, *rule) + apply_quadrature(b, *rule)


def test_selective_quadrature_on_one_reference_cell():
    K = cell(basix.CellType.triangle)
    V = function_space(K, basix.create_element(basix.ElementFamily.P, K.cell_type, 2))
    v, u = function(V, "v"), function(V, "u")
    W = forms.function_space("W", K, ())
    dual = dual_space(W)
    stiffness, mass = function(dual, "stiffness"), function(dual, "mass")
    diffusion = gradient(v) @ gradient(u)
    reaction = v * u
    a = form(partial(stiffness, diffusion) + partial(mass, reaction), stiffness, mass, v, u)

    g = function(W, "g")
    I = form(integral(g, K), g)
    rules = [basix.make_quadrature(K.cell_type, degree) for degree in (2, 4)]
    Q2, Q4 = (apply_quadrature(I, rule) for rule in rules)
    sampled = expand_applications(partial(a, Q2, Q4))
    expected = apply_quadrature(integral(diffusion, K), *rules[0])
    expected += apply_quadrature(integral(reaction, K), *rules[1])
    assert sampled == form(expected, v, u)

    blocks, _ = tabulate(sampled)
    assert blocks[sampled.bound()].value_shape == (6, 6)


def test_separate_points_and_weights_require_one_reference_integral():
    K = cell(basix.CellType.interval)
    a = integral(coordinate(K)[0], K)
    points, weights = basix.make_quadrature(K.cell_type, 2)
    with pytest.raises(TypeError, match="single Integral"):
        apply_quadrature(a + a, points, weights)
    with pytest.raises(TypeError, match="single Integral"):
        apply_quadrature(form(a), points, weights)
    with pytest.raises(ValueError, match="reference cell"):
        apply_quadrature(integral(num(1), value_space((1,))), points, weights)


def test_rule_shape_must_match_the_cell():
    expr = integral(num(1), cell(basix.CellType.triangle))
    with pytest.raises(ValueError, match="shape"):
        apply_quadrature(expr, [[0.5]], [1.0])


def test_explicit_weights_select_a_single_rule_for_tuple_points():
    K = cell(basix.CellType.triangle)
    a = integral(coordinate(K)[0], K)
    points = ((0.25, 0.5), (0.5, 0.25))
    weights = (0.25, 0.25)
    assert apply_quadrature(a, points, weights) is apply_quadrature(a, table(points), weights)


def test_factor_rules_follow_reference_cell_order():
    prism = cell(basix.CellType.prism)
    a = integral(num(1), prism)
    triangle, interval = (basix.make_quadrature(K.cell_type, 2) for K in prism.factors)
    with pytest.raises(ValueError, match="per reference factor"):
        apply_quadrature(a, (triangle,))
    with pytest.raises(ValueError, match="shape"):
        apply_quadrature(a, (interval, triangle))
    with pytest.raises(ValueError, match="point index"):
        apply_quadrature(a, (triangle, (interval[0], [1.0])))
    with pytest.raises(ValueError, match="product cell"):
        apply_quadrature(integral(num(1), prism.factors[0]), (triangle, interval))


def test_weights_must_match_the_sample_index():
    K = cell(basix.CellType.interval)
    a = integral(coordinate(K)[0], K)
    q = index("q")
    points = domain_map(value_space((0,)), table([[0.5]])[q], K)

    with pytest.raises(ValueError, match="point index"):
        apply_quadrature(a, points, [1.0, 2.0])

    with pytest.raises(ValueError, match="real arrays"):
        apply_quadrature(a, points, [1j])


def test_point_map_selects_the_cell_and_carries_its_row_index():
    K = cell(basix.CellType.interval)
    q = index("q")
    rows = table([[0.2], [0.8]])
    mapping = domain_map(value_space((0,)), rows[q], K)
    x = coordinate(K)
    assert evaluate_at(x, rows[q]) is evaluate_at_points(x, mapping)
    assert evaluate_at(x, rows[q]) is evaluate_at_points(x, rows, q)
    with pytest.raises(ValueError, match="point map"):
        evaluate_at_points(x, domain_map(K, x, K))
    with pytest.raises(ValueError, match="already free"):
        apply_quadrature(integral(x[0] * rows[q, 0], K), mapping, [0.5, 0.5])


def test_product_grid_basis_requests():
    K = cell(basix.CellType.quadrilateral)
    element = basix.create_element(basix.ElementFamily.P, K.cell_type, 2)
    u = function(function_space(K, element), "u")
    rule = basix.make_quadrature(basix.CellType.interval, 4)
    a = apply_quadrature(integral(u + gradient(u, K)[0], K), (rule, rule))
    (request,) = basis_table_requests(a)
    assert request.element == element
    assert request.order == 1
    assert len(request.point_source.free_indices) == 2


@pytest.mark.parametrize("factorise", [False, True])
def test_direct_columns_match_discrete_form(factorise):
    """Selecting basis columns early must preserve the discrete tensor and slot order."""
    K = cell(basix.CellType.quadrilateral)
    args = basix.ElementFamily.P, K.cell_type, 2, basix.LagrangeVariant.equispaced
    element = basix.create_element(*args, dof_ordering=basix.finite_element.tp_dof_ordering(*args))
    V = function_space(K, element)
    u, v = function(V, "u"), function(V, "v")
    body = integral(gradient(v, K) @ gradient(u, K), K)
    if factorise:
        rule = basix.make_quadrature(basix.CellType.interval, 4)
        sampled = apply_quadrature(body, (rule, rule))
    else:
        sampled = apply_quadrature(body, *basix.make_quadrature(K.cell_type, 4))
    a = form(sampled, v, u)
    result, tables = tabulate(a, factorise=factorise)
    local = discretise(a, factorise=factorise)
    expected, data = tabulate(local)
    assert list(result) == [a.bound()]
    assert list(expected) == [local.bound()]
    assert value_substitution(tables)(result[a.bound()]) == value_substitution(data)(
        expected[local.bound()]
    )


def test_direct_mixed_columns():
    """Only the two signed off-diagonal blocks contribute."""
    K = cell(basix.CellType.triangle)
    V = function_space(K, basix.create_element(basix.ElementFamily.P, K.cell_type, 1))
    v, q, u, p = (function(V, name) for name in ("v", "q", "u", "p"))
    rule = basix.make_quadrature(K.cell_type, 2)
    a = form(apply_quadrature(integral(v * p - q * u, K), *rule), (v, q), (u, p))
    actual, direct = tabulate(a)
    v, q, u, p = a.bound()
    assert list(actual) == [(v, u), (v, p), (q, u), (q, p)]
    assert isinstance(actual[v, u], nodes.Zero)
    assert isinstance(actual[q, p], nodes.Zero)
    assert len(direct) == 2  # Both blocks share the weights and basis.
    fix = value_substitution(direct)
    local = discretise(a)
    fields = dict(zip(local.bound(), a.bound(), strict=True))
    expected, tables = tabulate(local)
    substitute = value_substitution(tables)
    assert {key: fix(body) for key, body in actual.items()} == {
        tuple(fields[f] for f in block): substitute(body) for block, body in expected.items()
    }


def test_product_grid_reference_gradient():
    """Sample a gradient directly on the reference cell, with no cell pullback."""
    K = cell(basix.CellType.quadrilateral)
    args = basix.ElementFamily.P, K.cell_type, 2, basix.LagrangeVariant.equispaced
    element = basix.create_element(*args, dof_ordering=basix.finite_element.tp_dof_ordering(*args))
    u = function(function_space(K, element), "u")
    rule = basix.make_quadrature(basix.CellType.interval, 4)
    du = gradient(u, K)
    sampled = apply_quadrature(integral(du[0], K), (rule, rule))
    points = table(rule[0])
    data = dofs(u, factorise=True)
    rows = []

    def evaluate(field, matrices, component):
        assert field is data and component == ()
        rows.append(tuple(m.values for m in matrices))
        return num(1)

    result = BasisTables(sampled).product(du, {u: data}, (points, points), evaluate)
    assert result is not None and result.value_shape == (2,)
    ((x, y),) = element.get_tensor_product_representation()
    for matrices, orders in zip(rows, ((1, 0), (0, 1)), strict=True):
        for matrix, axis, order in zip(matrices, (x, y), orders, strict=True):
            np.testing.assert_allclose(
                matrix, axis.tabulate(1, rule[0])[order, :, :, 0], atol=4e-15
            )


def test_product_grid_derivative_rows(monkeypatch):
    """A value requested first shares storage with derivatives on the same interval."""
    K = cell(basix.CellType.quadrilateral)
    args = basix.ElementFamily.P, K.cell_type, 2, basix.LagrangeVariant.equispaced
    element = basix.create_element(*args, dof_ordering=basix.finite_element.tp_dof_ordering(*args))
    u = function(function_space(K, element), "u")
    rule = basix.make_quadrature(basix.CellType.interval, 4)
    hessian = gradient(gradient(u, K), K)
    sampled = apply_quadrature(integral(u + hessian[0, 0], K), (rule, rule))
    ((x, y),) = element.get_tensor_product_representation()
    assert dofs(u, factorise=True).value_shape == (3, 3)

    def repeated_factorisation(self):
        pytest.fail("The DOF layout already determined the tensor factors")

    monkeypatch.setattr(
        basix.finite_element.FiniteElement,
        "get_tensor_product_representation",
        repeated_factorisation,
    )
    tables = BasisTables(sampled)
    points = table(rule[0])
    values = tables.factor(x, points, 0)
    derivatives = tables.factor(y, points, 2)
    assert np.shares_memory(values, derivatives)
    assert not values.flags.writeable
    np.testing.assert_array_equal(values, derivatives[:1])
    np.testing.assert_allclose(derivatives, x.tabulate(2, rule[0]), atol=4e-15)
    reverse = tables.factor(x, table(rule[0][::-1]), 1)
    np.testing.assert_array_equal(reverse, derivatives[:2, ::-1])


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_tabulate_grid_preserves_point_and_derivative_order(dtype):
    x, y = np.array([[0.1], [0.7]]), np.array([[0.4], [0.2], [0.9]])
    points = np.array([(a, b) for a in x[:, 0] for b in y[:, 0]])
    element = basix.create_element(
        basix.ElementFamily.P, basix.CellType.quadrilateral, 2, dtype=dtype
    )
    expected = element.tabulate(2, points.astype(dtype)).astype(np.float64)
    grid = tabulate_grid(element, 2, (x, y))
    assert grid.shape == (6, 2, 3, 9, 1)
    assert grid.dtype == np.float64
    np.testing.assert_array_equal(grid.reshape(expected.shape), expected)

    factor = basix.create_element(basix.ElementFamily.P, basix.CellType.interval, 2, dtype=dtype)
    values = tabulate_grid(factor, 1, (x, y), axis=1)
    np.testing.assert_array_equal(values, factor.tabulate(1, y.astype(dtype)))
    dense = tabulate_grid(factor, 1, (points,), axis=1)
    np.testing.assert_array_equal(dense, np.tile(values, (1, 2, 1, 1)))


def test_form_rule_distinguishes_two_dense_rows_from_interval_rules():
    K = cell(basix.CellType.quadrilateral)
    a = form(integral(coordinate(K)[0], K))
    points = ((0.2, 0.4), (0.8, 0.6))
    weights = (0.5, 0.5)
    dense = apply_quadrature(a, (points, weights))
    assert dense.opened.body == apply_quadrature(a.opened.body, points, weights)
    rule = (((0.2,), (0.8,)), weights)
    grid = apply_quadrature(a, (rule, rule))
    assert grid.opened.body == apply_quadrature(a.opened.body, (rule, rule))
    g = function(forms.function_space("W", K, ()), "g")
    Q = apply_quadrature(form(integral(g, K), g), (rule, rule))
    assert apply_quadrature(a, Q) == grid


@pytest.mark.parametrize("dense", [False, True])
def test_projected_basis_uses_only_its_coordinate(dense):
    K = cell(basix.CellType.quadrilateral)
    interval = K.factors[1]
    element = basix.create_element(basix.ElementFamily.P, interval.cell_type, 2)
    phi = BasixBasis(function_space(interval, element), 0)
    projection = domain_map(K, tensor((coordinate(K)[1],)), interval)
    dy = lower_optimised(gradient(pull_back(phi, projection), K)[0, 1])
    a = form(integral(dy, K))
    if dense:
        points = np.array([[0.2, 0.9], [0.7, 0.1]])
        rule = (points, np.array([0.3, 0.7]))
        expected = points[:, 1:]
    else:
        rule = tuple(basix.make_quadrature(interval.cell_type, d) for d in (4, 6))
        expected = rule[1][0]
    sampled = apply_quadrature(a, rule)
    (request,) = basis_table_requests(sampled.opened.body)
    assert (request.element, request.order) == (element, 1)
    assert not basis_table_requests(sampled.opened.body, include_product_factors=False)
    _, tables = tabulate(sampled)
    (values,) = [data.values for data in tables.values() if len(data.value_shape) == 4]
    np.testing.assert_array_equal(values, element.tabulate(1, expected))


@pytest.mark.parametrize("permutation", [0, 1])
def test_evaluate_restriction_at_facet_point(permutation):
    K = cell(basix.CellType.triangle)
    V = function_space(K, basix.create_element(basix.ElementFamily.P, K.cell_type, 2))
    u = function(V, "u")
    edge = subentity_inclusion(K, dimension=1, local_entity=0, permutation=permutation)
    s = function(value_space((1,)), "s")
    x = function(value_space((2,)), "x")
    point = lower_optimised(evaluate_at(edge.expression, s))

    for field in (u, gradient(u)):
        evaluate = form(evaluate_at(field, x), x)
        direct = expand_applications(partial(evaluate, point))
        restricted = lower_optimised(evaluate_at(pull_back(field, edge), s))
        assert restricted.expression.expression is direct.expression.expression
        assert lower_optimised(restricted.expression.map.expression) is point


@pytest.mark.parametrize("permutation", [0, 1])
def test_facet_form_applies_to_different_fields(permutation):
    K = cell(basix.CellType.triangle)
    V = function_space(K, basix.create_element(basix.ElementFamily.P, K.cell_type, 2))
    u, v = function(V, "u"), function(V, "v")
    points = np.array([[0.2], [0.65]])
    q = index("q")

    def sample(e):
        return facet_values(e, points, q, local_facet=0, permutation=permutation)

    T = sample(form(u, u))
    G = sample(form(gradient(u), u))
    assert T.free_indices == G.free_indices == ((q, len(points)),)
    assert T.free_functions == G.free_functions == ()
    assert G.value_shape == (K.dimension,)

    for field in (u, v):
        assert expand_applications(partial(T, dofs(field))) is sample(field)
        assert expand_applications(partial(G, dofs(field))) is sample(gradient(field))


def test_facet_form_keeps_geometry_free():
    K = cell(basix.CellType.triangle)
    V = function_space(K, basix.create_element(basix.ElementFamily.P, K.cell_type, 1))
    u, v = function(V, "u"), function(V, "v")
    x = function(tensor_product(V, value_space((2,))), "x")
    points = np.array([[0.2], [0.65]])
    q = index("q")

    def sample(e):
        return facet_values(e, points, q, local_facet=1)

    T = sample(form(grad(u, x), u))
    assert T.free_functions == (dofs(x),)
    assert expand_applications(partial(T, dofs(v))) is sample(grad(v, x))


@pytest.mark.parametrize("permutation", [0, 1])
def test_edge_values_and_parent_derivatives_share_a_table(permutation):
    K = cell(basix.CellType.triangle)
    element = basix.create_element(basix.ElementFamily.P, K.cell_type, 2)
    phi = BasixBasis(function_space(K, element), 0)
    edge = subentity_inclusion(K, dimension=1, local_entity=0, permutation=permutation)
    value = pull_back(phi, edge)[0]
    derivative = pull_back(gradient(phi, K), edge)[0, 1]
    a = form(integral(value + derivative, edge.source))
    points = np.array([[0.2], [0.65]])
    _, tables = tabulate(apply_quadrature(a, (points, np.array([0.3, 0.7]))))
    (values,) = [data.values for data in tables.values() if len(data.value_shape) == 4]
    parent = np.hstack((1 - points, points))
    if permutation:
        parent = parent[:, ::-1].copy()
    np.testing.assert_allclose(values, element.tabulate(1, parent), atol=1e-14)


@pytest.mark.parametrize(
    "parent, face, count",
    [
        (basix.CellType.tetrahedron, basix.CellType.triangle, 6),
        (basix.CellType.hexahedron, basix.CellType.quadrilateral, 8),
    ],
)
def test_runtime_face_tables(parent, face, count):
    from uflx_extensions.runtime_arrays import runtime_array

    K = cell(parent)
    element = basix.create_element(basix.ElementFamily.P, parent, 2)
    phi = BasixBasis(function_space(K, element), 0)
    facets = runtime_array("facet", (1,), dtype=np.int32)
    permutations = runtime_array("permutation", (1,), dtype=np.uint8)
    inclusion = subentity_inclusion(
        K, dimension=2, local_entity=facets[0], permutation=permutations[0]
    )
    trace = pull_back(gradient(phi, K), inclusion)
    a = form(integral(trace[0, 0], inclusion.source))
    points = np.array([[0.1, 0.6], [0.25, 0.3]])
    _, tables = tabulate(apply_quadrature(a, (points, np.array([0.3, 0.7]))))
    (values,) = [data.values for data in tables.values() if len(data.value_shape) == 6]
    faces = basix.topology(parent)[2]
    assert values.shape[:2] == (len(faces), count)
    p1 = basix.create_element(basix.ElementFamily.P, parent, 1)
    for f, vertices in enumerate(faces):
        for code in range(count):
            order = np.array(vertices, dtype=np.int32)
            p1.permute_subentity_closure_inv(order, code, face)
            v = basix.geometry(parent)[order]
            mapped = v[0] + points @ (v[1:3] - v[0])
            np.testing.assert_allclose(values[f, code], element.tabulate(1, mapped), atol=1e-14)


def test_prism_grid():
    """The triangle supplies two coordinates but only one quadrature axis."""
    prism = cell(basix.CellType.prism)
    triangle, interval = prism.factors
    x, y = (basix.make_quadrature(K.cell_type, 4)[0] for K in prism.factors)
    points = np.array([(*r, *s) for r in x for s in y])
    for K, axis, grid in ((prism, None, points), (triangle, 0, x), (interval, 1, y)):
        element = basix.create_element(basix.ElementFamily.P, K.cell_type, 2)
        expected = element.tabulate(2, grid)
        raw = tabulate_grid(element, 2, (x, y), axis)
        if axis is None:
            assert raw.shape[1:3] == (len(x), len(y))
            raw = raw.reshape(expected.shape)
        np.testing.assert_allclose(raw, expected, atol=1e-14)


def test_fixed_tables_without_a_coordinate_field():
    """Two free fields on a reference cell can be bound in either order."""
    K = cell(basix.CellType.interval)
    V = function_space(K, basix.create_element(basix.ElementFamily.P, K.cell_type, 1))
    u, v, k = (function(V, name) for name in "uvk")
    rule = basix.make_quadrature(K.cell_type, 3)
    a = apply_quadrature(form(integral(k * u * v, K), v), rule)
    blocks, tables = tabulate(a)
    value = value_substitution(tables)(blocks[a.bound()])

    assert set(form(value).free_functions) == {dofs(k), dofs(u)}
    assert form(value, dofs(k), dofs(u)).free_functions == ()
    assert form(value, dofs(u), dofs(k)).free_functions == ()


def test_fixed_tables_across_grids():
    K = cell(basix.CellType.interval)
    V = function_space(K, basix.create_element(basix.ElementFamily.P, K.cell_type, 2))
    v, u = function(V, "v"), function(V, "u")
    mass = apply_quadrature(integral(u * v, K), *basix.make_quadrature(K.cell_type, 4))
    load = apply_quadrature(integral(v, K), *basix.make_quadrature(K.cell_type, 1))

    def block(body):
        a = form(body, v)
        blocks, tables = tabulate(a)
        return value_substitution(tables)(blocks[a.bound()])

    assert block(mass + load) == block(mass) + block(load)


@pytest.mark.parametrize("expand", [False, True])
def test_rectangular_zero_blocks(expand):
    K = cell(basix.CellType.triangle)

    def field(name, degree):
        element = basix.create_element(basix.ElementFamily.P, K.cell_type, degree)
        return function(function_space(K, element), name)

    v, q = field("v", 1), field("q", 2)
    u, p = field("u", 2), field("p", 1)
    a = form(integral(v * p + q * u, K), (v, q), (u, p))
    if expand:
        a = discretise(a)

    sampled = apply_quadrature(a, basix.make_quadrature(K.cell_type, 4))
    blocks, tables = tabulate(sampled)
    v, q, u, p = sampled.bound()
    assert list(blocks) == [(v, u), (v, p), (q, u), (q, p)]
    assert isinstance(blocks[v, u], nodes.Zero)
    assert isinstance(blocks[q, p], nodes.Zero)
    assert [b.value_shape for b in blocks.values()] == [(3, 6), (3, 3), (6, 6), (6, 3)]
    assert len(tables) == 3

    grouped, data = tabulate_form(sampled)
    (row0, row1), (col0, col1) = grouped.opened.arguments
    extracted = extract_blocks(grouped)
    assert list(extracted) == [(row0, col0), (row0, col1), (row1, col0), (row1, col1)]
    assert [b.value_shape for b in extracted.values()] == [b.value_shape for b in blocks.values()]
    assert extracted[row0, col0] == blocks[v, u]
    assert extracted[row1, col1] == blocks[q, p]
    assert len(data) == 3


def test_functional_has_one_empty_key():
    K = cell(basix.CellType.interval)
    V = function_space(K, basix.create_element(basix.ElementFamily.P, K.cell_type, 1))
    u = function(V, "u")
    a = form(integral(u * u, K))
    sampled = apply_quadrature(a, basix.make_quadrature(K.cell_type, 2))
    blocks, tables = tabulate(sampled)
    assert list(blocks) == [()]
    assert blocks[()].value_shape == ()
    assert form(value_substitution(tables)(blocks[()])).free_functions == (dofs(u),)


def test_zero_form_preserves_dof_and_value_axes():
    K = cell(basix.CellType.interval)
    V = function_space(K, basix.create_element(basix.ElementFamily.P, K.cell_type, 1))
    v, u = function(V, "v"), function(V, "u")
    rule = basix.make_quadrature(K.cell_type, 2)
    a = apply_quadrature(form(integral(num(0) * v * u, K), v, u), rule)
    blocks, _ = tabulate(a)
    assert blocks == {a.bound(): zero((2, 2), (), (), "real")}

    vector = form(zero((3,), (), (), "real"), v, u)
    blocks, tables = tabulate(vector)
    assert blocks == {vector.bound(): zero((2, 2, 3), (), (), "real")}
    assert tables == {}


def test_table_names_do_not_capture_coefficients():
    K = cell(basix.CellType.interval)
    V = function_space(K, basix.create_element(basix.ElementFamily.P, K.cell_type, 1))
    v, u = function(V, "v"), function(V, "u")
    data = function(value_space((2,)), "weights")
    rule = basix.make_quadrature(K.cell_type, 2)
    a = apply_quadrature(form(integral(u * v, K), v), rule)
    blocks, tables = tabulate(a, coefficients={u: data})
    assert data not in tables
    assert form(value_substitution(tables)(blocks[a.bound()])).free_functions == (data,)
