# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

import basix
import numpy as np
import pytest

from uflx import nodes, optimisation, spaces
from uflx.arithmetic import num, zero
from uflx.binding import value_substitution
from uflx.calculus import coordinate, evaluate_at, gradient, integral
from uflx.forms import apply, operator, variable
from uflx.geometry import domain_map, pull_back
from uflx.optimisation import extract_blocks, lower_optimised
from uflx.passes import expand_applications
from uflx.spaces import dual_space, euclidean_space, tensor_product_space
from uflx.tensors import component_tensor, index, tensor
from uflx_basix import sampling
from uflx_basix._sampling import factor_tables
from uflx_basix.basis import _basis_field
from uflx_basix.cells import cell
from uflx_basix.discretisation import discretise, dofs
from uflx_basix.facets import facet_values, subentity_inclusion
from uflx_basix.spaces import function_space
from uflx_basix.tabulation import basis_table_requests, tabulate_grid
from uflx_extensions.literals import table
from uflx_extensions.quadrature import apply_quadrature, discrete_integral, evaluate_at_points
from uflx_extensions.reference_geometry import grad


def test_form_rule_samples_each_reference_integral():
    K = cell(basix.CellType.interval)
    x = coordinate(K)[0]
    a, b = integral(x, K), integral(x * x, K)
    W_star = spaces.dual_space(spaces.function_space("W", K, spaces.euclidean_space()))
    rule = discrete_integral(W_star, basix.make_quadrature(K.cell_type, 2))
    sampled = apply_quadrature(operator(a + b), rule)
    assert sampled.opened.body == apply_quadrature(a, rule) + apply_quadrature(b, rule)


def test_nested_measure_leaves_two_linear_slots():
    K = cell(basix.CellType.interval)
    V = function_space(K, basix.create_element(basix.ElementFamily.P, K.cell_type, 1))
    v, u = variable("v", V), variable("u", V)
    W = spaces.function_space("W", K, spaces.euclidean_space())
    ds = variable("ds", dual_space(W))
    length = apply(ds, num(1))
    a = operator(apply(ds, v * u / length), ds, v, u)
    Q = discrete_integral(ds.space, basix.make_quadrature(K.cell_type, 2))
    sampled = apply(a, Q)

    exact = integral(v * u / integral(num(1), K), K)
    assert apply_quadrature(exact, ds) == apply(ds, v * u / length)
    assert apply_quadrature(operator(exact, v, u), Q) == expand_applications(sampled)

    evaluated, tables = sampling.sample(sampled)
    blocks = optimisation.extract_blocks(evaluated)
    matrix = blocks[evaluated.bound()]
    assert matrix.value_shape == (2, 2)
    assert len(tables) == 2  # Both sums share the same weights.


def test_discrete_tensor_extraction_checks_array_arguments():
    K = cell(basix.CellType.interval)
    V = function_space(K, basix.create_element(basix.ElementFamily.P, K.cell_type, 1))
    u = variable("u", V)
    W_star = spaces.dual_space(spaces.function_space("W", K, spaces.euclidean_space()))
    Q = discrete_integral(W_star, basix.make_quadrature(K.cell_type, 2))
    local = discretise(operator(integral(u * u, K), u))
    sampled = apply_quadrature(local, Q)

    # Keeping a nonlinear operator intact is valid. Extracting a vector is not.
    grouped, _ = sampling.sample(sampled)
    with pytest.raises(ValueError, match=r"multilinearity|Nonlinear"):
        extract_blocks(grouped)


def test_selective_quadrature_on_one_reference_cell():
    K = cell(basix.CellType.triangle)
    V = function_space(K, basix.create_element(basix.ElementFamily.P, K.cell_type, 2))
    v, u = variable("v", V), variable("u", V)
    rules = [basix.make_quadrature(K.cell_type, degree) for degree in (2, 4)]
    W_star = spaces.dual_space(spaces.function_space("W", K, spaces.euclidean_space()))
    Q2, Q4 = (discrete_integral(W_star, rule) for rule in rules)
    stiffness, mass = variable("stiffness", W_star), variable("mass", W_star)
    diffusion = gradient(v) @ gradient(u)
    reaction = v * u
    a = operator(apply(stiffness, diffusion) + apply(mass, reaction), stiffness, mass, v, u)

    sampled = expand_applications(apply(a, Q2, Q4))
    expected = apply_quadrature(integral(diffusion, K), Q2)
    expected += apply_quadrature(integral(reaction, K), Q4)
    assert sampled == operator(expected, v, u)

    evaluated, _ = sampling.sample(sampled)
    blocks = optimisation.extract_blocks(evaluated)
    assert blocks[evaluated.bound()].value_shape == (6, 6)


def test_application_accepts_only_forms_and_integrals_with_a_prepared_rule():
    K = cell(basix.CellType.interval)
    a = integral(coordinate(K)[0], K)
    rule = basix.make_quadrature(K.cell_type, 2)
    W_star = spaces.dual_space(spaces.function_space("W", K, spaces.euclidean_space()))
    Q = discrete_integral(W_star, rule)

    with pytest.raises(TypeError, match="single Integral"):
        apply_quadrature(a + a, Q)

    with pytest.raises(TypeError, match="UFLx operator"):
        apply_quadrature(operator(a), rule)

    with pytest.raises(TypeError, match="dual space"):
        discrete_integral(K, rule)


def test_rule_shape_must_match_the_cell():
    K = cell(basix.CellType.triangle)
    W_star = spaces.dual_space(spaces.function_space("W", K, spaces.euclidean_space()))
    with pytest.raises(ValueError, match="shape"):
        discrete_integral(W_star, ([[0.5]], [1.0]))


@pytest.mark.parametrize("product", [False, True])
def test_rule_preserves_vector_values(product):
    K = cell(basix.CellType.quadrilateral)
    if product:
        rules = tuple(basix.make_quadrature(c.cell_type, 2) for c in K.factors)
    else:
        rules = (basix.make_quadrature(K.cell_type, 2),)

    x = coordinate(K)
    W_star = spaces.dual_space(spaces.function_space("W", K, spaces.euclidean_space()))
    Q = discrete_integral(W_star, *rules)
    sampled = apply_quadrature(integral(x, K), Q)
    i = index("i")
    component = apply_quadrature(integral(x[i], K), Q)
    assert sampled == component_tensor(component, i)
    assert sampled.value_shape == (2,)
    assert len(component.extents) == len(rules)

    with pytest.raises(ValueError, match="value shape"):
        apply(Q, x)


def test_supply_one_functional_for_scalar_and_vector_integrals():
    K = cell(basix.CellType.interval)
    V = function_space(K, basix.create_element(basix.ElementFamily.P, K.cell_type, 1))
    v = variable("v", V)
    W = spaces.function_space("W", K, spaces.euclidean_space())
    dx = variable("dx", dual_space(W))
    length = integral(num(1), K)
    vector = lower_optimised(integral(tensor((v, num(2) * v)) / length, K))
    A = operator(apply_quadrature(vector, dx), dx, v)

    Q = discrete_integral(dx.space, basix.make_quadrature(K.cell_type, 2))
    sampled = apply(A, Q)
    direct = operator(apply_quadrature(vector, Q), v)
    assert expand_applications(sampled) == direct

    evaluated, tables = sampling.sample(sampled)
    blocks = optimisation.extract_blocks(evaluated)
    assert blocks[evaluated.bound()].value_shape == (2, 2)
    assert len(tables) == 2


def test_explicit_weights_select_a_single_rule_for_tuple_points():
    K = cell(basix.CellType.triangle)
    points = ((0.25, 0.5), (0.5, 0.25))
    weights = (0.25, 0.25)
    W_star = spaces.dual_space(spaces.function_space("W", K, spaces.euclidean_space()))
    assert discrete_integral(W_star, (points, weights)) is discrete_integral(
        W_star, (table(points), weights)
    )


def test_factor_rules_follow_reference_cell_order():
    prism = cell(basix.CellType.prism)
    triangle, interval = (basix.make_quadrature(K.cell_type, 2) for K in prism.factors)
    W_star = spaces.dual_space(spaces.function_space("W", prism, spaces.euclidean_space()))
    with pytest.raises(ValueError, match="per reference factor"):
        discrete_integral(W_star, triangle, interval, interval)
    with pytest.raises(ValueError, match="shape"):
        discrete_integral(W_star, interval, triangle)
    with pytest.raises(ValueError, match="point index"):
        discrete_integral(W_star, triangle, (interval[0], [1.0]))
    triangle_dual = spaces.dual_space(
        spaces.function_space("W", prism.factors[0], spaces.euclidean_space())
    )
    with pytest.raises(ValueError, match="product cell"):
        discrete_integral(triangle_dual, triangle, interval)


def test_weights_must_match_the_sample_index():
    K = cell(basix.CellType.interval)
    q = index("q")
    points = domain_map(euclidean_space(0), table([[0.5]])[q], K)

    W_star = spaces.dual_space(spaces.function_space("W", K, spaces.euclidean_space()))
    with pytest.raises(ValueError, match="point index"):
        discrete_integral(W_star, (points, [1.0, 2.0]))

    with pytest.raises(ValueError, match="real arrays"):
        discrete_integral(W_star, (points, [1j]))


def test_point_map_selects_the_cell_and_carries_its_row_index():
    K = cell(basix.CellType.interval)
    q = index("q")
    rows = table([[0.2], [0.8]])
    mapping = domain_map(euclidean_space(0), rows[q], K)
    x = coordinate(K)
    assert evaluate_at(x, rows[q]) is evaluate_at_points(x, mapping)
    assert evaluate_at(x, rows[q]) is evaluate_at_points(x, rows, q)
    with pytest.raises(ValueError, match="point map"):
        evaluate_at_points(x, domain_map(K, x, K))
    # Construction binds the row before application, so a caller can reuse q.
    W_star = spaces.dual_space(spaces.function_space("W", K, spaces.euclidean_space()))
    Q = discrete_integral(W_star, (mapping, [0.5, 0.5]))
    result = apply_quadrature(integral(x[0] * rows[q, 0], K), Q)
    assert result.free_indices == ((q, 2),)


def test_product_grid_basis_requests():
    K = cell(basix.CellType.quadrilateral)
    element = basix.create_element(basix.ElementFamily.P, K.cell_type, 2)
    u = variable("u", function_space(K, element))
    rule = basix.make_quadrature(basix.CellType.interval, 4)
    W_star = spaces.dual_space(spaces.function_space("W", K, spaces.euclidean_space()))
    a = apply_quadrature(integral(u + gradient(u, K)[0], K), discrete_integral(W_star, rule, rule))
    (request,) = basis_table_requests(a)
    assert request.element == element
    assert request.order == 1
    assert len(request.point_source.free_indices) == 2


@pytest.mark.parametrize("factorise", [False, True])
def test_sampling_before_discretisation(factorise):
    """Both orders of sampling and discretisation preserve the tensor and slot order."""
    K = cell(basix.CellType.quadrilateral)
    args = basix.ElementFamily.P, K.cell_type, 2, basix.LagrangeVariant.equispaced
    element = basix.create_element(*args, dof_ordering=basix.finite_element.tp_dof_ordering(*args))
    V = function_space(K, element)
    u, v = variable("u", V), variable("v", V)
    body = integral(gradient(v, K) @ gradient(u, K), K)
    W_star = spaces.dual_space(spaces.function_space("W", K, spaces.euclidean_space()))
    if factorise:
        rule = basix.make_quadrature(basix.CellType.interval, 4)
        sampled = apply_quadrature(body, discrete_integral(W_star, rule, rule))
    else:
        sampled = apply_quadrature(
            body, discrete_integral(W_star, basix.make_quadrature(K.cell_type, 4))
        )
    a = operator(sampled, v, u)
    result_form, tables = sampling.sample(a, factorise=factorise)
    result = optimisation.extract_blocks(result_form)
    local = discretise(a, factorise=factorise)
    expected_form, data = sampling.sample(local)
    expected = optimisation.extract_blocks(expected_form)
    assert list(result) == [result_form.bound()]
    assert list(expected) == [expected_form.bound()]
    assert value_substitution(tables)(result[result_form.bound()]) == value_substitution(data)(
        expected[expected_form.bound()]
    )


def test_sampled_mixed_form():
    """Only the two signed off-diagonal blocks contribute."""
    K = cell(basix.CellType.triangle)
    V = function_space(K, basix.create_element(basix.ElementFamily.P, K.cell_type, 1))
    v, q, u, p = (variable(name, V) for name in ("v", "q", "u", "p"))
    rule = basix.make_quadrature(K.cell_type, 2)
    W_star = spaces.dual_space(spaces.function_space("W", K, spaces.euclidean_space()))
    a = operator(
        apply_quadrature(integral(v * p - q * u, K), discrete_integral(W_star, rule)),
        (v, q),
        (u, p),
    )
    actual_form, direct = sampling.sample(a)
    actual = optimisation.extract_blocks(actual_form)
    v, q, u, p = actual_form.bound()
    assert list(actual) == [(v, u), (v, p), (q, u), (q, p)]
    assert isinstance(actual[v, u], nodes.Zero)
    assert isinstance(actual[q, p], nodes.Zero)
    assert len(direct) == 2  # Both blocks share the weights and basis.
    fix = value_substitution(direct)
    local = discretise(a)
    expected_form, tables = sampling.sample(local)
    expected = optimisation.extract_blocks(expected_form)
    fields = dict(zip(expected_form.bound(), actual_form.bound(), strict=True))
    substitute = value_substitution(tables)
    assert {key: fix(body) for key, body in actual.items()} == {
        tuple(fields[f] for f in block): substitute(body) for block, body in expected.items()
    }


def test_product_grid_reference_gradient():
    """Sample a gradient directly on the reference cell, with no cell pullback."""
    K = cell(basix.CellType.quadrilateral)
    args = basix.ElementFamily.P, K.cell_type, 2, basix.LagrangeVariant.equispaced
    element = basix.create_element(*args, dof_ordering=basix.finite_element.tp_dof_ordering(*args))
    u = variable("u", function_space(K, element))
    rule = basix.make_quadrature(basix.CellType.interval, 4)
    du = gradient(u, K)
    W_star = spaces.dual_space(spaces.function_space("W", K, spaces.euclidean_space()))
    sampled = apply_quadrature(integral(du[0], K), discrete_integral(W_star, rule, rule))
    data = dofs(u, factorise=True)
    rows = []

    def evaluate(field, matrices, component):
        assert field is data and component == ()
        rows.append(tuple(m.values for m in matrices))
        return table(np.ones(tuple(m.value_shape[0] for m in matrices)))

    sampling.sample(operator(sampled), factorise=True, transform=evaluate)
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
    u = variable("u", function_space(K, element))
    rule = basix.make_quadrature(basix.CellType.interval, 4)
    hessian = gradient(gradient(u, K), K)
    W_star = spaces.dual_space(spaces.function_space("W", K, spaces.euclidean_space()))
    sampled = apply_quadrature(
        integral(u + hessian[0, 0], K), discrete_integral(W_star, rule, rule)
    )
    ((x, y),) = element.get_tensor_product_representation()
    assert dofs(u, factorise=True).value_shape == (3, 3)

    def repeated_factorisation(self):
        pytest.fail("The DOF layout already determined the tensor factors")

    monkeypatch.setattr(
        basix.finite_element.FiniteElement,
        "get_tensor_product_representation",
        repeated_factorisation,
    )
    factor = factor_tables(sampled)
    points = table(rule[0])
    values = factor(x, points, 0)
    derivatives = factor(y, points, 2)
    assert np.shares_memory(values, derivatives)
    assert not values.flags.writeable
    np.testing.assert_array_equal(values, derivatives[:1])
    np.testing.assert_allclose(derivatives, x.tabulate(2, rule[0]), atol=4e-15)
    reverse = factor(x, table(rule[0][::-1]), 1)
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
    a = operator(integral(coordinate(K)[0], K))
    points = ((0.2, 0.4), (0.8, 0.6))
    weights = (0.5, 0.5)
    W_star = spaces.dual_space(spaces.function_space("W", K, spaces.euclidean_space()))
    dense = discrete_integral(W_star, (points, weights))
    rule = (((0.2,), (0.8,)), weights)
    product = discrete_integral(W_star, rule, rule)
    assert apply_quadrature(a, dense).opened.body.extents == (2,)
    assert apply_quadrature(a, product).opened.body.extents == (2, 2)


@pytest.mark.parametrize("dense", [False, True])
def test_projected_basis_uses_only_its_coordinate(dense):
    K = cell(basix.CellType.quadrilateral)
    interval = K.factors[1]
    element = basix.create_element(basix.ElementFamily.P, interval.cell_type, 2)
    phi = _basis_field(function_space(interval, element))
    projection = domain_map(K, tensor((coordinate(K)[1],)), interval)
    dy = lower_optimised(gradient(pull_back(phi, projection), K)[0, 1])
    a = operator(integral(dy, K))
    W_star = spaces.dual_space(spaces.function_space("W", K, spaces.euclidean_space()))
    if dense:
        points = np.array([[0.2, 0.9], [0.7, 0.1]])
        Q = discrete_integral(W_star, (points, np.array([0.3, 0.7])))
        expected = points[:, 1:]
    else:
        rules = tuple(basix.make_quadrature(interval.cell_type, d) for d in (4, 6))
        Q = discrete_integral(W_star, *rules)
        expected = rules[1][0]

    sampled = apply_quadrature(a, Q)
    (request,) = basis_table_requests(sampled.opened.body)
    assert (request.element, request.order) == (element, 1)
    assert not basis_table_requests(sampled.opened.body, include_product_factors=False)
    _, tables = sampling.sample(sampled)
    (values,) = [data.values for data in tables.values() if len(data.value_shape) == 4]
    np.testing.assert_array_equal(values, element.tabulate(1, expected))


@pytest.mark.parametrize("permutation", [0, 1])
def test_evaluate_restriction_at_facet_point(permutation):
    K = cell(basix.CellType.triangle)
    V = function_space(K, basix.create_element(basix.ElementFamily.P, K.cell_type, 2))
    u = variable("u", V)
    edge = subentity_inclusion(K, dimension=1, local_entity=0, permutation=permutation)
    s = variable("s", euclidean_space(1))
    x = variable("x", euclidean_space(2))
    point = lower_optimised(evaluate_at(edge.expression, s))

    for field in (u, gradient(u)):
        evaluate = operator(evaluate_at(field, x), x)
        direct = expand_applications(apply(evaluate, point))
        restricted = lower_optimised(evaluate_at(pull_back(field, edge), s))
        assert restricted.expression.expression is direct.expression.expression
        assert lower_optimised(restricted.expression.map.expression) is point


@pytest.mark.parametrize("permutation", [0, 1])
def test_facet_form_applies_to_different_fields(permutation):
    K = cell(basix.CellType.triangle)
    V = function_space(K, basix.create_element(basix.ElementFamily.P, K.cell_type, 2))
    u, v = variable("u", V), variable("v", V)
    points = np.array([[0.2], [0.65]])
    q = index("q")

    def sample(e):
        return facet_values(e, points, q, local_facet=0, permutation=permutation)

    T = sample(operator(u, u))
    G = sample(operator(gradient(u), u))
    assert T.free_indices == G.free_indices == ((q, len(points)),)
    assert T.free_variables == G.free_variables == ()
    assert G.value_shape == (K.dimension,)

    for field in (u, v):
        assert expand_applications(apply(T, dofs(field))) is sample(field)
        assert expand_applications(apply(G, dofs(field))) is sample(gradient(field))


def test_facet_form_keeps_geometry_free():
    K = cell(basix.CellType.triangle)
    V = function_space(K, basix.create_element(basix.ElementFamily.P, K.cell_type, 1))
    u, v = variable("u", V), variable("v", V)
    x = variable("x", tensor_product_space(V, euclidean_space(2)))
    points = np.array([[0.2], [0.65]])
    q = index("q")

    def sample(e):
        return facet_values(e, points, q, local_facet=1)

    T = sample(operator(grad(u, x), u))
    assert T.free_variables == (dofs(x),)
    assert expand_applications(apply(T, dofs(v))) is sample(grad(v, x))


@pytest.mark.parametrize("permutation", [0, 1])
def test_edge_values_and_parent_derivatives_share_a_table(permutation):
    K = cell(basix.CellType.triangle)
    element = basix.create_element(basix.ElementFamily.P, K.cell_type, 2)
    phi = _basis_field(function_space(K, element))
    edge = subentity_inclusion(K, dimension=1, local_entity=0, permutation=permutation)
    value = pull_back(phi, edge)[0]
    derivative = pull_back(gradient(phi, K), edge)[0, 1]
    a = operator(integral(value + derivative, edge.source))
    points = np.array([[0.2], [0.65]])
    W_star = spaces.dual_space(spaces.function_space("W", edge.source, spaces.euclidean_space()))
    Q = discrete_integral(W_star, (points, np.array([0.3, 0.7])))
    _, tables = sampling.sample(apply_quadrature(a, Q))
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
    phi = _basis_field(function_space(K, element))
    facets = runtime_array("facet", (1,), dtype=np.int32)
    permutations = runtime_array("permutation", (1,), dtype=np.uint8)
    inclusion = subentity_inclusion(
        K, dimension=2, local_entity=facets[0], permutation=permutations[0]
    )
    trace = pull_back(gradient(phi, K), inclusion)
    a = operator(integral(trace[0, 0], inclusion.source))
    points = np.array([[0.1, 0.6], [0.25, 0.3]])
    W_star = spaces.dual_space(
        spaces.function_space("W", inclusion.source, spaces.euclidean_space())
    )
    Q = discrete_integral(W_star, (points, np.array([0.3, 0.7])))
    _, tables = sampling.sample(apply_quadrature(a, Q))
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
    u, v, k = (variable(name, V) for name in "uvk")
    rule = basix.make_quadrature(K.cell_type, 3)
    W_star = spaces.dual_space(spaces.function_space("W", K, spaces.euclidean_space()))
    a = apply_quadrature(operator(integral(k * u * v, K), v), discrete_integral(W_star, rule))
    evaluated, tables = sampling.sample(a)
    blocks = optimisation.extract_blocks(evaluated)
    value = value_substitution(tables)(blocks[evaluated.bound()])

    assert set(operator(value).free_variables) == {dofs(k), dofs(u)}
    assert operator(value, dofs(k), dofs(u)).free_variables == ()
    assert operator(value, dofs(u), dofs(k)).free_variables == ()


def test_fixed_tables_across_grids():
    K = cell(basix.CellType.interval)
    V = function_space(K, basix.create_element(basix.ElementFamily.P, K.cell_type, 2))
    v, u = variable("v", V), variable("u", V)
    W_star = spaces.dual_space(spaces.function_space("W", K, spaces.euclidean_space()))
    mass = apply_quadrature(
        integral(u * v, K), discrete_integral(W_star, basix.make_quadrature(K.cell_type, 4))
    )
    load = apply_quadrature(
        integral(v, K), discrete_integral(W_star, basix.make_quadrature(K.cell_type, 1))
    )

    def block(body):
        a = operator(body, v)
        evaluated, tables = sampling.sample(a)
        blocks = optimisation.extract_blocks(evaluated)
        return value_substitution(tables)(blocks[evaluated.bound()])

    assert block(mass + load) == block(mass) + block(load)


@pytest.mark.parametrize("expand", [False, True])
def test_rectangular_zero_blocks(expand):
    K = cell(basix.CellType.triangle)

    def field(name, degree):
        element = basix.create_element(basix.ElementFamily.P, K.cell_type, degree)
        return variable(name, function_space(K, element))

    v, q = field("v", 1), field("q", 2)
    u, p = field("u", 2), field("p", 1)
    a = operator(integral(v * p + q * u, K), (v, q), (u, p))
    if expand:
        a = discretise(a)

    W_star = spaces.dual_space(spaces.function_space("W", K, spaces.euclidean_space()))
    sampled = apply_quadrature(a, discrete_integral(W_star, basix.make_quadrature(K.cell_type, 4)))
    evaluated, tables = sampling.sample(sampled)
    blocks = optimisation.extract_blocks(evaluated)
    v, q, u, p = evaluated.bound()
    assert list(blocks) == [(v, u), (v, p), (q, u), (q, p)]
    assert isinstance(blocks[v, u], nodes.Zero)
    assert isinstance(blocks[q, p], nodes.Zero)
    assert [b.value_shape for b in blocks.values()] == [(3, 6), (3, 3), (6, 6), (6, 3)]
    assert len(tables) == 3


def test_functional_has_one_empty_key():
    K = cell(basix.CellType.interval)
    V = function_space(K, basix.create_element(basix.ElementFamily.P, K.cell_type, 1))
    u = variable("u", V)
    a = operator(integral(u * u, K))
    W_star = spaces.dual_space(spaces.function_space("W", K, spaces.euclidean_space()))
    sampled = apply_quadrature(a, discrete_integral(W_star, basix.make_quadrature(K.cell_type, 2)))
    evaluated, tables = sampling.sample(sampled)
    blocks = optimisation.extract_blocks(evaluated)
    assert list(blocks) == [()]
    assert blocks[()].value_shape == ()
    assert operator(value_substitution(tables)(blocks[()])).free_variables == (dofs(u),)


def test_zero_form_preserves_dof_and_value_axes():
    K = cell(basix.CellType.interval)
    V = function_space(K, basix.create_element(basix.ElementFamily.P, K.cell_type, 1))
    v, u = variable("v", V), variable("u", V)
    rule = basix.make_quadrature(K.cell_type, 2)
    W_star = spaces.dual_space(spaces.function_space("W", K, spaces.euclidean_space()))
    a = apply_quadrature(
        operator(integral(num(0) * v * u, K), v, u), discrete_integral(W_star, rule)
    )
    evaluated, _ = sampling.sample(a)
    blocks = optimisation.extract_blocks(evaluated)
    assert blocks == {evaluated.bound(): zero((2, 2), (), (), "real")}

    vector = operator(zero((3,), (), (), "real"), v, u)
    evaluated, tables = sampling.sample(vector)
    blocks = optimisation.extract_blocks(evaluated)
    assert blocks == {evaluated.bound(): zero((2, 2, 3), (), (), "real")}
    assert tables == {}


def test_table_names_do_not_capture_coefficients():
    K = cell(basix.CellType.interval)
    V = function_space(K, basix.create_element(basix.ElementFamily.P, K.cell_type, 1))
    v, u = variable("v", V), variable("u", V)
    data = variable("weights", euclidean_space(2))
    W_star = spaces.dual_space(spaces.function_space("W", K, spaces.euclidean_space()))
    rule = discrete_integral(W_star, basix.make_quadrature(K.cell_type, 2))
    a = apply_quadrature(operator(integral(u * v, K), v), rule)
    evaluated, tables = sampling.sample(a, coefficients={u: data})
    blocks = optimisation.extract_blocks(evaluated)
    assert data not in tables
    assert operator(value_substitution(tables)(blocks[evaluated.bound()])).free_variables == (data,)
