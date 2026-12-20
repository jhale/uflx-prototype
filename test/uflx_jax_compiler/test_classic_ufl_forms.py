# SPDX-License-Identifier: MIT
"""Cell-level translations of classic UFL form, geometry and derivative cases."""

import pickle

import basix
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from uflx.algorithms import alpha_equivalent, lower_optimised, replace
from uflx.arithmetic import conditional, conjugate, less_than, logarithm, num
from uflx.calculus import (
    coordinate,
    directional_derivative,
    divergence,
    gradient,
    integral,
    reference_integral,
)
from uflx.forms import apply, dual_space, form, function, partial
from uflx.geometry import (
    create_mesh,
    density,
    domain_map,
    euclidean_space,
    pull_back,
    push_forward,
)
from uflx.passes import apply_derivatives, lower
from uflx.tensors import determinant, identity, index, index_sum, inverse, tensor
from uflx_basix.cells import create_topology
from uflx_basix.interpolation import interpolate
from uflx_basix.spaces import function_space, tensor_product
from uflx_extensions.external_operators import (
    apply_external_derivatives,
    external_operator,
    operation,
    output_type,
)
from uflx_jax_compiler.interpreter import trace

from ..testutil import table
from ..uflx.sides import outward_conormal
from ..uflx.spaces import space
from ..uflx_basix.integrals import DIAGONAL, GEOMETRY, D
from ..uflx_basix.meshes import side_domain, side_map
from .quadrature import integrate_at


@pytest.fixture
def triangle():
    kind = basix.CellType.triangle
    T = create_topology(kind)
    p1 = basix.create_element(basix.ElementFamily.P, kind, 1)
    x = function(tensor_product(function_space(T, p1), euclidean_space((2,))), "geometry")
    mesh = create_mesh(x, euclidean_space((2,)))
    vertices = np.array([[0.2, 0.1], [1.7, 0.4], [0.3, 1.3]])
    return mesh, {x: vertices}, p1


# test_form.py, test_derivative.py::test_mass_derived_from_functional and test_pickle.py.
def test_mass_form_application_and_energy_hessian(triangle):
    mesh, geometry, p1 = triangle
    V = function_space(mesh, p1)
    u, v, w = (function(V, name) for name in "uvw")
    body = integral(v * u, mesh)
    mass = form(body, (v, u))
    vertices = next(iter(geometry.values()))
    area = abs(np.linalg.det(vertices[1:] - vertices[0])) / 2
    expected = (np.ones((3, 3)) + np.eye(3)) * area / 12
    y, z = np.array([1.0, 3.0, -2.0]), np.array([0.3, -0.5, 1.0])

    assert mass.argument_spaces == (V, V)
    np.testing.assert_allclose(integrate_at(mass, geometry, degree=2), expected)
    np.testing.assert_allclose(integrate_at(mass / num(2), geometry, degree=2), expected / 2)
    np.testing.assert_allclose(
        integrate_at(partial(mass, {u: w}), {**geometry, w: z}, degree=2), expected @ z
    )
    np.testing.assert_allclose(
        integrate_at(apply(mass, (v, w)), {**geometry, v: y, w: z}, degree=2), y @ expected @ z
    )

    energy = integral(u * u / num(2), mesh)
    d = directional_derivative(energy, u, v)
    hessian = form(directional_derivative(d, u, w), (v, w))
    np.testing.assert_allclose(integrate_at(hessian, {**geometry, u: y}, degree=2), expected)
    np.testing.assert_allclose(integrate_at(lower_optimised(hessian), geometry, degree=2), expected)
    loaded = pickle.loads(pickle.dumps(mass))
    assert loaded == mass
    np.testing.assert_allclose(integrate_at(loaded, geometry, degree=2), expected)


# test_new_ad.py and test_replace.py::test_replace_keeps_arguments_of_a_vanishing_derivative.
def test_independent_derivative_keeps_bound_form_slots(triangle):
    mesh, geometry, p1 = triangle
    V = function_space(mesh, p1)
    u, v, w, h = (function(V, name) for name in "uvwh")
    body = integral(u * v, mesh)
    assert apply_derivatives(body) is body
    derivative = directional_derivative(body, w, h)
    zero = form(replace(derivative, {u: num(2) * w}), (v, h))
    assert lower(zero).argument_spaces == (V, V)
    np.testing.assert_array_equal(integrate_at(zero, geometry, degree=2), np.zeros((3, 3)))


# test_replace.py::test_replace_derivative_preserves_divergence.
def test_replace_inside_a_divergence_derivative(triangle):
    mesh, geometry, p1 = triangle
    V = tensor_product(function_space(mesh, p1), euclidean_space((2,)))
    u, w, h = (function(V, name) for name in "uwh")
    d = directional_derivative(integral(divergence(u, mesh) ** num(2), mesh), u, h)
    replaced = replace(d, {u: w})
    vertices = next(iter(geometry.values()))
    field = np.array([[2.0, -1.0], [0.3, 1.0]])
    variation = np.array([[1.0, 3.0], [0.0, -0.25]])
    expected = (
        abs(np.linalg.det(vertices[1:] - vertices[0])) * np.trace(field) * np.trace(variation)
    )
    np.testing.assert_allclose(
        integrate_at(
            replaced, {**geometry, w: vertices @ field.T, h: vertices @ variation.T}, degree=1
        ),
        expected,
    )


# test_derivative.py::testConditional, testIndexSum and testListTensor.
@pytest.mark.parametrize("point", [-2.0, 2.0])
def test_conditional_directional_derivative(triangle, point):
    mesh, _, p1 = triangle
    u, h = (function(function_space(mesh, p1), name) for name in "uh")
    u_at = conditional(less_than(u, num(0)), u * u, num(3) * u)
    d = directional_derivative(u_at, u, h)
    local = lower(pull_back(d, mesh[0]))
    K = mesh[0].source
    result = trace(local, u, h, K)(np.full(3, point), np.full(3, 0.3), [0.2, 0.3])
    np.testing.assert_allclose(result, 0.3 * (2 * point if point < 0 else 3))


def test_indexed_vector_derivative(triangle):
    mesh, _, p1 = triangle
    V = tensor_product(function_space(mesh, p1), euclidean_space((2,)))
    u, h = (function(V, name) for name in "uh")
    i = index("i")
    body = tensor((index_sum(u[i] * u[i], (i,)), u[0] * u[1]))
    local = lower(pull_back(directional_derivative(body, u, h), mesh[0]))
    value = trace(local, u, h, mesh[0].source)(
        np.tile([2.0, 3.0], (3, 1)), np.tile([5.0, -1.0], (3, 1)), [0.2, 0.3]
    )
    np.testing.assert_allclose(value, [14, 13])


# test_replace.py::test_replace_derivative_of_variable_derivative.
def test_compressible_energy_mixed_second_variation(triangle):
    mesh, geometry, p1 = triangle
    V = tensor_product(function_space(mesh, p1), euclidean_space((2,)))
    u, h, k = (function(V, name) for name in "uhk")
    F = identity(2) + gradient(u, mesh)
    i, j = index("i"), index("j")
    log_j = logarithm(determinant(F))
    energy = (
        (index_sum(F[i, j] * F[i, j], (i, j)) - num(2)) / num(2) - log_j + log_j ** num(2) / num(2)
    )
    hessian = directional_derivative(directional_derivative(integral(energy, mesh), u, h), u, k)
    w = function(V, "w")
    hessian = replace(hessian, {u: w})
    A = np.array([[0.3, 0.4], [-0.1, 0.2]])
    H = np.array([[0.5, 0.1], [0.9, -0.2]])
    K = np.array([[-0.2, 0.5], [0.1, 1.1]])
    vertices = next(iter(geometry.values()))

    def reference(s, t):
        F = jnp.eye(2) + A + s * H + t * K
        ell = jnp.linalg.slogdet(F)[1]
        return (jnp.sum(F * F) - 2) / 2 - ell + ell**2 / 2

    area = abs(np.linalg.det(vertices[1:] - vertices[0])) / 2
    expected = area * jax.grad(jax.grad(reference, 0), 1)(0.0, 0.0)
    bindings = {**geometry, w: vertices @ A.T, h: vertices @ H.T, k: vertices @ K.T}
    np.testing.assert_allclose(integrate_at(hessian, bindings, degree=2), expected, atol=1e-12)


# test_mixed_function_space.py::test_action and test_complex.py::test_compute_form_adjoint.
def test_mixed_complex_form_adjoint_and_partial_application(triangle):
    mesh, geometry, p1 = triangle
    P2 = basix.create_element(basix.ElementFamily.P, p1.cell_type, 2)
    V, W = (function_space(mesh, element, scalar_type="complex") for element in (p1, P2))
    u, p = function((V, W), "trial")
    v, q = function((V, W), "test")
    row = (conjugate(v), conjugate(q))
    column = (u, p)
    expr = integral(num(2 + 3j) * conjugate(v) * p - num(1j) * conjugate(q) * u, mesh)
    A = form(expr, (row, column))
    adjoint = form(conjugate(expr), ((conjugate(u), conjugate(p)), (v, q)))
    values = integrate_at(A, geometry, degree=3)
    expected_shape = (p1.dim + P2.dim,) * 2
    assert values.shape == expected_shape
    np.testing.assert_allclose(integrate_at(adjoint, geometry, degree=3), values.conj().T)
    y1, y2 = function((V, W), "data")
    a = np.array([1.0j, 2.0, -1.0j])
    b = np.arange(P2.dim) + 1.0j
    reduced = partial(A, {column: (y1, y2)})
    np.testing.assert_allclose(
        integrate_at(reduced, {**geometry, y1: a, y2: b}, degree=3), values @ np.r_[a, b]
    )


# test_apply_algebra_lowering.py's rectangular determinant and test_cell.py's reference cells.
@pytest.mark.parametrize(
    "jacobian", [[[3.0], [4.0]], [[2.0], [3.0], [6.0]], [[1.0, 2.0], [3.0, -1.0], [1.0, 5.0]]]
)
def test_rectangular_geometry_density_and_left_inverse(jacobian):
    J = np.array(jacobian)
    space = euclidean_space((J.shape[1],))
    ambient = euclidean_space((J.shape[0],))
    matrix = table(jacobian)
    map_ = domain_map(space, matrix @ coordinate(space), ambient)
    point = np.zeros(J.shape[1])
    np.testing.assert_allclose(
        trace(lower(density(map_)), space)(point), np.sqrt(np.linalg.det(J.T @ J))
    )
    np.testing.assert_allclose(trace(lower(inverse(matrix)))(), np.linalg.pinv(J))


# test_equals.py and test_signature.py. The UFLx form binder has structural and alpha equality.
@pytest.mark.parametrize("dual", [False, True])
def test_free_field_identity_depends_on_space_and_label(triangle, dual):
    mesh, _, p1 = triangle
    p2 = basix.create_element(basix.ElementFamily.P, p1.cell_type, 2)
    V, W = (function_space(mesh, element) for element in (p1, p2))
    V, W = (dual_space(V), dual_space(W)) if dual else (V, W)
    u = function(V, "u")
    assert u == function(V, "u")
    assert u != function(V, "v")
    assert u != function(W, "u")
    assert pickle.loads(pickle.dumps(u)) == u


def test_form_alpha_equivalence_and_slot_order(triangle):
    mesh, _, p1 = triangle
    V = function_space(mesh, p1)
    u, v, p, q = (function(V, name) for name in "uvpq")

    def mass(test, trial):
        return form(integral(test * trial, mesh), (test, trial))

    a = mass(v, u)
    assert alpha_equivalent(a, mass(q, p))
    assert not alpha_equivalent(a, form(integral(v * u, mesh), (u, v)))


# test_apply_function_pullbacks.py::test_interpolate_pullbacks_nested and test_interpolate.py.
def test_nested_interpolation_and_directional_derivative(triangle):
    mesh, geometry, p1 = triangle
    p2 = basix.create_element(basix.ElementFamily.P, p1.cell_type, 2)
    V, W = (function_space(mesh, element) for element in (p1, p2))
    u, h = (function(V, name) for name in "uh")
    expression = interpolate(interpolate(u * u, W), V)
    derivative = directional_derivative(expression, u, h)
    chart = mesh[0]
    point = np.array([0.23, 0.31])
    basis = p1.tabulate(0, point[None, :])[0, 0, :, 0]
    coefficients, direction = np.array([2.0, -1.0, 0.5]), np.array([1.3, 0.2, -2.0])
    x, vertices = next(iter(geometry.items()))
    for expr, expected in (
        (expression, basis @ coefficients**2),
        (derivative, basis @ (2 * coefficients * direction)),
    ):
        local = lower(pull_back(expr, chart))
        actual = trace(local, x, u, h, chart.source)(vertices, coefficients, direction, point)
        np.testing.assert_allclose(actual, expected)


# test_apply_restrictions.py. Explicit side maps implement the two traces.
def test_two_sided_coordinates_gradients_and_conormals():
    interface = side_domain(D, DIAGONAL)
    plus, minus = (side_map(D, interface, side) for side in ("+", "-"))
    X = coordinate(D)
    u = function(space("piecewise", D, scalar_type="real"), "u")
    # The piecewise fields have a jump in their gradients, even though the geometry agrees.
    fields = {u: {0: X[0] + num(2) * X[1], 1: num(3) * X[0] - X[1]}}
    bindings = GEOMETRY | fields
    coords = pull_back(X, plus) - pull_back(X, minus)
    normals = outward_conormal(plus) + outward_conormal(minus)
    derivative = pull_back(gradient(u, D), plus) - pull_back(gradient(u, D), minus)
    np.testing.assert_allclose(
        integrate_at(integral(coords, interface), bindings, degree=2), [0, 0], atol=1e-13
    )
    np.testing.assert_allclose(
        integrate_at(integral(normals, interface), bindings, degree=2), [0, 0], atol=1e-13
    )
    actual = integrate_at(integral(derivative @ derivative, interface), bindings, degree=2)
    np.testing.assert_allclose(actual, 13 * np.sqrt(2))


# test_change_to_reference_frame.py and test_apply_function_pullbacks.py.
@pytest.mark.parametrize(
    "family", [basix.ElementFamily.P, basix.ElementFamily.RT, basix.ElementFamily.N1E]
)
@pytest.mark.parametrize("reversed_orientation", [False, True])
def test_mapped_field_against_basix_push_forward(triangle, family, reversed_orientation):
    mesh, geometry, p1 = triangle
    x, vertices = next(iter(geometry.items()))
    if reversed_orientation:
        vertices = vertices[[0, 2, 1]]
    chart = mesh[0]
    element = basix.create_element(family, p1.cell_type, 1)
    V = function_space(mesh, element)
    u = function(V, "mapped")
    ref = function(V.reference_space, "reference")
    coeffs = np.arange(element.dim, dtype=float) + 0.3
    pt = np.array([0.29, 0.36])
    J = (vertices[1:] - vertices[0]).T
    values = (coeffs @ element.tabulate(0, pt[None, :])[0, 0])[None, None, :]
    want = element.push_forward(
        values, np.ascontiguousarray(J[None]), np.array([np.linalg.det(J)]), np.linalg.inv(J)[None]
    )
    for field in (u, push_forward(ref, mesh, V.law)):
        local = lower(pull_back(field, chart))
        actual = trace(local, x, u if field is u else ref, chart.source)(vertices, coeffs, pt)
        np.testing.assert_allclose(actual, want.reshape(V.value_shape), atol=1e-13)


# test_cell.py. Use Basix-provided instances of the reference-cell abstraction.
@pytest.mark.parametrize(
    "kind,dimension,vertices,product",
    [
        ("interval", 1, 2, ()),
        ("triangle", 2, 3, ()),
        ("quadrilateral", 2, 4, ("interval", "interval")),
        ("tetrahedron", 3, 4, ()),
        ("hexahedron", 3, 8, ("interval", "interval", "interval")),
        ("prism", 3, 6, ("triangle", "interval")),
        ("pyramid", 3, 5, ()),
    ],
)
def test_reference_cell_values_and_product_factors(kind, dimension, vertices, product):
    (cell,) = create_topology(getattr(basix.CellType, kind)).cell_types
    assert (cell.dimension, cell.num_vertices) == (dimension, vertices)
    assert tuple(factor.cell_type.name for factor in cell.factors) == product
    assert pickle.loads(pickle.dumps(cell)) == cell
    points = trace(cell.vertices)()
    assert points.shape == (vertices, dimension)
    assert len(np.unique(points, axis=0)) == vertices


# test_derivative.py and test_diff.py. A directional derivative with unit seed
# represents the scalar derivatives from the classic tests.
@pytest.mark.parametrize(
    "expression, expected",
    [
        (lambda u: u + num(1), 1.0),
        (lambda u: num(3) * u, 3.0),
        (lambda u: u ** num(3), 12.0),
        (lambda u: u / num(3), 1 / 3),
        (lambda u: num(3) / u, -0.75),
        (logarithm, 0.5),
        (lambda u: abs(u - num(3)), -1.0),
    ],
    ids=["sum", "product", "power", "divide-by-constant", "reciprocal", "log", "absolute"],
)
def test_scalar_derivative_rules(expression, expected):
    u = function(euclidean_space(()), "u")
    derivative = directional_derivative(expression(u), u, num(2), num(1))
    np.testing.assert_allclose(trace(lower(derivative))(), expected)


# test_automatic_differentiation.py::test_coefficient_derivative_preserves_compound_gradient.
@pytest.mark.parametrize("order", [1, 2])
def test_gradient_of_compound_field_variation(triangle, order):
    mesh, geometry, p1 = triangle
    vertices = next(iter(geometry.values()))
    V = function_space(mesh, p1)
    u, h, k = (function(V, name) for name in "uhk")
    d = directional_derivative(gradient(u ** num(2), mesh), u, h)
    if order == 2:
        d = directional_derivative(d, u, k)
    chart = mesh[0]
    local = lower(pull_back(d, chart))
    point = np.array([0.24, 0.32])
    x = vertices[0] + point @ (vertices[1:] - vertices[0])
    offset = np.array([0.2, 0.3, 0.4])
    slopes = np.array([[1.1, 0.8], [-0.5, 0.3], [0.2, 0.1]])
    coeffs = offset[:, None] + slopes @ vertices.T
    values = offset + slopes @ x
    a = 0 if order == 1 else 2
    expected = 2 * (values[1] * slopes[a] + values[a] * slopes[1])
    kernel = trace(local, u, h, k, *geometry, chart.source)
    np.testing.assert_allclose(kernel(*coeffs, vertices, point), expected, atol=1e-13)


# test_measures.py and test_domains.py. Selection is by explicit local slots.
def test_selected_cell_integrals_with_separate_weights():
    x = coordinate(D)[0]
    left = reference_integral(x, D, 0)
    right = reference_integral(x, D, 1)
    np.testing.assert_allclose(integrate_at(left + num(2) * right, GEOMETRY, degree=2), 2 / 3)
    np.testing.assert_allclose(integrate_at(integral(x, D), GEOMETRY, degree=2), 1 / 2)


# test_external_operator.py::test_derivative_wrt_composed_operator.
def test_external_operator_composition_chain_rule():
    def scalar_output(operands):
        (operand,) = operands
        return output_type((), operand.scalar_type, operand.domain)

    law = operation("classic.ufl.square", 1, scalar_output)
    u, h = (function(euclidean_space(), name) for name in "uh")
    squared = external_operator(law, (u,))
    fourth_power = external_operator(law, (squared,))
    differential = directional_derivative(fourth_power, u, h)
    square = lambda value: value * value
    jvp = lambda value, direction: 2 * value * direction
    kernel = trace(apply_external_derivatives(differential), law, law.jvp_operator(), u, h)
    np.testing.assert_allclose(kernel(square, jvp, 2.0, -0.5), -16.0)


# test_evaluate.py::testCoefficient and testCoefficientDerivative.
def test_coefficient_and_spatial_derivative_from_p3_dofs(triangle):
    mesh, geometry, p1 = triangle
    x, vertices = next(iter(geometry.items()))
    p3 = basix.create_element(
        basix.ElementFamily.P, p1.cell_type, 3, basix.LagrangeVariant.equispaced
    )
    u = function(function_space(mesh, p3), "polynomial")
    chart = mesh[0]
    point = np.array([0.24, 0.32])
    edges = vertices[1:] - vertices[0]
    r, s = vertices[0] + point @ edges
    nodes = vertices[0] + p3.points @ edges
    coefficients = nodes[:, 0] * nodes[:, 1] ** 2

    g = gradient(u, mesh)
    value = tensor((u ** num(2), g @ g))
    kernel = jax.jit(trace(lower(pull_back(value, chart)), x, u, chart.source))
    np.testing.assert_allclose(
        kernel(vertices, coefficients, point), [(r * s**2) ** 2, s**4 + (2 * r * s) ** 2]
    )
