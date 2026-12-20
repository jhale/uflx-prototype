# SPDX-License-Identifier: MIT
"""Geometry cases from the classic UFL suite with cell-local numerical oracles."""

import basix
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from uflx.algorithms import bottom_up, lower_optimised
from uflx.arithmetic import num
from uflx.calculus import coordinate, directional_derivative, divergence, gradient, integral
from uflx.forms import apply, form, function, symmetric
from uflx.geometry import (
    create_mesh,
    domain_map,
    euclidean_space,
    jacobian,
    pull_back,
    push_forward,
    side_domain,
    side_map,
    transformation_law,
)
from uflx.nodes import Integral, MappedSpace, ReferenceValue
from uflx.passes import lower
from uflx.tensors import determinant, inverse, tensor
from uflx_basix.cells import create_topology
from uflx_basix.interpolation import interpolate
from uflx_basix.spaces import function_space, tensor_product
from uflx_extensions.quadrature import apply_quadrature
from uflx_jax_compiler.interpreter import trace

from .quadrature import integrate_at

TRIANGLE = basix.CellType.triangle


def mesh_with_coordinate_field(dimension, degree=1):
    topology = create_topology(TRIANGLE)
    coordinate_element = basix.create_element(basix.ElementFamily.P, TRIANGLE, degree)
    ambient = euclidean_space((dimension,))
    X = tensor_product(function_space(topology, coordinate_element), ambient)
    x = function(X, "coordinates")
    return create_mesh(x, ambient), x, coordinate_element


@pytest.mark.parametrize("orientation", [1, -1])
@pytest.mark.parametrize(
    "value_shape,variances,weight,use_symmetry",
    [
        ((), (), 0, False),
        ((), (), 1, False),
        ((2,), ("covariant",), 0, False),
        ((2,), ("contravariant",), 1, False),
        ((2, 2), ("covariant", "covariant"), 0, False),
        ((2, 2), ("contravariant", "contravariant"), 2, False),
        ((2, 2), ("covariant", "contravariant"), 1, False),
        ((2, 2), (), 0, True),
    ],
    ids=[
        "identity",
        "density",
        "covariant",
        "contravariant",
        "double-covariant",
        "double-contravariant",
        "covariant-contravariant",
        "symmetric",
    ],
)
def test_piola_value_round_trip(value_shape, variances, weight, use_symmetry, orientation):
    # test_pullback_inverse.py and test_apply_function_pullbacks.py.
    mesh, x, p1 = mesh_with_coordinate_field(2)
    cell = mesh[0].source
    block = euclidean_space(value_shape)
    if use_symmetry:
        block = symmetric(block)
    U = tensor_product(function_space(mesh.topology, p1), block)
    law = transformation_law(variances, weight)
    V = MappedSpace(U, mesh, law)
    ref = function(U, "reference")
    physical = push_forward(ref, mesh, law)
    u = function(V, "supplied")
    read_reference = form(pull_back(ReferenceValue(u, V), mesh.topology[0]), (u,))
    recovered = lower(apply(read_reference, (physical,)))
    assert physical.value_shape == u.value_shape == V.value_shape == value_shape
    assert recovered.value_shape == ref.value_shape == value_shape
    vertices = np.array([[0.3, 0.1], [1.5, 0.4], [0.2, 1.8]])
    if orientation < 0:
        vertices = vertices[[0, 2, 1]]
    point = np.array([0.24, 0.33])
    data = np.linspace(0.1, 1.8, U.num_dofs)
    original = pull_back(ref, mesh.topology[0])
    expected = trace(lower(original), ref, cell)(data, point)
    actual = trace(recovered, x, ref, cell)(vertices, data, point)
    np.testing.assert_allclose(actual, expected, atol=1e-12)

    if weight == 1 and not variances:
        # Check the inverse density multiplier independently of the round trip.
        factor = function(euclidean_space(), "density")
        value = lower(apply(read_reference, (factor,)))
        signed_det = np.linalg.det((vertices[1:] - vertices[0]).T)
        np.testing.assert_allclose(
            trace(value, x, factor, cell)(vertices, 2.5, point), 2.5 * signed_det
        )


@pytest.mark.parametrize(
    "family,physical_shape,reference_shape",
    [
        (basix.ElementFamily.P, (), ()),
        (basix.ElementFamily.RT, (3,), (2,)),
        (basix.ElementFamily.N1E, (3,), (2,)),
        (basix.ElementFamily.Regge, (3, 3), (2, 2)),
        (basix.ElementFamily.HHJ, (3, 3), (2, 2)),
    ],
)
def test_embedded_space_component_shapes(family, physical_shape, reference_shape):
    # test_reference_shapes.py and test_apply_function_pullbacks.py.
    mesh, x, _ = mesh_with_coordinate_field(3)
    V = function_space(mesh, basix.create_element(family, TRIANGLE, 1))
    u = function(V, "u")
    ref = ReferenceValue(u, V)
    assert u.value_shape == physical_shape
    assert ref.value_shape == reference_shape
    y = np.array([[0.3, 0.1, 0.2], [1.5, 0.4, -0.3], [0.2, 1.8, 2.0]])
    dofs = np.arange(V.reference_space.num_dofs, dtype=float) / 5 + 0.2
    point = np.array([0.17, 0.33])
    K = mesh[0].source
    assert trace(lower(pull_back(u, mesh[0])), x, u, K)(y, dofs, point).shape == physical_shape
    assert (
        trace(lower(pull_back(ref, mesh.topology[0])), x, u, K)(y, dofs, point).shape
        == reference_shape
    )


@pytest.mark.parametrize("order", [1, 2, 3])
@pytest.mark.parametrize("vector", [False, True])
def test_affine_cell_change_to_reference_gradient(order, vector):
    # test_change_to_local.py. The independent oracle differentiates the interpolated polynomial.
    mesh, x, _ = mesh_with_coordinate_field(2)
    cell = mesh[0].source
    vertices = np.array([[0.2, 0.1], [1.7, 0.4], [0.3, 1.3]])
    jacobian = (vertices[1:] - vertices[0]).T
    p3 = basix.create_element(basix.ElementFamily.P, TRIANGLE, 3, basix.LagrangeVariant.equispaced)
    V = function_space(mesh, p3)
    if vector:
        V = tensor_product(V, euclidean_space((2,)))
    u = function(V, "polynomial")

    def polynomial(point):
        r, s = point
        first = r**2 * s + 0.7 * s**2
        return jnp.array([first, 2 * r * s**2 - r]) if vector else first

    nodes = vertices[0] + p3.points @ jacobian.T
    data = jax.vmap(polynomial)(nodes)
    point = np.array([0.16, 0.28])
    expected = polynomial
    expr = u
    for _ in range(order):
        expected = jax.jacfwd(expected)
        expr = gradient(expr, mesh)
    value = trace(lower(pull_back(expr, mesh[0])), x, u, cell)(vertices, data, point)
    np.testing.assert_allclose(value, expected(vertices[0] + jacobian @ point), atol=1e-11)


@pytest.mark.parametrize("bind_parameter", [False, True])
def test_domain_free_parameter_in_a_curved_mesh_integral(bind_parameter):
    # test_domains.py: domain-free terminal and mesh from a P2 coordinate field.
    mesh, x, coordinate_element = mesh_with_coordinate_field(2, degree=2)
    element = basix.create_element(basix.ElementFamily.P, TRIANGLE, 1)
    u = function(function_space(mesh, element), "test")
    parameter = function(euclidean_space(), "parameter")
    expr = integral(parameter * u, mesh)
    (r, s) = coordinate_element.points.T
    # x = r, y = (1 + r)s gives measure density 1 + r and total area 2/3.
    y = np.column_stack((r, (1 + r) * s))
    if bind_parameter:
        action = apply(form(expr, (u, parameter)), (num(1), num(2)))
        value = integrate_at(action, {x: y}, degree=3)
    else:
        load = integrate_at(form(expr, (u,)), {x: y, parameter: 2.0}, degree=3)
        value = np.sum(load)
    np.testing.assert_allclose(value, 4 / 3)


def test_inverse_mapping_checks_value_shape_and_mesh():
    # test_apply_function_pullbacks.py::test_apply_inverse_pullback_checks_shapes.
    mesh, _, p1 = mesh_with_coordinate_field(2)
    rt = basix.create_element(basix.ElementFamily.RT, TRIANGLE, 1)
    target = function_space(mesh, rt)
    with pytest.raises(ValueError, match="physical value shape"):
        ReferenceValue(function(function_space(mesh, p1), "scalar"), target)
    other_x = function(mesh.coordinate_function.space, "other coordinates")
    other_mesh = create_mesh(other_x, mesh.ambient_domain)
    other_rt = function(function_space(other_mesh, rt), "other field")
    with pytest.raises(ValueError, match="field on the mapped mesh"):
        ReferenceValue(other_rt, target)


@pytest.mark.parametrize("dimension", [2, 3])
def test_jacobian_contractions_and_reciprocal_factors(dimension):
    # test_cancel_jacobian_products.py: changes due to the UFLx rewrite recipe
    # are checked by value, using a distinct oracle for the tangent projector.
    mesh, x, _ = mesh_with_coordinate_field(dimension)
    J = jacobian(mesh[0])
    K = inverse(J)
    vertices = np.array([[0.2, 0.1, 0.5], [1.7, 0.4, -0.3], [0.3, 1.3, 1.2]])[:, :dimension]
    matrix = (vertices[1:] - vertices[0]).T
    cases = [(K @ J, np.eye(2)), (J @ K, matrix @ np.linalg.pinv(matrix))]
    if dimension == 2:
        det = determinant(J)
        for exponent in (2, 3):
            expr = det ** num(exponent) * (num(1) / det) ** num(2)
            cases.append((expr, np.linalg.det(matrix) ** (exponent - 2)))
    for expr, expected in cases:
        for recipe in (lower, lower_optimised):
            evaluate = trace(recipe(expr), x, mesh[0].source)
            np.testing.assert_allclose(evaluate(vertices, [0.2, 0.3]), expected, atol=1e-12)


@pytest.mark.parametrize("orientation", [1, -1])
def test_divergence_form_and_independent_interpolated_rhs(orientation):
    # test_cancel_jacobian_products.py::test_cancel_jacobian_products_on_form
    # and test_apply_function_pullbacks.py's interpolation in a form before AD.
    mesh, x, _ = mesh_with_coordinate_field(2)
    rt = basix.create_element(basix.ElementFamily.RT, TRIANGLE, 1)
    V = function_space(mesh, rt)
    v, u, h = (function(V, label) for label in "vuh")
    # x is represented exactly by RT1, whose functions are a + b*x.
    prescribed = interpolate(coordinate(mesh), V)
    bilinear = form(integral(divergence(v, mesh) * divergence(h, mesh), mesh), (v, h))
    right = integral(divergence(v, mesh) * divergence(prescribed, mesh), mesh)
    residual = integral(divergence(v, mesh) * divergence(u, mesh), mesh) - right
    d_residual = form(directional_derivative(residual, u, h), (v, h))
    vertices = np.array([[0.3, 0.1], [1.5, 0.4], [0.2, 1.8]])
    if orientation < 0:
        vertices = vertices[[0, 2, 1]]
    determinant_value = np.linalg.det((vertices[1:] - vertices[0]).T)
    points, weights = basix.make_quadrature(TRIANGLE, 2)
    derivatives = rt.tabulate(1, points)
    reference_divergence = (
        derivatives[basix.index(1, 0), :, :, 0] + derivatives[basix.index(0, 1), :, :, 1]
    )
    expected = np.einsum("q,qi,qj->ij", weights, reference_divergence, reference_divergence)
    expected /= abs(determinant_value)
    expected_rhs = 2 * np.einsum("q,qi->i", weights, reference_divergence) * orientation

    # The interpolant also introduces zero-dimensional point samples. Supply
    # quadrature only for the outer triangle integral.
    def triangle_rule(node):
        if isinstance(node, Integral) and node.integration_domain == mesh[0].source:
            return apply_quadrature(node, points, weights)
        return node

    load = bottom_up(lower(form(right, (v,))), triangle_rule)
    np.testing.assert_allclose(trace(load, x)(vertices), expected_rhs)
    for expr in (bilinear, d_residual):
        np.testing.assert_allclose(
            integrate_at(lower_optimised(expr), {x: vertices}, degree=2), expected
        )


@pytest.mark.parametrize("slot", [0, 1], ids=["plus", "minus"])
def test_interpolate_either_side_trace_on_an_explicit_facet(slot):
    # test_apply_restrictions.py::test_restrict_interpolation_into_facet_mesh.
    topology = create_topology(TRIANGLE, TRIANGLE)
    p1 = basix.create_element(basix.ElementFamily.P, TRIANGLE, 1)
    ambient = euclidean_space((2,))
    x = function(tensor_product(function_space(topology, p1, p1), ambient), "x")
    mesh = create_mesh(x, ambient)
    S = create_topology(basix.CellType.interval)
    (edge,) = S.cell_types
    t = coordinate(edge)[0]
    A = domain_map(edge, tensor((t, num(0))), topology.cell_types[0])
    facet = side_domain(S, (mesh[0], A))
    p2_edge = basix.create_element(basix.ElementFamily.P, basix.CellType.interval, 2)
    u = function(function_space(mesh, p1, p1), "u")
    f = u * (num(1) + coordinate(mesh)[0])
    trace_on_facet = pull_back(f, side_map(facet, (mesh[slot], A)))
    interpolant = interpolate(trace_on_facet, function_space(facet, p2_edge))
    evaluate = trace(lower(pull_back(interpolant, facet[0])), x, u, edge)
    vertices = np.array([[0, 0], [1, 0], [0, 1], [0, 0], [1, 0], [0, -1]], dtype=float)
    values = np.array([1.0, 2.0, 3.0, 4.0, 7.0, 9.0])
    for point in (0.25, 0.73):
        left, right = values[3 * slot : 3 * slot + 2]
        expected = ((1 - point) * left + point * right) * (1 + point)
        np.testing.assert_allclose(evaluate(vertices, values, [point]), expected)
