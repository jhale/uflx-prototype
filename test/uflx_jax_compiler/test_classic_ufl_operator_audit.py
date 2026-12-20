# SPDX-License-Identifier: MIT
"""Value-level ports of classic external-operator and interpolation checks."""

import basix
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from uflx.algorithms import bottom_up
from uflx.arithmetic import num
from uflx.calculus import coordinate, directional_derivative, gradient, integral
from uflx.forms import apply, form, function
from uflx.geometry import create_mesh, euclidean_space, pull_back
from uflx.nodes import Integral
from uflx.passes import apply_derivatives, lower
from uflx.tensors import determinant, identity, index, index_sum
from uflx_basix.cells import BasixCell, create_topology
from uflx_basix.interpolation import interpolate
from uflx_basix.spaces import function_space, tensor_product
from uflx_extensions.external_operators import (
    apply_external_derivatives,
    external_operator,
    operation,
    output_type,
)
from uflx_extensions.quadrature import apply_quadrature
from uflx_jax_compiler.interpreter import trace


def _result_type(shape):
    def rule(operands):
        return output_type(shape, operands[0].scalar_type, operands[0].domain)

    return rule


SHAPES = [(), (2,), (2, 2)]
LAWS = {
    shape: operation(f"classic.audit.norm-square.{shape}", 1, _result_type(shape))
    for shape in SHAPES
}


@pytest.mark.parametrize("input_shape", SHAPES)
@pytest.mark.parametrize("output_shape", SHAPES)
def test_external_first_and_second_derivative_shape(input_shape, output_shape):
    # test_external_operator.py::test_derivative_shape
    op = LAWS[output_shape]
    tangent = op.jvp_operator()
    U = euclidean_space(input_shape)
    u, h, k, v = (function(U, name) for name in "uhkv")
    value = external_operator(op, (u,))
    first = directional_derivative(value, u, h)
    second = directional_derivative(first, u, k)
    independent = directional_derivative(value, v, h)
    point = np.arange(np.prod(input_shape, dtype=int), dtype=float).reshape(input_shape) + 1
    direction = np.full(input_shape, 2.0)
    other = np.full(input_shape, -3.0)

    def first_rule(x, dx):
        return jnp.broadcast_to(2 * jnp.sum(x * dx), output_shape)

    def second_rule(x, dx, dy, dxy):
        return first_rule(dy, dx) + first_rule(x, dxy)

    for expr, want in (
        (first, first_rule(point, direction)),
        (second, first_rule(other, direction)),
        (independent, np.zeros(output_shape)),
    ):
        expr = apply_external_derivatives(expr)
        assert expr.value_shape == output_shape
        kernel = trace(expr, u, h, k, tangent, tangent.jvp_operator())
        np.testing.assert_allclose(kernel(point, direction, other, first_rule, second_rule), want)


def test_external_vector_jacobian_by_direction_and_form_application():
    # test_external_operator.py::test_diff_external_operator_wrt_vector_variable
    # and test_derivative_in_coefficient_direction
    U = euclidean_space((3,))
    u, h, v = (function(U, name) for name in "uhv")
    op = operation("classic.audit.vector-response", 1, _result_type((2,)))
    d = directional_derivative(external_operator(op, (u,)), u, h)
    applied = apply(form(d, (h,)), (v,))

    def tangent(x, dx):
        return jnp.stack((x[1] * dx[0] + x[0] * dx[1], 2 * x[1] * dx[1] + 2 * dx[2]))

    evaluate = trace(apply_external_derivatives(applied), op.jvp_operator(), u, v)
    columns = [evaluate(tangent, [1.0, 2.0, 3.0], e) for e in np.eye(3)]
    np.testing.assert_array_equal(np.column_stack(columns), [[2, 1, 0], [0, 4, 2]])


@pytest.fixture
def interval():
    kind = basix.CellType.interval
    topology = create_topology(kind)
    element = basix.create_element(basix.ElementFamily.P, kind, 1)
    p2 = basix.create_element(basix.ElementFamily.P, kind, 2)
    x = function(tensor_product(function_space(topology, element), euclidean_space((1,))), "x")
    mesh = create_mesh(x, euclidean_space((1,)))
    return (
        mesh,
        {x: np.array([[0.0], [2.0]])},
        function_space(mesh, element),
        function_space(mesh, p2),
    )


def test_reference_interpolant_gradient(interval):
    # test_interpolate.py::test_reference_value_derivative
    mesh, geometry, _, target = interval
    x = coordinate(mesh)[0]
    f = interpolate(x * x, target)
    assert apply_derivatives(f) is f
    chart = mesh[0]
    derivative = gradient(pull_back(f, chart), chart.source)
    coords, vertices = next(iter(geometry.items()))
    evaluate = jax.jit(trace(lower(derivative), coords, chart.source))
    # Reference field is (2r)^2. This tests the reference, not the physical, derivative.
    np.testing.assert_allclose(evaluate(vertices, np.array([0.3])), [2.4])


@pytest.mark.parametrize("add_gradient_energy", [False, True])
def test_interpolation_energy_hessian(interval, add_gradient_energy):
    # test_interpolate.py::test_scaled_second_derivative and
    # test_second_derivative_with_integral_without_interpolate
    mesh, geometry, source, target = interval
    u, h, k = (function(source, name) for name in "uhk")
    Iu = interpolate(u, target)
    energy = Iu * Iu / num(2)
    expected = np.array([[2, 1], [1, 2]]) / 3
    if add_gradient_energy:
        g = gradient(u, mesh)
        energy = energy + (g @ g) / num(2)
        expected += np.array([[1, -1], [-1, 1]]) / 2
    first = directional_derivative(integral(energy, mesh), u, h)
    assemble = form(num(2) * directional_derivative(first, u, k), (h, k))

    def apply_rule(node):
        if isinstance(node, Integral) and isinstance(node.integration_domain, BasixCell):
            return apply_quadrature(
                node, *basix.make_quadrature(node.integration_domain.cell_type, 4)
            )
        return node

    kernel = trace(bottom_up(lower(assemble), apply_rule), *geometry, u)
    actual = kernel(*geometry.values(), np.array([0.2, -0.75]))
    np.testing.assert_allclose(actual, 2 * expected, atol=1e-13)


def test_external_deformation_invariant_stress_and_tangent():
    # test_external_operator.py::test_diff_external_energy_through_deformation_invariant
    space = euclidean_space((2, 2))
    u, v, w = (function(space, name) for name in "uvw")
    op = operation("classic.audit.constitutive-energy", 1, _result_type(()))
    tangent = op.jvp_operator()
    F = identity(2) + u
    i, j = index("i"), index("j")
    invariant = index_sum(F[i, j] ** num(2), (i, j)) - num(2)
    volumetric = (determinant(F) - num(1)) ** num(2) / num(2)
    energy = external_operator(op, (invariant,)) + volumetric

    first = directional_derivative(energy, u, v)
    second = directional_derivative(first, u, w)
    point = np.array([[0.2, 0.3], [-0.4, 0.1]])
    variation = np.array([[0.7, -0.6], [0.5, 0.4]])
    other = np.array([[0.6, 0.8], [-0.7, 0.5]])

    def reference(a, b):
        f = jnp.eye(2) + point + a * variation + b * other
        return (jnp.sum(f * f) - 2) ** 2 / 4 + (jnp.linalg.det(f) - 1) ** 2 / 2

    def first_rule(s, ds):
        return s * ds / 2

    def second_rule(s, ds, dt, dts):
        return (dt * ds + s * dts) / 2

    for expr, want in (
        (first, jax.grad(reference)(0.0, 0.0)),
        (second, jax.grad(jax.grad(reference), 1)(0.0, 0.0)),
    ):
        evaluate = trace(apply_external_derivatives(expr), u, v, w, tangent, tangent.jvp_operator())
        np.testing.assert_allclose(evaluate(point, variation, other, first_rule, second_rule), want)


@pytest.mark.xfail(
    strict=True, raises=TypeError, reason="ExternalOperator has no registered cell pull-back rule"
)
def test_external_chain_through_nested_interpolation(interval):
    # test_external_operator.py::test_derivative_through_nested_operators_and_interpolations
    mesh, geometry, source, target = interval
    u, h = (function(source, name) for name in "uh")
    op = operation("classic.audit.interpolation-square", 1, _result_type(()))
    n1 = external_operator(op, (interpolate(u, target),))
    n2 = external_operator(op, (interpolate(n1, target),))
    chart = mesh[0]
    d = directional_derivative(n2, u, h)
    evaluate = trace(
        lower(pull_back(apply_external_derivatives(d), chart)),
        *geometry,
        u,
        h,
        chart.source,
        op,
        op.jvp_operator(),
    )

    def square(field):
        return lambda r: field(r) ** 2

    def tangent(field, direction):
        return lambda r: 2 * field(r) * direction(r)

    r = np.array([0.3])
    values = np.array([0.2, 1.5])
    directions = np.array([-0.4, 0.8])
    b = np.array([1 - r[0], r[0]])
    # The intermediate square is quadratic, hence P2 interpolates it exactly.
    want = 4 * (b @ values) ** 3 * (b @ directions)
    actual = evaluate(*geometry.values(), values, directions, r, square, tangent)
    np.testing.assert_allclose(actual, want, atol=1e-13)


def test_external_functional_hessian_through_composition():
    # test_external_operator.py::test_functional_hessian_through_composition
    # The outer JVP varies both the inner law's value and the inner JVP.
    U = euclidean_space()
    u, h, k = (function(U, name) for name in "uhk")
    law = operation("classic.audit.scalar-square", 1, _result_type(()))
    tangent = law.jvp_operator()
    square = external_operator(law, (u,))
    fourth_power = external_operator(law, (square,))
    second = directional_derivative(directional_derivative(fourth_power, u, h), u, k)

    def square_value(x):
        return x * x

    def first_rule(x, dx):
        return 2 * x * dx

    def second_rule(x, dx, dy, dxy):
        return 2 * (dy * dx + x * dxy)

    evaluate = trace(
        apply_external_derivatives(second), u, h, k, law, tangent, tangent.jvp_operator()
    )
    x, dx, dy = 0.9, 0.2, -0.5
    np.testing.assert_allclose(
        evaluate(x, dx, dy, square_value, first_rule, second_rule), 12 * x**2 * dx * dy
    )
