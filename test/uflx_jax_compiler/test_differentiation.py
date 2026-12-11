# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Analytic derivatives of expressions, cell bases and external operations."""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from uflx.algorithms import substitute_values
from uflx.arithmetic import conditional, conjugate, less_than, num
from uflx.calculus import coordinate, directional_derivative, gradient
from uflx.forms import function
from uflx.geometry import create_mesh, pull_back
from uflx.nodes import EuclideanSpace
from uflx.passes import apply_derivatives, apply_gradients, lower
from uflx.tensors import determinant, tensor
from uflx_extensions.external_operators import (
    AbstractOperation,
    apply_external_derivatives,
    external_operator,
    output_type,
)
from uflx_jax_compiler.interpreter import trace

from ..uflx.spaces import space as field_space
from ..uflx_extensions.operations import Energy


def test_quotient_derivative_uses_the_denominator_dependence():
    V = field_space("scalar", None, scalar_type="real")
    u, c = (function(V, name) for name in ("u", "c"))
    one = num(1)
    derivative = apply_derivatives(directional_derivative(u / c, u, one, one))
    assert derivative is one / c
    assert trace(derivative, c)(1e-200) == pytest.approx(1e200)

    P = EuclideanSpace((1,), "real")
    x = coordinate(P)[0]
    np.testing.assert_allclose(trace(lower(gradient(x / c, P)), P, c)([1.0], 1e-200), [1e200])
    varying = directional_derivative(one / u, u, num(2), num(3))
    assert trace(lower(varying))() == -0.75


def test_derivatives_at_scales_where_perturbations_round_away():
    P = EuclideanSpace((1,), "real")
    x = coordinate(P)[0]
    assert trace(lower(gradient(x, P)), P)([1e24])[0] == 1
    u = function(field_space("scalar", None, scalar_type="real"), "u")
    d = directional_derivative(u * u, u, num(1e24), num(2))
    assert trace(lower(d))() == 4e24
    for exponent in (num(0), num(0.0), num(1)):
        derivative = directional_derivative(u**exponent, u, num(0), num(1))
        assert trace(lower(derivative))() == exponent.value


@pytest.mark.parametrize("scale", [1e-200, 1e200])
def test_quotient_and_absolute_derivatives_at_extreme_scales(scale):
    V = field_space("scalar", None, scalar_type="real")
    u, h = (function(V, name) for name in ("u", "h"))
    for expr, expected in ((u / u, 0), (num(1) / u, -1 / scale), (abs(u), scale)):
        kernel = trace(lower(directional_derivative(expr, u, h)), u, h)
        np.testing.assert_allclose(kernel(scale, scale), expected, atol=0)


@pytest.mark.parametrize("exponent", [3, 3.0, 3 + 0j])
def test_repeated_polynomial_derivatives_at_zero(exponent):
    u = function(field_space("polynomial", None, scalar_type="real"), "u")
    differential = u ** num(exponent)
    for expected in (0, 0, 6, 0):
        differential = directional_derivative(differential, u, num(1))
        assert trace(lower(differential), u)(0.0) == expected


def test_power_distinguishes_a_fixed_exponent_from_one_evaluated_at_zero():
    V = field_space("scalar", None, scalar_type="real")
    base, exponent = (function(V, name) for name in ("base", "exponent"))
    power = base**exponent

    vary_base = directional_derivative(power, base, num(-2), num(1))
    assert trace(apply_derivatives(vary_base), exponent)(3.0) == 12.0

    vary_exponent = directional_derivative(power, exponent, num(0), num(1))
    assert trace(apply_derivatives(vary_exponent), base)(2.0) == pytest.approx(math.log(2))


def test_nested_spatial_and_directional_seeds():
    P = EuclideanSpace((1,), "real")
    u = function(field_space("field", P, scalar_type="real"), "u")
    x = coordinate(P)[0]
    cubic = x ** num(3)
    d = directional_derivative(u * u, u, u, x)
    for expr in (gradient(d, P), directional_derivative(gradient(u * u, P), u, u, x)):
        substituted = substitute_values(apply_derivatives(expr), {u: cubic})
        np.testing.assert_allclose(trace(lower(substituted), P)([2]), [64])
    hessian = gradient(gradient(cubic, P), P)
    np.testing.assert_allclose(trace(lower(hessian), P)([2]), [[12]])


def test_real_linear_complex_variation_and_determinant_at_singular_matrix():
    u = function(field_space("complex", None), "u")
    d = directional_derivative(conjugate(u) * u, u, num(1 + 2j), num(3 + 4j))
    assert trace(lower(d))() == 22
    A = tensor((tensor((u, num(0))), tensor((num(0), num(3)))))
    assert trace(lower(directional_derivative(determinant(A), u, num(0), num(2))))() == 6


class Sine(AbstractOperation):
    identifier = "test.Sine"
    value_fields = index_fields = labels = binding_fields = scope = ()

    def output_type(self, operands):
        return output_type((), "real", operands[0].domain)


def test_spatial_pass_requires_a_pointwise_node_to_use_its_forward_rule():
    P = EuclideanSpace((1,), "real")
    field = external_operator(Sine(), (coordinate(P)[0],))
    with pytest.raises(TypeError, match="no derivative rule for ExternalOperator"):
        apply_gradients(gradient(field, P))


def test_spatial_and_field_derivatives_of_pointwise_external():
    P = EuclideanSpace((1,), "real")
    x = coordinate(P)[0]
    u = function(field_space("field", P, scalar_type="real"), "u")
    response = external_operator(Sine(), (u * u,))
    sine = lambda field: lambda point: jnp.sin(field(point))
    point = jnp.array([2.0])
    evaluate = trace(response, u, Sine(), P)
    assert evaluate(x, sine, point) == pytest.approx(math.sin(4))
    assert jax.grad(lambda p: evaluate(x, sine, p))(point)[0] == pytest.approx(4 * math.cos(4))
    _, tangent = jax.jvp(
        lambda shift: evaluate(lambda p: p[0] + shift, sine, point), (0.0,), (3.0,)
    )
    assert tangent == pytest.approx(12 * math.cos(4))


def test_second_derivative_of_pointwise_external():
    P = EuclideanSpace((1,), "real")
    x = coordinate(P)[0]
    response = external_operator(Sine(), (x * x,))
    sine = lambda field: lambda point: jnp.sin(field(point))
    evaluate = trace(response, Sine(), P)
    hessian = jax.hessian(lambda point: evaluate(sine, point))
    for x0 in (0.0, 2.0):
        result = hessian(jnp.array([x0]))
        np.testing.assert_allclose(result, [[2 * math.cos(x0**2) - 4 * x0**2 * math.sin(x0**2)]])


def test_directional_derivative_of_whole_field_external():
    P = EuclideanSpace((1,), "real")
    u = function(field_space("field", P, scalar_type="real"), "u")
    a = function(field_space("parameter", None, scalar_type="real"), "a")
    expr = external_operator(Energy(), (u, a))
    point = np.array([0.25])
    env = {
        u: lambda x: x[0] ** 2,
        a: 2,
        Energy(): lambda field, scale: field(point) * scale,
        Energy().jvp_operator(): lambda field, scale, direction, step: (
            direction(point) * scale + field(point) * step
        ),
    }
    d = directional_derivative(expr, (u, a), (u, a), (coordinate(P)[0], num(3)))
    assert trace(apply_external_derivatives(d), *env)(*env.values()) == pytest.approx(
        0.25 * 2 + 0.25**2 * 3
    )
    v = function(a.space, "independent")
    zero = apply_external_derivatives(directional_derivative(expr, v, num(0), num(1)))
    assert trace(zero, *env)(*env.values()) == 0


def test_traceable_field_supports_spatial_and_directional_derivatives():
    P = EuclideanSpace((1,), "real")
    u = function(field_space("field", P, scalar_type="real"), "u")

    def square(point):
        return point[0] ** 2

    assert trace(u, u, P)(square, [3]) == 9
    evaluate = trace(u, u, P)
    np.testing.assert_allclose(jax.grad(lambda p: evaluate(square, p))(jnp.array([3.0])), [6])
    derivative = directional_derivative(u * u, u, u, num(2))
    assert trace(lower(derivative), u, P)(square, [3]) == 36


def test_predicate_can_read_an_opaque_value_while_differentiating_a_branch():
    P = EuclideanSpace((1,), "real")
    x = coordinate(P)[0]
    u = function(field_space("predicate", P, scalar_type="real"), "u")
    field = conditional(less_than(u, num(0)), x * x, x)
    assert trace(lower(gradient(field, P)), u, P)(lambda point: float(point[0]), [-2])[0] == -4

    response = external_operator(Sine(), (u,))
    field = conditional(less_than(response, num(0)), u * u, u)
    derivative = directional_derivative(field, u, x, num(3))
    # JAX cannot apply forward AD to a custom_vjp function. The comparison
    # only uses its value, even when its operand depends on the variable.
    sine = jax.custom_vjp(jnp.sin)
    sine.defvjp(lambda x: (jnp.sin(x), x), lambda x, g: (jnp.cos(x) * g,))
    assert (
        trace(apply_external_derivatives(derivative), Sine(), P)(
            lambda field: lambda point: sine(field(point)), [-2]
        )
        == -12
    )


def test_comparison_evaluates_the_spatial_derivative_in_its_operand():
    P = EuclideanSpace((1,), "real")
    x = coordinate(P)[0]
    slope = gradient(x * x, P)[0]
    field = conditional(less_than(slope, num(0)), x * x, x)

    sample = trace(lower(field), P)

    assert sample(jnp.array([-1.0])) == 1
    values, derivatives = jax.jit(jax.vmap(jax.value_and_grad(sample)))(jnp.array([[-1.0], [2.0]]))
    np.testing.assert_allclose(values, [1, 2])
    np.testing.assert_allclose(derivatives, [[-2], [1]])


def test_basix_second_derivatives_come_from_basis_tabulation():
    import basix

    from uflx_basix.cells import create_topology
    from uflx_basix.spaces import function_space

    T = create_topology(basix.CellType.triangle)
    (K,) = T.cell_types
    (V,) = function_space(T, basix.create_element(basix.ElementFamily.P, K.cell_type, 2))
    u = function(V, "u")
    x, y = V.element(0).points.T
    dofs = x * x + 3 * x * y + 2 * y * y
    np.testing.assert_allclose(
        trace(gradient(gradient(u, K), K), u, K)(dofs, [0.23, 0.17]),
        [[2, 3], [3, 4]],
        atol=1e-13,
    )


def test_second_spatial_derivative_on_a_curved_mesh():
    import basix

    from uflx.geometry import euclidean_space
    from uflx_basix.cells import create_topology
    from uflx_basix.spaces import function_space, tensor_product

    T = create_topology(basix.CellType.interval)
    (K,) = T.cell_types
    element = basix.create_element(basix.ElementFamily.P, K.cell_type, 2)
    t = element.points[:, 0]
    coordinates = function(tensor_product(function_space(T, element), euclidean_space((2,))), "x")
    curve = create_mesh(coordinates, EuclideanSpace((2,), "real"))
    x = coordinate(curve)[0]
    # grad(x) = (1, 2t) / (1 + 4t**2). Differentiate along the curve at t = 1/2.
    expression = lower(pull_back(gradient(gradient(x, curve), curve), curve[0]))
    actual = trace(expression, coordinates, K)(np.column_stack((t, t**2)), [0.5])
    np.testing.assert_allclose(actual, [[-0.5, -0.5], [0, 0]], atol=1e-14)
