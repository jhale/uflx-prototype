# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

"""Assemble a symbolic external VJP on a P1 interval."""

from functools import partial

import basix
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from uflx.arithmetic import num
from uflx.calculus import coordinate, integral, linearize
from uflx.forms import apply, form, function
from uflx.forms import partial as partial_form
from uflx.geometry import domain_map, euclidean_space, pull_back
from uflx.nodes import AbstractExpression, ScalarType
from uflx_basix.cells import create_topology
from uflx_basix.spaces import function_space, tensor_product
from uflx_extensions.external_operators import (
    AbstractOperation,
    apply_external_derivatives,
    external_operator,
    jvp,
    operation,
    output_type,
    vjp,
)
from uflx_extensions.quadrature import apply_quadrature
from uflx_jax_compiler.interpreter import trace

from ..uflx.spaces import space


def vector_type(operands):
    x = operands[0]
    return output_type(x.value_shape, x.scalar_type, x.domain)


class Response(AbstractOperation):
    identifier = "test.ResponseVJP"
    value_fields = index_fields = labels = binding_fields = scope = ()
    output_type = staticmethod(vector_type)


def test_reverse_action_checks_pointwise_dependence_before_propagating_a_seed():
    q = function(euclidean_space(), "q")
    line = euclidean_space((1,))
    x = coordinate(line)[0]
    with pytest.raises(ValueError, match="pointwise"):
        vjp(integral(external_operator(Response(), (q,)), line), q, x, num(1))
    local = vjp(q * q, q, x, num(1))
    assert trace(local, line)([0.3], 2.0) == pytest.approx(1.2)


def test_reverse_seed_uses_the_domain_of_the_evaluated_derivative():
    q = function(euclidean_space(), "q")
    line = euclidean_space((1,))
    x = coordinate(line)[0]
    adjoint = vjp(q * q, q, point=x, seed=x)
    assert trace(adjoint, line)([0.5], 3.0) == 1.5
    with pytest.raises(ValueError, match="derivative domain"):
        vjp(q * q, q, point=x, seed=coordinate(euclidean_space((2,)))[0])


def test_external_adjoint_assembles_transpose_without_a_tangent_rule():
    T = create_topology(basix.CellType.interval)
    (K,) = T.cell_types
    P1 = basix.create_element(basix.ElementFamily.P, K.cell_type, 1)
    (V,) = tensor_product(function_space(T, P1), euclidean_space((2,)))
    u, v, z, h = (function(V, label) for label in ("u", "v", "z", "h"))
    law = Response()
    residual = form(integral(external_operator(law, (u,)) @ v, K), (v,))
    adjoint = vjp(residual, u, u, z)
    (direction,) = adjoint.arguments
    assert direction.space == h.space
    transpose = form(adjoint.expression, (direction, z))

    def compile(f, op, impl, *inputs):
        body = apply_quadrature(f.expression, *basix.make_quadrature(K.cell_type, 3))
        return jax.jit(partial(trace(form(body, f.arguments), op, *inputs), impl))

    def response(field):
        def evaluate(point):
            x = field(point)
            return jnp.array([x[0] * x[1], x[0] + 2 * x[1]])

        return evaluate

    def response_vjp(field, seed):
        def cotangent(point):
            x, z = field(point), seed(point)
            return jnp.array([x[1] * z[0] + z[1], x[0] * z[0] + 2 * z[1]])

        return (cotangent,)

    R = compile(residual, law, response, u)
    JT = compile(adjoint, law.vjp_operator(), response_vjp, u, z)
    values = np.array([1.0, 2.0, 3.0, 4.0])
    seed = np.array([2.0, -1.0, 1.0, 3.0])
    jac = jax.jacfwd(R)(values)
    assert not np.allclose(jac @ seed, jac.T @ seed)
    np.testing.assert_allclose(JT(values, seed), jac.T @ seed, rtol=1e-6)
    transpose_kernel = compile(transpose, law.vjp_operator(), response_vjp, u)
    np.testing.assert_allclose(transpose_kernel(values), jac.T)


def test_chain_rule_sums_vjps_for_repeated_inputs_and_holds_seed_fixed():
    u, v, h = (function(euclidean_space(), n) for n in ("u", "v", "h"))
    law = operation("test.product", 2, vector_type)

    def multiply(x, y):
        return x * y

    def pullback(x, y, seed):
        return y * seed, x * seed

    square = external_operator(law, (u, u))
    cubic = external_operator(law, (square, u))
    residual = form((cubic + u) * v, (v,))
    # z = u is substituted after differentiation: z * (3*u**2 + 1) * h.
    adjoint = vjp(residual, u, u, u)
    evaluate = trace(adjoint, law, law.vjp_operator(), u)
    result = evaluate(multiply, pullback, 2.0, 3.0)
    assert result == 78.0
    both = apply(adjoint, (h,))
    assert trace(both, law, law.vjp_operator(), u, h)(multiply, pullback, 2.0, 3.0) == result


def test_reverse_only_library_node_receives_propagated_cotangent():
    class ScalarProduct(AbstractExpression):
        identifier = "test.ReverseOnlyScalarProduct"
        is_terminal = False
        is_pointwise = True
        requires_matching_domains = True
        value_fields = ("left", "right")
        index_fields = labels = binding_fields = scope = commuting = ()
        left: AbstractExpression
        right: AbstractExpression
        value_shape = free_indices = argument_spaces = ()
        domain = None
        scalar_type = ScalarType.real

        def reverse_derivative(self, slot, points, cotangent):
            return points[1 - slot] * cotangent

    u, a, p = (function(euclidean_space(), name) for name in ("u", "a", "p"))
    objective = ScalarProduct(ScalarProduct(u, u), a)
    adjoint = vjp(objective, u, point=p, seed=u)
    evaluate = trace(adjoint, u, a, p)
    # The inner product receives a * seed and contributes p * a * seed for each u slot.
    assert evaluate(2.0, 7.0, 5.0, 3.0) == 2 * 7 * (2 * 5) * 3


def test_jvp_direction_remains_free_when_it_is_also_the_test_function():
    V = euclidean_space()
    u, v = (function(V, name) for name in ("u", "v"))
    square = operation("test.square_bound_direction", 1, vector_type)
    residual = form(external_operator(square, (u,)) * v, (v,))

    tangent = jvp(residual, u, u, v)
    (test,) = tangent.arguments
    assert test != v
    kernel = trace(tangent, square, square.jvp_operator(), u, v)
    assert kernel(lambda x: x * x, lambda x, h: 2 * x * h, 2.0, 3.0, 5.0) == 60.0


def test_unsupported_external_component_selection_is_explicit():
    T = create_topology(basix.CellType.interval)
    (K,) = T.cell_types
    P1 = basix.create_element(basix.ElementFamily.P, K.cell_type, 1)
    (V,) = tensor_product(function_space(T, P1), euclidean_space((2,)))
    u, v, h = (function(V, n) for n in ("u", "v", "h"))
    residual = form(integral(external_operator(Response(), (u,))[0] * v[0], K), (v,))
    with pytest.raises(TypeError, match="unsupported external adjoint through Indexed"):
        vjp(residual, u, u, h)


def test_public_jvp_vjp_pairing_for_automatically_derived_actions():
    T = create_topology(basix.CellType.interval)
    (K,) = T.cell_types
    P1 = basix.create_element(basix.ElementFamily.P, K.cell_type, 1)
    (V,) = tensor_product(function_space(T, P1), euclidean_space((2,)))
    u, v, h, z = (function(V, name) for name in ("u", "v", "h", "z"))
    law = operation("test.linear_map", 1, vector_type)
    residual = form(integral(external_operator(law, (u,)) @ v, K), (v,))
    forward, reverse = jvp(residual, u, u, h), vjp(residual, u, u, z)
    assert forward.arguments == (v,)
    assert reverse.arguments[0].space == V
    assert reverse.arguments[0] not in (u, v, h, z)

    rule = basix.make_quadrature(K.cell_type, 2)

    def pairing(linear_form, slot_value, *inputs):
        body = apply_quadrature(linear_form.expression, *rule)
        return trace(apply(form(body, linear_form.arguments), (slot_value,)), *inputs)

    A = jnp.array([[2.0, 3.0], [-1.0, 4.0]])
    values = np.array([1.0, 2.0, 3.0, 4.0])
    delta = np.array([2.0, 0.0, 0.0, 1.0])
    seed = np.array([0.0, 1.0, 3.0, 0.0])
    push = pairing(forward, z, law, law.jvp_operator(), u, h, z)
    pull = pairing(reverse, h, law.vjp_operator(), u, h, z)
    response = lambda field: lambda point: A @ field(point)
    tangent = lambda field, direction: lambda point: A @ direction(point)
    adjoint = lambda field, seed: (lambda point: A.T @ seed(point),)
    lhs = push(response, tangent, values, delta, seed)
    rhs = pull(adjoint, values, delta, seed)
    np.testing.assert_allclose(lhs, rhs, atol=1e-6)


def test_partial_linearization_dispatches_only_the_requested_external_rule(monkeypatch):
    V = euclidean_space()
    u, v = (function(V, name) for name in ("u", "v"))
    law = operation("test.mode_selection", 1, vector_type)
    push, pull = law.jvp_operator(), law.vjp_operator()
    R = form(external_operator(law, (u,)) * v, (v,))

    def unexpected(*args):
        pytest.fail("requested the unused derivative rule")

    with monkeypatch.context() as guard:
        guard.setattr(AbstractOperation, "jvp_operator", unexpected)
        guard.setattr(AbstractOperation, "vjp_operator", unexpected)
        B = linearize(R, u)
        direction, test = B.arguments
        # The seed depends on u but is held fixed during differentiation.
        seeded = partial_form(B, {test: u})
        pushed = partial_form(B, {direction: u})

    with monkeypatch.context() as guard:
        guard.setattr(AbstractOperation, "jvp_operator", unexpected)
        scalar = apply_external_derivatives(apply(seeded, (u,)))
        assert trace(scalar, pull, u)(lambda x, z: (2 * x * z,), 3.0) == 54.0

    with monkeypatch.context() as guard:
        guard.setattr(AbstractOperation, "vjp_operator", unexpected)
        for pairing in (apply(pushed, (u,)), apply(B, (u, u))):
            scalar = apply_external_derivatives(pairing)
            assert trace(scalar, law, push, u)(lambda x: x * x, lambda x, h: 2 * x * h, 3.0) == 54.0


def test_scalar_objective_vjp_matches_seeded_residual_and_analytic_gradient():
    T = create_topology(basix.CellType.interval)
    (K,) = T.cell_types
    P1 = basix.create_element(basix.ElementFamily.P, K.cell_type, 1)
    (U,) = function_space(T, P1)
    u = function(U, "u")
    test = function(euclidean_space(), "test")
    law = operation("test.energy_density", 1, vector_type)
    density = external_operator(law, (u,))
    J = integral(density, K)
    seed = num(2)
    direct = vjp(J, u, u, seed)
    assert vjp(form(J, ()), u, u, seed) is direct
    lifted = vjp(form(integral(density * test, K), (test,)), u, u, seed)
    rule = basix.make_quadrature(K.cell_type, 2)
    for derivative in (direct, lifted):
        sampled = apply_quadrature(derivative.expression, *rule)
        kernel = trace(form(sampled, derivative.arguments), law.vjp_operator(), u)
        # J = integral(u²/2), u has nodal values [1, 4]. The gradient is M u.
        values = kernel(
            lambda field, seed: (lambda point: field(point) * seed,), np.array([1.0, 4.0])
        )
        np.testing.assert_allclose(values, [2.0, 3.0], rtol=1e-6)


def test_scalar_objective_seed_is_held_fixed():
    u = function(euclidean_space(), "u")
    square = operation("test.square_objective", 1, vector_type)
    J = external_operator(square, (u,))
    gradient = vjp(J, u, u, u)
    evaluate = trace(gradient, square.vjp_operator(), u)
    # At u=3 in direction 2: seed * (2*u) * 2.
    assert evaluate(lambda x, bar: (2 * x * bar,), 3.0, 2.0) == 36.0


@pytest.mark.parametrize("as_residual", [False, True])
def test_external_vjp_includes_variation_of_the_sampling_map(as_residual):
    V = euclidean_space()
    u, v = (function(V, name) for name in ("u", "v"))
    line = euclidean_space((1,))
    X = coordinate(line)
    mapped = pull_back(X[0], domain_map(line, u * X, line))
    identity = operation("test.moving_sample_identity", 1, vector_type)
    objective = external_operator(identity, (u,)) * mapped
    expression = form(objective * v, (v,)) if as_residual else objective

    # F(u, t) = u² t. Evaluate at p = u + 1 and hold the seed u fixed.
    point = u + num(1)
    seed = u
    adjoint = vjp(expression, u, point, seed)
    tangent = jvp(expression, u, point, num(1))
    seeded = apply(tangent, (seed,)) if as_residual else seed * tangent
    site = np.array([0.5])
    expected = 2 * 3.0 * site[0] * 2.0
    forward = trace(seeded, identity, identity.jvp_operator(), u, line)
    assert forward(lambda x: x, lambda x, h: h, 2.0, site) == expected
    reverse = trace(adjoint, identity, identity.vjp_operator(), u, line)
    assert reverse(lambda x: x, lambda x, z: (z,), 2.0, site, 1.0) == expected


def test_external_operand_varying_only_through_its_map_uses_reverse_rule():
    line = euclidean_space((1,))
    X = coordinate(line)
    u = function(euclidean_space(), "u")
    mapping = domain_map(line, u * X, line)
    square = operation("test.square_of_moving_sample", 1, vector_type)
    objective = external_operator(square, (pull_back(X[0], mapping),))
    adjoint = vjp(objective, u, num(3), num(1))

    def square_vjp(field, seed):
        return (lambda t: 2 * field(t) * seed,)

    # D[(u*t)²] at u=3, t=0.5 in direction 1, using only the external VJP.
    kernel = trace(adjoint, square.vjp_operator(), line)
    assert kernel(square_vjp, np.array([0.5]), 1.0) == 1.5


def test_one_pullback_serves_scalar_and_vector_operands():
    a = function(euclidean_space(), "a")
    x = function(space("vector", None, (2,), scalar_type="real"), "x")
    law = operation("test.scaled_norm", 2, lambda operands: output_type((), "real", None))
    objective = external_operator(law, (a, x))
    da = trace(vjp(objective, a, a, num(1)), law.vjp_operator(), a, x)
    dx = trace(vjp(objective, x, x, num(1)), law.vjp_operator(), a, x)

    def pullback(scale, vector, seed):
        _, back = jax.vjp(lambda s, v: s * (v @ v), scale, vector)
        return back(seed)

    values = jnp.array([2.0, 3.0])
    assert da(pullback, 4.0, values, 1.0) == 13.0
    assert dx(pullback, 4.0, values, jnp.array([0.0, 1.0])) == 24.0
    with pytest.raises(ValueError, match="tuple of 2 cotangents"):
        da(lambda a, x, seed: (x @ x * seed,), 4.0, values, 1.0)


def test_actions_at_explicit_point_keep_direction_and_seed_fixed():
    V = euclidean_space()
    u, v = (function(V, name) for name in ("u", "v"))
    square = operation("test.square_at_point", 1, vector_type)
    objective = u * external_operator(square, (u,))
    residual = form(objective * v, (v,))
    point = u + num(1)

    # At u=2, D(u³) at point=3 is 27. Both the direction and seed are u=2.
    for expression in (objective, residual):
        forward = jvp(expression, u, point, direction=u)
        reverse = vjp(expression, u, point=point, seed=u)
        if expression is residual:
            forward = apply(forward, (num(1),))
        evaluate_forward = trace(forward, u, square, square.jvp_operator())
        evaluate_reverse = trace(reverse, u, square, square.vjp_operator())
        assert evaluate_forward(2.0, jnp.square, lambda x, h: 2 * x * h) == 54.0
        assert evaluate_reverse(2.0, jnp.square, lambda x, z: (2 * x * z,), 1.0) == 54.0


def test_residual_vjp_keeps_point_free_when_it_is_also_the_test_function():
    V = euclidean_space()
    u, v = (function(V, name) for name in ("u", "v"))
    square = operation("test.square_bound_point", 1, vector_type)
    residual = form(external_operator(square, (u,)) * v, (v,))

    adjoint = vjp(residual, u, point=v, seed=u)
    kernel = trace(adjoint, square.vjp_operator(), v, u)
    assert kernel(lambda x, z: (2 * x * z,), 3.0, 5.0, 1.0) == 30.0

    vector = function(space("vector", None, (2,), scalar_type="real"), "x")
    with pytest.raises(ValueError, match="shape"):
        vjp(residual, u, point=vector, seed=u)
    with pytest.raises(ValueError, match="shape"):
        vjp(residual, u, point=v, seed=vector)


def test_field_jvp_at_constant_point():
    T = create_topology(basix.CellType.interval)
    (K,) = T.cell_types
    p1 = basix.create_element(basix.ElementFamily.P, K.cell_type, 1)
    (V,) = function_space(T, p1)
    u, h = (function(V, label) for label in ("u", "h"))
    square = operation("test.square_constant_point", 1, vector_type)
    tangent = jvp(external_operator(square, (u,)), u, num(2), h)
    assert tangent.domain == K
    evaluate = trace(tangent, square.jvp_operator(), h, K)
    tangent_impl = lambda x, direction: lambda point: 2 * x * direction(point)
    assert evaluate(tangent_impl, np.array([1.0, 5.0]), [0.25]) == 8

    # A whole-field reduction still returns a domain-independent scalar.
    reduction = operation("test.field_reduction", 1, lambda xs: output_type((), "real", None))
    assert jvp(external_operator(reduction, (u,)), u, num(2), h).domain is None


@pytest.mark.parametrize("shape", [(2,), (2, 3)])
def test_tensor_expression_vjp_pairs_all_components(shape):
    V = space("array", None, shape, scalar_type="real")
    u, p = (function(V, name) for name in ("u", "p"))
    square = operation("test.tensor_square", 1, vector_type)
    expr = external_operator(square, (u,))
    adjoint = vjp(expr, u, p, u)
    evaluate = trace(adjoint, square.vjp_operator(), u, p)
    point = np.arange(np.prod(shape)).reshape(shape) + 1.0
    seed = point + 2.0
    direction = point - 3.0
    result = evaluate(lambda x, z: (2 * x * z,), seed, point, direction)
    np.testing.assert_allclose(result, np.sum(seed * 2 * point * direction))
    with pytest.raises(ValueError, match="shape"):
        vjp(expr, u, p, num(1))
