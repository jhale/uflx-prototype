# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

import basix
import numpy as np
import pytest

from uflx import types
from uflx._src.nodes import Conjugate
from uflx._src.nodes.forms import entry_function
from uflx._src.passes import applications, derivatives
from uflx.arithmetic import absolute, conjugate, multiply, num
from uflx.calculus import directional_derivative, integral
from uflx.forms import form, function
from uflx.geometry import euclidean_space
from uflx.passes import apply_derivatives
from uflx_basix.cells import create_topology
from uflx_basix.spaces import function_space, tensor_product
from uflx_extensions.complex_differentiation import complex_derivative_parts
from uflx_jax_compiler.interpreter import trace

from ..testutil import ill_typed, keeps_static_type
from ..uflx.spaces import space
from .quadrature import integrate_at

# Derivatives in two unknowns at once, as for a mixed problem.
C, R = space("C", None), space("R", None, scalar_type=types.ScalarType.real)
u, p, a0, a1, h0, h1 = (function(C, n) for n in ("u", "p", "a0", "a1", "h0", "h1"))
ENV = {u: 0.3 + 0.2j, p: -0.5 + 0.4j, a0: 0.7 - 0.1j, a1: 0.2 + 0.6j, h0: 0.4j, h1: 1.1}


def passes(e):
    out = derivatives.apply_derivatives(applications.expand_applications(e))
    assert not (ill_typed(e) or ill_typed(out)), ill_typed(e) or ill_typed(out)
    return out


def test_a_tuple_variable_moves_every_member_to_the_point():
    # At a point other than x, the differential of u p is h0 a1 + a0 h1, not h0 p + u h1.
    e = directional_derivative(multiply(u, p), (u, p), (a0, a1), (h0, h1))
    expected = ENV[h0] * ENV[a1] + ENV[a0] * ENV[h1]
    assert np.isclose(trace(passes(e), *ENV)(*ENV.values()), expected)
    assert not np.isclose(expected, ENV[h0] * ENV[p] + ENV[u] * ENV[h1])


def check(F, x, entry, values):
    directions = tuple(entry_function(member) for member in entry)
    body = directional_derivative(F, x, x, directions)
    if x[0].space.scalar_type == "complex":
        body = complex_derivative_parts(F, x, x, directions)[int(isinstance(entry[0], Conjugate))]
    e = form(body, (entry,))
    out = passes(e)
    assert keeps_static_type(e, out)
    return trace(out, *ENV)(*ENV.values(), values)


def test_a_real_mixed_derivative():
    x, y = function(R, "x"), function(R, "y")
    v, q = function(R, "v"), function(R, "q")
    ENV.update({x: 0.4, y: -0.3})
    # d(x^2 y) in (v, q) is 2 x y v + x^2 q.
    value = check(multiply(multiply(x, x), y), (x, y), (v, q), (0.5, 0.25))
    assert np.isclose(value, 2 * 0.4 * -0.3 * 0.5 + 0.16 * 0.25)


def test_a_holomorphic_mixed_derivative_and_its_zero_antilinear_part():
    v, q = function(C, "v"), function(C, "q")
    F = multiply(multiply(u, u), p)
    w = (0.3 - 0.2j, 0.1 + 0.5j)
    value = check(F, (u, p), (v, q), w)
    assert np.isclose(value, 2 * ENV[u] * ENV[p] * w[0] + ENV[u] ** 2 * w[1])
    assert np.isclose(check(F, (u, p), (conjugate(v), conjugate(q)), w), 0)


def test_a_mixed_derivative_that_is_not_holomorphic():
    v, q = function(C, "v"), function(C, "q")
    # |u|^2 p is not holomorphic in u, so both parts of the derivative are terms.
    F = multiply(absolute(multiply(u, u)), p)
    w = (0.2 + 0.1j, -0.4 + 0.3j)
    check(F, (u, p), (v, q), w)
    check(F, (u, p), (conjugate(v), conjugate(q)), w)


def test_a_constant_point_and_direction():
    e = directional_derivative(multiply(u, p), (u, p), (num(2), num(3)), (num(1), num(0)))
    assert np.isclose(trace(passes(e), *ENV)(*ENV.values()), 3)


def test_mixed_scalar_variables_are_valid_but_a_mixed_product_slot_is_not():
    lam, v, mu = function(R, "lam"), function(C, "v"), function(R, "mu")
    d = directional_derivative(u * lam, (u, lam), (u, lam), (v, mu))
    data = {u: 0.3 + 0.2j, lam: 0.4, v: 0.5 - 0.1j, mu: -0.2}
    expected = data[v] * data[lam] + data[u] * data[mu]
    assert np.isclose(trace(passes(d), *data)(*data.values()), expected)
    with pytest.raises(ValueError, match="one scalar type"):
        form(d, ((v, mu),))


def test_nested_velocity_pressure_control_residual_and_jacobian():
    T = create_topology(basix.CellType.triangle)
    (triangle,) = T.cell_types
    p1 = basix.create_element(basix.ElementFamily.P, triangle.cell_type, 1)
    (velocity,) = tensor_product(function_space(T, p1), euclidean_space((2,)))
    (scalar,) = function_space(T, p1)

    def fields(labels):
        return tuple(
            function(V, label) for V, label in zip((velocity, scalar, scalar), labels, strict=True)
        )

    u, p, m = state = fields(("u", "p", "m"))
    test = fields(("v", "q", "h"))
    trial = fields(("du", "dp", "dm"))
    energy = integral((u @ u) * m + p * m + p * p, triangle)
    dofs = tuple(
        np.arange(V.num_dofs, dtype=float) + i for i, V in enumerate((velocity, scalar, scalar))
    )

    def assemble(x, v, dx):
        residual = form(directional_derivative(energy, x, v), (v,))
        jacobian = form(directional_derivative(residual, x, dx), (dx,))
        bindings = dict(zip(state, dofs, strict=True))
        return tuple(integrate_at(passes(f), bindings, degree=3) for f in (residual, jacobian))

    def group(values):
        return (values[0], values[1]), values[2]

    flat = assemble(state, test, trial)
    nested = assemble(group(state), group(test), group(trial))
    n = velocity.num_dofs + 2 * scalar.num_dofs
    assert nested[0].shape == (n,) and nested[1].shape == (n, n)
    for actual, expected in zip(nested, flat, strict=True):
        np.testing.assert_allclose(actual, expected)


def test_nested_complex_derivative_and_symbolic_lowering():
    z = function(C, "nested-z")
    variables = ((u, p), z)
    directions = ((h0, h1), function(C, "nested-h2"))
    # Evaluate away from the declared variables. The first term is holomorphic,
    # and the conjugate term couples the first and last leaves antilinearly.
    expression = u * p + conjugate(z * u)
    point = ((num(1 + 2j), num(2 - 1j)), num(-1j))
    step = ((0.3j, 0.7), -0.2j)
    linear, antilinear = complex_derivative_parts(expression, variables, point, directions)
    expected = (
        step[0][0] * (2 - 1j) + (1 + 2j) * step[0][1],
        np.conj(step[1] * (1 + 2j) - 1j * step[0][0]),
    )
    for part, value in zip((linear, antilinear), expected, strict=True):
        operands = (*directions[0], directions[1])
        np.testing.assert_allclose(
            trace(apply_derivatives(part), *operands)(*step[0], step[1]), value, atol=1e-6
        )


def test_nested_tuple_derivative_at_explicit_point():
    X = ((R, R), R)
    x, point, direction = (function(X, name) for name in ("x", "point", "h"))
    (a, b), c = x
    derivative = directional_derivative(a * b + num(2) * b * c, x, point, direction)
    # Bind the point and direction as separate slots, each with its own nesting.
    differential = form(passes(derivative), (point, direction))
    evaluate = trace(differential)
    value = evaluate(((2.0, 3.0), 5.0), ((7.0, 11.0), 13.0))
    assert np.isclose(value, 7 * 3 + 2 * 11 + 2 * (11 * 5 + 3 * 13))
