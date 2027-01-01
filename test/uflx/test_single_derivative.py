# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Contracts for form construction around one directional derivative primitive."""

import pytest

from uflx._src.nodes import DirectionalDerivative, Operator
from uflx.arithmetic import conjugate
from uflx.binding import replace
from uflx.calculus import directional_derivative
from uflx.forms import apply, operator, variable
from uflx.passes import apply_derivatives, expand_applications, lower
from uflx.spaces import dual_space

from .spaces import space


def test_apply_derivative_of_a_functional_keeps_its_argument_fixed():
    V = space("scalar", None, scalar_type="real")
    A, H = (variable(name, dual_space(V)) for name in ("A", "H"))
    v = variable("v", V)
    g = apply(A, v)
    derivative = directional_derivative(A, A, H, at=A)
    action = apply(derivative, g)

    expanded = expand_applications(action)
    assert isinstance(expanded, DirectionalDerivative)
    assert expanded.opened.variable != A
    assert expanded.opened.body is apply(expanded.opened.variable, g)
    assert expanded.point is A and expanded.direction is H
    assert lower(action) is apply(H, g)


def test_derivative_at_the_variable_is_the_same_node():
    V = space("shorthand", None, scalar_type="real")
    u, v, a, h, k = (variable(name, V) for name in "uvahk")
    body = u * v
    for wrt, point, direction in ((u, a, h), ((u, v), (a, v), (h, k))):
        expected = DirectionalDerivative(body, wrt, wrt, direction)
        assert directional_derivative(body, wrt, direction) is expected
        assert (
            directional_derivative(expression=body, variable=wrt, direction=direction) is expected
        )
        assert directional_derivative(body, wrt, direction, at=wrt) is expected
        at_point = DirectionalDerivative(body, wrt, point, direction)
        assert directional_derivative(body, wrt, direction, at=point) is at_point
        assert directional_derivative(body, wrt, at=point, direction=direction) is at_point
        assert replace(expected, {u: a}) is at_point
    with pytest.raises(TypeError):
        directional_derivative(body, u, at=a)


@pytest.mark.parametrize("complex_", [False, True])
def test_factory_is_interned_and_point_substitution_commutes(complex_):
    V = space("factory", None, scalar_type="complex" if complex_ else "real")
    u, a, b, w = (variable(label, V) for label in ("u", "a", "b", "w"))
    F = u * u
    e = operator(directional_derivative(F, u, w, at=a), w)
    assert operator(directional_derivative(F, u, w, at=a), w) is e
    assert replace(e, {a: b}) is operator(directional_derivative(F, u, w, at=b), w)
    if not complex_:
        assert e is Operator(DirectionalDerivative(F, u, a, w), (w,), ())


@pytest.mark.parametrize("conjugated", [False, True])
def test_duplicate_tuple_direction_binders_are_rejected(conjugated):
    V = space("tuple", None)
    u, v, w = (variable(label, V) for label in ("u", "v", "w"))
    entry = conjugate(w) if conjugated else w
    with pytest.raises(ValueError, match="operator binders must be distinct"):
        operator(directional_derivative(u * v, (u, v), (entry, entry), at=(u, v)), (entry, entry))


def test_point_evaluation_reuses_product_prefixes(monkeypatch):
    from uflx._src.binding import substitution

    V = space("product", None, scalar_type="real")
    x, a, h = (variable(name, V) for name in "xah")
    body = x
    for _ in range(64):
        body = body * x

    variation = directional_derivative(body, x, h, at=a)
    rewrite = substitution._rewrite_fields
    visits = 0

    def counted(*args):
        nonlocal visits
        visits += 1
        return rewrite(*args)

    monkeypatch.setattr(substitution, "_rewrite_fields", counted)
    apply_derivatives(variation)

    # Count both opening the derivative and evaluating its overlapping prefixes.
    assert visits < 3 * 64
