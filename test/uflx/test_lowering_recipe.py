# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Completed recipes honor output contracts after substitution and extension work."""

from uflx.arithmetic import num
from uflx.calculus import coordinate, directional_derivative, gradient
from uflx.forms import variable
from uflx.optimisation import lower_optimised
from uflx.passes import lower
from uflx.spaces import euclidean_space

from .spaces import space


def test_lowering_is_idempotent():
    x = variable(space("lower-idempotent", None), "x")
    out = lower(directional_derivative(x * x, x, num(1), at=x))
    assert lower(out) is out


def test_reference_lowering_preserves_singularities():
    x = variable(euclidean_space(), "x")
    for expression in (num(0) / x, num(0) * (num(1) / x)):
        assert lower(expression) is expression


def test_optimised_lowering_simplifies_components_introduced_by_expansion():
    plane = euclidean_space(2)
    V = space("vector", plane, (2,), "real")
    u, v = variable(V, "u"), variable(V, "v")
    identity = gradient(coordinate(plane), plane)
    expression = (identity @ (u + v))[0]
    expected = u[0] + v[0]
    assert lower(expression) is not expected
    assert lower_optimised(expression) is expected


def test_optimised_energy_derivatives():
    from uflx.tensors import index, index_sum

    V = euclidean_space(2)
    u, v, h = (variable(V, name) for name in "uvh")
    i = index("i")
    dot = lambda a, b: index_sum(a[i] * b[i], i)
    energy = num(0.5) * dot(u, u) - u[0] + num(1.5) * u[0] * u[0]
    residual = directional_derivative(energy, u, v)
    tangent = directional_derivative(residual, u, h)
    assert lower_optimised(residual) is dot(v, u) + (num(-1) + num(3.0) * u[0]) * v[0]
    assert lower_optimised(tangent) is dot(v, h) + num(3.0) * (v[0] * h[0])


def test_lowered_arithmetic_still_receives_algebraic_optimisation():
    x = variable(euclidean_space(), "x")
    expression = x + x
    assert lower(expression) is expression
    assert lower_optimised(expression) == num(2.0) * x
