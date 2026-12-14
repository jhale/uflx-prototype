# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Completed recipes honor output contracts after substitution and extension work."""

from uflx.algorithms import lower_optimised
from uflx.arithmetic import num
from uflx.calculus import coordinate, directional_derivative, gradient
from uflx.forms import function
from uflx.geometry import euclidean_space
from uflx.passes import lower

from .spaces import space


def test_lowering_is_idempotent():
    x = function(space("lower-idempotent", None), "x")
    out = lower(directional_derivative(x * x, x, x, num(1)))
    assert lower(out) is out


def test_reference_lowering_preserves_singularities():
    x = function(euclidean_space(), "x")
    for expression in (num(0) / x, num(0) * (num(1) / x)):
        assert lower(expression) is expression


def test_optimised_lowering_simplifies_components_introduced_by_expansion():
    plane = euclidean_space((2,))
    V = space("vector", plane, (2,), "real")
    u, v = function(V, "u"), function(V, "v")
    identity = gradient(coordinate(plane), plane)
    expression = (identity @ (u + v))[0]
    expected = u[0] + v[0]
    assert lower(expression) is not expected
    assert lower_optimised(expression) is expected
