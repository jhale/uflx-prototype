# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""General algebra and opaque library boundaries in derivative lowering."""

from __future__ import annotations

import numpy as np
import pytest

from uflx._src.nodes import Complex, DirectionalDerivative
from uflx._src.passes import derivatives
from uflx.arithmetic import conjugate
from uflx.forms import form, function
from uflx.nodes import Integer
from uflx_extensions.complex_differentiation import complex_derivative_parts
from uflx_jax_compiler.interpreter import trace

from ..uflx.spaces import space


@pytest.fixture
def expanded_derivatives(monkeypatch):
    calls = []
    original = derivatives.expand_directional_derivative

    def record(derivative):
        calls.append(derivative)
        return original(derivative)

    monkeypatch.setattr(derivatives, "expand_directional_derivative", record)
    return calls


@pytest.mark.parametrize("antilinear", [False, True])
def test_rotated_direction_uses_the_general_differential(expanded_derivatives, antilinear):
    V = space("reuse", None)
    u, h = function(V, "u"), function(V, "h")
    body = conjugate(u * u) if antilinear else u * u
    out = derivatives.apply_derivatives(form(complex_derivative_parts(body, u, u, h)[0], (h,)))
    assert len(expanded_derivatives) == 2
    point, direction = 0.7 + 0.2j, 0.3 - 0.1j
    expected = 0 if antilinear else 2 * point * direction
    assert np.isclose(trace(out, u)(point, direction), expected)


def test_direction_occurring_at_point_does_not_use_shortcut(expanded_derivatives):
    V = space("nonfresh-direction", None)
    u, h = function(V, "u"), function(V, "h")
    out = derivatives.apply_derivatives(
        DirectionalDerivative(u * u, u, h, Complex(Integer(0), Integer(1)) * h)
    )
    assert len(expanded_derivatives) == 1
    assert expanded_derivatives[0].direction is Complex(Integer(0), Integer(1)) * h
    point = 0.7 + 0.2j
    assert np.isclose(trace(out, h)(point), 2j * point**2)


def test_mixed_differential_retains_general_projection(expanded_derivatives):
    V = space("mixed-fallback", None)
    u, h = function(V, "u"), function(V, "h")
    out = derivatives.apply_derivatives(
        form(complex_derivative_parts(u * conjugate(u), u, u, h)[0], (h,))
    )
    assert len(expanded_derivatives) == 2
    point, direction = 0.7 + 0.2j, 0.3 - 0.1j
    assert np.isclose(trace(out, u)(point, direction), point.conjugate() * direction)
