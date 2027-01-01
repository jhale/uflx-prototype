# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Diagnostic contracts are read-only checks, independent of lowering recipes."""

import pytest

from uflx._src.binding import scope
from uflx._src.nodes import DirectionalDerivative
from uflx._src.passes.contracts import (
    core_normal_form,
    derivatives_expanded,
    in_core_normal_form,
    reference_integration,
)
from uflx.calculus import directional_derivative, gradient
from uflx.forms import operator, variable
from uflx.passes import apply_derivatives, lower
from uflx.spaces import euclidean_space
from uflx.tensors import tensor

from .spaces import space


def test_reports_shared_nodes_once_and_does_not_lower():
    u, h = (variable(name, space("contract", None)) for name in ("u", "h"))
    d = directional_derivative(u * u, u, h, at=u)
    e = tensor((d, d))
    assert derivatives_expanded(e) == ((d, "directional derivative remains"),)
    assert isinstance(e.entries[0], DirectionalDerivative)
    assert not derivatives_expanded(apply_derivatives(e))


def test_reports_multiple_failures_in_stable_order():
    u, h = (variable(name, space("contract-order", None)) for name in ("u", "h"))
    first = directional_derivative(u, u, h, at=u)
    second = directional_derivative(u * u, u, h, at=u)
    e = tensor((first, second, first))
    assert tuple(n for n, _ in derivatives_expanded(e)) == (first, second)
    assert derivatives_expanded(e) == derivatives_expanded(e)


def test_nonexpanded_gradient_is_allowed_at_earlier_boundaries():
    P = euclidean_space(2)
    u = variable("u", space("gradient-contract", P))
    e = gradient(u * u, P)
    assert not derivatives_expanded(e)
    assert not reference_integration(e)
    assert core_normal_form(e) == ((e, "Gradient is outside core normal form"),)
    assert bool(core_normal_form(e)) == (not in_core_normal_form(e))
    assert not core_normal_form(gradient(u, P))


def test_lowered_form_needs_no_named_opening(monkeypatch):
    P = euclidean_space(2)
    u = variable("u", space("retained-gradient", P))
    f = operator(gradient(u, P), u)

    def unexpected(*args):
        pytest.fail("checking a retained gradient should leave its form closed")

    monkeypatch.setattr(scope, "open_fields", unexpected)
    assert lower(f) is f
    assert not derivatives_expanded(f)
    assert not reference_integration(f)


def test_diagnostics_use_the_opened_body():
    P = euclidean_space(2)
    u = variable("u", space("expand-gradient", P))
    f = operator(gradient(u * u, P), u)
    ((offender, reason),) = core_normal_form(f)
    assert offender is f.opened.body
    assert reason == "Gradient is outside core normal form"
    assert in_core_normal_form(lower(f))
