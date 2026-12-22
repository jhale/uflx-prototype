# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Negative controls deliberately break a pass and check that its tests detect the error."""

import pytest

from uflx._src.algorithms.rewriting import zero_like
from uflx._src.binding import substitution
from uflx._src.passes import derivatives
from uflx.forms import form, function
from uflx_jax_compiler.interpreter import trace

from ..uflx.spaces import space
from .test_pipeline import main as pipeline_trials


def test_without_freshening_values_change(monkeypatch):
    V = space("capture-control", None)
    u, v = (function(V, name) for name in ("u", "v"))
    expression = form(u * v, (v,))
    (slot,) = expression.bound()
    safe = substitution.substitute_values(expression, {u: slot})
    assert trace(safe, slot)(2.0, 3.0) == 6.0
    monkeypatch.setattr(substitution, "_protect", lambda node, start: node)
    captured = substitution.substitute_values(expression, {u: slot})
    assert trace(captured, slot)(2.0, 3.0) == 9.0


def test_a_zero_without_argument_spaces_is_ill_typed(monkeypatch):
    # The values do not change, so only the check of the argument spaces notices.
    def without_spaces(f, spaces, *others):
        return zero_like(f, (), *others)

    monkeypatch.setattr(derivatives, "zero_like", without_spaces)
    with pytest.raises(ValueError):
        pipeline_trials(1000)
