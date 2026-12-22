# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Negative controls deliberately break a pass and check that its tests detect the error."""

from uflx import types
from uflx._src import forms
from uflx._src.binding import substitution
from uflx._src.passes import applications
from uflx.arithmetic import multiply, num
from uflx.forms import apply, form, function

from .spaces import space


def test_sequential_substitution_captures(monkeypatch):
    # Binding the members of a tuple entry one at a time captures a later member's function.
    y0, y1 = (
        function(space("V", None, scalar_type=types.ScalarType.real), "y0"),
        function(space("V", None, scalar_type=types.ScalarType.real), "y1"),
    )
    f = form(multiply(y0, y1), ((y0, y1),))
    detached = f.bound()[1]
    e = apply(f, ((detached, num(2)),))
    assert applications.expand_applications(e) == multiply(detached, num(2))

    def sequential(form, mapping):
        e = form.opened.expression
        for name, value in zip(form.bound(), mapping[0], strict=True):
            e = substitution.substitute_values(e, {name: value})
        return e

    monkeypatch.setattr(forms, "partial", sequential)
    assert applications.expand_applications(e) == multiply(num(2), num(2))
