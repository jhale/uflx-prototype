# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Negative controls deliberately break a pass and check that its tests detect the error."""

from uflx._src.binding import scope, substitution
from uflx._src.passes import applications
from uflx.arithmetic import multiply, num
from uflx.forms import apply, operator, variable

from .spaces import space


def test_sequential_substitution_captures(monkeypatch):
    # Binding the members of a tuple entry one at a time captures a later member's function.
    y0, y1 = (
        variable("y0", space("V", None, scalar_type="real")),
        variable("y1", space("V", None, scalar_type="real")),
    )
    f = operator(multiply(y0, y1), (y0, y1))
    detached = f.bound()[1]
    e = apply(f, (detached, num(2)))
    assert applications.expand_applications(e) == multiply(detached, num(2))

    def sequential(op, mapping):
        e = op.opened.body
        for name, value in zip(op.bound(), mapping[0], strict=True):
            e = substitution.value_substitution({name: value})(e)
        return e

    monkeypatch.setattr(scope, "instantiate", sequential)
    assert applications.expand_applications(e) == multiply(num(2), num(2))
