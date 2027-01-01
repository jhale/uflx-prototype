# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Variables, operators and applications.

A variable names a member of a space. An operator binds variables in
an expression. Applying it supplies values for some or all of its slots.

>>> from uflx.forms import apply, operator, variable
>>> from uflx.spaces import euclidean_space
>>> V = euclidean_space()
>>> x, y, w = (variable(name, V) for name in "xyw")
>>> f = operator(x * y, x, y)
>>> f is operator(y * x, y, x)
True
>>> operator(x * w, x).free_variables == (w,)
True

Use Python's Placeholder to skip a slot. Omitted trailing slots stay open.
A second call fills the remaining slots from left to right. Expansion
substitutes the supplied expressions into explicit operators.

>>> from functools import Placeholder as _
>>> from uflx.passes import expand_applications
>>> g = apply(f, _, y)
>>> g.argument_spaces == (V,)
True
>>> apply(g, w) is apply(f, w, y)
True
>>> expand_applications(apply(g, w)) is w * y
True

Each tuple supplies one mixed argument. Nested operators expose inherited
slots first, followed by their own declarations.

>>> outer = operator(operator(x * y + w, w), (x, y))
>>> inner = apply(outer, _, (y, x))
>>> expand_applications(apply(inner, w)) is y * x + w
True
"""

from ._src.forms import apply, as_operator, compose, operator, variable
from ._src.tensors import inverse

__all__ = ["apply", "as_operator", "compose", "inverse", "operator", "variable"]
