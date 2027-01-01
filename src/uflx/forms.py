# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Variables, function spaces, operators and applications.

A variable names a member of a space. An operator binds variables in
an expression. Applying it supplies values for some or all of its slots.

>>> from uflx.forms import apply, euclidean_space, operator, variable
>>> V = euclidean_space()
>>> x, y, w = (variable(V, name) for name in "xyw")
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

from ._src.forms import apply, compose, operator, variable
from ._src.nodes.mapped import transport
from ._src.spaces import (
    conjugate_space,
    dual_space,
    euclidean_space,
    expansion,
    function_space,
    linear_map_space,
    tensor_product,
)

__all__ = [
    "apply",
    "compose",
    "conjugate_space",
    "dual_space",
    "euclidean_space",
    "expansion",
    "function_space",
    "linear_map_space",
    "operator",
    "tensor_product",
    "transport",
    "variable",
]
