# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Functions, function spaces, form arguments and application.

Bind functions in an existing expression. Only free coefficients keep
their names. Supply arguments by position, starting at zero.

>>> from uflx.forms import form, function, partial
>>> from uflx.forms import value_space
>>> x, y, w = (function(value_space(), name) for name in "xyw")
>>> f = form(x * y, x, y)
>>> V = value_space()
>>> f is form(y * x, y, x)
True
>>> form(x * w, x).free_functions == (w,)
True

Use Python's Placeholder to skip a slot. Omitted trailing slots stay open.
A second call fills the remaining slots from left to right. Expansion
substitutes the supplied expressions into explicit forms.

>>> from functools import Placeholder as _
>>> from uflx.passes import expand_applications
>>> g = partial(f, _, y)
>>> g.argument_spaces == (V,)
True
>>> partial(g, w) is partial(f, w, y)
True
>>> expand_applications(partial(g, w)) is w * y
True

Each tuple supplies one mixed argument. Nested forms expose inherited
slots first, followed by their own declarations.

>>> outer = form(form(x * y + w, w), (x, y))
>>> inner = partial(outer, _, (y, x))
>>> expand_applications(partial(inner, w)) is y * x + w
True
"""

from ._src.forms import compose, form, function, partial
from ._src.nodes.mapped import transport
from ._src.spaces import (
    conjugate_space,
    dual_space,
    expansion,
    function_space,
    tensor_product,
    value_space,
)

__all__ = [
    "compose",
    "conjugate_space",
    "dual_space",
    "expansion",
    "form",
    "function",
    "function_space",
    "partial",
    "tensor_product",
    "transport",
    "value_space",
]
