# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Functions, function spaces, form arguments and application.

Select arguments by the names used to build the form. Expressions expose
a shared canonical graph on demand. Its internal names identify slots
within their enclosing scopes. The named expression remembers the
canonical digest. Keep a reference to the canonical graph if you plan
to traverse it repeatedly.

>>> from uflx.forms import form, function, partial
>>> from uflx.geometry import euclidean_space
>>> x, y, w = (function(euclidean_space(), name) for name in "xyw")
>>> f, g = form(x * w, (x,)), form(y * w, (y,))
>>> f.canonical is g.canonical
True
>>> partial(f, {x: y}) is partial(g, {y: y}) is y * w
True

Applying an outer form restores the inner argument names where safe.
Read the returned arguments when a value contains a name the form binds.

>>> outer = form(form(x * y, (y,)), (x,))
>>> partial(outer, {x: w}).arguments == (y,)
True
>>> inner = partial(outer, {x: y})
>>> partial(inner, {inner.arguments[0]: w}) is y * w
True
"""

from ._src.binding.substitution import rebind
from ._src.forms import apply, form, function, partial
from ._src.spaces import conjugate_space, dual_space, symmetric, tensor_product

__all__ = [
    "apply",
    "conjugate_space",
    "dual_space",
    "form",
    "function",
    "partial",
    "rebind",
    "symmetric",
    "tensor_product",
]
