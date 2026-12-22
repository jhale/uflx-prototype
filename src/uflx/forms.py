# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Functions, function spaces, form arguments and application.

Use names to write an expression. Supply values by position, starting at
zero. A free coefficient can have the same name as a bound argument.

>>> from uflx.forms import form, function, partial
>>> from uflx.geometry import euclidean_space
>>> x, y, w = (function(euclidean_space(), name) for name in "xyw")
>>> f = form(x * y, (x, y))
>>> g = partial(f, {0: y})
>>> g.free_functions == (y,)
True
>>> partial(g, {0: w}) is y * w
True

Each call addresses the current outer arguments. A tuple is one argument.

>>> outer = form(form(x * y + w, (w,)), ((x, y),))
>>> inner = partial(outer, {0: (y, x)})
>>> partial(inner, {0: w}) is y * x + w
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
