# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Functions, function spaces, form arguments and application.

Bind functions in an existing expression or supply a space for each parameter
of a callable. Both styles produce the same form. Only free coefficients keep
their names. Supply arguments by position, starting at zero.

>>> from uflx.forms import form, function, partial
>>> from uflx.forms import tensor_space
>>> x, y, w = (function(tensor_space(), name) for name in "xyw")
>>> f = form(x * y, (x, y))
>>> V = tensor_space()
>>> f is form((V, V), lambda u, v: u * v)
True
>>> form(V, lambda u: u * w) is form(x * w, (x,))
True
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

from ._src.forms import apply, form, function, partial
from ._src.spaces import (
    coefficient_shape,
    component_index,
    conjugate_space,
    dual_space,
    independent_components,
    symmetric,
    tensor_product,
    tensor_space,
)

__all__ = [
    "apply",
    "coefficient_shape",
    "component_index",
    "conjugate_space",
    "dual_space",
    "form",
    "function",
    "independent_components",
    "partial",
    "symmetric",
    "tensor_product",
    "tensor_space",
]
