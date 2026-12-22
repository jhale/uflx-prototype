# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Experimental forms with stable argument selectors.

Use F.arguments to select slots, and F.named to pass a regular form to the
rest of UFLx. If a selector also occurs free, F.named.arguments shows the
declarations used in F.expression.

>>> from uflx import scoped
>>> from uflx.forms import function
>>> from uflx.geometry import euclidean_space
>>> V = euclidean_space()
>>> x, y, w = (function(V, name) for name in "xyw")
>>> F = scoped.form(x * w, (x,))
>>> G = scoped.replace(F, {w: x})
>>> G.arguments == G.free_functions == (x,)
True
>>> scoped.partial(G, {x: y}) is y * x
True

A callable is evaluated once on symbolic arguments. Its parameter names
supply the default selectors. Keep its temporary symbols local to the call.

>>> H = scoped.form((V, V), lambda x, y: x * y + w)
>>> H.arguments == (x, y)
True
>>> scoped.partial(H, {x: y, y: x}) is y * x + w
True

F.scope is an ordinary UFLx form with canonical internal names. It shares
unchanged subexpressions with F.named. Its bound names are local to the
enclosing form and should stay inside it.
"""

from ._src.scoped import Form, apply, form, partial, replace
from ._src.scoped_builders import component_tensor, directional_derivative, index_sum

__all__ = [
    "Form",
    "apply",
    "component_tensor",
    "directional_derivative",
    "form",
    "index_sum",
    "partial",
    "replace",
]
