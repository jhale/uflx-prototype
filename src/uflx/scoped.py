# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Build ordinary UFLx expressions from Python callables.

Builders evaluate once on temporary symbols. Parameter names are local to
the Python function. Use the ordinary form operations on the result.

>>> from uflx import scoped
>>> from uflx.forms import function, partial
>>> from uflx.geometry import euclidean_space
>>> V = euclidean_space()
>>> x, y = (function(V, name) for name in "xy")
>>> f = scoped.form((V, V), lambda u, v: u * v + x)
>>> f is scoped.form((V, V), lambda a, b: a * b + x)
True
>>> partial(f, {1: y, 0: x}) is x * y + x
True
"""

from ._src.forms import form
from ._src.scoped_builders import component_tensor, directional_derivative, index_sum

__all__ = ["component_tensor", "directional_derivative", "form", "index_sum"]
