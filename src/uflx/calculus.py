# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Differentiation and integration of UFLx expressions.

Gradient, divergence and curl infer the domain of each field in a tuple.
An explicit domain applies to every field, including constants. A tuple of
coordinate domains denotes one product domain.

>>> from uflx.forms import value_space
>>> D, E = value_space((2,)), value_space((3,))
>>> x, y = coordinate(D), coordinate(E)
>>> gradient((x, y)) == (gradient(x, D), gradient(y, E))
True

On an interface, ``restrict(gradient(w), interface)`` takes the traces of the
cell gradients. Reversing the order with ``gradient(restrict(w, interface))``
takes the tangential gradients of the traces.

For directional derivatives, use a direction as the third positional argument. The evaluation point
defaults to the variable. A callable binds a fresh variable at the given point.

>>> from uflx.forms import function
>>> x, a, h = (function(value_space(), label) for label in "xah")
>>> d = directional_derivative(x * x, x, h, at=a)
>>> d is directional_derivative(lambda u: u * u, at=a, direction=h)
True
>>> directional_derivative(x * x, x, h).point is x
True
"""

from ._src.calculus import (
    coordinate,
    curl,
    directional_derivative,
    divergence,
    gradient,
    integral,
    linearize,
)
from ._src.rules.integration import reference_integral

__all__ = [
    "coordinate",
    "curl",
    "directional_derivative",
    "divergence",
    "gradient",
    "integral",
    "linearize",
    "reference_integral",
]
