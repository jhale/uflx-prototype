# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Differentiation and integration of UFLx expressions.

Use a direction as the third positional argument. The evaluation point
defaults to the variable. A callable binds a fresh variable at the given point.

>>> from uflx.forms import function, value_space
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
