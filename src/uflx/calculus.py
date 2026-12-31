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

On an interface, ``traces(gradient(w), F)`` takes the traces of the
cell gradients. Reversing the order with ``gradient(traces(w, F))``
takes the tangential gradients of the traces.

Integration is a linear operator. Apply it to a field with ``partial``.
For a scalar integral the dual space specifies the entire domain.

>>> from uflx.forms import dual_space, function, function_space, partial
>>> W = function_space("W", D, ())
>>> dx = integral(dual_space(W))
>>> f = function(W, "f")
>>> partial(dx, f).domain is None
True

To integrate just one factor or to integrate a tensor componentwise,
specify the space of fields and the region of integration.

>>> Z = function_space("Z", (D, E), (2,))
>>> z = function(Z, "z")
>>> result = partial(integral_operator(Z, D), z)
>>> result.domain == E and result.value_shape == (2,)
True

Bind the field, the point or both to make evaluation an ordinary form.
For a fixed point, the resulting operator is linear in the field.

>>> from uflx.forms import form, function, function_space, partial
>>> from uflx.geometry import domain
>>> from uflx.passes import expand_applications
>>> V = function_space("V", domain("Ω", 2, 2), ())
>>> u, v = function(V, "u"), function(V, "v")
>>> p = function(value_space((2,)), "p")
>>> delta = form(evaluate_at(u, p), u)
>>> expand_applications(partial(delta, v)) is evaluate_at(v, p)
True

For directional derivatives, use a direction as the third positional argument. The evaluation point
defaults to the variable. Use ``at`` to specify another point.

>>> from uflx.forms import function
>>> x, a, h = (function(value_space(), label) for label in "xah")
>>> d = directional_derivative(x * x, x, h, at=a)
>>> d.point is a and d.direction is h
True
>>> directional_derivative(x * x, x, h).point is x
True
"""

from ._src.calculus import (
    coordinate,
    curl,
    directional_derivative,
    divergence,
    evaluate_at,
    gradient,
    integral,
    integral_operator,
    linearize,
)
from ._src.rules.integration import reference_integral

__all__ = [
    "coordinate",
    "curl",
    "directional_derivative",
    "divergence",
    "evaluate_at",
    "gradient",
    "integral",
    "integral_operator",
    "linearize",
    "reference_integral",
]
