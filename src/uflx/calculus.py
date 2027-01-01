# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Differentiation and integration of UFLx expressions.

Gradient, divergence and curl infer the domain of each field in a tuple.
An explicit domain applies to every field, including constants. A tuple of
coordinate domains denotes one product domain.

>>> from uflx.spaces import euclidean_space
>>> D, E = euclidean_space(2), euclidean_space(3)
>>> x, y = coordinate(D), coordinate(E)
>>> gradient((x, y)) == (gradient(x, D), gradient(y, E))
True

On an interface, ``traces(gradient(w), F)`` takes the traces of the
cell gradients. Reversing the order with ``gradient(traces(w, F))``
takes the tangential gradients of the traces.

Bind the field, the point or both to make evaluation an ordinary form.
For a fixed point, the resulting operator is linear in the field.

>>> from uflx.forms import operator, variable, apply
>>> from uflx.spaces import function_space
>>> from uflx.domains import domain
>>> from uflx.passes import expand_applications
>>> V = function_space("V", domain("Ω", 2, euclidean_space(2)), euclidean_space())
>>> u, v = variable("u", V), variable("v", V)
>>> p = variable("p", euclidean_space(2))
>>> delta = operator(evaluate_at(u, p), u)
>>> expand_applications(apply(delta, v)) is evaluate_at(v, p)
True

Restrict a function of ambient coordinates to a domain. A parent field
can also be restricted to a facet. Use traces for distinct one-sided values.

>>> f = operator(p[0] * p[1], p)
>>> w = restrict(f, V.domain)
>>> expand_applications(evaluate_at(w, p)) == p[0] * p[1]
True

Likewise, bind the integrand to pass integration itself as an operator argument.

>>> I = operator(integral(u, V.domain), u)
>>> expand_applications(apply(I, v)) is integral(v, V.domain)
True

For directional derivatives, use a direction as the third positional argument. The evaluation point
defaults to the variable. Use ``at`` to specify another point.

>>> from uflx.forms import variable
>>> x, a, h = (variable(label, euclidean_space()) for label in "xah")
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
    linearize,
    restrict,
)

__all__ = [
    "coordinate",
    "curl",
    "directional_derivative",
    "divergence",
    "evaluate_at",
    "gradient",
    "integral",
    "linearize",
    "restrict",
]
