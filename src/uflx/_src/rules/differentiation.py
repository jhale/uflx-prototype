# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Directional differentiation and shared chain rules."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import cache
from typing import TYPE_CHECKING

from ..algorithms.rewriting import complete_indices, promote, zero_like
from ..algorithms.substitution import occurs_in_values, substitute_values
from ..algorithms.traversal import memoized
from ..nodes import AbstractExpression, DirectionalDerivative
from ..nodes.arguments import argument_leaves
from ..typing import Argument
from ..typing.nodes import (
    Construction,
    SupportsForwardDerivative,
    SupportsForwardDerivativeWithDependencies,
    Transform,
)
from .structural import commute

if TYPE_CHECKING:
    from ..nodes.forms import Function


def derivative_of_node(
    f: AbstractExpression,
    derivative: Transform,
    depends_on_variable: Callable[[AbstractExpression], bool],
    avoid: Sequence[Construction],
    at: Transform = lambda e: e,
) -> AbstractExpression:
    """Apply a local derivative rule or commute differentiation through the node."""
    match f:
        case SupportsForwardDerivative():
            return f.forward_derivative(at, derivative)
        case SupportsForwardDerivativeWithDependencies():
            return f.forward_derivative_with_dependencies(at, derivative, depends_on_variable)
        case _:
            return commute_derivative(f, derivative, depends_on_variable, avoid, at)


def commute_derivative(
    f: AbstractExpression,
    derivative: Transform,
    depends_on_variable: Callable[[AbstractExpression], bool],
    avoid: Sequence[Construction],
    at: Transform = lambda e: e,
) -> AbstractExpression:
    if f.commuting == ():
        raise TypeError(f"no derivative rule for {type(f).__name__}")
    return commute(f, derivative, avoid, lambda e: not depends_on_variable(e), at)


def deriv(
    f: AbstractExpression,
    x: Argument[Function],
    a: Argument[AbstractExpression],
    h: Argument[AbstractExpression],
) -> AbstractExpression:
    # Evaluate undifferentiated operands at the point; inserted directions stay unchanged.
    xs, points, directions = argument_leaves(x), argument_leaves(a), argument_leaves(h)
    points = tuple(promote(v, p) for v, p in zip(xs, points, strict=True))
    directions = tuple(promote(v, w) for v, w in zip(xs, directions, strict=True))
    mapping = dict(zip(xs, points, strict=True))

    @cache
    def at(e: AbstractExpression) -> AbstractExpression:
        return substitute_values(e, mapping)

    def depends_on_variable(e: AbstractExpression) -> bool:
        return any(occurs_in_values(v, e) for v in xs)

    avoid = (*xs, *points, *directions)

    def differentiate(
        d: Callable[[AbstractExpression], AbstractExpression], e: AbstractExpression
    ) -> AbstractExpression:
        expected = DirectionalDerivative(e, x, a, h)
        if not depends_on_variable(e):  # L10, SH15, D15.
            return zero_like(expected, expected.argument_spaces)
        for variable, direction in zip(xs, directions, strict=True):
            if e == variable:  # D11.
                return complete_indices(expected, direction)
        out = derivative_of_node(e, d, depends_on_variable, avoid, at)
        return complete_indices(expected, out)

    return complete_indices(DirectionalDerivative(f, x, a, h), memoized(differentiate)(f))
