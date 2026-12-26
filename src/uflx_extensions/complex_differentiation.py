# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Library compositions for complex projections of the real differential."""

from __future__ import annotations

from uflx import nodes, types
from uflx._src.extension import argument_leaves, map_argument
from uflx.arithmetic import complex_literal, num
from uflx.calculus import directional_derivative

__all__ = ["complex_derivative_parts"]


def complex_derivative_parts(
    f: nodes.AbstractExpression,
    x: types.Argument[nodes.Function],
    direction: types.Argument[nodes.AbstractExpression],
    *,
    at: types.Argument[nodes.AbstractExpression] | None = None,
) -> tuple[nodes.AbstractExpression, nodes.AbstractExpression]:
    """Return the complex-linear and antilinear directional contributions.

    The evaluation point defaults to x. The direction stays free. For a fresh
    complex direction function h, the returned expressions can be bound with
    entries h and conjugate(h), respectively. Their sum is the full real
    differential; each contribution can be complex even when f is real.
    """
    variables = argument_leaves(x)
    if any(variable.space.scalar_type != types.ScalarType.complex for variable in variables):
        raise ValueError("complex derivative parts require a complex variable")
    i = complex_literal(num(0), num(1))
    delta = directional_derivative(f, x, direction, at=at)
    rotated_direction = map_argument(lambda value: i * value, direction)
    rotated = directional_derivative(f, x, rotated_direction, at=at)
    return (delta - i * rotated) / num(2), (delta + i * rotated) / num(2)
