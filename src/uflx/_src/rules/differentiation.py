# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Node and commuting rules shared by directional and spatial differentiation."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from ..nodes import AbstractExpression
from ..typing.nodes import (
    Construction,
    SupportsForwardDerivative,
    SupportsForwardDerivativeWithDependencies,
    Transform,
)
from .structural import commute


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
