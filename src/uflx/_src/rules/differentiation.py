# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Forward rules shared by directional and spatial differentiation."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..nodes.expressions import AbstractExpression
    from ..typing.nodes import Transform


def derivative_of_node(
    f: AbstractExpression,
    derivative: Transform,
    depends_on_variable: Callable[[AbstractExpression], bool],
    at: Transform = lambda e: e,
) -> AbstractExpression:
    """Apply the forward rule selected by the node."""
    from ..algorithms.traversal import map_value_fields
    from ..arithmetic import total
    from ..typing.nodes import SupportsForwardDerivative, SupportsForwardDerivativeWithDependencies

    match f:
        case SupportsForwardDerivative():
            return f.forward_derivative(at, derivative)
        case SupportsForwardDerivativeWithDependencies():
            return f.forward_derivative_with_dependencies(at, derivative, depends_on_variable)
        case _ if (blocks := f.linear_blocks) != ():
            # Vary one block at a time, keeping all other operands at the point.
            return total(
                map_value_fields(f, {k: derivative if k in block else at for k in f.value_fields})
                for block in blocks
            )
        case _:
            raise TypeError(f"no derivative rule for {type(f).__name__}")
