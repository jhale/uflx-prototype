# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Forward rules shared by directional and spatial differentiation."""

from __future__ import annotations

from collections.abc import Callable

from .. import nodes, protocols


def derivative_of_node(
    f: nodes.AbstractExpression,
    derivative: Callable[[nodes.AbstractExpression], nodes.AbstractExpression],
    depends_on_variable: Callable[[nodes.AbstractExpression], bool],
    at: Callable[[nodes.AbstractExpression], nodes.AbstractExpression] = lambda e: e,
) -> nodes.AbstractExpression:
    """Apply the forward rule selected by the node."""
    from ..algorithms.traversal import map_value_fields
    from ..arithmetic import total

    match f:
        case protocols.SupportsForwardDerivative():
            return f.forward_derivative(at, derivative)
        case protocols.SupportsForwardDerivativeWithDependencies():
            return f.forward_derivative_with_dependencies(at, derivative, depends_on_variable)
        case _ if (blocks := f.linear_in) != ():
            # Vary one block at a time, keeping all other operands at the point.
            return total(
                map_value_fields(f, {k: derivative if k in block else at for k in f.value_fields})
                for block in blocks
            )
        case _:
            raise TypeError(f"no derivative rule for {type(f).__name__}")
