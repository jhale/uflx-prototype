# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

from __future__ import annotations

from typing import TYPE_CHECKING, TypeGuard

from . import Boolean, Complex, Float, Gradient, IndexSum, Integer, Zero

if TYPE_CHECKING:
    from .expressions import AbstractExpression
    from .indices import AbstractExtent, Index


# The free functions read the static type of an expression.


def free_indices(*es: AbstractExpression) -> tuple[tuple[Index, int | AbstractExtent], ...]:
    """Collect free indices and their extents in first-operand occurrence order."""
    merged: dict[Index, int | AbstractExtent] = {}
    for e in es:
        merged |= dict(e.free_indices)

    return tuple(merged.items())


def field_terminal(e: AbstractExpression) -> bool:
    # Literal terminals have their own evaluation rows; fields may remain unevaluated.
    return e.is_terminal and not isinstance(e, (Boolean, Integer, Float, Complex, Zero))


def is_statically_zero(node: AbstractExpression) -> TypeGuard[Zero | Gradient]:
    """Recognise typed zeros and gradients of spatially constant values."""
    return isinstance(node, Zero) or (isinstance(node, Gradient) and node.expression.domain is None)


def is_statically_nonempty_sum(node: IndexSum) -> bool:
    """Only known positive extents guarantee the body will be evaluated."""
    return all(isinstance(n, int) and n > 0 for n in node.extents)


def is_statically_empty_sum(node: AbstractExpression) -> bool:
    """Return whether an index sum binds an index of known extent zero."""
    return isinstance(node, IndexSum) and 0 in node.extents
