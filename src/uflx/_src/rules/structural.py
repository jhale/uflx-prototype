# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Movement through tensor construction and binding."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TypeVar

from ..algorithms.substitution import freshen
from ..algorithms.traversal import map_values
from ..forms import apply
from ..nodes import AbstractExpression, Apply
from ..typing.nodes import Construction, SupportsApplication

_Expression = TypeVar("_Expression", bound=AbstractExpression)


def commute(
    f: _Expression,
    transform: Callable[[AbstractExpression], AbstractExpression],
    avoid: Sequence[Construction],
    independent: Callable[[AbstractExpression], bool],
    at: Callable[[AbstractExpression], AbstractExpression] = lambda e: e,
) -> _Expression:
    """Move an operation through the node's declared operands, keeping other values fixed."""
    from ..nodes.structure import nodes_in

    unchanged = tuple(name for name in f.value_fields if name not in f.commuting)
    if any(
        isinstance(value, AbstractExpression) and not independent(value)
        for value in nodes_in(f, unchanged)
    ):
        raise TypeError(f"cannot commute through dependent operands of {type(f).__name__}")
    fresh = freshen(f, avoid)
    return map_values(map_values(fresh, at, unchanged), transform, f.commuting)


def application_retained(f: AbstractExpression) -> bool:
    """ST03 and ST04. Retain applications of transformed forms and library terminals."""
    from ..nodes import Function, Gradient, PullBack
    from ..nodes.static import field_terminal

    return isinstance(f, Function | Gradient | PullBack) or field_terminal(f)


def expand_application(node: AbstractExpression) -> AbstractExpression:
    if not isinstance(node, Apply):
        return node

    f, arguments = node.form, node.arguments
    match f:
        case _ if application_retained(f):
            return node
        case SupportsApplication():
            return f.expand_application(arguments)
        case _ if f.commuting != ():
            return commute(
                f,
                lambda operand: apply(operand, arguments),
                arguments,
                lambda operand: operand.argument_spaces == (),
            )
        case _:
            raise TypeError(f"no application rule for {type(f).__name__}")
