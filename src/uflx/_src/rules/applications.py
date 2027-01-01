# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Application of explicit and composite operators."""

from __future__ import annotations

from typing import TypeGuard

from .. import nodes, protocols, types
from ..algorithms.reconstruction import map_value_fields
from ..binding.occurrence import occurs
from ..forms import apply, operator, variable
from ..nodes.static import field_terminal
from ..nodes.structure import bind


def application_retained(f: nodes.AbstractExpression) -> bool:
    """Keep arguments outside transforms that change their interpretation."""

    # ST17 can only commute application with D when freshening the derivative
    # variables preserves the spaces in which the arguments were supplied.
    if isinstance(f, nodes.DirectionalDerivative):
        return any(occurs(v, f.opened.body.argument_spaces) for v in f.bound())

    if isinstance(f, nodes.Inverse):
        return not f.has_coordinates

    return isinstance(f, nodes.Variable | nodes.Gradient | nodes.PullBack) or field_terminal(f)


def requires_application(node: nodes.AbstractExpression) -> TypeGuard[nodes.Application]:
    """Open slots require binders even when the complete application is retained."""
    return isinstance(node, nodes.Application) and (
        () in node.arguments or not application_retained(node.operator)
    )


def expand_application(node: nodes.AbstractExpression) -> nodes.AbstractExpression:
    if not requires_application(node):
        return node

    if () in node.arguments:
        return _open_application(node)

    return apply_arguments(node.operator, node.arguments)


def _open_application(node: nodes.Application) -> nodes.AbstractExpression:
    """Expose the remaining slots as binders when lowering a partial application."""
    from ..binding.scope import instantiate

    f = node.operator
    if isinstance(f, nodes.Operator):
        inherited = len(node.arguments) - f.arity
        if all(arg == () for arg in node.arguments[:inherited]):
            return instantiate(f, node.arguments[inherited:])

    # Bind the remaining arguments around the whole application when a slot
    # inherited from the body is supplied or the operator has no declarations.
    args, names = complete_slots(node)

    return operator(apply(f, *args), *names)


def complete_slots(
    node: nodes.Application,
) -> tuple[
    tuple[types.Argument[nodes.AbstractExpression], ...],
    tuple[types.Argument[nodes.Variable], ...],
]:
    """Fill open positions with distinct temporary parameters of their declared spaces."""
    names = tuple(
        variable(("apply", node.operator, node.arguments, i), space)
        for i, space in enumerate(node.argument_spaces)
    )
    holes = iter(names)
    args = tuple(next(holes) if x == () else x for x in node.arguments)

    return args, names


def apply_arguments(
    f: nodes.AbstractExpression, args: tuple[types.Argument[nodes.AbstractExpression], ...]
) -> nodes.AbstractExpression:
    if isinstance(f, nodes.Inverse) and f.target is not None:
        from ..forms import inverse_operator, map_target

        return inverse_operator(f.operand, f.target, map_target(f.operand)).expand_application(args)

    if isinstance(f, protocols.SupportsApplication):
        return f.expand_application(args)

    # Structural application is defined only for signatures derived from bindings.
    if type(f).argument_spaces is not nodes.AbstractExpression.argument_spaces:
        raise TypeError(f"no application rule for {type(f).__name__}")

    # Instantiate all formal parameters simultaneously, after avoiding capture.
    values = bind(f, args)
    return map_value_fields(
        f,
        values.keys(),
        lambda field, child: apply(child, *values[field]),
        arguments=f.fresh_arguments(),
    )
