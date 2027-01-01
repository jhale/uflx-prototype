# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Application of explicit and composite operators."""

from __future__ import annotations

from collections.abc import Callable
from typing import TypeGuard

from .. import nodes, protocols, types
from ..algorithms.reconstruction import map_value_fields, map_values
from ..binding.occurrence import occurs
from ..forms import apply, operator, variable
from ..nodes.maps import Coordinates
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
    if not isinstance(node, nodes.Application):
        return False

    if (point := node.point) is not None:
        field = node.operator
        if isinstance(point, nodes.Coordinate) and point.domain == field.domain:
            return True

        if isinstance(field, nodes.Application) and field.point is not None:
            return True

        if isinstance(field, nodes.PullBack) and isinstance(field.mapping, Coordinates):
            return field.expression.domain == field.mapping.target

        return field.domain is None or field.is_pointwise or isinstance(field, nodes.Coordinate)

    return () in node.arguments or not application_retained(node.operator)


def _evaluate(
    field: nodes.AbstractExpression, point: nodes.AbstractExpression
) -> nodes.AbstractExpression:
    """Distribute evaluation through pointwise algebra, leaving opaque fields applied."""
    if field.domain is None or (
        isinstance(point, nodes.Coordinate) and point.domain == field.domain
    ):
        return field

    if isinstance(field, nodes.Coordinate):
        return point

    def sample(child: nodes.AbstractExpression) -> nodes.AbstractExpression:
        return child if child.domain is None else apply(child, point)

    # (f ∘ F)(p) = f(F(p)). Only the spatial argument is evaluated.
    if isinstance(field, nodes.Application) and field.point is not None:
        return apply(field.operator, sample(field.point))

    # Partial coordinate maps leave other factors free.
    if isinstance(field, nodes.PullBack) and isinstance(field.mapping, Coordinates):
        return apply(field.expression, sample(field.mapping.expression))

    return map_values(
        field,
        sample,
        arguments=field.fresh_arguments(),
    )


def evaluation_derivative(
    field: nodes.AbstractExpression,
    point: nodes.AbstractExpression,
    at: Callable[[nodes.AbstractExpression], nodes.AbstractExpression],
    d: Callable[[nodes.AbstractExpression], nodes.AbstractExpression],
    depends: Callable[[nodes.AbstractExpression], bool],
) -> nodes.AbstractExpression:
    """Differentiate u(p) as δu(p) + Du(p) δp."""
    position = at(point)
    if not depends(field):
        return evaluation_motion(at(field), position, d(point))

    variation = d(field)
    value = variation if variation.domain is None else apply(variation, position)
    if not depends(point):
        return value

    return value + evaluation_motion(at(field), position, d(point))


def evaluation_motion(
    field: nodes.AbstractExpression,
    point: nodes.AbstractExpression,
    velocity: nodes.AbstractExpression,
) -> nodes.AbstractExpression:
    """Contract the spatial derivative at the evaluation point with its velocity."""
    from ..calculus import gradient
    from ..indices import derived_indices
    from ..tensors import index_sum, indexed

    if field.domain is None:
        from ..algorithms.completion import zero_like

        return zero_like(field, (), point, velocity)

    axes = derived_indices("uflx.evaluation", (field, point, velocity), len(point.value_shape))
    derivative = apply(gradient(field), point)
    return index_sum(derivative[..., *axes] * indexed(velocity, *axes), *axes)


def expand_application(node: nodes.AbstractExpression) -> nodes.AbstractExpression:
    if not requires_application(node):
        return node

    if (point := node.point) is not None:
        return _evaluate(node.operator, point)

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
