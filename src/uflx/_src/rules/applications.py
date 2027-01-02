# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Application of explicit and composite operators."""

from __future__ import annotations

from collections.abc import Callable

from .. import nodes, protocols, types
from ..algorithms.reconstruction import map_value_fields, map_values
from ..binding.occurrence import occurs
from ..forms import apply, operator, variable
from ..nodes.static import field_terminal
from ..nodes.structure import bind_arguments


def application_retained(f: nodes.AbstractExpression) -> bool:
    """Keep arguments outside transforms that change their interpretation."""

    # ST17 can only commute application with D when freshening the derivative
    # variables preserves the spaces in which the arguments were supplied.
    if isinstance(f, nodes.DirectionalDerivative):
        return any(occurs(v, f.opened.body.argument_spaces) for v in f.bound())

    if isinstance(f, nodes.Inverse):
        return not f.has_coordinates

    return isinstance(f, nodes.Variable | nodes.Gradient) or field_terminal(f)


def _expansion(node: nodes.AbstractExpression) -> Callable[[], nodes.AbstractExpression] | None:
    """Select a rewrite without opening binders or constructing a replacement."""
    if not isinstance(node, nodes.Application):
        return None

    field = node.operator
    point = node.point
    if point is None:
        if () in node.arguments:
            return lambda: _open_application(node)

        if application_retained(field):
            return None

        return lambda: apply_arguments(field, node.arguments)

    if field.domain is None or (
        isinstance(point, nodes.Restriction) and point.is_identity and point.domain == field.domain
    ):
        return lambda: field

    if isinstance(field, nodes.Restriction):
        if field.is_identity:
            return lambda: point

        # A coordinate field supplies a point only when it is itself sampled.
        if point.domain is None:
            return lambda: apply(field.operator, point)

        return None

    def sample(child: nodes.AbstractExpression) -> nodes.AbstractExpression:
        return child if child.domain is None else apply(child, point)

    # (f ∘ F)(p) = f(F(p)). Only the spatial argument is evaluated.
    if isinstance(field, nodes.Application) and (inner := field.point) is not None:
        return lambda: apply(field.operator, sample(inner))

    if field.is_pointwise:
        return lambda: map_values(field, sample, arguments=field.fresh_arguments())

    return None


def requires_application(node: nodes.AbstractExpression) -> bool:
    return _expansion(node) is not None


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
    expand = _expansion(node)
    return node if expand is None else expand()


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
    values = bind_arguments(f, args)
    return map_value_fields(
        f,
        values.keys(),
        lambda field, child: apply(child, *values[field]),
        arguments=f.fresh_arguments(),
    )
