# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

from __future__ import annotations

from collections.abc import Callable

from .. import nodes, protocols, types
from ..algorithms.completion import check_rewrite, zero_like
from ..algorithms.reconstruction import map_values
from ..algorithms.rewriting import rewrite
from ..algorithms.scheduler import resolve_requests
from ..algorithms.traversal import canonical_values, tensor_requests
from ..binding.occurrence import occurs_in_values
from ..binding.scope import open_scope
from ..calculus import gradient, restrict
from ..forms import apply_slots, operator
from ..nodes.arguments import argument_leaves
from ..rules.applications import evaluation_motion, expand_application
from ..rules.coordinates import coordinate_partial
from ..rules.differentiation import derivative_of_node
from ..rules.gradients import (
    gradient_component,
    gradient_from_partials,
    gradient_remains,
    integral_partial,
)
from .derivatives import apply_derivatives, differentiate_at, expand_directional_derivative


def _spatial_partial(
    partial: Callable[
        [nodes.AbstractExpression, types.SpatialDomain, tuple[nodes.Index, ...]],
        nodes.AbstractExpression,
    ],
    f: nodes.AbstractExpression,
    P: types.SpatialDomain,
    j: tuple[nodes.Index, ...],
) -> nodes.AbstractExpression:
    """Differentiate with respect to the coordinate component indexed by j."""

    def d(operand: nodes.AbstractExpression) -> nodes.AbstractExpression:
        return partial(operand, P, j)

    component = gradient_component(f, P, j)

    match f:
        case nodes.Application(form, arguments, point=None):
            result = apply_slots(d(form), arguments)

        case _ if f.domain is None:
            if f.scalar_type == "boolean":
                raise ValueError("Boolean values have no gradient")

            return zero_like(component, component.argument_spaces)

        case nodes.Application(field, point=nodes.AbstractExpression() as point):
            result = evaluation_motion(field, point, d(point))

        case nodes.Restriction() if not gradient_remains(f, P):
            direction = coordinate_partial(P, j)
            body, (x,) = open_scope(f.operator)
            assert isinstance(x, nodes.Variable)
            result = differentiate_at(apply_derivatives(body), {x: x}, {x: direction}, {})
            if occurs_in_values(x, result):
                result = restrict(operator(result, x), P)

        case nodes.Integral():
            result = integral_partial(f, j)

        case _ if gradient_remains(f, P):
            return component
        case nodes.DirectionalDerivative() if any(
            x.domain is not None for x in argument_leaves((f.point, f.direction))
        ):
            raise TypeError("cannot commute through dependent operands of DirectionalDerivative")
        case nodes.DirectionalDerivative():
            result = map_values(f, d, (f.scope[0],))
        case _ if f.is_pointwise or isinstance(f, nodes.Operator):
            result = derivative_of_node(
                f, at=lambda b: b, d=d, depends=lambda b: b.domain is not None
            )
        case _:
            raise TypeError(f"no derivative rule for {type(f).__name__}")

    return check_rewrite(component, result)


def apply_gradients(f: nodes.AbstractExpression) -> nodes.AbstractExpression:
    """Expand spatial operators, leaving directional derivatives for a later pass."""
    return _expand(f, derivatives=False)


def lower_spatial(f: nodes.AbstractExpression) -> nodes.AbstractExpression:
    """Resolve spatial operations and any derivatives exposed by their replacements."""
    return _expand(f, derivatives=True)


def _expand(f: nodes.AbstractExpression, *, derivatives: bool) -> nodes.AbstractExpression:
    if not any(
        (derivatives and isinstance(n, nodes.DirectionalDerivative))
        or isinstance(n, nodes.Application | protocols.SupportsGradientExpansion)
        or (isinstance(n, nodes.Gradient) and not gradient_remains(n.expression, n.domain))
        for n in canonical_values(f)
    ):
        return f

    partial = resolve_requests(_spatial_partial, batch=tensor_requests)
    extension_budget: int | None = None

    def rule(node: nodes.AbstractExpression) -> nodes.AbstractExpression:
        nonlocal extension_budget

        match node:
            case nodes.DirectionalDerivative() if derivatives:
                return expand_directional_derivative(node)
            case nodes.Curl() | nodes.Divergence():
                return node.expand_in_gradients()
            case protocols.SupportsGradientExpansion():
                # A nonterminating extension can generate distinct nodes forever.
                # Reserve one expansion per input node plus room for new operations.
                if extension_budget is None:
                    extension_budget = 1024 + sum(1 for _ in canonical_values(f))

                if extension_budget == 0:
                    raise ValueError("spatial extension expansion limit exceeded", node)

                extension_budget -= 1
                return node.expand_in_gradients()

            case nodes.Gradient(nodes.Operator() as op, p):
                view = open_scope(op)
                return operator(gradient(view.body, p), *view.arguments)
            case nodes.Gradient(nodes.Application(form, arguments, point=None), p):
                return apply_slots(gradient(form, p), arguments)
            case nodes.Gradient(g, p) if not gradient_remains(g, p):
                return gradient_from_partials(g, p, partial)
            case _:
                return expand_application(node)

    return rewrite(f, rule)
