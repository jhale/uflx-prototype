# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

from __future__ import annotations

from functools import cache
from typing import TYPE_CHECKING

from .. import nodes
from ..algorithms.rewriting import complete_rewrite, promote, rewrite, zero_like
from ..algorithms.scheduler import resolve_requests
from ..algorithms.traversal import everywhere, tensor_requests
from ..binding.occurrence import occurs_in_values
from ..binding.scope import evaluate_metadata, open_scope
from ..binding.substitution import freshen, substitute_values
from ..derivative_geometry import prepare_derivative_body
from ..nodes.arguments import argument_pairs
from ..nodes.static import free_indices
from ..rules.differentiation import derivative_of_node
from ..rules.structural import expand_application

if TYPE_CHECKING:
    from collections.abc import Callable


def apply_derivatives(f: nodes.AbstractExpression) -> nodes.AbstractExpression:
    """Resolve applications and directional derivatives from the inside out."""

    def rule(node: nodes.AbstractExpression) -> nodes.AbstractExpression:
        if isinstance(node, nodes.DirectionalDerivative):
            return expand_directional_derivative(node)
        return expand_application(node)

    # Resolve each binder in its own scope. An application inside D contributes
    # to the variation, while an application of D supplies its arguments afterwards.
    return rewrite(f, rule)


def _derivatives_complete(e: nodes.AbstractExpression) -> bool:
    return everywhere(e, lambda n: not isinstance(n, nodes.DirectionalDerivative))


def expand_directional_derivative(
    derivative: nodes.DirectionalDerivative,
) -> nodes.AbstractExpression:
    """Evaluate undifferentiated operands at the point and insert directions unchanged."""
    derivative = open_scope(derivative)
    x = derivative.variable
    field_parameters = frozenset(v for v, _ in derivative.field_arguments)
    f = prepare_derivative_body(derivative.expression, x, field_parameters=field_parameters)
    points = {v: promote(v, p) for v, p in argument_pairs(x, derivative.point)}
    directions = {v: promote(v, h) for v, h in argument_pairs(x, derivative.direction)}
    supplied = (*points.values(), *directions.values())

    # A rule may be replayed after requesting a child. Reuse its opening
    # so the child's identity stays the same on every replay.
    @cache
    def prepare_binder(e: nodes.AbstractExpression) -> nodes.AbstractExpression:
        return freshen(e, supplied)

    @cache
    def at(e: nodes.AbstractExpression) -> nodes.AbstractExpression:
        return substitute_values(e, points)

    def depends_on_variable(e: nodes.AbstractExpression) -> bool:
        return any(occurs_in_values(v, e) for v in points)

    def differentiate(
        d: Callable[[nodes.AbstractExpression], nodes.AbstractExpression],
        e: nodes.AbstractExpression,
    ) -> nodes.AbstractExpression:
        if not depends_on_variable(e):  # L10, SH15, D15.
            return zero_like(e, e.argument_spaces, *supplied)
        if e in directions:  # D11.
            out = directions[e]
        else:
            operand = prepare_binder(e) if e.scope != () else e
            out = derivative_of_node(operand, d, depends_on_variable, at)
        # A subexpression inside an independent integral keeps its own spatial domain.
        lifted = any(occurs_in_values(v, e) for v in field_parameters)
        domain = derivative.domain if lifted else e.domain
        return complete_rewrite(e, out, domain, free_indices(e, *supplied))

    result = resolve_requests(differentiate, batch=tensor_requests)(f)
    return evaluate_metadata(result, points)
