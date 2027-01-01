# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

from __future__ import annotations

from functools import cache
from typing import TYPE_CHECKING

from .. import nodes, types
from ..algorithms.completion import check_signature, promote, zero_like
from ..algorithms.rewriting import rewrite
from ..algorithms.scheduler import resolve_requests
from ..algorithms.traversal import contains_operation, tensor_requests
from ..binding.occurrence import occurs_in_values
from ..binding.scope import evaluate_metadata, open_scope
from ..binding.substitution import value_substitution
from ..derivative_geometry import prepare_derivative_body
from ..nodes.arguments import argument_pairs
from ..nodes.static import free_indices
from ..rules.applications import expand_application
from ..rules.differentiation import derivative_of_node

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
    if not contains_operation(f, nodes.DirectionalDerivative, nodes.Application):
        return f

    return rewrite(f, rule)


def expand_directional_derivative(
    derivative: nodes.DirectionalDerivative,
) -> nodes.AbstractExpression:
    """Evaluate undifferentiated operands at the point and insert directions unchanged."""
    body, x = open_scope(derivative)
    points = {v: promote(v, p) for v, p in argument_pairs(x, derivative.point)}
    directions = {v: promote(v, h) for v, h in argument_pairs(x, derivative.direction)}
    field_domains = {v: value.domain for v, value in derivative.field_arguments(x)}
    return differentiate_at(body, points, directions, field_domains)


def differentiate_at(
    body: nodes.AbstractExpression,
    points: dict[nodes.Variable, nodes.AbstractExpression],
    directions: dict[nodes.Variable, nodes.AbstractExpression],
    field_domains: dict[nodes.Variable, types.SpatialDomain | None],
) -> nodes.AbstractExpression:
    """Differentiate an open expression with one point and direction per variable.

    Field-valued arguments lift only the subexpressions that depend on them.
    """
    f = prepare_derivative_body(body, tuple(points), field_parameters=frozenset(field_domains))
    supplied = (*points.values(), *directions.values())

    at = value_substitution(points)

    # Block selection and the derivative rule query the same original operands.
    @cache
    def depends(e: nodes.AbstractExpression) -> bool:
        return any(occurs_in_values(v, e) for v in points)

    def differentiate(
        d: Callable[[nodes.AbstractExpression], nodes.AbstractExpression],
        e: nodes.AbstractExpression,
    ) -> nodes.AbstractExpression:
        if not depends(e):  # L10, SH15, D15.
            return zero_like(e, e.argument_spaces, *supplied)

        if e in directions:  # D11.
            out = directions[e]
        else:
            out = derivative_of_node(e, at, d, depends)

        # A subexpression inside an independent integral keeps its own spatial domain.
        domain = next(
            (domain for v, domain in field_domains.items() if occurs_in_values(v, e)), e.domain
        )

        return check_signature(e, out, domain, free_indices(e, *supplied))

    result = resolve_requests(differentiate, batch=tensor_requests)(f)
    return evaluate_metadata(result, points)
