# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

from __future__ import annotations

from functools import cache
from typing import TYPE_CHECKING

from ..algorithms.derivative_geometry import prepare_derivative_body
from ..algorithms.occurrence import occurs_in_values
from ..algorithms.rewriting import complete_rewrite, promote, rewrite, zero_like
from ..algorithms.substitution import substitute_values
from ..algorithms.traversal import everywhere, resolve_requests
from ..nodes import DirectionalDerivative
from ..nodes.arguments import argument_leaves
from ..nodes.static import free_indices
from ..rules.differentiation import derivative_of_node
from .applications import expand_applications

if TYPE_CHECKING:
    from collections.abc import Callable

    from ..nodes.expressions import AbstractExpression
    from ..nodes.forms import Function
    from ..typing import Argument


def apply_derivatives(f: AbstractExpression) -> AbstractExpression:
    """Expand directional derivatives using node, linear and structural rules."""
    differentiate = cache(expand_directional_derivative)

    def rule(node: AbstractExpression) -> AbstractExpression:
        match node:
            case DirectionalDerivative(g, x, a, h):
                return differentiate(g, x, a, h)
            case _:
                return node

    # Applying a newly exposed action can reveal another derivative.
    seen: set[AbstractExpression] = set()
    while f not in seen:
        seen.add(f)
        f = expand_applications(rewrite(f, rule))
        if _derivatives_complete(f):
            return f
    raise ValueError("derivative rewriting made no progress", f)


def _derivatives_complete(e: AbstractExpression) -> bool:
    return everywhere(e, lambda n: not isinstance(n, DirectionalDerivative))


def expand_directional_derivative(
    f: AbstractExpression,
    x: Argument[Function],
    a: Argument[AbstractExpression],
    h: Argument[AbstractExpression],
) -> AbstractExpression:
    # Evaluate undifferentiated operands at the point; inserted directions stay unchanged.
    derivative = DirectionalDerivative(f, x, a, h)
    field_parameters = frozenset(v for v, _ in derivative.field_arguments)
    f = prepare_derivative_body(f, x, field_parameters=field_parameters)
    xs, points, directions = argument_leaves(x), argument_leaves(a), argument_leaves(h)
    points = tuple(promote(v, p) for v, p in zip(xs, points, strict=True))
    directions = tuple(promote(v, w) for v, w in zip(xs, directions, strict=True))
    mapping = dict(zip(xs, points, strict=True))

    @cache
    def at(e: AbstractExpression) -> AbstractExpression:
        return substitute_values(e, mapping)

    def depends_on_variable(e: AbstractExpression) -> bool:
        return any(occurs_in_values(v, e) for v in xs)

    avoid = (*xs, *points, *directions)

    def differentiate(
        d: Callable[[AbstractExpression], AbstractExpression], e: AbstractExpression
    ) -> AbstractExpression:
        if not depends_on_variable(e):  # L10, SH15, D15.
            return zero_like(e, e.argument_spaces, *points, *directions)
        for variable, direction in zip(xs, directions, strict=True):
            if e == variable:  # D11.
                out = direction
                break
        else:
            out = derivative_of_node(e, d, depends_on_variable, avoid, at)
        # A subexpression inside an independent integral keeps its own spatial domain.
        lifted = any(occurs_in_values(v, e) for v in field_parameters)
        domain = derivative.domain if lifted else e.domain
        return complete_rewrite(e, out, domain, free_indices(e, *points, *directions))

    return resolve_requests(differentiate)(f)
