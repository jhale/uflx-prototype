# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

from __future__ import annotations

from functools import cache
from typing import TYPE_CHECKING

from ..algorithms.occurrence import occurs_in_metadata, occurs_in_values
from ..algorithms.rewriting import complete_indices, promote, rewrite, zero_like
from ..algorithms.substitution import substitute_values
from ..algorithms.traversal import everywhere, memoized
from ..nodes import DirectionalDerivative
from ..nodes.arguments import argument_leaves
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
                variables = argument_leaves(x)
                if any(occurs_in_metadata(variable, g) for variable in variables):
                    # The bottom-up rewrite has resolved inner derivatives.
                    # Expose only this body's geometry before selecting a
                    # constant or chain rule; point and direction stay outside.
                    from .integrals import expand_integrals
                    from .spatial import lower_spatial

                    g = lower_spatial(expand_integrals(expand_applications(g)), apply_derivatives)
                    if any(occurs_in_metadata(variable, g) for variable in variables):
                        raise ValueError(
                            "differentiation has unresolved geometry or space dependence; "
                            "an explicit reference representation or derivative rule is required"
                        )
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
        expected = DirectionalDerivative(e, x, a, h)
        if not depends_on_variable(e):  # L10, SH15, D15.
            return zero_like(expected, expected.argument_spaces)
        for variable, direction in zip(xs, directions, strict=True):
            if e == variable:  # D11.
                return complete_indices(expected, direction)
        out = derivative_of_node(e, d, depends_on_variable, avoid, at)
        return complete_indices(expected, out)

    return memoized(differentiate)(f)
