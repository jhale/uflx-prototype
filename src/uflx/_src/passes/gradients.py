# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from ..algorithms.rewriting import complete_indices, rewrite
from ..algorithms.traversal import memoized
from ..calculus import expand_curl, expand_divergence
from ..nodes import (
    Apply,
    Coordinate,
    Curl,
    Divergence,
    DomainMap,
    Gradient,
    PullBack,
    Zero,
)
from ..nodes.static import free_indices
from ..rules.coordinates import chain_partial, chained, piola_law
from ..rules.differentiation import coordinate_partial, derivative_of_node
from ..rules.structural import gradient_component, gradient_remains, retain_gradient
from ..typing.nodes import SupportsForwardDerivative
from .applications import expand_applications

if TYPE_CHECKING:
    from ..nodes.domains import AbstractDomain
    from ..nodes.expressions import AbstractExpression
    from ..nodes.indices import Index


def _rule(
    partial: Callable[[AbstractExpression, AbstractDomain, Index], AbstractExpression],
    f: AbstractExpression,
    P: AbstractDomain,
    j: Index,
) -> AbstractExpression:
    # Entry j of the last axis of Gradient(f, P), with the leaf rows of apply_gradients first.
    match f:
        case Apply(form, arguments):
            return Apply(partial(form, P, j), arguments)
        case _ if f.domain is None:
            if f.scalar_type == "boolean":
                raise ValueError("Boolean values have no gradient")
            return Zero(
                f.value_shape,
                (*free_indices(f), (j, P.ambient_coordinate_domain.dimension)),
                f.argument_spaces,
                f.scalar_type,
            )
        case Coordinate() if P.dimension == P.ambient_coordinate_domain.dimension:
            return coordinate_partial(f, P, j)
        case PullBack(g, DomainMap() as phi) if chained(f):
            return chain_partial(f, g, phi, P, j, partial)
        case _ if gradient_remains(f, P):
            return gradient_component(f, P, j)
        case SupportsForwardDerivative() if f.is_pointwise:
            return f.forward_derivative(lambda b: b, lambda b: partial(b, P, j))
        case _:
            return derivative_of_node(f, lambda b: partial(b, P, j), lambda c: c.domain is None, [])


def apply_gradients(f: AbstractExpression) -> AbstractExpression:
    # Inner gradients first, then the rule for the expression of each gradient.
    def component_rule(
        partial: Callable[[AbstractExpression, AbstractDomain, Index], AbstractExpression],
        e: AbstractExpression,
        P: AbstractDomain,
        j: Index,
    ) -> AbstractExpression:
        return complete_indices(gradient_component(e, P, j), _rule(partial, e, P, j))

    partial = memoized(component_rule)

    def evaluate(e: AbstractExpression) -> AbstractExpression:
        match e:
            case Divergence(g, p) if piola_law(e) is None:
                return expand_divergence(g, p)
            case Curl(g, p) if piola_law(e) is None:
                return expand_curl(g, p)
            case Gradient(Apply(form, arguments), p):
                return Apply(Gradient(form, p), arguments)
            case Gradient(g, p) if not gradient_remains(g, p):
                return retain_gradient(g, p, partial)
            case _:
                return e

    return expand_applications(rewrite(f, evaluate))
