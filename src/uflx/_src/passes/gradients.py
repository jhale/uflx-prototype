# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from ..algorithms.rewriting import complete_indices, rewrite
from ..algorithms.traversal import map_values, resolve_requests
from ..nodes import (
    Apply,
    Coordinate,
    DirectionalDerivative,
    DomainMap,
    Form,
    Gradient,
    Integral,
    PullBack,
    Zero,
)
from ..nodes.arguments import argument_leaves
from ..nodes.domains import SpatialDomain, coordinate_dimension, dimension
from ..nodes.static import free_indices
from ..rules.coordinates import chain_partial, coordinate_partial, piola_law
from ..rules.differentiation import derivative_of_node
from ..rules.gradients import (
    gradient_component,
    gradient_from_partials,
    gradient_remains,
    integral_partial,
)
from ..rules.structural import expand_application
from ..typing.nodes import SupportsGradientExpansion

if TYPE_CHECKING:
    from ..nodes.expressions import AbstractExpression
    from ..nodes.indices import Index


def _spatial_partial(
    partial: Callable[[AbstractExpression, SpatialDomain, Index], AbstractExpression],
    f: AbstractExpression,
    P: SpatialDomain,
    j: Index,
) -> AbstractExpression:
    """Compute component j on the last axis of Gradient(f, P)."""
    component = gradient_component(f, P, j)
    match f:
        case Apply(form, arguments):
            result = Apply(partial(form, P, j), arguments)
        case _ if f.domain is None:
            if f.scalar_type == "boolean":
                raise ValueError("Boolean values have no gradient")
            result = Zero(
                f.value_shape,
                (*free_indices(f), (j, coordinate_dimension(P))),
                f.argument_spaces,
                f.scalar_type,
            )
        case Coordinate() if dimension(P) == coordinate_dimension(P):
            result = coordinate_partial(P, j)
        case Integral():
            result = integral_partial(f, j)
        case PullBack(g, DomainMap() as phi):
            result = chain_partial(f, g, phi, P, j, partial)
        case _ if gradient_remains(f, P):
            return component
        case DirectionalDerivative() if any(
            x.domain is not None for x in argument_leaves((f.point, f.direction))
        ):
            raise TypeError("cannot commute through dependent operands of DirectionalDerivative")
        case Form() | DirectionalDerivative():
            result = map_values(f, lambda b: partial(b, P, j), ("expression",))
        case _ if f.is_pointwise:
            result = derivative_of_node(
                f, lambda b: partial(b, P, j), lambda b: b.domain is not None
            )
        case _:
            raise TypeError(f"no derivative rule for {type(f).__name__}")

    return complete_indices(component, result)


def apply_gradients(f: AbstractExpression) -> AbstractExpression:
    """Expand spatial differential operators, visiting inner gradients first."""
    partial = resolve_requests(_spatial_partial)

    def rule(node: AbstractExpression) -> AbstractExpression:
        match node:
            case SupportsGradientExpansion() if piola_law(node) is None:
                return node.expand_in_gradients()
            case Gradient(Apply(form, arguments), p):
                return Apply(Gradient(form, p), arguments)
            case Gradient(g, p) if not gradient_remains(g, p):
                return gradient_from_partials(g, p, partial)
            case _:
                return expand_application(node)

    return rewrite(f, rule)
