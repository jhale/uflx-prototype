# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

from __future__ import annotations

from collections.abc import Callable

from .. import nodes, protocols, types
from ..algorithms.completion import complete_indices
from ..algorithms.reconstruction import map_values
from ..algorithms.rewriting import rewrite
from ..algorithms.scheduler import resolve_requests
from ..algorithms.traversal import canonical_values, tensor_requests
from ..calculus import gradient
from ..forms import apply_slots
from ..literals import zero
from ..nodes.arguments import argument_leaves
from ..nodes.domains import ambient_dimension, coordinate_shape, intrinsic_dimension
from ..nodes.static import free_indices
from ..rules.coordinates import (
    coordinate_partial,
    mapped_coordinates,
    piola_law,
    pullback_motion,
    pullback_target,
)
from ..rules.differentiation import derivative_of_node
from ..rules.gradients import (
    gradient_component,
    gradient_from_partials,
    gradient_remains,
    integral_partial,
)
from ..rules.structural import expand_application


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
    component = gradient_component(f, P, j)

    match f:
        case nodes.Partial(form, arguments):
            result = apply_slots(partial(form, P, j), arguments)

        case _ if f.domain is None:
            if f.scalar_type == "boolean":
                raise ValueError("Boolean values have no gradient")

            result = zero(
                f.value_shape,
                (*free_indices(f), *zip(j, coordinate_shape(P), strict=True)),
                f.argument_spaces,
                f.scalar_type,
            )

        case nodes.Coordinate() if intrinsic_dimension(P) == ambient_dimension(P):
            result = coordinate_partial(P, j)
        case nodes.Integral():
            result = integral_partial(f, j)

        case nodes.PullBack(g, nodes.DomainMap() as phi):
            target = pullback_target(g, phi)
            velocity = partial(mapped_coordinates(target, phi), P, j)
            result = pullback_motion(g, phi, target, velocity, partial)

        case _ if gradient_remains(f, P):
            return component
        case nodes.DirectionalDerivative() if any(
            x.domain is not None for x in argument_leaves((f.point, f.direction))
        ):
            raise TypeError("cannot commute through dependent operands of DirectionalDerivative")
        case nodes.Form() | nodes.DirectionalDerivative():
            result = map_values(f, lambda b: partial(b, P, j), (f.scope[0],))
        case _ if f.is_pointwise:
            result = derivative_of_node(
                f, lambda b: partial(b, P, j), lambda b: b.domain is not None
            )
        case _:
            raise TypeError(f"no derivative rule for {type(f).__name__}")

    return complete_indices(component, result)


def apply_gradients(f: nodes.AbstractExpression) -> nodes.AbstractExpression:
    """Expand spatial differential operators, visiting inner gradients first."""
    if not any(
        isinstance(n, nodes.Partial | protocols.SupportsGradientExpansion)
        or (isinstance(n, nodes.Gradient) and not gradient_remains(n.expression, n.domain))
        for n in canonical_values(f)
    ):
        return f

    partial = resolve_requests(_spatial_partial, batch=tensor_requests)

    def rule(node: nodes.AbstractExpression) -> nodes.AbstractExpression:
        match node:
            case protocols.SupportsGradientExpansion() if piola_law(node) is None:
                return node.expand_in_gradients()
            case nodes.Gradient(nodes.Partial(form, arguments), p):
                return apply_slots(gradient(form, p), arguments)
            case nodes.Gradient(g, p) if not gradient_remains(g, p):
                return gradient_from_partials(g, p, partial)
            case _:
                return expand_application(node)

    return rewrite(f, rule)
