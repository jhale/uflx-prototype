# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Construction and retention of spatial gradients."""

from __future__ import annotations

from collections.abc import Callable
from typing import cast

from .. import nodes, types
from ..indices import derived_index, derived_indices
from ..nodes.domains import coordinate_dimension, dimension, factor_coordinate_range
from ..nodes.static import field_terminal
from .coordinates import chained


def gradient_from_partials(
    f: nodes.AbstractExpression,
    P: types.SpatialDomain,
    partial: Callable[
        [nodes.AbstractExpression, types.SpatialDomain, nodes.Index], nodes.AbstractExpression
    ],
) -> nodes.ComponentTensor:
    """ST08. Reconstruct the gradient from component derivatives."""
    j = derived_index("uflx.apply_gradients", f, P, "j")
    axes = derived_indices("uflx.apply_gradients", (f, P), len(f.value_shape))
    df = partial(f, P, j)
    return nodes.ComponentTensor(nodes.Indexed(df, axes) if axes != () else df, (*axes, j))


def gradient_remains(f: nodes.AbstractExpression, P: types.SpatialDomain) -> bool:
    """ST12. Retain whole gradients of fields and mapped values."""
    identity = isinstance(f, nodes.Coordinate) and dimension(P) == coordinate_dimension(P)
    # Inner differential operators have either expanded already or await a cell pullback.
    leaf = field_terminal(f) or isinstance(
        f, nodes.PullBack | nodes.Gradient | nodes.PushForward | nodes.Divergence | nodes.Curl
    )
    return f.domain is not None and leaf and not identity and not chained(f)


def gradient_component(
    f: nodes.AbstractExpression, P: types.SpatialDomain, j: nodes.Index
) -> nodes.AbstractExpression:
    """ST09. Select a component of a retained gradient; also its partial type."""
    return nodes.Gradient(f, P)[..., j]


def integral_partial(f: nodes.Integral, j: nodes.Index) -> nodes.AbstractExpression:
    """Differentiate the integrand in the coordinates left free by integration."""
    source = cast("types.SpatialDomain", f.expression.domain)
    grad = nodes.Gradient(f.expression, source)

    bound = factor_coordinate_range(source, f.integration_domain)
    entries = tuple(grad[..., k] for k in range(coordinate_dimension(source)) if k not in bound)
    if len(entries) == 0:
        return nodes.Zero(
            f.value_shape, (*f.free_indices, (j, 0)), f.argument_spaces, f.scalar_type
        )
    return nodes.Integral(nodes.Tensor(entries)[j], f.integration_domain)
