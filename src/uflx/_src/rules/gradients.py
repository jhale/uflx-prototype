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
from ..calculus import gradient, integral
from ..indices import derived_indices
from ..literals import zero
from ..nodes.domains import (
    ambient_dimension,
    coordinate_shape,
    factor_coordinate_range,
    intrinsic_dimension,
)
from ..nodes.static import field_terminal
from ..tensors import component_tensor, indexed, repetition_axes
from .coordinates import chained, group_entries


def gradient_from_partials(
    f: nodes.AbstractExpression,
    P: types.SpatialDomain,
    partial: Callable[
        [nodes.AbstractExpression, types.SpatialDomain, tuple[nodes.Index, ...]],
        nodes.AbstractExpression,
    ],
) -> nodes.AbstractExpression:
    """ST08. Reconstruct the gradient from component derivatives."""
    j = derived_indices("uflx.apply_gradients", (f, P, "j"), len(coordinate_shape(P)))
    axes = derived_indices("uflx.apply_gradients", (f, P), len(f.value_shape))
    df = partial(f, P, j)
    return component_tensor(indexed(df, *axes), *axes, *repetition_axes(df, j, coordinate_shape(P)))


def gradient_remains(f: nodes.AbstractExpression, P: types.SpatialDomain) -> bool:
    """ST12. Retain whole gradients of fields and mapped values."""
    identity = isinstance(f, nodes.Coordinate) and intrinsic_dimension(P) == ambient_dimension(P)

    # Inner differential operators have either expanded already or await a cell pullback.
    leaf = (
        field_terminal(f)
        or isinstance(f, nodes.PullBack | nodes.Gradient | nodes.Divergence | nodes.Curl)
        or (isinstance(f, nodes.Transport) and f.direction == "physical")
    )

    return f.domain is not None and leaf and not identity and not chained(f)


def gradient_component(
    f: nodes.AbstractExpression, P: types.SpatialDomain, j: tuple[nodes.Index, ...]
) -> nodes.AbstractExpression:
    """ST09. Select a component of a retained gradient; also its partial type."""
    return gradient(f, P)[(..., *j)]


def integral_partial(f: nodes.Integral, j: tuple[nodes.Index, ...]) -> nodes.AbstractExpression:
    """Differentiate the integrand in the coordinates left free by integration."""
    source = cast("types.SpatialDomain", f.expression.domain)
    grad = gradient(f.expression, source)

    assert f.domain is not None

    shape = coordinate_shape(f.domain)
    bound = factor_coordinate_range(source, f.integration_domain)
    entries = tuple(grad[..., k] for k in range(ambient_dimension(source)) if k not in bound)

    if len(entries) == 0:
        return zero(
            f.value_shape,
            (*f.free_indices, *zip(j, shape, strict=True)),
            f.argument_spaces,
            f.scalar_type,
        )

    return integral(group_entries(entries, shape)[j], f.integration_domain)
