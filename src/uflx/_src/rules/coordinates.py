# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Coordinate changes, tensor transformations and Piola identities."""

from __future__ import annotations

from .. import nodes, types
from ..arithmetic import divide, multiply
from ..geometry import piola_scale
from ..indices import derived_index, derived_indices
from ..literals import num, zero
from ..nodes.domains import coordinate_shape
from ..nodes.static import is_statically_zero
from ..tensors import (
    component_tensor,
    identity,
    index_sum,
    indexed,
    inverse,
)
from ..transformations import component_shape


def coordinate_partial(
    P: types.SpatialDomain, j: tuple[nodes.Index, ...]
) -> nodes.AbstractExpression:
    """D17. The coordinate derivative on a full-dimensional domain."""
    shape = coordinate_shape(P)
    if shape == ():
        return num(1)

    if len(shape) == 1:
        return identity(shape[0])[..., j[0]]

    axes = derived_indices("uflx.coordinate_partial", (P, j), len(shape))
    result: nodes.AbstractExpression = num(1)

    for n, i, k in zip(shape, axes, j, strict=True):
        result = result * identity(n)[i, k]

    return component_tensor(result, *axes)


def transform_components(
    ghat: nodes.AbstractExpression,
    law: types.TransformationLaw,
    J: nodes.Gradient,
    *,
    inverse_map: bool = False,
) -> nodes.AbstractExpression:
    """Apply a Piola map or its inverse to values in reference coordinates.

    Covariant axes use the inverse transpose and contravariant axes use J.
    The weight acts on the signed determinant or the density of an immersion.
    """
    variances, weight = law
    if variances == () and weight == 0:
        return ghat

    n, k = J.value_shape
    source, target = (n, k) if inverse_map else (k, n)
    shape = component_shape(law, ghat.value_shape, source, target)
    if is_statically_zero(ghat):
        return zero(shape, ghat.free_indices, ghat.argument_spaces, ghat.scalar_type)

    def axes(role: str, count: int) -> tuple[nodes.Index, ...]:
        return tuple(
            derived_index("uflx.transform_components", ghat, J, (role, n)) for n in range(count)
        )

    mapped_axes = len(variances)
    lead = axes("lead", len(ghat.value_shape) - mapped_axes)
    out = axes("out", mapped_axes)
    summed = axes("sum", mapped_axes)

    value = indexed(ghat, *lead, *summed)

    for variance, output_axis, summed_axis in zip(variances, out, summed, strict=True):
        if variance == "covariant":
            entry = indexed(J if inverse_map else inverse(J), summed_axis, output_axis)
        else:
            entry = indexed(inverse(J) if inverse_map else J, output_axis, summed_axis)

        value = multiply(value, entry)

    value = index_sum(value, *summed)

    if weight != 0:
        value = _apply_weight(value, J, -weight if inverse_map else weight)

    return component_tensor(value, *lead, *out)


def _apply_weight(
    value: nodes.AbstractExpression, J: nodes.Gradient, weight: int
) -> nodes.AbstractExpression:
    """Full-dimensional Piola laws use the signed determinant, embedded laws the density."""
    scale = piola_scale(J)
    rescale = divide if weight > 0 else multiply

    for _ in range(abs(weight)):
        value = rescale(value, scale)

    return value
