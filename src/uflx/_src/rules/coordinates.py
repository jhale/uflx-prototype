# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Coordinate changes, tensor transformations and Piola identities."""

from __future__ import annotations

from collections.abc import Callable

from .. import nodes, types
from ..algorithms.scheduler import resolve_requests
from ..arithmetic import divide, multiply
from ..geometry import piola_scale
from ..indices import derived_index, derived_indices
from ..literals import num, zero
from ..nodes.domains import coordinate_shape
from ..nodes.mapped import component_shape
from ..nodes.static import is_statically_zero
from ..nodes.structure import value_operands
from ..spaces import transport
from ..tensors import (
    component_tensor,
    identity,
    index_sum,
    indexed,
    inverse,
)
from ..transformations import transformation_law


def _field_law(expression: nodes.AbstractExpression) -> types.TransformationLaw | None:
    match expression:
        case nodes.PullBack(_, nodes.Domain(), law):
            return law
        case nodes.Application(nodes.Variable(space=nodes.LinearMapSpace(target=target)), _):
            data = transport(target)
            return data[1] if data is not None else None
        case nodes.Variable() if isinstance(expression.domain, nodes.Domain):
            data = transport(expression.space)
            return data[1] if data is not None else None
        case _:
            return None


def _tangential(
    check: Callable[[nodes.AbstractExpression, int | nodes.Index], bool],
    value: nodes.AbstractExpression,
    axis: int | nodes.Index,
) -> bool:
    """Follow a trailing value axis (negative position) or its free index through a contraction."""

    def independent(operand: nodes.AbstractExpression) -> bool:
        if isinstance(axis, int):
            return operand.value_shape == ()

        return axis not in dict(operand.free_indices)

    if is_statically_zero(value):
        return True

    if independent(value):
        return False

    if isinstance(axis, int):
        if (law := _field_law(value)) is not None:
            return -axis <= len(law[0])

        if isinstance(value, nodes.Gradient):
            # The derivative axis is tangential. The coordinate gradient is a symmetric projector.
            return axis == -1 or isinstance(value.expression, nodes.Coordinate)

    match value:
        case nodes.Application(operator=nodes.Operator()):
            from .applications import expand_application

            return check(expand_application(value), axis)

        case nodes.ComponentTensor(opened=(body, axes)):
            entry = axes[axis] if isinstance(axis, int) else axis
            return isinstance(entry, nodes.Index) and check(body, entry)

        case nodes.Indexed(source, indices) if isinstance(axis, nodes.Index):
            # A diagonal or a selector depending on the same index can mix components.
            if any(isinstance(i, nodes.AbstractExpression) and not independent(i) for i in indices):
                return False

            if axis not in indices:
                return check(source, axis)

            if indices.count(axis) != 1 or not independent(source):
                return False

            return check(source, indices.index(axis) - len(indices))

        case (
            nodes.IndexSum(opened=(x, _))
            | nodes.Conjugate(x)
            | nodes.RealPart(x)
            | nodes.ImaginaryPart(x)
        ):
            return check(x, axis)

        case nodes.Sum() | nodes.Product() | nodes.Division() | nodes.Conditional():
            operands = tuple(zip(value.value_fields, value_operands(value), strict=True))
        case _:
            return False

    # For componentwise arithmetic, only one jointly linear group may vary with the axis.
    for group in value.linear_in:
        if all(independent(x) for field, x in operands if field not in group):
            return all(check(x, axis) for field, x in operands if field in group)

    return False


def check_mapped_value(value: nodes.AbstractExpression, law: types.TransformationLaw) -> None:
    """On an embedded mesh both variances map into the same tangent plane."""
    check = resolve_requests(_tangential)
    variances, _ = law
    for axis in range(-len(variances), 0):
        if not check(value, axis):
            raise ValueError(
                f"cannot establish tangency of argument axis {axis}. "
                "Project each mapped axis with P = gradient(coordinate(M), M)"
            )


def _operator_law(
    operator: nodes.Divergence | nodes.Curl, law: types.TransformationLaw
) -> types.TransformationLaw | None:
    match operator, law:
        case nodes.Divergence(), (("contravariant",), 1):
            return transformation_law((), 1)
        case nodes.Curl(), (("covariant",), 0):
            return transformation_law(("contravariant",) * len(operator.value_shape), 1)

    return None


def piola_law(expression: nodes.AbstractExpression) -> types.TransformationLaw | None:
    """Recognise a commuting derivative of a transported field."""
    if isinstance(expression, nodes.Divergence | nodes.Curl):
        field = expression.expression
        if isinstance(field, nodes.PullBack) and field.domain == expression.domain:
            return _operator_law(expression, field.law)

    return None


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

    if is_statically_zero(ghat):
        n, k = J.value_shape
        source, target = (n, k) if inverse_map else (k, n)
        shape = component_shape(law, ghat.value_shape, source, target)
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
