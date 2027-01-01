# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Coordinate changes, tensor transformations and Piola identities."""

from __future__ import annotations

from collections.abc import Callable
from itertools import product
from typing import cast

from .. import nodes, types
from ..algorithms.scheduler import resolve_requests
from ..arithmetic import divide, multiply
from ..calculus import coordinate
from ..geometry import jacobian, piola_scale
from ..indices import derived_index, derived_indices
from ..literals import num, zero
from ..maps import on_reference_cell, pull_back
from ..nodes.domains import (
    ambient_dimension,
    coordinate_shape,
    factor_coordinate_range,
    replace_factor,
)
from ..nodes.mapped import component_shape
from ..nodes.maps import Coordinates
from ..nodes.static import is_statically_zero
from ..nodes.structure import value_operands
from ..spaces import transport
from ..tensors import (
    component_tensor,
    identity,
    index_sum,
    indexed,
    inverse,
    pack_tensor,
    tensor,
)
from ..transformations import is_physical_cell, transformation_law


def _field_law(expression: nodes.AbstractExpression) -> types.TransformationLaw | None:
    match expression:
        case nodes.PullBack(_, nodes.InverseMap(), law):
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


_Local = tuple[nodes.AbstractExpression, types.TransformationLaw]


def _local_field(
    read: Callable[[nodes.AbstractExpression, nodes.Inclusion], _Local | None],
    value: nodes.AbstractExpression,
    cell: nodes.Inclusion,
) -> _Local | None:
    """Factor a common transformation out of a linear combination on this cell."""
    if value.domain != cell.target:
        return None

    match value:
        case nodes.PullBack(reference, nodes.InverseMap(), law):
            return on_reference_cell(reference, cell), law
        case nodes.Gradient() if len(value.value_shape) == 1:
            local = value.expand_pullback(cell)
            return local if isinstance(local, tuple) else None

        case nodes.Sum(a, b):
            left = read(a, cell)
            if left is None:
                return None

            right = read(b, cell)
            if right is None or left[1] != right[1]:
                return None

            return left[0] + right[0], left[1]

        case nodes.Product(a, b) | nodes.Division(a, b):
            scalar_first = a.value_shape == ()
            scale, vector = (a, b) if scalar_first else (b, a)
            local = read(vector, cell)
            if local is None:
                return None

            ref, law = local
            factor = scale if scale.domain is None else pull_back(scale, cell)
            if isinstance(value, nodes.Division):
                return ref / factor, law

            # Products concatenate argument slots in operand order.
            return (factor * ref if scalar_first else ref * factor), law

        case _:
            return None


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
    """Recognise an operator that can be retained without selecting a cell."""
    if isinstance(expression, nodes.Divergence | nodes.Curl):
        field = expression.expression
        if (
            isinstance(field, nodes.PullBack)
            and isinstance(field.map, nodes.InverseMap)
            and field.domain == expression.domain
        ):
            return _operator_law(expression, field.law)

    return None


def piola_pullback(
    operator: nodes.Divergence | nodes.Curl,
    mapping: Coordinates | nodes.Inclusion,
) -> nodes.AbstractExpression | _Local:
    """Commute divergence or curl with transport when the field has the required law."""
    if not is_physical_cell(mapping) or mapping.target != operator.domain:
        return pull_back(operator, mapping)

    local = resolve_requests(_local_field)(operator.expression, mapping)
    result = _commute(operator, mapping, local)
    return result if result is not None else pull_back(operator, mapping)


def _commute(
    operator: nodes.Divergence | nodes.Curl, cell: nodes.Inclusion, local: _Local | None
) -> _Local | None:
    from ..calculus import curl, divergence

    if local is None:
        return None

    field, law = local
    result_law = _operator_law(operator, law)
    if result_law is None:
        return None

    differentiate = divergence if isinstance(operator, nodes.Divergence) else curl
    reference = differentiate(field, cell.source)
    return reference.expand_in_gradients(), result_law


def field_resolver(
    fields: dict[nodes.Variable, tuple[nodes.Variable, types.TransformationLaw]],
) -> Callable[[nodes.AbstractExpression, nodes.Inclusion], nodes.AbstractExpression | None]:
    """Resolve physical values and commuting derivatives using the same field laws."""

    def local_field(
        read: Callable[[nodes.AbstractExpression, nodes.Inclusion], _Local | None],
        value: nodes.AbstractExpression,
        cell: nodes.Inclusion,
    ) -> _Local | None:
        if isinstance(value, nodes.Variable) and value in fields:
            h, law = fields[value]
            if value.domain != cell.target or h.domain not in (cell.topology, cell.source.factors):
                raise ValueError("Field and cell must share physical and reference domains")

            return on_reference_cell(h, cell), law

        return _local_field(read, value, cell)

    read = resolve_requests(local_field)

    def resolve(
        f: nodes.AbstractExpression, cell: nodes.Inclusion
    ) -> nodes.AbstractExpression | None:
        if isinstance(f, nodes.Variable) and f in fields:
            local = read(f, cell)
            assert local is not None
        elif isinstance(f, nodes.Divergence | nodes.Curl):
            local = _commute(f, cell, read(f.expression, cell))
            if local is None:
                # Without a commuting Piola identity use the ordinary chain rule.
                return pull_back(f.expand_in_gradients(), cell)
        else:
            return None

        h, law = local
        return transform_components(h, law, jacobian(cell))

    return resolve


def dual_pairing(value: nodes.IndexSum, cell: nodes.Inclusion) -> _Local | None:
    """Use K J = I for a full vector contraction. Keep both density weights."""
    match value.canonical:
        case (nodes.Product(nodes.Indexed(a, (i,)), nodes.Indexed(b, (j,))), (k,)) if i == j == k:
            # The summation must only select the two components.
            if k in dict(a.free_indices) or k in dict(b.free_indices):
                return None
        case _:
            return None

    read = resolve_requests(_local_field)
    left = read(a, cell)
    if left is None:
        return None

    match left, read(b, cell):
        case (a_ref, ((v,), m)), (b_ref, ((w,), n)) if v != w:
            return a_ref @ b_ref, transformation_law((), m + n)
        case _:
            return None


def chained(f: nodes.AbstractExpression) -> bool:
    # A pull-back by a domain map, whose gradient is the chain rule.
    return isinstance(f, nodes.PullBack) and isinstance(f.map, nodes.AbstractExpression)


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


def coordinate_entries(
    value: nodes.AbstractExpression, domain: types.SpatialDomain
) -> tuple[nodes.AbstractExpression, ...]:
    """Pack a factor into a product coordinate in row-major order."""
    shape = coordinate_shape(domain)
    return tuple(indexed(value, *entry) for entry in product(*(range(n) for n in shape)))


def coordinate_projection(
    domain: tuple[types.SpatialDomain, ...], factor: nodes.CoordinateDomain, axes: range
) -> Coordinates:
    """Project onto a factor by position, even when the same domain occurs twice."""
    x = coordinate(domain)
    local = tuple(x[i] for i in axes)
    shape = coordinate_shape(factor)
    point = pack_tensor(shape, local) if local != () else zero(shape, (), (), "real")
    return Coordinates(domain, point, factor)


def pullback_target(g: nodes.AbstractExpression, phi: Coordinates) -> types.SpatialDomain:
    """The full target of a pull-back, including untouched product factors."""
    return cast("types.SpatialDomain", g.domain) if isinstance(g.domain, tuple) else phi.target


def mapped_coordinates(target: types.SpatialDomain, phi: Coordinates) -> nodes.AbstractExpression:
    """Coordinates of the product map, with identity on every untouched factor."""
    if target == phi.target or not isinstance(target, tuple):
        return phi.expression

    assert nodes.is_coordinate_domain(phi.source)

    domain = replace_factor(target, phi.target, phi.source)
    assert isinstance(domain, tuple)

    x = coordinate(domain)
    target_axes = factor_coordinate_range(target, phi.target)
    source_axes = range(target_axes.start, target_axes.start + ambient_dimension(phi.source))
    entries = [x[i] for i in range(ambient_dimension(domain))]
    value = phi.expression

    if value.domain is not None:
        value = pull_back(value, coordinate_projection(domain, phi.source, source_axes))

    entries[source_axes.start : source_axes.stop] = coordinate_entries(value, phi.target)
    return tensor(tuple(entries)) if len(entries) != 0 else zero((0,), phi.free_indices, (), "real")


def pullback_motion(
    field: nodes.AbstractExpression,
    point: Coordinates,
    target: types.SpatialDomain,
    velocity: nodes.AbstractExpression,
    partial: Callable[
        [nodes.AbstractExpression, types.SpatialDomain, tuple[nodes.Index, ...]],
        nodes.AbstractExpression,
    ],
) -> nodes.AbstractExpression:
    """D14, CC01. Contract the field derivative with the motion of the evaluation point."""
    axes = derived_indices(
        "uflx.evaluation",
        (field, point.source, point.expression, point.target, velocity),
        len(velocity.value_shape),
    )
    component = partial(field, target, axes)
    if component.domain is not None:
        component = pull_back(component, point)

    return index_sum(component * indexed(velocity, *axes), *axes)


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
            derived_index("uflx.expand_pull_backs", ghat, J, (role, n)) for n in range(count)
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
