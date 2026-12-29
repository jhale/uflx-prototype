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

from .. import nodes, protocols, types
from ..algorithms.scheduler import resolve_requests
from ..arithmetic import divide, multiply, square_root
from ..calculus import coordinate
from ..geometry import jacobian
from ..indices import derived_index, derived_indices
from ..literals import num, zero
from ..maps import domain_map, on_reference_cell, pull_back
from ..meshes import is_mesh_cell, transformation_law
from ..nodes.domains import (
    ambient_dimension,
    coordinate_shape,
    factor_coordinate_range,
    replace_factor,
)
from ..nodes.meshes import mapped_shape
from ..nodes.static import is_statically_zero
from ..nodes.structure import value_operands
from ..tensors import (
    component_tensor,
    determinant,
    gram,
    identity,
    index_sum,
    indexed,
    inverse,
    tensor,
)


def _field_law(expression: nodes.AbstractExpression) -> types.TransformationLaw | None:
    match expression:
        case nodes.PullBack(_, nodes.Mesh(), law, True):
            return law
        case nodes.Function(mapped_space=space) if space is not None:
            return space.law
        case protocols.SupportsPullback() if isinstance(expression.domain, nodes.Mesh):
            space = getattr(expression, "space", None)
            return space.law if isinstance(space, nodes.MappedSpace) else None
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
    read: Callable[[nodes.AbstractExpression, nodes.CellMap], _Local | None],
    value: nodes.AbstractExpression,
    cell: nodes.CellMap,
) -> _Local | None:
    """Factor a common transformation out of a linear combination on this cell."""
    if value.domain != cell.target:
        return None

    match value:
        case nodes.PullBack(field, nodes.Mesh(), law, True):
            return on_reference_cell(field, cell), law
        case protocols.SupportsPullback() if (
            isinstance(value, nodes.Gradient) and len(value.value_shape) == 1
        ) or _field_law(value) is not None:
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
        if field.domain == expression.domain and (law := _field_law(field)) is not None:
            return _operator_law(expression, law)

    return None


def piola_pullback(
    operator: nodes.Divergence | nodes.Curl,
    mapping: types.Map,
) -> nodes.AbstractExpression | _Local:
    """Commute divergence or curl with transport when the field has the required law."""
    from ..calculus import curl, divergence

    if not is_mesh_cell(mapping) or mapping.target != operator.domain:
        return pull_back(operator, mapping)

    local = resolve_requests(_local_field)(operator.expression, mapping)
    if local is None:
        return pull_back(operator, mapping)

    field, law = local
    result_law = _operator_law(operator, law)
    if result_law is None:
        return pull_back(operator, mapping)

    differentiate = divergence if isinstance(operator, nodes.Divergence) else curl
    reference = differentiate(field, mapping.source)
    return reference.expand_in_gradients(), result_law


def dual_pairing(value: nodes.IndexSum, cell: nodes.CellMap) -> _Local | None:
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
    return isinstance(f, nodes.PullBack) and isinstance(f.map, nodes.DomainMap)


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


def group_entries(
    entries: tuple[nodes.AbstractExpression, ...], shape: tuple[int, ...]
) -> nodes.AbstractExpression:
    """Restore nonempty coordinate axes in front of each entry's own axes."""
    values = iter(entries)

    def build(axes: tuple[int, ...]) -> nodes.AbstractExpression:
        if axes == ():
            return next(values)

        return tensor(tuple(build(axes[1:]) for _ in range(axes[0])))

    return build(shape)


def coordinate_projection(
    domain: tuple[types.SpatialDomain, ...], factor: nodes.CoordinateDomain, axes: range
) -> nodes.DomainMap:
    """Project onto a factor by position, even when the same domain occurs twice."""
    x = coordinate(domain)
    local = tuple(x[i] for i in axes)
    shape = coordinate_shape(factor)
    point = group_entries(local, shape) if local != () else zero(shape, (), (), "real")
    return domain_map(domain, point, factor)


def pullback_target(g: nodes.AbstractExpression, phi: nodes.DomainMap) -> types.SpatialDomain:
    """The full target of a pull-back, including untouched product factors."""
    return cast("types.SpatialDomain", g.domain) if isinstance(g.domain, tuple) else phi.target


def mapped_coordinates(
    target: types.SpatialDomain, phi: nodes.DomainMap
) -> nodes.AbstractExpression:
    """Coordinates of the product map, with identity on every untouched factor."""
    if target == phi.target or not isinstance(target, tuple):
        return phi.parameterisation

    assert nodes.is_coordinate_domain(phi.source)

    domain = replace_factor(target, phi.target, phi.source)
    assert isinstance(domain, tuple)

    x = coordinate(domain)
    target_axes = factor_coordinate_range(target, phi.target)
    source_axes = range(target_axes.start, target_axes.start + ambient_dimension(phi.source))
    entries = [x[i] for i in range(ambient_dimension(domain))]
    value = phi.parameterisation

    if value.domain is not None:
        value = pull_back(value, coordinate_projection(domain, phi.source, source_axes))

    entries[source_axes.start : source_axes.stop] = coordinate_entries(value, phi.target)
    return tensor(tuple(entries)) if len(entries) != 0 else zero((0,), phi.free_indices, (), "real")


def pullback_motion(
    field: nodes.AbstractExpression,
    point: nodes.DomainMap,
    target: types.SpatialDomain,
    velocity: nodes.AbstractExpression,
    partial: Callable[
        [nodes.AbstractExpression, types.SpatialDomain, tuple[nodes.Index, ...]],
        nodes.AbstractExpression,
    ],
) -> nodes.AbstractExpression:
    """D14, CC01. Contract the field derivative with the motion of the evaluation point."""
    axes = derived_indices("uflx.evaluation", (field, point, velocity), len(velocity.value_shape))
    component = partial(field, target, axes)
    if component.domain is not None:
        component = pull_back(component, point)

    return index_sum(component * indexed(velocity, *axes), *axes)


def transformed(
    ghat: nodes.AbstractExpression,
    law: types.TransformationLaw,
    C: nodes.CellMap,
    *,
    inverse_map: bool = False,
) -> nodes.AbstractExpression:
    """Transport the final tensor axes and apply the density weight.

    The forward map applies the inverse Jacobian transpose to covariant axes and
    the Jacobian to contravariant axes. It divides by the signed determinant
    (or the density on an embedded cell) raised to the weight.
    """
    if not inverse_map and is_statically_zero(ghat):
        assert isinstance(C.target, nodes.Mesh)
        shape = mapped_shape(law, ghat.value_shape, C.target)
        return zero(shape, ghat.free_indices, ghat.argument_spaces, ghat.scalar_type)

    return transform_components(ghat, law, jacobian(C), inverse_map=inverse_map)


def transform_components(
    ghat: nodes.AbstractExpression,
    law: types.TransformationLaw,
    J: nodes.Gradient,
    *,
    inverse_map: bool = False,
) -> nodes.AbstractExpression:
    """Apply a Piola map or its inverse to values in reference coordinates."""
    variances, weight = law
    if variances == () and weight == 0:
        return ghat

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
    scale = (
        determinant(J)
        if J.value_shape[0] == J.value_shape[1]
        else square_root(determinant(gram(J)))
    )
    rescale = divide if weight > 0 else multiply

    for _ in range(abs(weight)):
        value = rescale(value, scale)

    return value
