# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Coordinate changes, tensor transformations and Piola identities."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, cast

from ..algorithms.names import derived_index, derived_indices
from ..arithmetic import divide, multiply
from ..geometry import density, jacobian
from ..meshes import is_mesh_cell
from ..nodes import (
    AbstractFunctionSpace,
    CellMap,
    Coordinate,
    Curl,
    Divergence,
    DomainMap,
    Function,
    PullBack,
    PushForward,
    ReferenceValue,
    SideMap,
    TransformationLaw,
    Zero,
)
from ..nodes.domains import (
    AbstractCoordinateDomain,
    SpatialDomain,
    coordinate_dimension,
    factor_coordinate_range,
    replace_factor,
)
from ..tensors import component_tensor, determinant, identity, index_sum, indexed, inverse, tensor

if TYPE_CHECKING:
    from ..nodes.domains import AbstractDomain
    from ..nodes.expressions import AbstractExpression
    from ..nodes.indices import Index


def mapped_field(expression: AbstractExpression) -> PushForward | None:
    match expression:
        case PushForward():
            return expression
        case Function(mapped_space=AbstractFunctionSpace() as space):
            return PushForward(ReferenceValue(expression, space), space.domain, space.law)
        case _:
            return None


def _piola_identity(
    expression: AbstractExpression,
) -> tuple[PushForward, TransformationLaw] | None:
    """Return the reference field and output law of a matching Piola identity."""
    if not isinstance(expression, Divergence | Curl):
        return None

    field = mapped_field(expression.expression)
    if field is None or field.mesh != expression.domain:
        return None

    match expression, field.law:
        case Divergence(), TransformationLaw(("contravariant",), 1):
            return field, TransformationLaw((), 1)
        case Curl(), TransformationLaw(("covariant",), 0) if (
            field.mesh.dimension == coordinate_dimension(field.mesh)
        ):
            return field, TransformationLaw(("contravariant",) * len(expression.value_shape), 1)
        case _:
            return None


def piola_law(expression: AbstractExpression) -> TransformationLaw | None:
    """Return the output transformation law, or None when no identity applies."""
    identity = _piola_identity(expression)
    return None if identity is None else identity[1]


def piola_pullback(
    operator: Divergence | Curl,
    mapping: DomainMap | CellMap | SideMap,
    expand: Callable[[AbstractExpression, AbstractDomain], AbstractExpression],
) -> AbstractExpression:
    if not is_mesh_cell(mapping) or mapping.target != operator.domain:
        return PullBack(operator, mapping)

    identity = _piola_identity(operator)
    if identity is None:
        return PullBack(operator, mapping)

    field, law = identity
    reference = field.on_reference_cell(mapping.cell_slot)
    return transformed(expand(reference, mapping.source), law, mapping)


def chained(f: AbstractExpression) -> bool:
    # A pull-back by a domain map, whose gradient is the chain rule.
    return isinstance(f, PullBack) and isinstance(f.map, DomainMap)


def coordinate_partial(f: AbstractExpression, P: SpatialDomain, j: Index) -> AbstractExpression:
    """D17. The coordinate derivative on a full-dimensional domain."""
    i = derived_index("uflx.apply_gradients", f, P)
    return component_tensor(indexed(identity(coordinate_dimension(P)), (i, j)), (i,))


def coordinate_projection(
    domain: tuple[SpatialDomain, ...], factor: AbstractCoordinateDomain, start: int
) -> DomainMap:
    """Project onto a factor by position, even when the same domain occurs twice."""
    x = Coordinate(domain)
    local = tuple(x[i] for i in range(start, start + factor.dimension))
    return DomainMap(domain, tensor(local) if local != () else Zero((0,), (), (), "real"), factor)


def pullback_target(g: AbstractExpression, phi: DomainMap) -> SpatialDomain:
    """The full target of a pull-back, including untouched product factors."""
    return cast("SpatialDomain", g.domain) if isinstance(g.domain, tuple) else phi.target


def mapped_coordinates(target: SpatialDomain, phi: DomainMap) -> AbstractExpression:
    """Coordinates of the product map, with identity on every untouched factor."""
    if target == phi.target or not isinstance(target, tuple):
        return phi.parameterisation
    assert isinstance(phi.source, AbstractCoordinateDomain)
    domain = replace_factor(target, phi.target, phi.source)
    assert isinstance(domain, tuple)
    x = Coordinate(domain)
    target_axes = factor_coordinate_range(target, phi.target)
    source_axes = slice(target_axes.start, target_axes.start + coordinate_dimension(phi.source))
    entries = [x[i] for i in range(coordinate_dimension(domain))]
    value = phi.parameterisation
    if value.domain is not None:
        value = PullBack(value, coordinate_projection(domain, phi.source, target_axes.start))

    entries[source_axes] = [value[i] for i in range(len(target_axes))]
    return tensor(tuple(entries)) if len(entries) != 0 else Zero((0,), phi.free_indices, (), "real")


def chain_partial(
    f: AbstractExpression,
    g: AbstractExpression,
    phi: DomainMap,
    P: SpatialDomain,
    j: Index,
    partial: Callable[[AbstractExpression, SpatialDomain, Index], AbstractExpression],
) -> AbstractExpression:
    """CC01. Transport a component derivative through a domain map."""
    axes = derived_indices("uflx.apply_gradients", (f, P), len(f.value_shape))
    r = derived_index("uflx.apply_gradients", f, P, "r")

    target = pullback_target(g, phi)
    parameters = mapped_coordinates(target, phi)
    dg = partial(g, target, r)
    outer = indexed(dg if dg.domain is None else PullBack(dg, phi), axes)
    inner = indexed(partial(parameters, P, j), (r,))
    return component_tensor(index_sum(outer * inner, (r,)), axes)


def transformed(
    ghat: AbstractExpression, law: TransformationLaw, C: CellMap, *, inverse_map: bool = False
) -> AbstractExpression:
    """Transport the final tensor axes and apply the density weight.

    The forward map applies the inverse Jacobian transpose to covariant axes and
    the Jacobian to contravariant axes. It divides by the signed determinant
    (or the density on an embedded cell) raised to the weight.
    """
    if law.variances == () and law.weight == 0:
        return ghat

    def axes(role: str, count: int) -> tuple[Index, ...]:
        return tuple(
            derived_index("uflx.expand_pull_backs", ghat, C, (role, n)) for n in range(count)
        )

    mapped_axes = len(law.variances)
    lead = axes("lead", len(ghat.value_shape) - mapped_axes)
    out = axes("out", mapped_axes)
    summed = axes("sum", mapped_axes)

    J = jacobian(C)
    K = inverse(J)
    covariant, contravariant = (J, K) if inverse_map else (K, J)

    value = indexed(ghat, (*lead, *summed))
    for variance, output_axis, summed_axis in zip(law.variances, out, summed, strict=True):
        if variance == "covariant":
            entry = indexed(covariant, (summed_axis, output_axis))
        else:
            entry = indexed(contravariant, (output_axis, summed_axis))
        value = multiply(value, entry)
    value = index_sum(value, summed)

    if law.weight != 0:
        scale = determinant(J) if J.value_shape[0] == J.value_shape[1] else density(C)
        weight = -law.weight if inverse_map else law.weight
        rescale = divide if weight > 0 else multiply
        for _ in range(abs(weight)):
            value = rescale(value, scale)

    return component_tensor(value, (*lead, *out))
