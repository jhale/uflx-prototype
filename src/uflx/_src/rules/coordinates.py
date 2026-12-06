# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Coordinate changes, tensor transformations and Piola identities."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from ..algorithms.names import derived_index, derived_indices
from ..arithmetic import divide, multiply
from ..geometry import density, jacobian
from ..meshes import is_mesh_cell
from ..nodes import (
    CellMap,
    Curl,
    Divergence,
    DomainMap,
    Function,
    Gradient,
    PullBack,
    PushForward,
    ReferenceValue,
    SideMap,
    TransformationLaw,
)
from ..nodes.meshes import MappedFunctionSpace
from ..tensors import component_tensor, determinant, identity, index_sum, indexed, inverse

if TYPE_CHECKING:
    from ..nodes.domains import AbstractDomain
    from ..nodes.expressions import AbstractExpression
    from ..nodes.indices import Index


def mapped_field(expression: AbstractExpression) -> PushForward | None:
    if isinstance(expression, Function) and isinstance(
        space := expression.space, MappedFunctionSpace
    ):
        return PushForward(ReferenceValue(expression, space), space.domain, space.law)
    return expression if isinstance(expression, PushForward) else None


def piola_law(expression: AbstractExpression) -> TransformationLaw | None:
    """Return the output transformation law, or None when no identity applies.

    This inspects the differential and mapped field only. A pull-back must
    separately establish that its map selects a cell of the matching mesh.
    """
    if not isinstance(expression, Divergence | Curl):
        return None
    field = mapped_field(expression.expression)
    match expression, field:
        case Divergence(_, p), PushForward(_, d, TransformationLaw(("contravariant",), 1)) if (
            p == d
        ):
            return TransformationLaw((), 1)
        case Curl(_, p), PushForward(_, d, TransformationLaw(("covariant",), 0)) if (
            p == d and d.dimension == d.ambient_coordinate_domain.dimension
        ):
            return TransformationLaw(("contravariant",) * len(expression.value_shape), 1)
        case _:
            return None


def piola_pullback(
    operator: Divergence | Curl,
    mapping: DomainMap | CellMap | SideMap,
    expand: Callable[[AbstractExpression, AbstractDomain], AbstractExpression],
) -> AbstractExpression:
    if not is_mesh_cell(mapping) or mapping.parent != operator.domain:
        return PullBack(operator, mapping)
    law = piola_law(operator)
    if law is None:
        return PullBack(operator, mapping)

    field = mapped_field(operator.expression)
    assert field is not None
    reference = PullBack(field.expression, CellMap(mapping.topology, mapping.cell_slot))
    return transformed(expand(reference, mapping.reference_cell), law, mapping)


def chained(f: AbstractExpression) -> bool:
    # A pull-back by a domain map, whose gradient is the chain rule.
    return isinstance(f, PullBack) and isinstance(f.map, DomainMap)


def coordinate_partial(f: AbstractExpression, P: AbstractDomain, j: Index) -> AbstractExpression:
    """D17. The coordinate derivative on a full-dimensional domain."""
    i = derived_index("uflx.apply_gradients", f, P)
    return component_tensor(indexed(identity(P.ambient_coordinate_domain.dimension), (i, j)), (i,))


def chain_partial(
    f: AbstractExpression,
    g: AbstractExpression,
    phi: DomainMap,
    P: AbstractDomain,
    j: Index,
    partial: Callable[[AbstractExpression, AbstractDomain, Index], AbstractExpression],
) -> AbstractExpression:
    """CC01. Transport a component derivative through a domain map."""
    axes = derived_indices("uflx.apply_gradients", (f, P), len(f.value_shape))
    r = derived_index("uflx.apply_gradients", f, P, "r")
    outer = indexed(PullBack(Gradient(g, phi.ambient_domain), phi), (*axes, r))
    inner = indexed(partial(phi.parameterisation, P, j), (r,))
    return component_tensor(index_sum(outer * inner, (r,)), axes)


def _derived_axis(
    f: AbstractExpression, m: DomainMap | CellMap | SideMap, axis: tuple[str, int]
) -> Index:
    """Identify a pull-back axis using the shared structural naming rule."""
    return derived_index("uflx.expand_pull_backs", f, m, axis)


def transformed(
    ghat: AbstractExpression, law: TransformationLaw, C: CellMap, *, inverse_map: bool = False
) -> AbstractExpression:
    # K^T on each covariant axis and J on each contravariant axis of ghat, divided by det J, or
    # by the density on a cell of lower dimension, to the weight.
    J = jacobian(C)
    scale = determinant(J) if J.value_shape[0] == J.value_shape[1] else density(C)
    K = inverse(J)
    if inverse_map:
        J, K = K, J
    rank = len(ghat.value_shape)
    mapped_axes = len(law.variances)
    lead = tuple(_derived_axis(ghat, C, ("lead", n)) for n in range(rank - mapped_axes))
    out = tuple(_derived_axis(ghat, C, ("out", n)) for n in range(mapped_axes))
    summed = tuple(_derived_axis(ghat, C, ("sum", n)) for n in range(mapped_axes))
    value = indexed(ghat, (*lead, *summed))
    for variance, output_axis, summed_axis in zip(law.variances, out, summed, strict=True):
        if variance == "covariant":
            entry = indexed(K, (summed_axis, output_axis))
        else:
            entry = indexed(J, (output_axis, summed_axis))
        value = multiply(value, entry)
    value = index_sum(value, summed)
    weight = -law.weight if inverse_map else law.weight
    for _ in range(weight):
        value = divide(value, scale)
    for _ in range(-weight):
        value = multiply(value, scale)
    axes = (*lead, *out)
    return component_tensor(value, axes)
