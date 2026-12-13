# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Coordinate changes, tensor transformations and Piola identities."""

from __future__ import annotations

from collections.abc import Callable
from typing import cast

from .. import nodes, types
from ..algorithms.names import derived_index
from ..arithmetic import divide, multiply
from ..geometry import density, jacobian
from ..meshes import is_mesh_cell
from ..nodes.domains import coordinate_dimension, factor_coordinate_range, replace_factor
from ..nodes.static import is_statically_zero
from ..tensors import component_tensor, determinant, identity, index_sum, indexed, inverse, tensor


def mapped_field(expression: nodes.AbstractExpression) -> nodes.PushForward | None:
    match expression:
        case nodes.PushForward():
            return expression
        case nodes.Function(mapped_space=nodes.AbstractFunctionSpace() as space):
            return nodes.PushForward(
                nodes.ReferenceValue(expression, space), space.domain, space.law
            )
        case _:
            return None


def _piola_identity(
    expression: nodes.AbstractExpression,
) -> tuple[nodes.PushForward, nodes.TransformationLaw] | None:
    """Return the reference field and output law of a matching Piola identity."""
    if not isinstance(expression, nodes.Divergence | nodes.Curl):
        return None

    field = mapped_field(expression.expression)
    if field is None or field.mesh != expression.domain:
        return None

    match expression, field.law:
        case nodes.Divergence(), nodes.TransformationLaw(("contravariant",), 1):
            return field, nodes.TransformationLaw((), 1)
        case nodes.Curl(), nodes.TransformationLaw(("covariant",), 0) if (
            field.mesh.dimension == coordinate_dimension(field.mesh)
        ):
            return field, nodes.TransformationLaw(
                ("contravariant",) * len(expression.value_shape), 1
            )
        case _:
            return None


def piola_law(expression: nodes.AbstractExpression) -> nodes.TransformationLaw | None:
    """Return the output transformation law, or None when no identity applies."""
    identity = _piola_identity(expression)
    return None if identity is None else identity[1]


def piola_pullback(
    operator: nodes.Divergence | nodes.Curl,
    mapping: nodes.DomainMap | nodes.CellMap | nodes.SideMap,
) -> nodes.AbstractExpression | tuple[nodes.AbstractExpression, nodes.TransformationLaw]:
    if not is_mesh_cell(mapping) or mapping.target != operator.domain:
        return nodes.PullBack(operator, mapping)

    identity = _piola_identity(operator)
    if identity is None:
        return nodes.PullBack(operator, mapping)

    field, law = identity
    reference = type(operator)(field.on_reference_cell(mapping.cell_slot), mapping.source)
    return reference.expand_in_gradients(), law


def chained(f: nodes.AbstractExpression) -> bool:
    # A pull-back by a domain map, whose gradient is the chain rule.
    return isinstance(f, nodes.PullBack) and isinstance(f.map, nodes.DomainMap)


def coordinate_partial(P: types.SpatialDomain, j: nodes.Index) -> nodes.AbstractExpression:
    """D17. The coordinate derivative on a full-dimensional domain."""
    return identity(coordinate_dimension(P))[..., j]


def coordinate_projection(
    domain: tuple[types.SpatialDomain, ...], factor: nodes.AbstractCoordinateDomain, start: int
) -> nodes.DomainMap:
    """Project onto a factor by position, even when the same domain occurs twice."""
    x = nodes.Coordinate(domain)
    local = tuple(x[i] for i in range(start, start + factor.dimension))
    return nodes.DomainMap(
        domain, tensor(local) if local != () else nodes.Zero((0,), (), (), "real"), factor
    )


def pullback_target(g: nodes.AbstractExpression, phi: nodes.DomainMap) -> types.SpatialDomain:
    """The full target of a pull-back, including untouched product factors."""
    return cast("types.SpatialDomain", g.domain) if isinstance(g.domain, tuple) else phi.target


def mapped_coordinates(
    target: types.SpatialDomain, phi: nodes.DomainMap
) -> nodes.AbstractExpression:
    """Coordinates of the product map, with identity on every untouched factor."""
    if target == phi.target or not isinstance(target, tuple):
        return phi.parameterisation
    assert isinstance(phi.source, nodes.AbstractCoordinateDomain)
    domain = replace_factor(target, phi.target, phi.source)
    assert isinstance(domain, tuple)
    x = nodes.Coordinate(domain)
    target_axes = factor_coordinate_range(target, phi.target)
    source_axes = slice(target_axes.start, target_axes.start + coordinate_dimension(phi.source))
    entries = [x[i] for i in range(coordinate_dimension(domain))]
    value = phi.parameterisation
    if value.domain is not None:
        value = nodes.PullBack(value, coordinate_projection(domain, phi.source, target_axes.start))

    entries[source_axes] = [value[i] for i in range(len(target_axes))]
    return (
        tensor(tuple(entries))
        if len(entries) != 0
        else nodes.Zero((0,), phi.free_indices, (), "real")
    )


def chain_partial(
    f: nodes.AbstractExpression,
    g: nodes.AbstractExpression,
    phi: nodes.DomainMap,
    P: types.SpatialDomain,
    j: nodes.Index,
    partial: Callable[
        [nodes.AbstractExpression, types.SpatialDomain, nodes.Index], nodes.AbstractExpression
    ],
) -> nodes.AbstractExpression:
    """CC01. Transport a component derivative through a domain map."""
    r = derived_index("uflx.apply_gradients", f, P, "r")

    target = pullback_target(g, phi)
    parameters = mapped_coordinates(target, phi)
    dg = partial(g, target, r)
    outer = dg if dg.domain is None else nodes.PullBack(dg, phi)
    inner = indexed(partial(parameters, P, j), (r,))
    return index_sum(outer * inner, (r,))


def transformed(
    ghat: nodes.AbstractExpression,
    law: nodes.TransformationLaw,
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
        shape = law.mapped_shape(ghat.value_shape, C.target)
        return nodes.Zero(shape, ghat.free_indices, ghat.argument_spaces, ghat.scalar_type)
    if law.variances == () and law.weight == 0:
        return ghat

    def axes(role: str, count: int) -> tuple[nodes.Index, ...]:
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
