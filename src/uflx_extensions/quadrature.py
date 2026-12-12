# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

"""Symbolic sampling and explicit quadrature on reference cells."""

from collections.abc import Container
from typing import NamedTuple

from numpy.typing import ArrayLike

from uflx import nodes
from uflx.algorithms import derived_index, derived_indices, is_statically_empty_sum
from uflx.geometry import domain_map, euclidean_space, pull_back
from uflx.nodes import (
    AbstractExpression,
    AbstractReferenceCell,
    Index,
    Integral,
)
from uflx.tensors import component_tensor, index_sum, indexed
from uflx.typing import FieldDomain, IndexEntry

from .literals import as_real_array


def _point_map(
    cell: FieldDomain | None,
    points: AbstractExpression | ArrayLike,
    q: Index,
) -> nodes.DomainMap:
    points = as_real_array(points)
    if not isinstance(cell, AbstractReferenceCell):
        raise ValueError("point evaluation needs a reference cell")
    if not isinstance(q, Index):
        raise TypeError("expected an index for the point rows")
    if len(points.value_shape) != 2 or points.value_shape[1] != cell.dimension:
        raise ValueError("expected reference points of shape (n, tdim)")
    return domain_map(euclidean_space((0,)), points[q], cell)


def evaluate_at_points(
    expression: AbstractExpression,
    points: nodes.DomainMap | AbstractExpression | ArrayLike,
    q: Index | None = None,
) -> Integral:
    """Sample with a map from the one-point domain into a reference cell.

    The target selects the sampled factor of a product. For a field on one
    reference cell, a coordinate array and row index construct the same map.
    """
    if isinstance(points, nodes.DomainMap):
        if q is not None:
            raise TypeError("a point map already carries its indices")
        mapping = points
    else:
        if q is None:
            raise TypeError("an array of points requires a row index")
        mapping = _point_map(expression.domain, points, q)

    source = mapping.source
    if not (
        isinstance(source, nodes.AbstractCoordinateDomain)
        and source.dimension == 0
        and isinstance(mapping.target, AbstractReferenceCell)
    ):
        raise ValueError("expected a point map into a reference cell")
    return Integral(pull_back(expression, mapping), source)


def measure_factors(
    expression: AbstractExpression,
) -> tuple[AbstractExpression, AbstractExpression] | None:
    """Split the scalar change-of-variables factor of a reference integrand."""
    match expression:
        case nodes.Product(
            value,
            (
                nodes.Absolute(nodes.Determinant()) | nodes.SquareRoot(nodes.Determinant())
            ) as density,
        ) if (
            density.free_indices == ()
            and density.argument_spaces == ()
            and density.scalar_type == nodes.ScalarType.real
        ):
            return value, density
        case _:
            return None


def weighted_sum(
    samples: AbstractExpression, weights: AbstractExpression | ArrayLike, q: Index
) -> AbstractExpression:
    """Sum weights[q] times samples over q, preserving all other axes."""
    weight_array = as_real_array(weights)
    if weight_array.value_shape != (dict(samples.free_indices).get(q),):
        raise ValueError("expected weights of shape (n,) matching the samples' point index")
    # Keep generated index names stable across the move from uflx_basix.
    axes = derived_indices("uflx_basix.quadrature_component", (samples,), len(samples.value_shape))
    return component_tensor(index_sum(weight_array[q] * indexed(samples, axes), (q,)), axes)


def apply_quadrature(
    integral: Integral,
    points: nodes.DomainMap | AbstractExpression | ArrayLike,
    weights: AbstractExpression | ArrayLike,
) -> AbstractExpression:
    """Evaluate one reference-cell integral by sampling its integrand and summing with weights."""
    if not isinstance(integral, Integral):
        raise TypeError("expected a single Integral")
    if isinstance(points, nodes.DomainMap):
        if points.target != integral.integration_domain:
            raise ValueError("point map target does not match the integration domain")
        if len(points.free_indices) != 1:
            raise ValueError("a quadrature point map requires one free row index")
        q, _ = points.free_indices[0]
        if q in dict(integral.free_indices):
            raise ValueError("the quadrature row index is already free in the integrand")
        mapping = points
    else:
        q = derived_index("uflx_basix.quadrature", integral)
        mapping = _point_map(integral.integration_domain, points, q)
    samples = evaluate_at_points(integral.expression, mapping)
    return weighted_sum(samples, weights, q)


def keeps_quadrature_point(node: AbstractExpression) -> bool:
    return (
        node.is_pointwise
        or (isinstance(node, Integral) and node.domain is not None)
        or isinstance(node, (nodes.Form, nodes.Gradient, nodes.Divergence, nodes.Curl))
        or (
            isinstance(node, nodes.PullBack)
            and isinstance(node.map, nodes.CellMap)
            and isinstance(node.map.target, nodes.AbstractTopology)
        )
    )


def sampled_points(
    mapping: nodes.DomainMap | nodes.CellMap | nodes.SideMap,
) -> tuple[AbstractExpression, Index, AbstractReferenceCell] | None:
    """Identify the reference cell and row selected by evaluate_at_points."""
    match mapping:
        case nodes.DomainMap(
            nodes.AbstractCoordinateDomain(dimension=0),
            nodes.ComponentTensor(nodes.Indexed(points, (q, j)), (k,)),
            cell,
        ) if (
            j == k
            and q != j
            and isinstance(q, nodes.Index)
            and isinstance(cell, nodes.AbstractReferenceCell)
            and points.domain is None
            and points.argument_spaces == ()
            and points.free_indices == ()
            and points.scalar_type == nodes.ScalarType.real
        ):
            return points, q, cell
        case _:
            return None


class _QuadratureOperands(NamedTuple):
    product: nodes.Product
    sample: Integral
    pullback: nodes.PullBack
    components: tuple[IndexEntry, ...]
    points: AbstractExpression
    cell: AbstractReferenceCell
    weights: AbstractExpression


def _quadrature_operands(
    node: AbstractExpression, bindings: Container[object]
) -> _QuadratureOperands | None:
    match node:
        case nodes.IndexSum(
            nodes.Product(nodes.Indexed(weights, (w,)), sample) as product, (q,)
        ) if w == q:
            if is_statically_empty_sum(node):
                return None
            components: tuple[IndexEntry, ...] = ()
            if isinstance(sample, nodes.Indexed):
                sample, components = sample.expression, sample.indices
            match sample:
                case nodes.Integral(
                    nodes.PullBack(_, nodes.DomainMap() as mapping) as pullback,
                    nodes.AbstractCoordinateDomain(dimension=0) as domain,
                ):
                    source = sampled_points(mapping)
                    if (
                        source is not None
                        and mapping.source == domain
                        and source[1] == q
                        and weights.domain is None
                        and weights.argument_spaces == ()
                        and weights.free_indices == ()
                        and weights.scalar_type == nodes.ScalarType.real
                        and sample not in bindings
                        and (sample, domain) not in bindings
                    ):
                        points, _, cell = source
                        return _QuadratureOperands(
                            product, sample, pullback, components, points, cell, weights
                        )
                case _:
                    return None
        case _:
            return None
    return None


def sampled_quadrature(
    node: AbstractExpression, bindings: Container[object] = ()
) -> (
    tuple[AbstractExpression, AbstractReferenceCell, AbstractExpression, AbstractExpression] | None
):
    """Read the weighted reference-point sum by its algebra, independently of index labels."""
    operands = _quadrature_operands(node, bindings)
    if operands is None:
        return None
    expr = operands.pullback.expression
    if operands.components != ():
        expr = indexed(expr, operands.components)
    return expr, operands.cell, operands.points, operands.weights


def weighted_quadrature_sample(
    node: AbstractExpression, bindings: Container[object]
) -> AbstractExpression | None:
    """Group a recognized quadrature sample at its original reference point."""
    operands = _quadrature_operands(node, bindings)
    if operands is None or operands.sample.domain is not None:
        return None
    product, pullback = operands.product, operands.pullback
    expr = pullback.expression
    if any(part in bindings for part in (product, product.second, pullback, expr)):
        return product
    factors = measure_factors(expr)
    if factors is None:
        return product
    value, density = factors
    # Keep one sampling site so the density and the integrand share the Jacobian.
    weighted = value * (product.first * density)
    at_point = Integral(nodes.PullBack(weighted, pullback.map), operands.sample.integration_domain)
    return indexed(at_point, operands.components) if operands.components != () else at_point
