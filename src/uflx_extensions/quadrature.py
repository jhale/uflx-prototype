# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

"""Symbolic sampling and explicit quadrature on reference cells."""

from collections.abc import Container
from typing import cast

from numpy.typing import ArrayLike

from uflx import nodes
from uflx.algorithms import derived_index, derived_indices, is_statically_empty_sum
from uflx.geometry import domain_map, euclidean_space, pull_back
from uflx.nodes import (
    AbstractDomain,
    AbstractExpression,
    AbstractReferenceCell,
    AbstractTopology,
    Index,
    Integral,
)
from uflx.tensors import component_tensor, index_sum, indexed
from uflx.typing import IndexEntry

from .literals import as_real_array


def _point_map(
    cell: AbstractDomain | AbstractTopology | None,
    points: AbstractExpression,
    q: Index,
) -> nodes.DomainMap:
    if not isinstance(cell, AbstractReferenceCell):
        raise ValueError("point evaluation needs a reference cell")
    if not isinstance(q, Index):
        raise TypeError("expected an index for the point rows")
    if len(points.value_shape) != 2 or points.value_shape[1] != cell.dimension:
        raise ValueError("expected reference points of shape (n, tdim)")
    return domain_map(euclidean_space(0), points[q], cell)


def _sample_on_cell(
    expression: AbstractExpression,
    points: AbstractExpression | ArrayLike,
    q: Index,
    cell: AbstractDomain | AbstractTopology | None,
) -> Integral:
    mapping = _point_map(cell, as_real_array(points), q)
    point_domain = cast(nodes.EuclideanSpace, mapping.parameter_domain)
    return Integral(pull_back(expression, mapping), point_domain)


def evaluate_at_points(
    expression: AbstractExpression, points: AbstractExpression | ArrayLike, q: Index
) -> Integral:
    """Evaluate an expression on its reference cell at points[q], leaving q free.

    Points can be a concrete array or a real UFLx operand of shape (n, tdim).
    Free indices and the expression's value shape are preserved.
    """
    return _sample_on_cell(expression, points, q, expression.domain)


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
    points: AbstractExpression | ArrayLike,
    weights: AbstractExpression | ArrayLike,
) -> AbstractExpression:
    """Evaluate one reference-cell integral by sampling its integrand and summing with weights."""
    if not isinstance(integral, Integral):
        raise TypeError("expected a single Integral")
    q = derived_index("uflx_basix.quadrature", integral)
    samples = _sample_on_cell(integral.expression, points, q, integral.integration_domain)
    return weighted_sum(samples, weights, q)


def keeps_quadrature_point(node: AbstractExpression) -> bool:
    return (
        node.is_pointwise
        or isinstance(node, (nodes.Gradient, nodes.Divergence, nodes.Curl))
        or (
            isinstance(node, nodes.PullBack)
            and isinstance(node.map, nodes.CellMap)
            and isinstance(node.map.parent, nodes.AbstractTopology)
        )
    )


def sampled_points(
    mapping: nodes.DomainMap | nodes.CellMap | nodes.SideMap,
) -> tuple[AbstractExpression, Index, AbstractReferenceCell] | None:
    """Identify the reference cell and row selected by evaluate_at_points."""
    match mapping:
        case nodes.DomainMap(
            nodes.EuclideanSpace(0),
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


def sampled_quadrature(
    node: AbstractExpression, bindings: Container[object] = ()
) -> (
    tuple[AbstractExpression, AbstractReferenceCell, AbstractExpression, AbstractExpression] | None
):
    """Read the weighted reference-point sum by its algebra, independently of index labels."""
    match node:
        case nodes.IndexSum(nodes.Product(nodes.Indexed(weights, (w,)), sample), (q,)) if w == q:
            if is_statically_empty_sum(node):
                return None
            components: tuple[IndexEntry, ...] = ()
            if isinstance(sample, nodes.Indexed):
                sample, components = sample.expression, sample.indices
            match sample:
                case nodes.Integral(
                    nodes.PullBack(expr, mapping), nodes.EuclideanSpace(0) as domain
                ):
                    source = sampled_points(mapping)
                    if (
                        source is not None
                        and source[1] == q
                        and weights.domain is None
                        and weights.argument_spaces == ()
                        and weights.free_indices == ()
                        and weights.scalar_type == nodes.ScalarType.real
                        and sample not in bindings
                        and (sample, domain) not in bindings
                    ):
                        points, _, cell = source
                        return (
                            indexed(expr, components) if components != () else expr,
                            cell,
                            points,
                            weights,
                        )
                case _:
                    return None
        case _:
            return None
    return None
