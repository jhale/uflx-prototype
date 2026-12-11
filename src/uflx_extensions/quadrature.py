# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

"""Symbolic sampling and explicit quadrature on reference cells."""

from collections.abc import Container
from functools import cached_property
from typing import final, overload

from numpy.typing import ArrayLike
from typing_extensions import override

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
from uflx.typing import (
    ArgumentSpaces,
    ExpressionScalarType,
    Extent,
    FieldDomain,
    IndexEntry,
    Transform,
)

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


def _check_point_map(mapping: nodes.DomainMap) -> None:
    if mapping.parameter_domain != euclidean_space((0,)) or not isinstance(
        mapping.ambient_domain, AbstractReferenceCell
    ):
        raise ValueError("expected a point map into a reference cell")


@final
class FactorSample(AbstractExpression):
    """Sample one reference-cell factor, leaving the complementary coordinates free."""

    identifier = "uflx_extensions.FactorSample"
    is_terminal = is_pointwise = requires_matching_domains = False
    value_fields = commuting = ("expression",)
    index_fields = labels = binding_fields = scope = ()
    expression: AbstractExpression
    map: nodes.DomainMap

    @cached_property
    def integral(self) -> Integral:
        return Integral(self.expression, self.map.ambient_domain)

    def spatial_partial(self, partial: Transform) -> AbstractExpression:
        # Sampling and integration bind the same factor. Reuse its coordinate projection.
        value = partial(self.integral)
        if isinstance(value, Integral):
            return FactorSample(value.expression, self.map)
        return value  # The remaining coordinate space has dimension zero.

    @property
    def domain(self) -> FieldDomain | None:
        return self.integral.domain

    @property
    def free_indices(self) -> tuple[tuple[Index, Extent], ...]:
        indices = dict(self.expression.free_indices)
        for q, size in self.map.free_indices:
            if indices.setdefault(q, size) != size:
                raise ValueError("one index has inconsistent extents")
        return tuple(indices.items())

    @property
    def value_shape(self) -> tuple[Extent, ...]:
        return self.expression.value_shape

    @property
    def scalar_type(self) -> ExpressionScalarType:
        return self.expression.scalar_type

    @property
    def argument_spaces(self) -> ArgumentSpaces:
        return self.expression.argument_spaces

    @override
    def _validate(self) -> None:
        _check_point_map(self.map)
        _ = self.domain, self.free_indices


@overload
def evaluate_at_points(
    expression: AbstractExpression, points: nodes.DomainMap
) -> AbstractExpression: ...


@overload
def evaluate_at_points(
    expression: AbstractExpression, points: AbstractExpression | ArrayLike, q: Index
) -> Integral: ...


def evaluate_at_points(
    expression: AbstractExpression,
    points: nodes.DomainMap | AbstractExpression | ArrayLike,
    q: Index | None = None,
) -> AbstractExpression:
    """Sample with a map from the one-point domain into a reference cell.

    The target selects the sampled factor of a product. For a field on one
    reference cell, a coordinate array and row index construct the same map.
    """
    if isinstance(points, nodes.DomainMap):
        if q is not None:
            raise TypeError("a point map already carries its indices")
        mapping = points
        _check_point_map(mapping)
    else:
        if q is None:
            raise TypeError("an array of points requires a row index")
        mapping = _point_map(expression.domain, points, q)
    if isinstance(expression.domain, tuple):
        return FactorSample(expression, mapping)
    return Integral(pull_back(expression, mapping), euclidean_space((0,)))


def measure_factors(expression: AbstractExpression):
    """Split the scalar change-of-variables factor of a reference integrand."""
    match expression:
        case nodes.Product(
            value,
            (
                nodes.Absolute(nodes.Determinant()) | nodes.SquareRoot(nodes.Determinant())
            ) as density,
        ) if (
            not density.free_indices
            and not density.argument_spaces
            and density.scalar_type == nodes.ScalarType.real
        ):
            return value, density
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
        if points.ambient_domain != integral.integration_domain:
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
        or isinstance(node, FactorSample)
        or (isinstance(node, Integral) and node.domain is not None)
        or isinstance(node, (nodes.Form, nodes.Gradient, nodes.Divergence, nodes.Curl))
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
            nodes.EuclideanSpace((0,)),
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


def _quadrature_operands(node, bindings):
    match node:
        case nodes.IndexSum(nodes.Product(nodes.Indexed(weights, (w,)), sample), (q,)) if w == q:
            if is_statically_empty_sum(node):
                return None
            components: tuple[IndexEntry, ...] = ()
            if isinstance(sample, nodes.Indexed):
                sample, components = sample.expression, sample.indices
            match sample:
                case nodes.Integral(
                    nodes.PullBack(_, mapping), nodes.EuclideanSpace((0,)) as domain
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
                        return sample, components, points, cell, weights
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
    sample, components, points, cell, weights = operands
    expr = sample.expression.expression
    return indexed(expr, components) if components else expr, cell, points, weights


def weighted_quadrature_sample(node: AbstractExpression, bindings: Container[object]):
    """Group a recognized quadrature sample at its original reference point."""
    operands = _quadrature_operands(node, bindings)
    if operands is None:
        return None
    sample, components, _, _, _ = operands
    product = node.expression
    pullback = sample.expression
    expr = pullback.expression
    if any(part in bindings for part in (product, product.second, pullback, expr)):
        return product
    factors = measure_factors(expr)
    if factors is None:
        return product
    value, density = factors
    # Keep one sampling site so the density and the integrand share the Jacobian.
    weighted = value * (product.first * density)
    at_point = Integral(nodes.PullBack(weighted, pullback.map), sample.integration_domain)
    return indexed(at_point, components) if components else at_point
