# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

"""Symbolic sampling and explicit quadrature on reference cells."""

from collections.abc import Container
from functools import reduce
from typing import NamedTuple, TypeAlias, cast, overload

from numpy.typing import ArrayLike

from uflx import nodes, types
from uflx._src.extension import (
    derived_index,
    derived_indices,
    is_point_domain,
    is_statically_empty_sum,
)
from uflx.algorithms import bottom_up
from uflx.arithmetic import multiply
from uflx.calculus import integral
from uflx.forms import value_space
from uflx.geometry import domain_map, pull_back
from uflx.tensors import index_sum, tensor

from .literals import as_real_array

_Array: TypeAlias = nodes.AbstractExpression | ArrayLike
_Rule: TypeAlias = tuple[_Array, _Array]


def _point_rows(points: _Array, dimension: int) -> nodes.AbstractExpression:
    rows = as_real_array(points)
    if len(rows.value_shape) != 2 or rows.value_shape[1] != dimension:
        raise ValueError("expected reference points of shape (n, tdim)")

    return rows


def _point_map(cell: types.FieldDomain | None, points: _Array, q: nodes.Index) -> nodes.DomainMap:
    if not isinstance(cell, nodes.AbstractReferenceCell):
        raise ValueError("point evaluation needs a reference cell")

    if not isinstance(q, nodes.Index):
        raise TypeError("expected an index for the point rows")

    return domain_map(value_space((0,)), _point_rows(points, cell.dimension)[q], cell)


def evaluate_at_points(
    expression: nodes.AbstractExpression,
    points: nodes.DomainMap | _Array,
    q: nodes.Index | None = None,
) -> nodes.Integral:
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
    if not (is_point_domain(source) and isinstance(mapping.target, nodes.AbstractReferenceCell)):
        raise ValueError("expected a point map into a reference cell")

    return integral(pull_back(expression, mapping), source)


def measure_factors(
    expression: nodes.AbstractExpression,
) -> tuple[nodes.AbstractExpression, nodes.AbstractExpression] | None:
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
            and density.scalar_type == "real"
        ):
            return value, density

        case _:
            return None


def _weight(weights: _Array, q: nodes.Index, n: types.Extent | None) -> nodes.AbstractExpression:
    w = as_real_array(weights)
    if w.value_shape != (n,):
        raise ValueError("expected weights of shape (n,) matching the samples' point index")

    return w[q]


def weighted_sum(
    samples: nodes.AbstractExpression, weights: _Array, q: nodes.Index
) -> nodes.AbstractExpression:
    """Sum weights[q] times samples over q, preserving all other axes."""
    w = _weight(weights, q, dict(samples.free_indices).get(q))
    return index_sum(w * samples, q)


@overload
def apply_quadrature(integral: nodes.Form, points: _Rule | tuple[_Rule, ...]) -> nodes.Form: ...


@overload
def apply_quadrature(
    integral: nodes.Integral,
    points: nodes.DomainMap | _Array,
    weights: _Array,
) -> nodes.AbstractExpression: ...


@overload
def apply_quadrature(
    integral: nodes.Integral, points: tuple[_Rule, ...]
) -> nodes.AbstractExpression: ...


def apply_quadrature(
    integral: nodes.Integral | nodes.Form,
    points: nodes.DomainMap | _Array | _Rule | tuple[_Rule, ...],
    weights: _Array | None = None,
) -> nodes.AbstractExpression:
    """Apply a common dense or product rule to a form or sample a single reference integral.

    Use ``apply_quadrature(local, (points, weights))`` to sample each reference
    integral in a form while preserving its argument slots.

    A product rule can also be supplied as ``(rule_x, rule_y)``.
    Use ``apply_quadrature(a, points, weights)`` for a single rule. For a product
    cell, ``apply_quadrature(a, (rule_x, rule_y))`` takes (points, weights) pairs
    in cell factor order. Each factor contributes one independent index to the sum.
    """
    if isinstance(integral, nodes.Form) and weights is None:
        if not isinstance(points, tuple):
            raise TypeError("expected a (points, weights) pair for a form")

        # A dense pair can itself contain tuples of two rows and two weights.
        entries = cast(tuple[object, ...], points)

        product_rule = bool(entries) and all(
            isinstance(rule, tuple)
            and len(cast(tuple[object, ...], rule)) == 2
            and not isinstance(cast(tuple[object, ...], rule)[1], (int, float))
            for rule in entries
        )

        def sample(e: nodes.AbstractExpression) -> nodes.AbstractExpression:
            if isinstance(e, nodes.Integral) and isinstance(
                e.integration_domain, nodes.AbstractReferenceCell
            ):
                if product_rule:
                    return apply_quadrature(e, cast(tuple[_Rule, ...], points))

                return apply_quadrature(e, *cast(_Rule, points))

            return e

        return bottom_up(integral, sample)

    if not isinstance(integral, nodes.Integral):
        raise TypeError("expected a single Integral")

    cell = integral.integration_domain

    if weights is None:
        if not isinstance(points, tuple):
            raise TypeError("expected a tuple of factor rules")

        if not isinstance(cell, nodes.AbstractReferenceCell) or cell.factors == ():
            raise ValueError("factor rules require a reference product cell")

        rules = cast(tuple[_Rule, ...], points)
        if len(rules) != len(cell.factors):
            raise ValueError("supply one (points, weights) pair per reference factor")

        axes = derived_indices("uflx.product_quadrature", (integral,), len(rules))
        coordinates = []
        weights_at_point = []

        for factor, rule, q in zip(cell.factors, rules, axes, strict=True):
            if not isinstance(rule, tuple) or len(rule) != 2:
                raise ValueError("expected a (points, weights) pair for each factor")

            rows = _point_rows(rule[0], factor.dimension)
            coordinates.extend(rows[q, i] for i in range(factor.dimension))
            weights_at_point.append(_weight(rule[1], q, rows.value_shape[0]))

        mapping = domain_map(value_space((0,)), tensor(tuple(coordinates)), cell)
        samples = evaluate_at_points(integral.expression, mapping)

        return index_sum(reduce(multiply, weights_at_point) * samples, *axes)

    if isinstance(points, nodes.DomainMap):
        if points.target != cell:
            raise ValueError("point map target does not match the integration domain")

        if len(points.free_indices) != 1:
            raise ValueError("a quadrature point map requires one free row index")

        q, _ = points.free_indices[0]
        if q in dict(integral.free_indices):
            raise ValueError("the quadrature row index is already free in the integrand")

        mapping = points
    else:
        q = derived_index("uflx_basix.quadrature", integral)
        # With explicit weights, even a tuple of pairs is an array of points.
        mapping = _point_map(cell, cast(_Array, points), q)

    samples = evaluate_at_points(integral.expression, mapping)
    return weighted_sum(samples, weights, q)


def keeps_quadrature_point(node: nodes.AbstractExpression) -> bool:
    return (
        node.is_pointwise
        or (isinstance(node, nodes.Integral) and node.domain is not None)
        or isinstance(node, (nodes.Form, nodes.Gradient, nodes.Divergence, nodes.Curl))
        or (isinstance(node, nodes.PullBack) and isinstance(node.map, nodes.Mesh))
        or (
            isinstance(node, nodes.PullBack)
            and (isinstance(node.map, nodes.DomainMap) and node.map.is_cell)
            and isinstance(node.map.target, nodes.AbstractTopology)
        )
    )


def sampled_points(
    mapping: nodes.DomainMap,
) -> tuple[nodes.AbstractExpression, nodes.Index, nodes.AbstractReferenceCell] | None:
    """Identify the reference cell and row selected by evaluate_at_points."""
    if not (
        (isinstance(mapping, nodes.DomainMap) and not mapping.is_cell)
        and is_point_domain(mapping.source)
        and isinstance(mapping.target, nodes.AbstractReferenceCell)
    ):
        return None

    cell = mapping.target

    match mapping.parameterisation:
        case nodes.ComponentTensor(opened=(nodes.Indexed(points, (q, j)), (k,))) if (
            j == k
            and q != j
            and isinstance(q, nodes.Index)
            and points.domain is None
            and points.argument_spaces == ()
            and points.free_indices == ()
            and points.scalar_type == "real"
        ):
            return points, q, cell

        case _:
            return None


def sampled_grid(
    mapping: nodes.DomainMap,
) -> (
    tuple[tuple[nodes.Index, ...], tuple[nodes.AbstractExpression, ...], nodes.AbstractExpression]
    | None
):
    """Return the axes, point tables and source identifying a sampling grid.

    A dense rule is identified by its point table. A Cartesian product of
    factor rules is identified by its indexed coordinate tensor.
    """
    if (source := sampled_points(mapping)) is not None:
        points, q, _ = source
        return (q,), (points,), points

    if not (
        is_point_domain(mapping.source)
        and isinstance(mapping.target, nodes.AbstractReferenceCell)
        and isinstance(mapping.parameterisation, nodes.Tensor)
        and len(mapping.parameterisation.entries) > 1
    ):
        return None

    factors: dict[nodes.Index, nodes.AbstractExpression] = {}
    entries = mapping.parameterisation.entries
    start = 0

    for factor in mapping.target.factors:
        stop = start + factor.dimension

        match entries[start:stop]:
            case (nodes.Indexed(x, (nodes.Index() as q, 0)), *_) if (
                q not in factors
                and x.domain is None
                and x.argument_spaces == ()
                and x.free_indices == ()
                and x.value_shape[1:] == (factor.dimension,)
                and all(entries[start + j] == x[q, j] for j in range(1, factor.dimension))
            ):
                factors[q] = x

            case _:
                return None

        start = stop

    if start != len(entries):
        return None

    return tuple(factors), tuple(factors.values()), mapping.parameterisation


class _QuadratureOperands(NamedTuple):
    product: nodes.Product
    sample: nodes.Integral
    pullback: nodes.PullBack
    components: tuple[types.IndexEntry, ...]
    points: nodes.AbstractExpression
    cell: nodes.AbstractReferenceCell
    weights: nodes.AbstractExpression


def _quadrature_operands(
    node: nodes.AbstractExpression, bindings: Container[object]
) -> _QuadratureOperands | None:
    match node:
        case nodes.IndexSum(
            opened=(nodes.Product(nodes.Indexed(weights, (w,)), sample) as product, (q,))
        ) if w == q:
            if is_statically_empty_sum(node):
                return None

            components: tuple[types.IndexEntry, ...] = ()

            if isinstance(sample, nodes.Indexed):
                sample, components = sample.expression, sample.indices

            match sample:
                case nodes.Integral(
                    nodes.PullBack(_, nodes.DomainMap(is_cell=False) as mapping) as pullback,
                    domain,
                ) if is_point_domain(domain):
                    source = sampled_points(mapping)
                    if (
                        source is not None
                        and mapping.source == domain
                        and source[1] == q
                        and weights.domain is None
                        and weights.argument_spaces == ()
                        and weights.free_indices == ()
                        and weights.scalar_type == "real"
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
    node: nodes.AbstractExpression, bindings: Container[object] = ()
) -> (
    tuple[
        nodes.AbstractExpression,
        nodes.AbstractReferenceCell,
        nodes.AbstractExpression,
        nodes.AbstractExpression,
    ]
    | None
):
    """Read the weighted reference-point sum by its algebra, independently of index labels."""
    operands = _quadrature_operands(node, bindings)
    if operands is None:
        return None

    expr = operands.pullback.expression[operands.components]

    return expr, operands.cell, operands.points, operands.weights


def weighted_quadrature_sample(
    node: nodes.AbstractExpression, bindings: Container[object]
) -> nodes.AbstractExpression | None:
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
    assert isinstance(pullback.map, nodes.DomainMap) and not pullback.map.is_cell
    at_point = integral(pull_back(weighted, pullback.map), operands.sample.integration_domain)

    return at_point[operands.components]
