# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

"""Integration functionals, point evaluation and reference-cell quadrature."""

from collections.abc import Container
from functools import reduce
from typing import TypeAlias, cast, overload

from numpy.typing import ArrayLike

from uflx import nodes, types
from uflx._src.extension import (
    derived_index,
    derived_indices,
    expand_application,
    is_point_domain,
    is_statically_empty_sum,
)
from uflx.algorithms import bottom_up
from uflx.arithmetic import multiply
from uflx.calculus import evaluate_at
from uflx.forms import partial, value_space
from uflx.geometry import domain_map
from uflx.optimisation import check_multilinear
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
    """Sample with a map from the one-point domain into the field's domain.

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

    return evaluate_at(expression, mapping)


def _weight(weights: _Array, q: nodes.Index, n: types.Extent) -> nodes.AbstractExpression:
    w = as_real_array(weights)
    if w.value_shape != (n,):
        raise ValueError("expected weights of shape (n,) matching the samples' point index")

    return w[q]


@overload
def apply_quadrature(
    integral: nodes.Form, points: nodes.Form | _Rule | tuple[_Rule, ...]
) -> nodes.Form: ...


@overload
def apply_quadrature(
    integral: nodes.Integral,
    points: nodes.DomainMap | _Array,
    weights: _Array,
) -> nodes.AbstractExpression: ...


@overload
def apply_quadrature(
    integral: nodes.Integral, points: nodes.Form | tuple[_Rule, ...]
) -> nodes.AbstractExpression: ...


def apply_quadrature(
    integral: nodes.Integral | nodes.Form,
    points: nodes.DomainMap | _Array | _Rule | tuple[_Rule, ...],
    weights: _Array | None = None,
) -> nodes.AbstractExpression:
    """Apply an integration functional or a reference-cell rule to an integral or form.

    Use ``apply_quadrature(a, Q)`` for a linear form on scalar fields. Its
    argument space determines the domain, including for constant integrands.
    To choose different functionals for separate terms, use ordinary form slots.

    Use ``apply_quadrature(local, (points, weights))`` to sample each reference
    integral in a form while preserving its argument slots.

    A product rule can also be supplied as ``(rule_x, rule_y)``.
    Use ``apply_quadrature(a, points, weights)`` for a single rule. For a product
    cell, ``apply_quadrature(a, (rule_x, rule_y))`` takes (points, weights) pairs
    in cell factor order. Each factor contributes one independent index to the sum.
    """
    if not isinstance(integral, nodes.Integral | nodes.Form):
        raise TypeError("expected a single Integral or a Form")

    if weights is not None:
        if not isinstance(integral, nodes.Integral):
            raise TypeError("expected a single Integral with separate points and weights")

        domain = integral.integration_domain
        if isinstance(points, nodes.DomainMap):
            if points.target != domain:
                raise ValueError("point map target does not match the integration domain")

            mapping = points
        else:
            q = derived_index("uflx.quadrature", integral)
            mapping = _point_map(domain, cast(_Array, points), q)

        if len(mapping.free_indices) != 1:
            raise ValueError("a quadrature point map requires one free row index")

        ((q, n),) = mapping.free_indices
        if q in dict(integral.free_indices):
            raise ValueError("the quadrature row index is already free in the integrand")

        return index_sum(_weight(weights, q, n) * evaluate_at(integral.expression, mapping), q)

    pair = None
    if isinstance(points, nodes.Form):
        if (
            points.domain is not None
            or points.value_shape != ()
            or points.scalar_type != "real"
            or points.free_indices != ()
            or points.arity != 1
        ):
            raise ValueError("expected a real scalar integration functional")

        check_multilinear(points)
    elif not isinstance(points, tuple):
        raise TypeError("expected an integration functional or a tuple of quadrature data")
    elif isinstance(integral, nodes.Form) and not _factor_rules(cast(tuple[object, ...], points)):
        if len(points) != 2:
            raise ValueError("expected a (points, weights) pair for a form")

        pair = cast(_Rule, points)

    def sample(e: nodes.AbstractExpression) -> nodes.AbstractExpression:
        if not isinstance(e, nodes.Integral) or is_point_domain(e.integration_domain):
            return e

        if isinstance(points, nodes.Form):
            match points.argument_spaces:
                case (
                    nodes.AbstractSpace(
                        value_shape=(), scalar_type="real", argument_spaces=()
                    ) as W,
                ):
                    if W.domain != e.integration_domain:
                        raise ValueError("functional does not match the integration domain")
                case _:
                    raise ValueError("expected a functional on real scalar fields")

            return expand_application(partial(points, e.expression))

        if pair is not None:
            return apply_quadrature(e, *pair)

        return _product_sum(e, cast(tuple[_Rule, ...], points))

    if isinstance(integral, nodes.Form):
        return bottom_up(integral, sample)

    return sample(integral)


def _factor_rules(entries: tuple[object, ...]) -> bool:
    # A dense pair can itself contain tuples of two rows and two weights.
    return bool(entries) and all(
        isinstance(rule, tuple)
        and len(cast(tuple[object, ...], rule)) == 2
        and not isinstance(cast(tuple[object, ...], rule)[1], (int, float))
        for rule in entries
    )


def _product_sum(integral: nodes.Integral, rules: tuple[_Rule, ...]) -> nodes.AbstractExpression:
    cell = integral.integration_domain
    if not isinstance(cell, nodes.AbstractReferenceCell) or cell.factors == ():
        raise ValueError("factor rules require a reference product cell")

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


def keeps_quadrature_point(node: nodes.AbstractExpression) -> bool:
    return (
        node.is_pointwise
        or (isinstance(node, nodes.Integral) and node.domain is not None)
        or isinstance(node, (nodes.Form, nodes.Gradient, nodes.Divergence, nodes.Curl))
        or isinstance(node, nodes.ReferenceValue | nodes.PushForward)
        or (isinstance(node, nodes.PullBack) and isinstance(node.map, nodes.Chart))
        or (
            isinstance(node, nodes.PullBack)
            and isinstance(node.map, nodes.Inclusion)
            and isinstance(node.map.target, nodes.AbstractTopology)
        )
    )


def sampled_points(
    mapping: nodes.DomainMap,
) -> tuple[nodes.AbstractExpression, nodes.Index, nodes.AbstractReferenceCell] | None:
    """Identify the reference cell and row selected by evaluate_at_points."""
    if not (
        is_point_domain(mapping.source) and isinstance(mapping.target, nodes.AbstractReferenceCell)
    ):
        return None

    cell = mapping.target

    match mapping.expression:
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
        and isinstance(mapping.expression, nodes.Tensor)
        and len(mapping.expression.entries) > 1
    ):
        return None

    factors: dict[nodes.Index, nodes.AbstractExpression] = {}
    entries = mapping.expression.entries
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

    return tuple(factors), tuple(factors.values()), mapping.expression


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
    match node:
        case nodes.IndexSum(opened=(nodes.Product(nodes.Indexed(weights, (w,)), sample), (q,))) if (
            w == q
        ):
            if is_statically_empty_sum(node):
                return None

            components: tuple[types.IndexEntry, ...] = ()

            if isinstance(sample, nodes.Indexed):
                sample, components = sample.expression, sample.indices

            match sample:
                case nodes.Integral(
                    nodes.PullBack(_, nodes.DomainMap() as mapping) as pullback,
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
                        return pullback.expression[components], cell, points, weights

                case _:
                    return None

        case _:
            return None

    return None
