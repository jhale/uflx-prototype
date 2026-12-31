# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

"""Integration functionals, point evaluation and reference-cell quadrature."""

from collections.abc import Container
from functools import reduce
from typing import TypeAlias, overload

from numpy.typing import ArrayLike

from uflx import nodes, types
from uflx._src.extension import (
    derived_index,
    derived_indices,
    expand_application,
    integrand_space,
    is_point_domain,
    is_statically_empty_sum,
    multilinear_body,
)
from uflx.algorithms import bottom_up
from uflx.arithmetic import multiply
from uflx.calculus import evaluate_at
from uflx.forms import form, function, partial, value_space
from uflx.geometry import ambient_dimension, domain_map
from uflx.tensors import component_tensor, index_sum, tensor

from .literals import as_real_array

_Array: TypeAlias = nodes.AbstractExpression | ArrayLike


def _point_rows(points: _Array, dimension: int) -> nodes.AbstractExpression:
    rows = as_real_array(points)
    if len(rows.value_shape) != 2 or rows.value_shape[1] != dimension:
        raise ValueError("expected points of shape (n, dimension)")

    return rows


def _point_map(
    domain: nodes.AbstractReferenceCell | nodes.Domain, points: _Array, q: nodes.Index
) -> nodes.DomainMap:
    if not isinstance(q, nodes.Index):
        raise TypeError("expected an index for the point rows")

    rows = _point_rows(points, ambient_dimension(domain))
    return domain_map(value_space((0,)), rows[q], domain)


def evaluate_at_points(
    expression: nodes.AbstractExpression,
    points: nodes.DomainMap | _Array,
    q: nodes.Index | None = None,
) -> nodes.Partial:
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

        if not isinstance(expression.domain, nodes.AbstractReferenceCell):
            raise ValueError("point evaluation needs a reference cell")

        mapping = _point_map(expression.domain, points, q)

    return evaluate_at(expression, mapping)


def _weight(weights: _Array, q: nodes.Index, n: types.Extent) -> nodes.AbstractExpression:
    w = as_real_array(weights)
    if w.value_shape != (n,):
        raise ValueError("expected weights of shape (n,) matching the samples' point index")

    return w[q]


def discrete_integral(
    W_star: nodes.DualSpace,
    *data: tuple[_Array | nodes.DomainMap, _Array],
) -> nodes.Form:
    """Return the linear form taking g to the weighted sum of its point values.

    W_star is the dual of the real scalar field space containing g.

    A single pair gives a dense rule, even on a product cell. Pass separate
    pairs in factor order to retain independent summation indices. The points
    may also be a map from the singleton domain indexed by one row index.
    """
    if not isinstance(W_star, nodes.DualSpace):
        raise TypeError("expected the dual space of the integrands")

    W = integrand_space(W_star)
    domain = W.domain
    if not isinstance(domain, nodes.AbstractReferenceCell | nodes.Domain):
        raise TypeError("expected a named domain or reference cell")

    if data == () or any(not isinstance(pair, tuple) or len(pair) != 2 for pair in data):
        raise TypeError("expected one or more (points, weights) pairs")

    if len(data) == 1:
        rows, w = data[0]
        if isinstance(rows, nodes.DomainMap):
            if rows.target != domain:
                raise ValueError("point map target does not match the integration domain")

            mapping = rows
        else:
            mapping = _point_map(domain, rows, derived_index("uflx.quadrature", domain))

        if len(mapping.free_indices) != 1:
            raise ValueError("a quadrature point map requires one free row index")

        ((q, n),) = mapping.free_indices
        axes = (q,)
        weight = _weight(w, q, n)
    else:
        if not isinstance(domain, nodes.AbstractReferenceCell) or domain.factors == ():
            raise ValueError("factor rules require a reference product cell")

        if len(data) != len(domain.factors):
            raise ValueError("supply one (points, weights) pair per reference factor")

        axes = derived_indices("uflx.product_quadrature", (domain,), len(data))
        coordinates = []
        weights = []

        for factor, (rows, w), q in zip(domain.factors, data, axes, strict=True):
            if isinstance(rows, nodes.DomainMap):
                raise TypeError("provide a coordinate array for each factor")

            table = _point_rows(rows, factor.dimension)
            coordinates.extend(table[q, i] for i in range(factor.dimension))
            weights.append(_weight(w, q, table.value_shape[0]))

        mapping = domain_map(value_space((0,)), tensor(tuple(coordinates)), domain)
        weight = reduce(multiply, weights)

    g = function(W, ("quadrature", mapping, weight))
    return form(index_sum(weight * evaluate_at(g, mapping), *axes), g)


@overload
def apply_quadrature(a: nodes.Form, Q: nodes.Form | nodes.Function) -> nodes.Form: ...


@overload
def apply_quadrature(
    a: nodes.AbstractExpression, Q: nodes.Form | nodes.Function
) -> nodes.AbstractExpression: ...


def apply_quadrature(
    a: nodes.AbstractExpression, Q: nodes.Form | nodes.Function
) -> nodes.AbstractExpression:
    """Apply the same integration functional to every integral in a.

    An explicit linear form supplies the samples immediately. A symbolic
    dual function leaves the choice of functional open. Scalar integrals
    must share its integrand space, even for constant integrands.
    The scalar functional acts componentwise on vector and tensor integrands.
    Integrals over singleton domains represent point evaluations and stay intact.
    """
    if not (
        isinstance(a, nodes.Form)
        or (isinstance(a, nodes.Partial) and isinstance(a.form, nodes.Integral))
    ):
        raise TypeError("expected a single Integral application or a Form")

    match Q:
        case nodes.Function(space=nodes.DualSpace() as W_star):
            W = integrand_space(W_star)
        case nodes.Form(arity=1, domain=None, free_indices=(), value_shape=(), scalar_type="real"):
            W = integrand_space(Q)
            body = multilinear_body(Q)
            if body is not Q.opened.body:
                Q = form(body, *Q.opened.arguments)

        case nodes.Form():
            raise ValueError("expected a real scalar functional with one field argument")
        case _:
            raise TypeError("expected a UFLx form or a symbolic dual function")

    def sample(e: nodes.AbstractExpression) -> nodes.AbstractExpression:
        if not isinstance(e, nodes.Partial) or not isinstance(e.form, nodes.Integral):
            return e

        I = e.form
        if is_point_domain(I.integration_domain):
            return e

        if I.integration_domain != W.domain or I.domain is not None:
            raise ValueError("functional does not match the integration domain")

        (field,) = e.arguments
        assert isinstance(field, nodes.AbstractExpression)

        if I.value_shape == ():
            if I.integrands != W:
                raise ValueError("functional and integral have different argument spaces")

            return expand_application(partial(Q, field))

        axes = derived_indices("uflx.integrand", (e, Q), len(e.value_shape))
        value = expand_application(partial(Q, field[axes]))
        return component_tensor(value, *axes)

    return bottom_up(a, sample)


def keeps_quadrature_point(node: nodes.AbstractExpression) -> bool:
    return (
        node.is_pointwise
        or (
            isinstance(node, nodes.Partial)
            and isinstance(node.form, nodes.Integral)
            and node.domain is not None
        )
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
                case nodes.Partial(
                    nodes.Integral(_, domain),
                    (nodes.PullBack(_, nodes.DomainMap() as mapping) as pullback,),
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
