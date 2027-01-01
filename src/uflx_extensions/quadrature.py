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
    is_point_domain,
    is_statically_empty_sum,
    multilinear_body,
)
from uflx.algorithms import bottom_up
from uflx.arithmetic import multiply
from uflx.calculus import evaluate_at
from uflx.forms import apply, operator, variable
from uflx.geometry import ambient_dimension
from uflx.passes import expand_applications
from uflx.spaces import euclidean_space
from uflx.tensors import component_tensor, index_sum, tensor

from .literals import as_real_array

_Array: TypeAlias = nodes.AbstractExpression | ArrayLike


def _point_rows(points: _Array, dimension: int) -> nodes.AbstractExpression:
    rows = as_real_array(points)
    if len(rows.value_shape) != 2 or rows.value_shape[1] != dimension:
        raise ValueError("expected points of shape (n, dimension)")

    return rows


def evaluate_at_points(
    expression: nodes.AbstractExpression, points: _Array, q: nodes.Index
) -> nodes.AbstractExpression:
    """Sample a field at the points in the rows of an array."""
    if not isinstance(q, nodes.Index):
        raise TypeError("expected an index for the point rows")

    if expression.domain is None:
        raise ValueError("point evaluation needs a field")

    rows = _point_rows(points, ambient_dimension(expression.domain))
    return evaluate_at(expression, rows[q])


def _weight(weights: _Array, q: nodes.Index, n: types.Extent) -> nodes.AbstractExpression:
    w = as_real_array(weights)
    if w.value_shape != (n,):
        raise ValueError("expected weights of shape (n,) matching the samples' point index")

    return w[q]


def _integrand_space(Q: nodes.LinearMapSpace | nodes.Operator) -> nodes.AbstractSpace:
    """Read the scalar field space shared by a dual space and its functionals."""
    if isinstance(Q, nodes.LinearMapSpace) and Q.target != euclidean_space():
        raise ValueError("expected a functional on real scalar fields with real scalar output")

    match Q.argument_spaces:
        case (
            nodes.AbstractSpace(argument_spaces=(), value_shape=(), scalar_type="real") as W,
        ) if W.domain is not None:
            return W
        case _:
            raise ValueError("expected a space of real scalar fields")


def discrete_integral(
    W_star: nodes.LinearMapSpace,
    *rule: tuple[_Array, _Array],
) -> nodes.Operator:
    """Return the linear form taking g to the weighted sum of its point values.

    W_star is the dual of the real scalar field space containing g.

    Supply the rule as one (points, weights) pair for dense quadrature,
    or one pair per factor in product order for independent summation indices.
    """
    if not isinstance(W_star, nodes.LinearMapSpace):
        raise TypeError("expected the dual space of the integrands")

    W = _integrand_space(W_star)
    domain = W.domain
    if not isinstance(domain, nodes.AbstractReferenceCell | nodes.Domain):
        raise TypeError("expected a named domain or reference cell")

    if rule == () or any(not isinstance(pair, tuple) or len(pair) != 2 for pair in rule):
        raise TypeError("expected one or more (points, weights) pairs")

    if len(rule) == 1:
        rows, w = rule[0]
        q = derived_index("uflx.quadrature", domain)
        table = _point_rows(rows, ambient_dimension(domain))
        point = table[q]

        axes = (q,)
        weight = _weight(w, q, table.value_shape[0])
    else:
        if not isinstance(domain, nodes.AbstractReferenceCell) or domain.factors == ():
            raise ValueError("factor rules require a reference product cell")

        if len(rule) != len(domain.factors):
            raise ValueError("supply one (points, weights) pair per reference factor")

        axes = derived_indices("uflx.product_quadrature", (domain,), len(rule))
        coordinates = []
        weights = []

        for factor, (rows, w), q in zip(domain.factors, rule, axes, strict=True):
            table = _point_rows(rows, factor.dimension)
            coordinates.extend(table[q, i] for i in range(factor.dimension))
            weights.append(_weight(w, q, table.value_shape[0]))

        point = tensor(tuple(coordinates))
        weight = reduce(multiply, weights)

    g = variable(("quadrature", domain, point, weight), W)
    return operator(index_sum(weight * evaluate_at(g, point), *axes), g)


@overload
def apply_quadrature(a: nodes.Operator, Q: nodes.Operator | nodes.Variable) -> nodes.Operator: ...


@overload
def apply_quadrature(
    a: nodes.Integral, Q: nodes.Operator | nodes.Variable
) -> nodes.AbstractExpression: ...


def apply_quadrature(
    a: nodes.Integral | nodes.Operator, Q: nodes.Operator | nodes.Variable
) -> nodes.AbstractExpression:
    """Apply the same integration functional to every integral in a.

    An explicit linear form supplies the samples immediately. A symbolic
    dual variable leaves the choice of functional open. Its input domain
    must coincide with the integration domain even for constant integrands.
    The scalar functional acts componentwise on vector and tensor integrands.
    Integrals over singleton domains represent point evaluations and stay intact.
    """
    if not isinstance(a, nodes.Integral | nodes.Operator):
        raise TypeError("expected a single Integral or an Operator")

    match Q:
        case nodes.Variable(space=nodes.LinearMapSpace() as W_star):
            domain = _integrand_space(W_star).domain
        case nodes.Operator(
            arity=1, domain=None, free_indices=(), value_shape=(), scalar_type="real"
        ):
            domain = _integrand_space(Q).domain
            body = multilinear_body(Q)
            if body is not Q.opened.body:
                Q = operator(body, *Q.opened.arguments)

        case nodes.Operator():
            raise ValueError("expected a real scalar functional with one field argument")
        case _:
            raise TypeError("expected a UFLx operator or a symbolic dual variable")

    def sample(e: nodes.AbstractExpression) -> nodes.AbstractExpression:
        if not isinstance(e, nodes.Integral) or is_point_domain(e.integration_domain):
            return e

        if e.integration_domain != domain:
            raise ValueError("functional does not match the integration domain")

        axes = derived_indices("uflx.integrand", (e, Q), len(e.value_shape))
        value = expand_applications(apply(Q, e.expression[axes]))
        return component_tensor(value, *axes)

    return bottom_up(a, sample)


def keeps_quadrature_point(node: nodes.AbstractExpression) -> bool:
    return (
        node.is_pointwise
        or (isinstance(node, nodes.Integral) and node.domain is not None)
        or isinstance(node, (nodes.Operator, nodes.Gradient, nodes.Divergence, nodes.Curl))
        or (isinstance(node, nodes.PullBack) and isinstance(node.map, nodes.Domain))
        or (
            isinstance(node, nodes.PullBack)
            and isinstance(node.map, nodes.Inclusion)
            and isinstance(node.map.target, nodes.AbstractReferenceCell | nodes.DisjointUnion)
        )
    )


def sampled_points(
    sample: nodes.Application,
) -> tuple[nodes.AbstractExpression, nodes.Index, nodes.AbstractReferenceCell] | None:
    """Identify a dense reference-cell sample by its row index."""
    cell = sample.operator.domain
    if not isinstance(cell, nodes.AbstractReferenceCell):
        return None

    match sample.point:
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
    sample: nodes.Application,
) -> (
    tuple[tuple[nodes.Index, ...], tuple[nodes.AbstractExpression, ...], nodes.AbstractExpression]
    | None
):
    """Return the axes, point tables and source identifying a sampling grid.

    A dense rule is identified by its point table. A Cartesian product of
    factor rules is identified by its indexed coordinate tensor.
    """
    if (source := sampled_points(sample)) is not None:
        points, q, _ = source
        return (q,), (points,), points

    cell = sample.operator.domain
    point = sample.point
    if not isinstance(cell, nodes.AbstractReferenceCell) or not isinstance(point, nodes.Tensor):
        return None

    factors: dict[nodes.Index, nodes.AbstractExpression] = {}
    entries = point.entries
    start = 0

    for factor in cell.factors:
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

    return tuple(factors), tuple(factors.values()), point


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

            if isinstance(sample, nodes.Application) and sample not in bindings:
                source = sampled_points(sample)
                if (
                    source is not None
                    and source[1] == q
                    and weights.domain is None
                    and weights.argument_spaces == ()
                    and weights.free_indices == ()
                    and weights.scalar_type == "real"
                ):
                    points, _, cell = source
                    return sample.operator[components], cell, points, weights

            return None
        case _:
            return None
