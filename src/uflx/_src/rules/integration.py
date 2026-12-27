# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""I01. Mesh integrals as sums over reference cells."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from functools import reduce
from itertools import product

from .. import nodes, types
from ..algorithms.reconstruction import map_values
from ..algorithms.scheduler import resolve_requests
from ..algorithms.traversal import tensor_requests
from ..arithmetic import multiply, total
from ..calculus import coordinate, integral
from ..geometry import density
from ..literals import zero
from ..maps import domain_map, pull_back
from ..nodes.arguments import argument_pairs, map_argument
from ..nodes.domains import ambient_dimension
from ..tensors import tensor
from .coordinates import coordinate_entries, coordinate_projection


def reference_integral(f: nodes.AbstractExpression, cell: nodes.CellMap) -> nodes.Integral:
    """Express one local mesh cell's integral on its reference cell."""
    D = cell.target
    if not isinstance(D, nodes.Mesh):
        raise TypeError("reference integration requires a physical cell")

    mapping = (
        domain_map(cell.source, cell.parameterisation, D.ambient_domain)
        if f.domain == D.ambient_domain
        else cell
    )

    integrand = pull_back(f, mapping) * density(cell)
    return integral(integrand, cell.source)


def _charts(
    domain: types.SpatialDomain,
) -> Iterator[types.Argument[nodes.CellMap | nodes.CoordinateDomain]]:
    """One chart per ordered choice of cells, preserving the product grouping."""
    match domain:
        case tuple():
            yield from product(*(_charts(d) for d in domain))
        case nodes.Mesh():
            yield from domain
        case nodes.ValueSpace() | nodes.AbstractReferenceCell():
            yield domain
        case _:
            raise ValueError("product factor requires a reference representation", domain)


def _source(
    chart: nodes.CellMap | nodes.CoordinateDomain,
) -> nodes.CoordinateDomain:
    return chart.source if isinstance(chart, nodes.CellMap) else chart


def _product_piece(
    f: nodes.AbstractExpression,
    coordinate: nodes.Coordinate,
    charts: tuple[types.Argument[nodes.CellMap | nodes.CoordinateDomain], ...],
) -> nodes.Integral:
    reference = tuple(map_argument(_source, chart) for chart in charts)
    position: list[nodes.AbstractExpression] = []
    weights: list[nodes.AbstractExpression] = []
    start = 0

    for chart, target in argument_pairs(charts, coordinate.domain):
        source = _source(chart)
        projection = coordinate_projection(reference, source, start)
        start += ambient_dimension(source)

        if isinstance(chart, nodes.CellMap):
            value = pull_back(chart.parameterisation, projection)
            weights.append(pull_back(density(chart), projection))
        else:
            value = projection.parameterisation

        position.extend(coordinate_entries(value, target))

    point = tensor(tuple(position)) if len(position) > 0 else zero((0,), (), (), "real")

    def sample(
        read: Callable[[nodes.AbstractExpression], nodes.AbstractExpression],
        node: nodes.AbstractExpression,
    ) -> nodes.AbstractExpression:
        # A domain-independent subexpression may itself bind a different integration point.
        if node.domain is None:
            return node

        if node == coordinate:
            return point

        if node.is_pointwise:
            return map_values(node, read)

        raise ValueError("product integrand requires a reference representation", node)

    return integral(
        reduce(multiply, weights, resolve_requests(sample, batch=tensor_requests)(f)), reference
    )


def reference_product(
    f: nodes.AbstractExpression, domain: tuple[types.SpatialDomain, ...]
) -> nodes.AbstractExpression:
    """Pull a coordinate kernel and its measure back to a fixed product of cells."""
    point = coordinate(domain)
    return total(
        _product_piece(f, point, charts) for charts in product(*(_charts(d) for d in domain))
    )
