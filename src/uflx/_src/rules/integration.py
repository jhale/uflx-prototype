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
from typing import TYPE_CHECKING

from ..algorithms.traversal import map_values, resolve_requests
from ..arithmetic import multiply, total
from ..geometry import density
from ..meshes import cell_map
from ..nodes import (
    AbstractCoordinateDomain,
    CellMap,
    Coordinate,
    DomainMap,
    Integral,
    Mesh,
    PullBack,
    Zero,
)
from ..nodes.arguments import argument_pairs, map_argument
from ..nodes.domains import coordinate_dimension
from ..tensors import tensor
from ..typing import Argument
from .coordinates import coordinate_projection

if TYPE_CHECKING:
    from ..nodes.domains import SpatialDomain
    from ..nodes.expressions import AbstractExpression


def reference_integral(f: AbstractExpression, D: Mesh, cell_slot: int) -> Integral:
    """Express one local mesh cell's integral on its reference cell."""
    cell = cell_map(D, cell_slot)
    P = cell.source
    piece = DomainMap(P, cell.parameterisation, D.ambient_domain)
    g = PullBack(f, piece if f.domain == D.ambient_domain else cell)
    return Integral(multiply(g, density(cell)), P)


_Factor = CellMap | AbstractCoordinateDomain


def _charts(domain: SpatialDomain) -> Iterator[Argument[_Factor]]:
    """One chart per ordered choice of cells, preserving the product grouping."""
    match domain:
        case tuple():
            yield from product(*(_charts(d) for d in domain))
        case Mesh():
            yield from domain
        case AbstractCoordinateDomain():
            yield domain
        case _:
            raise ValueError("product factor requires a reference representation", domain)


def _source(chart: _Factor) -> AbstractCoordinateDomain:
    return chart.source if isinstance(chart, CellMap) else chart


def _product_piece(
    f: AbstractExpression, coordinate: Coordinate, charts: tuple[Argument[_Factor], ...]
) -> Integral:
    reference = tuple(map_argument(_source, chart) for chart in charts)
    position: list[AbstractExpression] = []
    weights: list[AbstractExpression] = []
    start = 0
    for chart, target in argument_pairs(charts, coordinate.domain):
        source = _source(chart)
        projection = coordinate_projection(reference, source, start)
        start += source.dimension
        if isinstance(chart, CellMap):
            value = PullBack(chart.parameterisation, projection)
            weights.append(PullBack(density(chart), projection))
        else:
            value = projection.parameterisation
        position.extend(value[j] for j in range(coordinate_dimension(target)))
    point = tensor(tuple(position)) if len(position) > 0 else Zero((0,), (), (), "real")

    def sample(
        read: Callable[[AbstractExpression], AbstractExpression], node: AbstractExpression
    ) -> AbstractExpression:
        # A domain-independent subexpression may itself bind a different integration point.
        if node.domain is None:
            return node
        if node == coordinate:
            return point
        if node.is_pointwise:
            return map_values(node, read)
        raise ValueError("product integrand requires a reference representation", node)

    return Integral(reduce(multiply, weights, resolve_requests(sample)(f)), reference)


def reference_product(
    f: AbstractExpression, domain: tuple[SpatialDomain, ...]
) -> AbstractExpression:
    """Pull a coordinate kernel and its measure back to a fixed product of cells."""
    coordinate = Coordinate(domain)
    return total(
        _product_piece(f, coordinate, charts) for charts in product(*(_charts(d) for d in domain))
    )
