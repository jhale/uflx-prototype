# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""I01. Mesh integrals as sums over reference cells."""

from __future__ import annotations

from collections.abc import Iterator
from functools import reduce
from itertools import product
from typing import TypeAlias

from .. import nodes, types
from ..algorithms.rewriting import top_down
from ..arithmetic import multiply, total
from ..calculus import coordinate, gradient, integral
from ..geometry import coordinate_ranges, density
from ..literals import zero
from ..maps import cell_coordinates, pull_back
from ..nodes.arguments import argument_leaves, map_argument
from ..nodes.domains import ambient_domain
from ..nodes.maps import Coordinates
from ..tensors import inverse, tensor
from .coordinates import coordinate_entries, coordinate_projection

_Factor: TypeAlias = Coordinates | nodes.CoordinateDomain | tuple["_Factor", ...]


def reference_integral(
    f: nodes.AbstractExpression,
    cell: nodes.Inclusion | Coordinates | tuple[_Factor, ...],
) -> nodes.AbstractExpression:
    """Express an integral on the reference cells of a map, a selection or a product."""
    if isinstance(cell, tuple):
        return _reference_product(f, cell)

    if isinstance(cell, Coordinates):
        return total(reference_integral(f, selection) for selection in cell)

    D = cell.target
    if not isinstance(D, nodes.Domain):
        raise TypeError("reference integration requires a physical cell")

    ambient = ambient_domain(D)
    if f.domain == ambient:
        value = pull_back(f, cell_coordinates(cell), source=cell.source)
    else:
        value = pull_back(f, cell)

    integrand = value * density(cell)
    return integral(integrand, cell.source)


def _source(cell: nodes.Inclusion | nodes.EuclideanSpace) -> nodes.CoordinateDomain:
    return cell.source if isinstance(cell, nodes.Inclusion) else cell


def _product_geometry(
    cells: tuple[types.Argument[nodes.Inclusion | nodes.EuclideanSpace], ...],
) -> tuple[
    tuple[types.SpatialDomain, ...], nodes.AbstractExpression, tuple[nodes.AbstractExpression, ...]
]:
    """Build the physical point and separate measure factors on a product cell."""
    reference = tuple(map_argument(_source, cell) for cell in cells)
    position: list[nodes.AbstractExpression] = []
    weights: list[nodes.AbstractExpression] = []
    x = coordinate(reference)
    spans = coordinate_ranges(argument_leaves(reference))

    for cell, span in zip(argument_leaves(cells), spans, strict=True):
        match cell:
            case nodes.Inclusion(target=nodes.Domain() as mesh):
                projection = coordinate_projection(reference, cell.source, span)
                value = pull_back(cell_coordinates(cell), projection)
                position.extend(coordinate_entries(value, mesh))
                weights.append(pull_back(density(cell), projection))
            case _:
                # Reference factors already occupy their packed coordinate range.
                position.extend(x[i] for i in span)

    point = tensor(tuple(position)) if len(position) > 0 else zero((0,), (), (), "real")
    return reference, point, tuple(weights)


def _sample_coordinates(
    f: nodes.AbstractExpression,
    coordinate: nodes.Coordinate,
    point: nodes.AbstractExpression,
    reference: tuple[types.SpatialDomain, ...],
) -> nodes.AbstractExpression:
    """Replace the product coordinate only within the current integration scope."""

    def sample(node: nodes.AbstractExpression) -> nodes.AbstractExpression | None:
        # A domain-independent subexpression may itself bind a different integration point.
        if node.domain is None:
            return node

        if node == coordinate:
            return point

        if isinstance(node, nodes.Gradient) and node.expression == coordinate:
            # On an embedded product the coordinate gradient projects onto its tangent space.
            J = gradient(point, reference)
            return J @ inverse(J)

        if node.is_pointwise:
            return None

        raise ValueError("product integrand requires a reference representation", node)

    return top_down(f, sample)


def _cell_choices(
    domain: _Factor,
) -> Iterator[types.Argument[nodes.Inclusion | nodes.EuclideanSpace]]:
    """Enumerate ordered cell choices without flattening nested or repeated factors."""
    match domain:
        case tuple():
            yield from product(*(_cell_choices(factor) for factor in domain))
        case Coordinates() | nodes.AbstractReferenceCell():
            yield from domain
        case nodes.EuclideanSpace():
            yield domain
        case _:
            raise TypeError("expected a field domain", domain)


def _target(cell: nodes.Inclusion | nodes.EuclideanSpace) -> nodes.Domain | nodes.CoordinateDomain:
    if isinstance(cell, nodes.Inclusion):
        if isinstance(cell.target, nodes.DisjointUnion):
            raise TypeError("expected a spatial domain")

        return cell.target

    return cell


def _reference_product(
    f: nodes.AbstractExpression,
    domain: tuple[_Factor, ...],
) -> nodes.AbstractExpression:
    """Pull a coordinate kernel and its measure back to a fixed product of cells."""
    pieces = []

    for cells in _cell_choices(domain):
        assert isinstance(cells, tuple)
        x = coordinate(tuple(map_argument(_target, cell) for cell in cells))
        reference, point, weights = _product_geometry(cells)
        value = _sample_coordinates(f, x, point, reference)
        pieces.append(integral(reduce(multiply, weights, value), reference))

    return total(pieces)
