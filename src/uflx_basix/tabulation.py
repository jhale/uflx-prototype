# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Discover and evaluate Basix tables at a form's reference sampling points."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import numpy as np
from numpy import asarray, ascontiguousarray

from uflx import calculus, nodes
from uflx._src.extension import (
    argument_leaves,
    is_statically_empty_sum,
    value_operands,
    walk_graph,
)
from uflx_extensions.quadrature import (
    keeps_quadrature_point,
    sampled_grid,
)

if TYPE_CHECKING:
    from basix.finite_element import FiniteElement
    from numpy.typing import NDArray

    from ._elements import BuiltinElement, CustomElement


@dataclass(frozen=True, slots=True)
class BasisTable:
    """A Basix tabulation for an explicit points operand or an integral with a runtime rule."""

    point_source: nodes.AbstractExpression
    _element_data: BuiltinElement | CustomElement
    order: int

    @property
    def element(self) -> FiniteElement[np.float32] | FiniteElement[np.float64]:
        return self._element_data.native

    def elements_with_factors(
        self,
    ) -> tuple[FiniteElement[np.float32] | FiniteElement[np.float64], ...]:
        """Include spatial factors when planning tables for a split basis."""
        return (self.element, *(f.native for f in self._element_data.tensor_factors))


def _product_cell(mapping: nodes.DomainMap) -> nodes.AbstractReferenceCell | None:
    """A product map groups the same coordinates into factor domains."""
    if (
        isinstance(mapping.source, nodes.AbstractReferenceCell)
        and mapping.target == mapping.source.factors
        and mapping.expression == calculus.coordinate(mapping.source)
    ):
        return mapping.source

    return None


def _projection_axis(mapping: nodes.DomainMap) -> int | None:
    """Recognise the contiguous reference coordinates of one spatial factor."""
    source = mapping.source
    factors = source.factors if isinstance(source, nodes.AbstractReferenceCell) else source
    if not isinstance(factors, tuple) or not isinstance(mapping.expression, nodes.Tensor):
        return None

    entries = mapping.expression.entries

    match entries:
        case (nodes.Indexed(nodes.Coordinate(domain) as x, (int(start),)), *_) if domain == source:
            offset = 0
            for axis, factor in enumerate(factors):
                if not isinstance(factor, nodes.AbstractReferenceCell):
                    return None

                if offset == start and factor == mapping.target:
                    expected = tuple(x[start + j] for j in range(factor.dimension))
                    return axis if entries == expected else None

                offset += factor.dimension

        case _:
            pass

    return None


# A grid consists of its point source and the inclusion selecting the active cell.
_Grid = tuple[nodes.AbstractExpression, nodes.Inclusion]
_Request = tuple[nodes.AbstractExpression, _Grid | None, int]


def _outside(node: nodes.AbstractExpression) -> _Request:
    return node, None, 0


def _field_elements(
    node: nodes.Function | nodes.ReferenceValue, cell: nodes.Inclusion, split: bool
) -> tuple[BuiltinElement | CustomElement, ...]:
    """Identify native elements of a field before expansion into basis functions."""
    from ._layout import factor_leaves
    from .spaces import _descriptors, element_and_value

    space = node.coefficient_space if isinstance(node, nodes.ReferenceValue) else node.space
    if space is None:
        return ()

    if isinstance(space, nodes.TensorProductSpace):
        factors = (f for f in factor_leaves(space) if f.domain == cell.target)
    elif node.domain != cell.target:
        return ()
    elif split and isinstance(space, nodes.MappedSpace):
        factors = factor_leaves(space.reference_space)
    else:
        factors = (space if isinstance(space, nodes.AbstractSpace) else space.reference_space,)

    elements = []
    for factor in factors:
        base, _ = element_and_value(factor)
        if base is not None:
            slot = cell.slot if isinstance(base.domain, nodes.DisjointUnion) else 0
            elements.append(_descriptors(base)[slot])

    return tuple(elements)


def basis_table_requests(
    expression: nodes.AbstractExpression,
    *,
    include_product_factors: bool = True,
    bases: Mapping[nodes.Function, FiniteElement] | None = None,
    map_points: Callable[[nodes.DomainMap, nodes.AbstractExpression], nodes.AbstractExpression]
    | None = None,
) -> tuple[BasisTable, ...]:
    """Return the optional basis-table inputs of a reference-cell form in traversal order.

    Each request identifies the source of the points, a native Basix element
    and the highest reference derivative needed there. Cartesian grids use
    the indexed coordinate tensor as the source, preserving the axis order.
    Disable include_product_factors for consumers that cannot split a cell's
    coordinates into the point sets of its reference factors.
    Supply map_points to follow fixed reference inclusions at dense points.
    """
    from ._elements import element_data
    from .spaces import _basis_data

    def mapped(
        body: nodes.AbstractExpression, mapping: nodes.DomainMap, grid: _Grid | None, order: int
    ) -> Sequence[_Request]:
        source, target = mapping.source, mapping.target
        if isinstance(target, nodes.AbstractReferenceCell) and (sample := sampled_grid(mapping)):
            # A nested point evaluation has its own grid. In a product the
            # remaining factors still depend on the outer quadrature point.
            points = sample[2]
            requests: list[_Request] = [(body, (points, target[0]), 0), _outside(points)]
            if grid is not None and isinstance(body.domain, tuple):
                requests.append((body, grid, order))

            return requests

        if grid is None:
            return (_outside(body),)

        points, cell = grid
        if (
            include_product_factors
            and isinstance(target, nodes.AbstractReferenceCell)
            and _projection_axis(mapping) is not None
            and (source == cell.target or (isinstance(source, tuple) and target == cell.target))
        ):
            return ((body, (points, target[0]), order),)

        if source != cell.target:
            return ((body, grid, order),) if isinstance(body.domain, tuple) else (_outside(body),)

        if include_product_factors and (K := _product_cell(mapping)) is not None:
            return tuple((body, (points, k[0]), order) for k in reversed(K.factors))

        if (
            map_points is not None
            and isinstance(source, nodes.AbstractReferenceCell)
            and isinstance(target, nodes.AbstractReferenceCell)
        ):
            return ((body, (map_points(mapping, points), target[0]), order),)

        return _outside(body), (mapping.expression, grid, order)

    def children(request: _Request) -> Sequence[_Request]:
        node, grid, order = request
        if is_statically_empty_sum(node):
            return ()

        match node:
            case nodes.Integral(body, nodes.AbstractReferenceCell() as K):
                integral = (body, (node, K[0]), 0)
                if grid is not None and node.domain is not None:
                    return integral, (body, grid, order)

                return (integral,)

            case nodes.Integral(body, domain):
                if node.domain is None or grid is None or domain == grid[1].target:
                    return (_outside(body),)

            case nodes.PullBack(body, nodes.DomainMap() as mapping):
                return mapped(body, mapping, grid, order)

            case _ if grid is None or not keeps_quadrature_point(node):
                return tuple(map(_outside, value_operands(node)))

            case nodes.PullBack(body, nodes.Inclusion() as inclusion):
                points, cell = grid
                if cell.target == inclusion.source:
                    return ((body, (points, inclusion), order),)

                return (_outside(body),)

            case nodes.Gradient() | nodes.Divergence() | nodes.Curl():
                if grid[1].target in argument_leaves(node.domain):
                    return ((node.expression, grid, order + 1),)

        return tuple((child, grid, order) for child in value_operands(node))

    orders: dict[tuple[nodes.AbstractExpression, BuiltinElement | CustomElement], int] = {}
    for node, grid, order in walk_graph((_outside(expression),), children):
        if grid is None:
            continue

        points, cell = grid
        match node:
            case nodes.Function() if (
                data := _basis_data(node)
            ) is not None and node.domain == cell.target:
                elements = (data,)
            case nodes.Function() if (
                bases is not None and node in bases and node.domain == cell.target
            ):
                elements = (element_data(bases[node]),)
            case nodes.Function() | nodes.ReferenceValue():
                elements = _field_elements(node, cell, include_product_factors)
            case _:
                continue

        for element in elements:
            key = (points, element)
            orders[key] = max(order, orders.get(key, 0))

    return tuple(BasisTable(points, data, order) for (points, data), order in orders.items())


def tabulate_grid(
    element: FiniteElement[np.float32] | FiniteElement[np.float64],
    order: int,
    grids: tuple[NDArray[np.float64], ...],
    axis: int | None = None,
) -> NDArray[np.float64]:
    """Tabulate a cell or one spatial factor, retaining all point axes.

    One array gives a dense point set. Multiple arrays give a Cartesian
    product of factor rules. An axis selects a factor in a product grid,
    or its first coordinate column in a dense point set.
    """
    if len(grids) == 1:
        (points,) = grids
        if axis is not None:
            points = points[..., axis : axis + element.points.shape[1]]
    elif axis is not None:
        points = grids[axis]
    else:
        indices = np.meshgrid(*(np.arange(len(g)) for g in grids), indexing="ij")
        points = np.concatenate([g[i] for g, i in zip(grids, indices, strict=True)], axis=-1)

    flat = points.reshape(-1, cast(int, points.shape[-1]))
    native = cast("FiniteElement[np.float32 | np.float64]", element)
    values = native.tabulate(order, asarray(flat, dtype=native.points.dtype))

    return ascontiguousarray(values, dtype=np.float64).reshape(
        len(values), *points.shape[:-1], element.dim, element.value_size
    )
