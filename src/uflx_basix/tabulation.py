# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Discover and evaluate Basix tables at a form's reference sampling points."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, cast

import numpy as np
from numpy import asarray, ascontiguousarray

from uflx import calculus, nodes, types
from uflx._src.extension import (
    argument_leaves,
    is_statically_empty_sum,
    value_operands,
)
from uflx_extensions.quadrature import (
    keeps_quadrature_point,
    sampled_grid,
    sampled_quadrature,
)

if TYPE_CHECKING:
    from basix.finite_element import FiniteElement
    from numpy.typing import NDArray

    from ._elements import BuiltinElement, CustomElement


@dataclass(frozen=True)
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


@dataclass(frozen=True, slots=True)
class _SamplingContext:
    point_source: nodes.AbstractExpression
    domain: nodes.Chart | types.CoordinateDomain | nodes.AbstractTopology
    slot: int = 0
    order: int = 0


def _product_chart(mapping: nodes.DomainMap) -> nodes.AbstractReferenceCell | None:
    """A product chart groups the same coordinates into factor domains."""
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


def basis_table_requests(
    expression: nodes.AbstractExpression,
    *,
    include_product_factors: bool = True,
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
    from ._layout import factor_leaves
    from .basis import BasixBasis
    from .spaces import element_and_value

    orders: dict[tuple[nodes.AbstractExpression, BuiltinElement | CustomElement], int] = {}

    # Outside an integral, locate integral nodes. Inside, follow only paths
    # known to keep the reference quadrature coordinate.
    pending: list[tuple[nodes.AbstractExpression, _SamplingContext | None]] = [(expression, None)]
    seen = set()

    def record_field(
        node: nodes.Function | nodes.ReferenceValue, context: _SamplingContext
    ) -> None:
        """Record the highest derivative needed for each active spatial factor."""
        space = node.coefficient_space if isinstance(node, nodes.ReferenceValue) else node.space
        if space is None:
            return

        if isinstance(space, nodes.TensorProductSpace):
            spaces = (f for f in factor_leaves(space) if f.domain == context.domain)
        elif node.domain != context.domain:
            return
        elif include_product_factors and isinstance(space, nodes.MappedSpace):
            spaces = factor_leaves(space.reference_space)
        else:
            field_space = space
            if not isinstance(field_space, nodes.AbstractSpace):
                field_space = field_space.reference_space

            spaces = (field_space,)

        for factor in spaces:
            if (space := element_and_value(factor)[0]) is not None:
                # Only topology spaces follow the parent cell slot. Each
                # reference factor carries its own single cell element.
                slot = 0 if isinstance(space.domain, nodes.AbstractReferenceCell) else context.slot
                key = (context.point_source, space.element_data[slot])
                orders[key] = max(context.order, orders.get(key, 0))

    def follow_map(
        expr: nodes.AbstractExpression, mapping: nodes.DomainMap, context: _SamplingContext | None
    ) -> None:
        """Follow factor projections, subentity inclusions and explicit sampling maps."""
        if (
            context is not None
            and include_product_factors
            and isinstance(mapping.target, nodes.AbstractReferenceCell)
            and _projection_axis(mapping) is not None
            and (
                context.domain == mapping.source
                or (isinstance(mapping.source, tuple) and context.domain == mapping.target)
            )
        ):
            pending.append((expr, replace(context, domain=mapping.target)))
            return

        if context is not None and context.domain == mapping.source:
            if include_product_factors and (cell := _product_chart(mapping)) is not None:
                for factor in cell.factors:
                    pending.append((expr, replace(context, domain=factor)))

                return

            if (
                map_points is not None
                and isinstance(mapping.source, nodes.AbstractReferenceCell)
                and isinstance(mapping.target, nodes.AbstractReferenceCell)
            ):
                points = map_points(mapping, context.point_source)
                pending.append((expr, replace(context, domain=mapping.target, point_source=points)))
                return

            pending.append((mapping.expression, context))
            context = None

        pending.append((expr, context if isinstance(expr.domain, tuple) else None))

        if (
            isinstance(mapping.target, nodes.AbstractReferenceCell)
            and (source := sampled_grid(mapping)) is not None
        ):
            _, _, points = source
            pending.extend(((points, None), (expr, _SamplingContext(points, mapping.target))))

    while len(pending) > 0:
        state = pending.pop()
        if state in seen:
            continue

        seen.add(state)

        node, context = state
        if is_statically_empty_sum(node):
            continue

        sampled = sampled_quadrature(node)
        if sampled is not None:
            expr, cell, points, weights = sampled
            if node.domain is not None and context is not None:
                pending.append((expr, context))

            pending.extend(
                ((weights, None), (points, None), (expr, _SamplingContext(points, cell)))
            )
            continue

        match node:
            case nodes.PullBack(expr, nodes.DomainMap() as mapping):
                follow_map(expr, mapping, context)
                continue

            case nodes.Partial(
                nodes.Integral(_, nodes.AbstractReferenceCell() as cell),
                (nodes.AbstractExpression() as expr,),
            ):
                if node.domain is not None and context is not None:
                    # The integral keeps the outer factor's point while sampling this one.
                    pending.append((expr, context))

                pending.append((expr, _SamplingContext(node, cell)))
                continue

            case nodes.Partial(nodes.Integral(_, region), (nodes.AbstractExpression() as expr,)):
                if node.domain is None or (context is not None and context.domain == region):
                    context = None

                pending.append((expr, context))
                continue

            case _:
                pass

        if context is not None:
            match node:
                case nodes.Function() | nodes.ReferenceValue():
                    record_field(node, context)
                    continue

                case BasixBasis(space, slot):
                    if node.domain == context.domain and slot == context.slot:
                        key = (context.point_source, space.element_data[slot])
                        orders[key] = max(context.order, orders.get(key, 0))

                    continue

                case _ if not keeps_quadrature_point(node):
                    context = None

                case nodes.PullBack(_, nodes.Inclusion() as mapping):
                    context = (
                        replace(context, domain=mapping.target, slot=mapping.slot)
                        if mapping.source == context.domain
                        else None
                    )

                case nodes.Gradient() | nodes.Divergence() | nodes.Curl() if (
                    context.domain in argument_leaves(node.domain)
                ):
                    context = replace(context, order=context.order + 1)

                case _:
                    pass

        pending.extend((child, context) for child in reversed(value_operands(node)))

    return tuple(
        BasisTable(point_source, data, order) for (point_source, data), order in orders.items()
    )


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
