# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Discover the Basix tables needed at a form's reference sampling points."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from uflx import nodes
from uflx.algorithms import expression_operands, is_statically_empty_sum
from uflx_extensions.quadrature import keeps_quadrature_point, sampled_points, sampled_quadrature

if TYPE_CHECKING:
    from basix.finite_element import FiniteElement

    from ._elements import BuiltinElement, CustomElement


@dataclass(frozen=True)
class BasisTable:
    """A Basix tabulation for an explicit points operand or an integral with a runtime rule."""

    point_source: nodes.AbstractExpression
    _element_data: BuiltinElement | CustomElement
    order: int

    @property
    def element(self) -> FiniteElement:
        return self._element_data.native


@dataclass(frozen=True, slots=True)
class _SamplingContext:
    point_source: nodes.AbstractExpression
    domain: nodes.AbstractDomain | nodes.AbstractTopology
    slot: int = 0
    order: int = 0


def basis_table_requests(expression):
    """Return the optional basis-table inputs of a reference-cell form in traversal order.

    Each request identifies the source of the points, a native Basix element
    and the highest reference derivative needed there.
    """
    from .basis import BasixBasis
    from .spaces import as_basix_space

    orders = {}
    # Outside an integral, locate integral nodes. Inside, follow only paths
    # known to keep the reference quadrature coordinate.
    pending = [(expression, None)]
    seen = set()
    while pending:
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
            pending.extend(
                ((weights, None), (points, None), (expr, _SamplingContext(points, cell)))
            )
            continue
        if isinstance(node, nodes.PullBack) and (source := sampled_points(node.map)) is not None:
            points, _, cell = source
            pending.extend(((points, None), (node.expression, _SamplingContext(points, cell))))
            continue
        if isinstance(node, nodes.Integral):
            domain = node.integration_domain
            context = (
                _SamplingContext(node, domain)
                if isinstance(domain, nodes.AbstractReferenceCell)
                else None
            )
        elif context is not None:
            if (
                isinstance(node, nodes.Function | nodes.ReferenceValue)
                and node.domain == context.domain
            ):
                space = as_basix_space(node.space)
                if space is not None:
                    key = (context.point_source, space.element_data[context.slot])
                    orders[key] = max(context.order, orders.get(key, 0))
                continue
            if isinstance(node, BasixBasis):
                if node.domain == context.domain and node.cell_slot == context.slot:
                    key = (context.point_source, node.space.element_data[context.slot])
                    orders[key] = max(context.order, orders.get(key, 0))
                continue
            if not keeps_quadrature_point(node) or (
                isinstance(node, nodes.PullBack) and node.map.reference_cell != context.domain
            ):
                # Still discover any independent, nested integrals.
                context = None
            elif isinstance(node, nodes.PullBack):
                context = replace(context, domain=node.map.parent, slot=node.map.cell_slot)
            elif (
                isinstance(node, (nodes.Gradient, nodes.Divergence, nodes.Curl))
                and node.domain == context.domain
            ):
                context = replace(context, order=context.order + 1)
        pending.extend((child, context) for child in reversed(expression_operands(node)))
    return tuple(
        BasisTable(point_source, data, order) for (point_source, data), order in orders.items()
    )
