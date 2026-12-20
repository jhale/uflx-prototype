# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Discover the Basix tables needed at a form's reference sampling points."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from uflx import calculus, nodes
from uflx.algorithms import argument_leaves, expression_operands, is_statically_empty_sum
from uflx_extensions.quadrature import (
    keeps_quadrature_point,
    sampled_grid,
    sampled_quadrature,
)

if TYPE_CHECKING:
    import numpy as np
    from basix.finite_element import FiniteElement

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


@dataclass(frozen=True, slots=True)
class _SamplingContext:
    point_source: nodes.AbstractExpression
    domain: nodes.AbstractDomain | nodes.AbstractTopology
    slot: int = 0
    order: int = 0


def basis_table_requests(
    expression: nodes.AbstractExpression, *, include_product_factors: bool = True
) -> tuple[BasisTable, ...]:
    """Return the optional basis-table inputs of a reference-cell form in traversal order.

    Each request identifies the source of the points, a native Basix element
    and the highest reference derivative needed there. Cartesian grids use
    the indexed coordinate tensor as the source, preserving the axis order.
    Disable include_product_factors for consumers that cannot split a cell's
    coordinates into the point sets of its reference factors.
    """
    from ._layout import factor_leaves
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
            if node.domain is not None and context is not None:
                pending.append((expr, context))
            pending.extend(
                ((weights, None), (points, None), (expr, _SamplingContext(points, cell)))
            )
            continue

        match node:
            case nodes.PullBack(expr, nodes.DomainMap() as mapping):
                if context is not None and context.domain == mapping.source:
                    if (
                        include_product_factors
                        and isinstance(mapping.source, nodes.AbstractReferenceCell)
                        and mapping.target == mapping.source.factors
                        and mapping.parameterisation == calculus.coordinate(mapping.source)
                    ):
                        # A product chart groups the same coordinates into factor domains.
                        for factor in mapping.source.factors:
                            pending.append((expr, replace(context, domain=factor)))
                        continue
                    pending.append((mapping.parameterisation, context))
                    context = None
                pending.append((expr, context if isinstance(expr.domain, tuple) else None))
                if (source := sampled_grid(mapping)) is not None:
                    _, _, points = source
                    pending.extend(
                        ((points, None), (expr, _SamplingContext(points, mapping.target)))
                    )
                continue

            case nodes.Integral(expr, nodes.AbstractReferenceCell() as cell):
                if node.domain is not None and context is not None:
                    # The integral keeps the outer factor's point while sampling this one.
                    pending.append((expr, context))
                context = _SamplingContext(node, cell)
            case nodes.Integral():
                if node.domain is None or (context and context.domain == node.integration_domain):
                    context = None

            case _ if context is None:
                pass  # Keep looking for nested integrals and sampling maps.

            case nodes.Function() | nodes.ReferenceValue():
                if isinstance(node.space, nodes.TensorProductSpace):
                    spaces = (f for f in factor_leaves(node.space) if f.domain == context.domain)
                elif node.domain != context.domain:
                    continue
                elif include_product_factors and isinstance(node.space, nodes.MappedSpace):
                    spaces = factor_leaves(node.space.reference_space)
                else:
                    spaces = (node.space,)
                for factor in spaces:
                    if (space := as_basix_space(factor)) is not None:
                        # Only topology spaces follow the parent cell slot. Each
                        # reference factor carries its own single cell element.
                        slot = (
                            context.slot if isinstance(space.domain, nodes.AbstractTopology) else 0
                        )
                        key = (context.point_source, space.element_data[slot])
                        orders[key] = max(context.order, orders.get(key, 0))
                continue

            case BasixBasis(space, slot):
                if node.domain == context.domain and slot == context.slot:
                    key = (context.point_source, space.element_data[slot])
                    orders[key] = max(context.order, orders.get(key, 0))
                continue

            case _ if not keeps_quadrature_point(node):
                context = None

            case nodes.PullBack(_, mapping):
                context = (
                    replace(context, domain=mapping.target, slot=mapping.cell_slot)
                    if mapping.source == context.domain
                    else None
                )

            case nodes.Gradient() | nodes.Divergence() | nodes.Curl() if (
                context.domain in argument_leaves(node.domain)
            ):
                context = replace(context, order=context.order + 1)

        pending.extend((child, context) for child in reversed(expression_operands(node)))

    return tuple(
        BasisTable(point_source, data, order) for (point_source, data), order in orders.items()
    )
