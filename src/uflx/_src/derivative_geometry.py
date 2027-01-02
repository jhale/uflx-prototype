# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Prepare local parameter laws and geometry for forward and reverse differentiation."""

from __future__ import annotations

from . import nodes, types
from .algorithms.traversal import canonical_operands, walk_graph
from .binding.occurrence import occurs
from .nodes.arguments import argument_leaves
from .nodes.base import template
from .nodes.structure import nodes_in, value_operands


def prepare_derivative_body(
    body: nodes.AbstractExpression,
    variable: types.Argument[nodes.Variable],
    *,
    field_parameters: frozenset[nodes.Variable] = frozenset(),
) -> nodes.AbstractExpression:
    """Resolve pointwise laws and expose dependencies on geometry before differentiation."""
    from .passes.derivatives import apply_derivatives
    from .passes.gradients import lower_spatial

    variables = argument_leaves(variable)

    def metadata_varies(expression: nodes.AbstractExpression) -> bool:
        # A declaration carries its space even when its slot is unused.
        for node in canonical_operands(expression):
            if node.lexical_fields == node.operand_fields:
                continue

            fields = tuple(f for f in node.lexical_fields if f not in node.operand_fields)
            data = nodes_in(template(node), fields)
            if any(occurs(v, data) for v in variables):
                return True

        return False

    varying_geometry = metadata_varies(body)

    if len(field_parameters) > 0 or varying_geometry:
        body = apply_derivatives(body)

    if len(field_parameters) > 0:
        _require_pointwise_dependence(body, field_parameters)

    if varying_geometry:
        body = lower_spatial(body)
        if metadata_varies(body):
            raise ValueError(
                "differentiation has unresolved geometry or space dependence; "
                "an explicit reference representation or derivative rule is required"
            )

    return body


def _require_pointwise_dependence(
    body: nodes.AbstractExpression, parameters: frozenset[nodes.Variable]
) -> None:
    """A field may replace a parameter only where the law uses its point value."""

    def children(
        state: tuple[nodes.AbstractExpression, frozenset[nodes.Variable]],
    ) -> tuple[tuple[nodes.AbstractExpression, frozenset[nodes.Variable]], ...]:
        node, active = state

        if node.is_pointwise:
            metadata = nodes_in(
                node, tuple(k for k in node.lexical_fields if k not in node.value_fields)
            )

            if any(occurs(p, metadata) for p in active):
                raise ValueError("a pointwise parameter cannot determine shape or index metadata")

            return tuple((child, active) for child in value_operands(node))

        if node in active or not any(occurs(p, node) for p in active):
            return ()

        if isinstance(node, nodes.Operator) and not any(
            occurs(p, node.argument_spaces) for p in active
        ):
            return ((node.opened.body, active.difference(node.bound())),)

        raise ValueError("field-valued parameters require a pointwise material law")

    # A shared body can be subject to different parameters under different binders.
    for _ in walk_graph(((body, parameters),), children):
        pass
