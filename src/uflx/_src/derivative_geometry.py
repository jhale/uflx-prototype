# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Prepare local parameter laws and geometry for forward and reverse differentiation."""

from __future__ import annotations

from . import nodes, types
from .algorithms.traversal import walk_graph
from .binding.occurrence import occurs, occurs_in_metadata, occurs_in_values
from .nodes.arguments import argument_leaves


def prepare_derivative_body(
    body: nodes.AbstractExpression,
    variable: types.Argument[nodes.Function],
    *,
    field_parameters: frozenset[nodes.Function] = frozenset(),
) -> nodes.AbstractExpression:
    """Resolve pointwise laws and expose dependencies on geometry before differentiation."""
    from .passes.derivatives import apply_derivatives
    from .passes.pullbacks import expand_selected_pull_backs, pull_backs_expanded

    variables = argument_leaves(variable)
    varying_geometry = any(occurs_in_metadata(v, body) for v in variables)

    if len(field_parameters) > 0 or varying_geometry:
        body = apply_derivatives(body)

    if len(field_parameters) > 0:
        _require_pointwise_dependence(body, field_parameters)

    if varying_geometry:
        return _reference_body(body, variables)

    if pull_backs_expanded(body):
        return body

    # Only a moving read needs a spatial derivative. Fixed reads can
    # commute with D even if the field has no pull-back rule.
    return expand_selected_pull_backs(
        body, lambda m: any(occurs_in_values(v, m) for v in variables)
    )


def _reference_body(
    body: nodes.AbstractExpression, variables: tuple[nodes.Function, ...]
) -> nodes.AbstractExpression:
    """Expose moving geometry as value operands on fixed reference domains."""
    from .passes.integrals import expand_reference_integrals
    from .passes.spatial import lower_spatial

    reference = expand_reference_integrals(body, varying=variables)
    result = lower_spatial(reference)

    if any(occurs_in_metadata(v, result) for v in variables):
        raise ValueError(
            "differentiation has unresolved geometry or space dependence; "
            "an explicit reference representation or derivative rule is required"
        )

    return result


def _require_pointwise_dependence(
    body: nodes.AbstractExpression, parameters: frozenset[nodes.Function]
) -> None:
    """A field may replace a parameter only where the law uses its point value."""

    from .nodes.structure import nodes_in, value_operands

    def children(
        state: tuple[nodes.AbstractExpression, frozenset[nodes.Function]],
    ) -> tuple[tuple[nodes.AbstractExpression, frozenset[nodes.Function]], ...]:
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

        if isinstance(node, nodes.Form) and not any(
            occurs(p, node.argument_spaces) for p in active
        ):
            return ((node.opened.body, active.difference(node.bound())),)

        raise ValueError("field-valued parameters require a pointwise material law")

    # A shared body can be subject to different parameters under different binders.
    for _ in walk_graph(((body, parameters),), children):
        pass
