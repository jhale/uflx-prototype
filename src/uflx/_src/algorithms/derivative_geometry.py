# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Prepare local parameter laws and geometry for forward and reverse differentiation."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..nodes.arguments import argument_leaves
from .occurrence import occurs, occurs_in_metadata, occurs_in_values
from .traversal import walk

if TYPE_CHECKING:
    from ..nodes.expressions import AbstractExpression
    from ..nodes.forms import Function
    from ..typing import Argument


def prepare_derivative_body(
    body: AbstractExpression,
    variable: Argument[Function],
    *,
    field_parameters: frozenset[Function] = frozenset(),
) -> AbstractExpression:
    """Resolve pointwise laws and expose dependencies on geometry before differentiation."""
    from ..passes.derivatives import apply_derivatives
    from ..passes.pullbacks import expand_selected_pull_backs, pull_backs_expanded

    variables = argument_leaves(variable)
    varying_geometry = any(occurs_in_metadata(v, body) for v in variables)
    if len(field_parameters) > 0 or varying_geometry:
        body = apply_derivatives(body)
    if len(field_parameters) > 0:
        _require_pointwise_dependence(body, field_parameters)

    if varying_geometry:
        from ..passes.integrals import expand_reference_integrals
        from ..passes.spatial import lower_spatial

        reference = expand_reference_integrals(body, varying=variables)
        body = lower_spatial(reference, apply_derivatives)
        if any(occurs_in_metadata(v, body) for v in variables):
            raise ValueError(
                "differentiation has unresolved geometry or space dependence; "
                "an explicit reference representation or derivative rule is required"
            )
    elif not pull_backs_expanded(body):
        # Only a moving read needs a spatial derivative. Fixed reads can
        # commute with D even if the field has no pull-back rule.
        body = expand_selected_pull_backs(
            body, lambda m: any(occurs_in_values(v, m) for v in variables)
        )
    return body


def _require_pointwise_dependence(
    body: AbstractExpression, parameters: frozenset[Function]
) -> None:
    """A field may replace a parameter only where the law uses its point value."""
    from ..nodes.forms import Form
    from ..nodes.structure import nodes_in, value_operands

    for node in walk((body,), lambda n: value_operands(n) if n.is_pointwise else ()):
        if node.is_pointwise:
            metadata = nodes_in(
                node,
                tuple(
                    k
                    for k in node.construction_fields
                    if k not in (*node.value_fields, *node.labels)
                ),
            )
            if any(occurs(p, metadata) for p in parameters):
                raise ValueError("a pointwise parameter cannot determine shape or index metadata")
            continue
        if node in parameters or not any(occurs(p, node) for p in parameters):
            continue
        if isinstance(node, Form) and not any(occurs(p, node.argument_spaces) for p in parameters):
            _require_pointwise_dependence(node.expression, parameters.difference(node.bound()))
        else:
            raise ValueError("field-valued parameters require a pointwise material law")
