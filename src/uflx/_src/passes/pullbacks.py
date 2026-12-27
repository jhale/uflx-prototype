# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

from __future__ import annotations

from typing import TYPE_CHECKING

from .. import nodes, protocols, types
from ..algorithms.rewriting import value_rewriter
from ..algorithms.traversal import canonical_values, contains_operation
from ..forms import apply_slots
from ..maps import domain_map, pull_back
from ..meshes import is_mesh_cell
from ..nodes.static import field_terminal
from ..rules.coordinates import transformed
from ..rules.pullbacks import pointwise, pullback_remains
from ..rules.structural import expand_application

if TYPE_CHECKING:
    from collections.abc import Callable


def expand_pull_backs(f: nodes.AbstractExpression) -> nodes.AbstractExpression:
    return expand_selected_pull_backs(f, lambda m: True)


def expand_selected_pull_backs(
    f: nodes.AbstractExpression,
    select: Callable[[types.Map], bool],
) -> nodes.AbstractExpression:
    """Expand reads along the selected maps, including those exposed by composition."""

    def pb(operand: nodes.AbstractExpression, mapping: types.Map) -> nodes.AbstractExpression:
        return expand(pull_back(operand, mapping))

    def rule(node: nodes.AbstractExpression) -> nodes.AbstractExpression:
        if not isinstance(node, nodes.PullBack):
            return expand_application(node)

        operand, m = node.expression, node.map
        if not select(m):
            return node

        match operand:
            case nodes.Form():
                return pointwise(operand, m)
            case nodes.Partial(form, arguments):
                return apply_slots(pb(form, m), arguments)
            case _ if operand.domain is None:
                return operand
            case nodes.PullBack(domain=tuple()):
                return node

            # K[0] is the identity except when a field needs a slot to expand.
            case _ if (
                isinstance(m, nodes.CellMap)
                and isinstance(m.target, nodes.AbstractReferenceCell)
                and not isinstance(operand, nodes.ReferenceValue)
            ):
                return operand

            case nodes.PullBack(_, nodes.CellMap()):
                return node

            case nodes.PullBack(g, nodes.DomainMap() as phi):
                # The value traversal does not enter a map's parameterisation.
                parameters = pb(phi.parameterisation, m)
                return pb(g, domain_map(m.source, parameters, phi.target))

            case protocols.SupportsPullback() if (local := operand.expand_pullback(m)) is not None:
                if not isinstance(local, tuple):
                    return local

                reference, law = local
                if not is_mesh_cell(m):
                    raise ValueError("a transformation law requires a mesh cell")

                if reference.domain not in (None, m.source):
                    raise ValueError("reference value belongs to a different cell")

                return transformed(expand(reference), law, m)

            case _ if isinstance(operand, nodes.Integral) or field_terminal(operand):
                return node
            case _ if operand.is_pointwise:
                # PB06. Only these operations preserve pointwise values under pull-back.
                return pointwise(operand, m)
            case _:
                raise TypeError(f"no pull-back rule for {type(operand).__name__}")

    if not contains_operation(f, nodes.PullBack, nodes.Partial):
        return f

    expand = value_rewriter(rule)
    return expand(f)


def pull_backs_expanded(e: nodes.AbstractExpression) -> bool:
    return all(
        pullback_remains(node) for node in canonical_values(e) if isinstance(node, nodes.PullBack)
    )
