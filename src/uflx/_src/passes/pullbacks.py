# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

from __future__ import annotations

from typing import TYPE_CHECKING

from .. import nodes
from ..algorithms.rewriting import value_rewriter
from ..algorithms.traversal import canonical_values, contains_operation
from ..maps import domain_map, pull_back
from ..rules.applications import expand_application
from ..rules.pullbacks import expand_pullback, pullback_remains, reference_on_cell

if TYPE_CHECKING:
    from collections.abc import Callable


def expand_pull_backs(f: nodes.AbstractExpression) -> nodes.AbstractExpression:
    return expand_selected_pull_backs(f, lambda m: True)


def expand_selected_pull_backs(
    f: nodes.AbstractExpression,
    select: Callable[[nodes.DomainMap | nodes.Inclusion], bool],
) -> nodes.AbstractExpression:
    """Expand reads along the selected maps, including those exposed by composition."""

    def rule(node: nodes.AbstractExpression) -> nodes.AbstractExpression:
        if isinstance(node, nodes.ReferenceValue):
            if pullback_remains(node):
                return node

            # The reference domain is itself a cell, so the slot is unambiguous.
            cell = node.physical_domain[0]
            return reference_on_cell(node, cell) if select(cell) else node

        if not isinstance(node, nodes.PullBack):
            return expand_application(node)

        mapping = node.map
        if not select(mapping):
            return node

        # Value traversal visits the field. A substitution can also carry
        # nested reads in its coordinates, especially after composition.
        if isinstance(mapping, nodes.DomainMap):
            x = expand(mapping.expression)
            if x != mapping.expression:
                return pull_back(node.expression, domain_map(mapping.source, x, mapping.target))

        return expand_pullback(node, expand)

    if not contains_operation(f, nodes.PullBack, nodes.ReferenceValue, nodes.Application):
        return f

    expand = value_rewriter(rule)
    return expand(f)


def pull_backs_expanded(e: nodes.AbstractExpression) -> bool:
    return all(
        pullback_remains(node)
        for node in canonical_values(e)
        if isinstance(node, nodes.PullBack | nodes.ReferenceValue)
    )
