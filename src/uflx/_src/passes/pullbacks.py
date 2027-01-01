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
from ..maps import pull_back
from ..nodes.maps import Coordinates
from ..rules.applications import expand_application
from ..rules.pullbacks import expand_pullback, pullback_remains

if TYPE_CHECKING:
    from collections.abc import Callable


def expand_pull_backs(f: nodes.AbstractExpression) -> nodes.AbstractExpression:
    return expand_selected_pull_backs(f, lambda m: True)


def expand_selected_pull_backs(
    f: nodes.AbstractExpression,
    select: Callable[[nodes.AbstractExpression | nodes.Inclusion | nodes.InverseMap], bool],
) -> nodes.AbstractExpression:
    """Expand reads along the selected maps, including those exposed by composition."""

    def rule(node: nodes.AbstractExpression) -> nodes.AbstractExpression:
        if not isinstance(node, nodes.PullBack):
            return expand_application(node)

        mapping = node.mapping
        if isinstance(mapping, nodes.InverseMap) or not select(node.map):
            return node

        # Value traversal visits the field. A substitution can also carry
        # nested reads in its coordinates, especially after composition.
        if isinstance(mapping, Coordinates):
            x = expand(mapping.expression)
            if x != mapping.expression:
                return pull_back(node.expression, x, source=mapping.source, target=mapping.target)

        return expand_pullback(node, expand)

    if not contains_operation(f, nodes.PullBack, nodes.Application):
        return f

    expand = value_rewriter(rule)
    return expand(f)


def pull_backs_expanded(e: nodes.AbstractExpression) -> bool:
    return all(
        pullback_remains(node) for node in canonical_values(e) if isinstance(node, nodes.PullBack)
    )
