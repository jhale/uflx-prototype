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
from ..rules.applications import expand_application
from ..rules.pullbacks import expand_pullback, pullback_remains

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
        match node:
            case nodes.PullBack(_, nodes.DomainMap(is_chart=True)):
                return node
            case nodes.PullBack() if select(node.map):
                return expand_pullback(node, expand)
            case _:
                return expand_application(node)

    if not contains_operation(f, nodes.PullBack, nodes.Partial):
        return f

    expand = value_rewriter(rule)
    return expand(f)


def pull_backs_expanded(e: nodes.AbstractExpression) -> bool:
    return all(
        pullback_remains(node) for node in canonical_values(e) if isinstance(node, nodes.PullBack)
    )
