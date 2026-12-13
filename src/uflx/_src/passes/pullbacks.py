# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

from __future__ import annotations

from typing import TYPE_CHECKING

from ..algorithms.rewriting import complete_indices
from ..algorithms.traversal import preorder, value_rewriter
from ..nodes import Apply, CellMap, DomainMap, Form, Integral, PullBack, SideMap
from ..nodes.static import field_terminal
from ..rules.pullbacks import composed, pointwise, pullback_remains
from ..rules.structural import expand_application
from ..typing.nodes import SupportsPullback, SupportsPullbackWithOperands

if TYPE_CHECKING:
    from collections.abc import Callable

    from ..nodes.expressions import AbstractExpression


def expand_pull_backs(f: AbstractExpression) -> AbstractExpression:
    return expand_selected_pull_backs(f, lambda m: True)


def expand_selected_pull_backs(
    f: AbstractExpression, select: Callable[[DomainMap | CellMap | SideMap], bool]
) -> AbstractExpression:
    """Expand reads along the selected maps, including those exposed by composition."""

    def pb(
        operand: AbstractExpression, mapping: DomainMap | CellMap | SideMap
    ) -> AbstractExpression:
        return expand(PullBack(operand, mapping))

    def rule(node: AbstractExpression) -> AbstractExpression:
        if not isinstance(node, PullBack):
            return expand_application(node)
        operand, m = node.expression, node.map
        if not select(m):
            return node
        match operand:
            case Form():
                return pointwise(operand, m)
            case Apply(form, arguments):
                return Apply(pb(form, m), arguments)
            case _ if isinstance(m, SideMap) and operand.domain is not None:
                return node
            case _ if operand.domain is None:
                return operand
            case PullBack(domain=tuple()):
                return node
            case PullBack(g, SideMap() as sm) if isinstance(m, CellMap):
                outer, inner = sm.entries[m.cell_slot]
                return pb(pb(g, outer), inner)
            case PullBack(_, SideMap() | CellMap()):
                return node
            case PullBack(g, DomainMap() as phi) if isinstance(m, (DomainMap, CellMap)):
                return pb(g, composed(phi, m, pb))
            case SupportsPullback() if (local := operand.expand_pullback(m)) is not None:
                return local
            case SupportsPullbackWithOperands() if (
                local := operand.expand_pullback_with_operands(m, lambda child: pb(child, m))
            ) is not None:
                return local
            case _ if isinstance(operand, Integral) or field_terminal(operand):
                return node
            case _ if operand.is_pointwise:
                # PB06. Only these operations preserve pointwise values under pull-back.
                return pointwise(operand, m)
            case _:
                raise TypeError(f"no pull-back rule for {type(operand).__name__}")

    expand = value_rewriter(rule, complete_indices)
    return expand(f)


def pull_backs_expanded(e: AbstractExpression) -> bool:
    return all(pullback_remains(node) for node in preorder(e) if isinstance(node, PullBack))
