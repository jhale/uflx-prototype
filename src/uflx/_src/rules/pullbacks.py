# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""PB01-PB06. Pointwise preservation, composition and retained pull-backs."""

from __future__ import annotations

from collections.abc import Callable

from .. import nodes
from ..algorithms.substitution import freshen
from ..algorithms.traversal import map_values
from ..nodes.static import field_terminal
from .coordinates import piola_law


def composed(
    phi: nodes.DomainMap,
    m: nodes.DomainMap | nodes.CellMap,
    pb: Callable[
        [nodes.AbstractExpression, nodes.DomainMap | nodes.CellMap | nodes.SideMap],
        nodes.AbstractExpression,
    ],
) -> nodes.DomainMap:
    # Traversal does not enter stored maps, so lower the parameterisation here.
    return nodes.DomainMap(
        m.source,
        pb(phi.parameterisation, m),
        phi.target,
    )


def pointwise(
    f: nodes.AbstractExpression, m: nodes.DomainMap | nodes.CellMap | nodes.SideMap
) -> nodes.AbstractExpression:
    fresh = freshen(f, [m])
    return map_values(
        fresh, lambda operand: operand if operand.domain is None else nodes.PullBack(operand, m)
    )


def pullback_remains(node: nodes.PullBack) -> bool:
    """Whether the core representation permits this pull-back as a retained read."""
    f, m = node.expression, node.map
    if isinstance(f, nodes.Apply | nodes.Form) or f.domain is None:
        return False
    if isinstance(m, nodes.SideMap):
        return True

    match f:
        case nodes.PullBack(domain=tuple()):
            return True
        case nodes.Integral():
            return True
        case nodes.Coordinate():
            return False
        case nodes.Conormal() | nodes.PullBack(_, nodes.SideMap()):
            # A cell selecting this side resolves the normal or the restriction.
            return not isinstance(m, nodes.CellMap)
        case nodes.PullBack(_, nodes.CellMap()):
            return True
        case nodes.ReferenceValue(nodes.Function() as u, space) if u.mapped_space == space:
            return True
        case nodes.ReferenceValue() | nodes.PushForward() | nodes.Gradient():
            return not isinstance(m, nodes.CellMap)
        case nodes.Function(mapped_space=space) if space is not None:
            return not isinstance(m, nodes.CellMap)
        case nodes.Divergence() | nodes.Curl():
            return not isinstance(m, nodes.CellMap) and piola_law(f) is not None
        case _:
            return field_terminal(f)
