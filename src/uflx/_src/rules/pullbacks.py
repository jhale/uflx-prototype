# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""PB01-PB06. Pointwise preservation, composition and retained pull-backs."""

from __future__ import annotations

from .. import nodes, types
from ..algorithms.reconstruction import map_values
from ..maps import pull_back
from ..nodes.static import field_terminal
from .coordinates import piola_law


def pointwise(f: nodes.AbstractExpression, m: types.Map) -> nodes.AbstractExpression:
    return map_values(
        f,
        lambda operand: operand if operand.domain is None else pull_back(operand, m),
        arguments=f.fresh_arguments(),
    )


def pullback_remains(node: nodes.PullBack) -> bool:
    """Whether the core representation permits this pull-back as a retained read."""
    f, m = node.expression, node.map
    if isinstance(f, nodes.Partial | nodes.Form) or f.domain is None:
        return False

    match f:
        case nodes.PullBack(domain=tuple()):
            return True
        case nodes.Integral():
            return True
        case nodes.Coordinate():
            return False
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
