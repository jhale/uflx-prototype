# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""PB01-PB06. Pointwise preservation, composition and retained pull-backs."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from ..algorithms.rewriting import rewrite
from ..algorithms.substitution import freshen
from ..algorithms.traversal import map_values
from ..nodes import (
    Apply,
    CellMap,
    Conormal,
    Coordinate,
    Curl,
    Divergence,
    DomainMap,
    Form,
    Function,
    Gradient,
    PullBack,
    PushForward,
    ReferenceValue,
    SideMap,
)
from ..nodes.meshes import MappedFunctionSpace
from ..nodes.static import field_terminal
from .coordinates import piola_law

if TYPE_CHECKING:
    from ..nodes.expressions import AbstractExpression


def composed(
    phi: DomainMap,
    m: DomainMap | CellMap,
    pb: Callable[[AbstractExpression, DomainMap | CellMap | SideMap], AbstractExpression],
) -> DomainMap:
    # The map phi after m, so that only a pull-back by a cell keeps a pull-back inside it.
    # Traversal does not enter stored maps, so lower the parameterisation here.
    parameterisation = rewrite(
        phi.parameterisation,
        lambda node: pb(node.expression, node.map) if isinstance(node, PullBack) else node,
    )
    composed_parameterisation = pb(parameterisation, m)
    return DomainMap(
        m.reference_cell if isinstance(m, CellMap) else m.parameter_domain,
        composed_parameterisation,
        phi.ambient_domain,
    )


def pointwise(
    f: AbstractExpression,
    m: DomainMap | CellMap | SideMap,
    pb: Callable[[AbstractExpression, DomainMap | CellMap | SideMap], AbstractExpression],
) -> AbstractExpression:
    # a binding node is made fresh for the free indices of the map, which occur in the map.
    fresh = freshen(f, [m])
    if isinstance(fresh, Form):
        return Form(pb(fresh.expression, m), fresh.arguments)
    return map_values(fresh, lambda x: pb(x, m), fresh.value_fields)


def pullback_remains(node: PullBack) -> bool:
    """Whether the core representation permits this pull-back as a retained read."""
    f, m = node.expression, node.map
    if isinstance(f, Apply | Form) or f.domain is None:
        return False
    if isinstance(m, SideMap):
        return True

    match f:
        case Coordinate():
            return False
        case Conormal() | PullBack(_, SideMap()):
            # A cell selecting this side resolves the normal or the restriction.
            return not isinstance(m, CellMap)
        case PullBack(_, CellMap()):
            return True
        case ReferenceValue(Function() as u, space) if u.space == space:
            return True
        case ReferenceValue() | PushForward() | Gradient() | Function(MappedFunctionSpace()):
            return not isinstance(m, CellMap)
        case Divergence() | Curl():
            return not isinstance(m, CellMap) and piola_law(f) is not None
        case _:
            return field_terminal(f)
