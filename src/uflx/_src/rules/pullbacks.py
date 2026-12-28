# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""PB01-PB06. Pointwise preservation, composition and retained pull-backs."""

from __future__ import annotations

from collections.abc import Callable

from .. import nodes, protocols, types
from ..algorithms.reconstruction import map_values
from ..forms import apply_slots
from ..maps import domain_map, pull_back
from ..meshes import is_mesh_cell
from ..nodes.static import field_terminal
from .coordinates import piola_law, transformed


def expand_pullback(
    node: nodes.PullBack,
    expand: Callable[[nodes.AbstractExpression], nodes.AbstractExpression],
) -> nodes.AbstractExpression:
    """Transport a selected read, sharing nested requests with the enclosing rewrite."""
    operand, m = node.expression, node.map

    def pb(operand: nodes.AbstractExpression, mapping: types.Map) -> nodes.AbstractExpression:
        return expand(pull_back(operand, mapping))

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
