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

    match operand:
        case nodes.Form():
            return pointwise(operand, m)
        case nodes.Partial(form, arguments):
            return apply_slots(expand(pull_back(form, m)), arguments)
        case _ if operand.domain is None:
            return operand
        case nodes.PullBack(domain=tuple()):
            return node

        case _ if _identity_read(operand, m):
            return operand
        case nodes.PullBack(_, nodes.CellMap()):
            return node

        case nodes.PullBack(g, nodes.DomainMap() as phi):
            return expand(pull_back(g, _compose(phi, m, expand)))

        case protocols.SupportsPullback() if (local := operand.expand_pullback(m)) is not None:
            if isinstance(local, tuple):
                reference, law = local
                return _transport(reference, law, m, expand)

            return local

        case _ if isinstance(operand, nodes.Integral) or field_terminal(operand):
            return node
        case _ if operand.is_pointwise:
            # PB06. Only these operations preserve pointwise values under pull-back.
            return pointwise(operand, m)
        case _:
            raise TypeError(f"no pull-back rule for {type(operand).__name__}")


def _identity_read(f: nodes.AbstractExpression, m: types.Map) -> bool:
    """K[0] acts as the identity unless a reference value needs its cell slot."""
    match m:
        case nodes.CellMap(target=nodes.AbstractReferenceCell()):
            return not isinstance(f, nodes.ReferenceValue)
        case _:
            return False


def _compose(
    phi: nodes.DomainMap,
    m: types.Map,
    expand: Callable[[nodes.AbstractExpression], nodes.AbstractExpression],
) -> nodes.DomainMap:
    """Compose phi after m. Value traversal skips the map parameterisation."""
    parameters = expand(pull_back(phi.parameterisation, m))
    return domain_map(m.source, parameters, phi.target)


def _transport(
    reference: nodes.AbstractExpression,
    law: types.TransformationLaw,
    m: types.Map,
    expand: Callable[[nodes.AbstractExpression], nodes.AbstractExpression],
) -> nodes.AbstractExpression:
    """Resolve the reference value on its cell before applying the transformation law."""
    if not is_mesh_cell(m):
        raise ValueError("a transformation law requires a mesh cell")

    if reference.domain not in (None, m.source):
        raise ValueError("reference value belongs to a different cell")

    return transformed(expand(reference), law, m)


def pointwise(f: nodes.AbstractExpression, m: types.Map) -> nodes.AbstractExpression:
    return map_values(
        f,
        lambda operand: operand if operand.domain is None else pull_back(operand, m),
        arguments=f.fresh_arguments(),
    )


def pullback_remains(node: nodes.PullBack) -> bool:
    """Whether the core representation permits this pull-back as a retained read."""
    f = node.expression
    if f.domain is None:
        return False

    on_cell = isinstance(node.map, nodes.CellMap)

    match f:
        case nodes.Partial() | nodes.Form() | nodes.Coordinate():
            return False
        case nodes.PullBack(domain=tuple()) | nodes.PullBack(_, nodes.CellMap()) | nodes.Integral():
            return True

        case nodes.ReferenceValue(nodes.Function() as u, space) if u.mapped_space == space:
            return True
        case nodes.Function():
            return not on_cell or f.mapped_space is None
        case nodes.ReferenceValue() | nodes.PushForward() | nodes.Gradient():
            return not on_cell
        case nodes.Divergence() | nodes.Curl():
            return not on_cell and piola_law(f) is not None

        case _:
            return field_terminal(f)
