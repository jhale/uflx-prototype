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
from ..geometry import jacobian
from ..maps import compose, domain_map, on_reference_cell, pull_back
from ..nodes.static import field_terminal
from ..transformations import coefficient_space, is_physical_cell
from .coordinates import piola_law, transform_components


def expand_pullback(
    node: nodes.PullBack,
    expand: Callable[[nodes.AbstractExpression], nodes.AbstractExpression],
) -> nodes.AbstractExpression:
    """Transport a selected read, sharing nested requests with the enclosing rewrite."""
    operand, m = node.expression, node.map

    # The coordinate expression of a composed map is outside the field's value operands.
    if isinstance(m, nodes.DomainMap):
        x = expand(m.expression)
        if x != m.expression:
            return pull_back(operand, domain_map(m.source, x, m.target))

    match operand:
        case nodes.PullBack(_, nodes.DomainMap(is_chart=True) as chart) if isinstance(
            m, nodes.Inclusion
        ):
            return _chart_read(node, operand, chart[m.slot], expand)
        case nodes.Form():
            return pointwise(operand, m)
        case nodes.Partial(form, arguments):
            return apply_slots(expand(pull_back(form, m)), arguments)
        case _ if operand.domain is None:
            return operand

        case _ if isinstance(m, nodes.Inclusion) and isinstance(
            m.target, nodes.AbstractReferenceCell
        ):
            return operand
        case nodes.PullBack(_, nodes.Inclusion() | nodes.DomainMap(is_chart=True)):
            return node

        case nodes.PullBack(g, nodes.DomainMap(is_chart=False) as phi):
            if phi.source != m.target or g.domain != phi.target:
                # A factorwise read leaves the other product coordinates untouched.
                return node

            return pull_back(g, compose(phi, m))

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


def _chart_read(
    node: nodes.PullBack,
    read: nodes.PullBack,
    cell: nodes.Inclusion,
    expand: Callable[[nodes.AbstractExpression], nodes.AbstractExpression],
) -> nodes.AbstractExpression:
    """Compose a cell selection with a chart or its inverse."""
    field = read.expression
    if read.inverse:
        return _transport(on_reference_cell(field, cell), read.law, cell, expand)

    if coefficient_space(node.expression) is not None:
        return node

    # On an embedded cell KJ is the identity, while JK is a projector.
    match field:
        case nodes.PullBack(source, read.map, read.law, True):
            return on_reference_cell(source, cell)
        case _:
            return transform_components(
                pull_back(field, cell), read.law, jacobian(cell), inverse_map=True
            )


def _transport(
    reference: nodes.AbstractExpression,
    law: types.TransformationLaw,
    m: nodes.DomainMap | nodes.Inclusion,
    expand: Callable[[nodes.AbstractExpression], nodes.AbstractExpression],
) -> nodes.AbstractExpression:
    """Resolve the reference value on its cell before applying the transformation law."""
    if not is_physical_cell(m):
        raise ValueError("a transformation law requires a mesh cell")

    if reference.domain not in (None, m.source):
        raise ValueError("reference value belongs to a different cell")

    return transform_components(expand(reference), law, jacobian(m))


def pointwise(
    f: nodes.AbstractExpression, m: nodes.DomainMap | nodes.Inclusion
) -> nodes.AbstractExpression:
    return map_values(
        f,
        lambda operand: operand if operand.domain is None else pull_back(operand, m),
        arguments=f.fresh_arguments(),
    )


def pullback_remains(node: nodes.PullBack) -> bool:
    """Whether the core representation permits this pull-back as a retained read."""
    if isinstance(node.map, nodes.DomainMap) and node.map.is_chart:
        return True

    f = node.expression
    if f.domain is None:
        return False

    on_cell = isinstance(node.map, nodes.Inclusion)

    match f:
        case nodes.Partial() | nodes.Form() | nodes.Coordinate():
            return False
        case nodes.PullBack(_, nodes.Inclusion()) | nodes.Integral():
            return True

        case nodes.PullBack(g, nodes.DomainMap(is_chart=False) as phi):
            return phi.source != node.map.target or g.domain != phi.target

        case nodes.PullBack(_, nodes.DomainMap(is_chart=True)):
            return not on_cell or coefficient_space(f) is not None
        case nodes.Gradient():
            return not on_cell
        case nodes.Function():
            return not on_cell or f.mapped_space is None
        case nodes.Divergence() | nodes.Curl():
            return not on_cell and piola_law(f) is not None

        case _:
            return field_terminal(f)
