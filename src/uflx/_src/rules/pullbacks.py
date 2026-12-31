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
from ..maps import compose, on_reference_cell, pull_back
from ..nodes.static import field_terminal
from ..transformations import is_physical_cell
from .coordinates import piola_law, transform_components


def expand_pullback(
    node: nodes.PullBack,
    expand: Callable[[nodes.AbstractExpression], nodes.AbstractExpression],
) -> nodes.AbstractExpression:
    """Evaluate a field at a mapped point or on a selected cell."""
    operand, m = node.expression, node.map

    if isinstance(m, nodes.Chart):
        return node

    match operand, m:
        case nodes.PullBack(field, nodes.Chart() as chart), nodes.Inclusion(slot=i):
            return pull_back(field, chart[i])
        case nodes.ReferenceValue(coefficient_space=None) as read, nodes.Inclusion(slot=i):
            return _reference_value(read, read.chart[i])
        case nodes.ReferenceValue(), _:
            return node

        case nodes.Form(), _:
            return pointwise(operand, m)
        case nodes.Partial(nodes.Integral()), _:
            return operand if operand.domain is None else node
        case nodes.Partial(form, arguments), _:
            return apply_slots(expand(pull_back(form, m)), arguments)
        case _, _ if operand.domain is None:
            return operand
        case _, nodes.Inclusion(nodes.AbstractReferenceCell()):
            return operand

        case nodes.PullBack(g, nodes.DomainMap() as phi) as read, _ if _composable(read, m):
            return pull_back(g, compose(phi, m))
        case nodes.PullBack(), _:
            return node

        case protocols.SupportsPullback() as f, _ if (local := f.expand_pullback(m)) is not None:
            if isinstance(local, tuple):
                reference, law = local
                return _transport(reference, law, m, expand)

            return local

        case _ if field_terminal(operand):
            return node
        case _ if operand.is_pointwise:
            # PB06. Only these operations preserve pointwise values under pull-back.
            return pointwise(operand, m)
        case _:
            raise TypeError(f"no pull-back rule for {type(operand).__name__}")


def _composable(read: nodes.PullBack, inner: nodes.Inclusion | nodes.DomainMap) -> bool:
    """A factorwise read must preserve the untouched product coordinates."""
    return read.map.source == inner.target and read.expression.domain == read.map.target


def _reference_value(read: nodes.ReferenceValue, cell: nodes.Inclusion) -> nodes.AbstractExpression:
    """Convert the physical components on this cell to reference components."""
    # On an embedded cell KJ is the identity, while JK is a projector.
    match read.expression:
        case nodes.PushForward(source, read.chart, read.law):
            return on_reference_cell(source, cell)

        case _:
            value = pull_back(read.expression, cell)
            return transform_components(value, read.law, jacobian(cell), inverse_map=True)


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
    if isinstance(node.map, nodes.Chart):
        return True

    f = node.expression
    if f.domain is None:
        return False

    on_cell = isinstance(node.map, nodes.Inclusion)

    match f:
        case nodes.Partial(nodes.Integral()):
            return True
        case nodes.Partial() | nodes.Form() | nodes.Coordinate():
            return False
        case nodes.PullBack(_, nodes.Inclusion()):
            return True

        case nodes.PullBack(_, nodes.DomainMap()):
            return not _composable(f, node.map)

        case nodes.ReferenceValue():
            return not on_cell or f.coefficient_space is not None
        case nodes.PullBack(_, nodes.Chart()) | nodes.PushForward() | nodes.Gradient():
            return not on_cell
        case nodes.Function():
            return not on_cell or f.mapped_space is None
        case nodes.Divergence() | nodes.Curl():
            return not on_cell and piola_law(f) is not None

        case _:
            return field_terminal(f)
