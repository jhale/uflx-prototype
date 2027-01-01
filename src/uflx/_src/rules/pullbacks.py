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
from ..forms import apply, apply_slots
from ..geometry import jacobian
from ..maps import compose, on_reference_cell, pull_back
from ..nodes.maps import Coordinates
from ..nodes.static import field_terminal
from ..transformations import is_physical_cell
from .coordinates import piola_law, transform_components


def expand_pullback(
    node: nodes.PullBack,
    expand: Callable[[nodes.AbstractExpression], nodes.AbstractExpression],
) -> nodes.AbstractExpression:
    """Evaluate a field at a mapped point or on a selected cell."""
    operand, m = node.expression, node.mapping

    if isinstance(m, nodes.Domain):
        return node

    match operand, m:
        case nodes.Operator(), _:
            return pointwise(operand, m)
        case nodes.Application(form, arguments, point=None), _:
            return apply_slots(expand(pull_back(form, m)), arguments)
        case _, _ if operand.domain is None:
            return operand
        case nodes.Application(field, point=nodes.AbstractExpression() as point), _:
            return apply(field, expand(pull_back(point, m)))
        case _, nodes.Inclusion(nodes.AbstractReferenceCell()):
            return operand

        case nodes.PullBack(g, mapping=Coordinates() as phi), _ if _composable(g, phi, m):
            return pull_back(g, compose(phi, m))
        case nodes.PullBack(reference, nodes.Domain(), law), _ if is_physical_cell(m):
            return _transport(on_reference_cell(reference, m), law, m, expand)

        case nodes.PullBack(), _:
            return node

        case protocols.SupportsPullback() as f, _ if (local := f.expand_pullback(m)) is not None:
            if isinstance(local, tuple):
                reference, law = local
                return _transport(reference, law, m, expand)

            return local

        case nodes.Integral(), _:
            return node
        case _ if field_terminal(operand):
            return node
        case _ if operand.is_pointwise:
            # PB06. Only these operations preserve pointwise values under pull-back.
            return pointwise(operand, m)
        case _:
            raise TypeError(f"no pull-back rule for {type(operand).__name__}")


def _composable(
    field: nodes.AbstractExpression,
    outer: Coordinates,
    inner: nodes.Inclusion | Coordinates,
) -> bool:
    """A factorwise read must preserve the untouched product coordinates."""
    return outer.source == inner.target and field.domain == outer.target


def _transport(
    reference: nodes.AbstractExpression,
    law: types.TransformationLaw,
    m: Coordinates | nodes.Inclusion,
    expand: Callable[[nodes.AbstractExpression], nodes.AbstractExpression],
) -> nodes.AbstractExpression:
    """Resolve the reference value on its cell before applying the transformation law."""
    if not is_physical_cell(m):
        raise ValueError("a transformation law requires a mesh cell")

    if reference.domain not in (None, m.source):
        raise ValueError("reference value belongs to a different cell")

    return transform_components(expand(reference), law, jacobian(m))


def pointwise(
    f: nodes.AbstractExpression, m: Coordinates | nodes.Inclusion
) -> nodes.AbstractExpression:
    return map_values(
        f,
        lambda operand: operand if operand.domain is None else pull_back(operand, m),
        arguments=f.fresh_arguments(),
    )


def pullback_remains(node: nodes.PullBack) -> bool:
    """Whether the core representation permits this pull-back as a retained read."""
    if isinstance(node.mapping, nodes.Domain):
        return True

    f = node.expression
    if f.domain is None:
        return False

    on_cell = isinstance(node.mapping, nodes.Inclusion)

    match f:
        case nodes.Application() | nodes.Operator() | nodes.Coordinate():
            return False
        case nodes.PullBack(_, nodes.Inclusion()) | nodes.Integral():
            return True

        case nodes.PullBack(g, mapping=Coordinates() as phi):
            return not _composable(g, phi, node.mapping)

        case nodes.PullBack(_, nodes.Domain()) | nodes.Gradient():
            return not on_cell
        case nodes.Divergence() | nodes.Curl():
            return not on_cell and piola_law(f) is not None

        case _:
            return field_terminal(f)
