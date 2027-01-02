# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Forward rules shared by directional and spatial differentiation."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import TypeVar, cast

from .. import nodes, protocols, types
from ..algorithms.reconstruction import map_value_fields
from ..arithmetic import total
from ..nodes.arguments import argument_leaves, map_argument
from ..nodes.structure import expressions_in

_Slots = TypeVar("_Slots", bound=tuple[types.Argument[nodes.AbstractExpression], ...])


def variations(
    slots: _Slots,
    at: Callable[[nodes.AbstractExpression], nodes.AbstractExpression],
    d: Callable[[nodes.AbstractExpression], nodes.AbstractExpression],
    depends: Callable[[nodes.AbstractExpression], bool],
) -> Iterator[_Slots]:
    """Replace one dependent slot at a time, keeping mixed components together."""
    points = tuple(map_argument(at, slot) for slot in slots)

    for i, slot in enumerate(slots):
        if any(map(depends, argument_leaves(slot))):
            yield cast(_Slots, (*points[:i], map_argument(d, slot), *points[i + 1 :]))


def differentiate_multilinear(
    f: nodes.AbstractExpression,
    at: Callable[[nodes.AbstractExpression], nodes.AbstractExpression],
    d: Callable[[nodes.AbstractExpression], nodes.AbstractExpression],
    depends: Callable[[nodes.AbstractExpression], bool],
) -> nodes.AbstractExpression:
    """Vary each jointly linear block in turn, evaluating the other fields at the point."""

    def vary(block: tuple[object, ...]) -> nodes.AbstractExpression:
        def evaluate(field: object, operand: nodes.AbstractExpression) -> nodes.AbstractExpression:
            return d(operand) if field in block else at(operand)

        return map_value_fields(f, f.value_fields, evaluate)

    blocks = f.linear_in
    if len(blocks) == 1:
        return vary(blocks[0])

    terms = []
    for block in blocks:
        fields = tuple(field for field in f.value_fields if field in block)
        if any(map(depends, expressions_in(f, fields))):
            terms.append(vary(block))

    # Dependence can be confined to a fixed field, such as a predicate.
    # A single zero variation then preserves the signature of the result.
    return total(terms) if len(terms) > 0 else vary(blocks[0])


def derivative_of_node(
    f: nodes.AbstractExpression,
    at: Callable[[nodes.AbstractExpression], nodes.AbstractExpression],
    d: Callable[[nodes.AbstractExpression], nodes.AbstractExpression],
    depends: Callable[[nodes.AbstractExpression], bool],
) -> nodes.AbstractExpression:
    """An explicit rule takes precedence over linearity in a subset of the fields."""
    match f:
        case protocols.SupportsForwardDerivative():
            return f.forward_derivative(at, d, depends)
        case _ if f.linear_in != ():
            return differentiate_multilinear(f, at, d, depends)
        case _:
            raise TypeError(f"no derivative rule for {type(f).__name__}")
