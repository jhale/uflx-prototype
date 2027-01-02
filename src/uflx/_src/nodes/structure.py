# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Inspect node dependencies and expression operands."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import Field
from typing import TYPE_CHECKING, TypeVar, cast

from .base import Base, construction_field
from .caching import cached
from .expressions import AbstractExpression

if TYPE_CHECKING:
    from .. import types
    from .indices import AbstractExtent, Index
    from .spaces import AbstractSpace


def construction_nodes(value: types.Construction) -> Iterator[Base]:
    """Iterate nodes inside construction tuples in field order."""
    if not isinstance(value, tuple):
        if isinstance(value, Base):
            yield value

        return

    pending: list[types.Construction] = [value]

    while len(pending) > 0:
        item = pending.pop()
        if isinstance(item, Base):
            yield item
        elif isinstance(item, tuple):
            pending.extend(reversed(item))


def nodes_in(e: Base, fields: Sequence[Field[types.Construction]]) -> tuple[Base, ...]:
    """Collect nodes in field order, preserving repeated occurrences in nested tuples."""
    return tuple(
        node for field in fields for node in construction_nodes(construction_field(e, field))
    )


def expressions_in(
    e: Base, fields: Sequence[Field[types.Construction]]
) -> tuple[AbstractExpression, ...]:
    """Select only expression nodes from the requested fields."""
    return tuple(x for x in nodes_in(e, fields) if isinstance(x, AbstractExpression))


@cached
def value_operands(e: Base) -> tuple[AbstractExpression, ...]:
    """Ordered expression edges, shared by the passes over this immutable node."""
    return expressions_in(e, e.value_fields)


_T = TypeVar("_T")


def validate_linear_in(
    blocks: tuple[tuple[object, ...], ...],
    allowed: tuple[Field[types.Construction], ...],
) -> None:
    """Each field can belong to at most one block."""
    if blocks == () or (allowed != () and blocks == (allowed,)):
        return  # The node already validates the full list of fields.

    if not isinstance(blocks, tuple) or any(
        not isinstance(block, tuple) or block == () for block in blocks
    ):
        raise TypeError("linear_in must be a tuple of nonempty field tuples")

    fields = tuple(field for block in blocks for field in block)
    if len(set(fields)) != len(fields) or not set(fields) <= set(allowed):
        names = tuple(f.name for f in allowed)
        raise ValueError(f"linear_in requires distinct fields from {names}")


def argument_groups(
    e: AbstractExpression,
) -> Iterator[
    tuple[tuple[Field[types.Construction], ...], tuple[types.Argument[AbstractSpace], ...]]
]:
    """Each jointly linear group shares a signature and consumes its arguments once."""
    operands = value_operands(e)
    if all(child.argument_spaces == () for child in operands):
        return

    groups = cast("tuple[tuple[Field[types.Construction], ...], ...]", e.linear_in)
    if groups == ():
        # Sharing arguments by default makes no claim about differentiability.
        groups = (e.value_fields,)

    for fields in groups:
        children = operands if fields == e.value_fields else expressions_in(e, fields)
        if children == ():
            continue

        spaces = children[0].argument_spaces
        if any(child.argument_spaces != spaces for child in children[1:]):
            raise ValueError(f"{type(e).__name__} operands must have the same argument spaces")

        if spaces != ():
            yield fields, spaces


def bind_arguments(
    e: AbstractExpression, values: tuple[_T, ...]
) -> dict[Field[types.Construction], tuple[_T, ...]]:
    """Supply successive groups with disjoint slices of the argument list."""
    result = {}
    start = 0

    for fields, spaces in argument_groups(e):
        end = start + len(spaces)
        for field in fields:
            result[field] = values[start:end]

        start = end

    if start != len(values):
        raise ValueError("binding requires one value per argument slot")

    return result


@cached
def operand_indices(e: AbstractExpression) -> tuple[tuple[Index, int | AbstractExtent], ...]:
    """Check extents even on nodes that bind or add indices."""
    from .validation import merge_indices

    return merge_indices(*(x.free_indices for x in value_operands(e)))


def dtype_operands(e: AbstractExpression) -> tuple[AbstractExpression, ...]:
    """Value operands whose numerical types contribute to the result."""
    from .logic import Conditional

    if isinstance(e, Conditional):
        return e.true_value, e.false_value

    return value_operands(e)


def merge_domains(*values: types.SpatialDomain | None) -> types.SpatialDomain | None:
    domains = set(values)
    domains.discard(None)
    if len(domains) > 1:
        raise ValueError("operand domains differ")

    return next(iter(domains), None)
