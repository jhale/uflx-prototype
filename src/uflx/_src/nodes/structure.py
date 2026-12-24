# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Inspect node dependencies and expression operands."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import Field
from typing import TYPE_CHECKING, NamedTuple, TypeVar, cast

from .base import Base, construction_field
from .caching import cached
from .expressions import AbstractExpression

if TYPE_CHECKING:
    from .. import types
    from .indices import AbstractExtent, Index
    from .spaces import AbstractFunctionSpace


def dependencies(e: Base) -> list[Base]:
    """Return all immediate construction dependencies, including labels."""
    return list(_edges(e))


def dependencies_without_labels(e: Base) -> list[Base]:
    """Return construction dependencies in order, skipping label fields."""
    return list(nodes_in(e, [f for f in e.construction_fields if f not in e.labels]))


def operands(e: Base) -> list[Base]:
    """Return the immediate mathematical inputs used by value substitution."""
    return list(nodes_in(e, e.operand_fields))


def _edges(e: Base) -> tuple[Base, ...]:
    # All construction dependencies, including spaces, maps, labels and literal parts.
    memo = vars(e)
    if "edges" not in memo:
        memo["edges"] = nodes_in(e, e.construction_fields)
    return cast("tuple[Base, ...]", memo["edges"])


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
    return tuple(
        node for field in fields for node in construction_nodes(construction_field(e, field))
    )


def expressions_in(
    e: Base, fields: Sequence[Field[types.Construction]]
) -> tuple[AbstractExpression, ...]:
    return tuple(x for x in nodes_in(e, fields) if isinstance(x, AbstractExpression))


def value_operands(e: Base) -> tuple[AbstractExpression, ...]:
    """Ordered expression edges, shared by the passes over this immutable node."""
    memo = vars(e)
    if "uflx.value_operands" not in memo:
        memo["uflx.value_operands"] = expressions_in(e, e.value_fields)
    return cast("tuple[AbstractExpression, ...]", memo["uflx.value_operands"])


def expression_operands(e: Base) -> list[AbstractExpression]:
    """Return expression operands in the node's declared value fields."""
    return list(value_operands(e))


_T = TypeVar("_T")


class ArgumentBlock(NamedTuple):
    """Fields sharing one ordered sequence of argument spaces."""

    fields: tuple[Field[types.Construction], ...]
    spaces: tuple[types.Argument[AbstractFunctionSpace], ...]


def validate_blocks(
    name: str,
    blocks: tuple[tuple[object, ...], ...],
    allowed: tuple[Field[types.Construction], ...],
) -> None:
    """Each field can belong to at most one block."""
    if blocks == () or (allowed != () and blocks == (allowed,)):
        return  # The node already validates the full list of fields.
    if not isinstance(blocks, tuple) or any(
        not isinstance(block, tuple) or block == () for block in blocks
    ):
        raise TypeError(f"{name} must be a tuple of nonempty field tuples")
    fields = tuple(field for block in blocks for field in block)
    if len(set(fields)) != len(fields) or not set(fields) <= set(allowed):
        raise ValueError(f"{name} requires distinct fields from {tuple(f.name for f in allowed)}")


@cached
def argument_bindings(e: AbstractExpression) -> tuple[ArgumentBlock, ...]:
    """Independent blocks consume successive arguments in composition order."""

    # No default argument group can consume a slot if no operand supplies one.
    cls = type(e)
    if (
        cls.argument_blocks is AbstractExpression.argument_blocks
        and cls.arguments_from is AbstractExpression.arguments_from
        and all(child.argument_spaces == () for child in value_operands(e))
    ):
        return ()
    blocks = e.argument_blocks()
    validate_blocks(
        "argument_blocks", tuple(b.fields for b in blocks), e.value_fields + e.binding_fields
    )
    return tuple(block for block in blocks if block.spaces != ())


def bind(
    e: AbstractExpression, values: tuple[_T, ...]
) -> dict[Field[types.Construction], tuple[_T, ...]]:
    """Project argument spaces or supplied values onto the same fields."""
    result = {}
    start = 0
    for fields, spaces in argument_bindings(e):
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


@cached
def common_operand_domain(e: AbstractExpression) -> types.FieldDomain | None:
    """Return the shared domain of the value operands that have one."""
    return common_domain(*value_operands(e))


def common_domain(*expressions: AbstractExpression) -> types.FieldDomain | None:
    return merge_domains(*(operand.domain for operand in expressions))


def merge_domains(*values: types.FieldDomain | None) -> types.FieldDomain | None:
    domains = set(values)
    domains.discard(None)
    if len(domains) > 1:
        raise ValueError("operand domains differ")
    return next(iter(domains), None)
