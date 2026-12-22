# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Rebuild immutable nodes from their fields or transformed operands."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import Field
from typing import TypeVar, cast

from .. import nodes, types
from ..nodes.base import construction_equal, construction_field
from ..nodes.structure import value_operands
from ..types import Construction

_Expression = TypeVar("_Expression", bound=nodes.AbstractExpression)


def rebuild(e: nodes.Base, **changes: Construction) -> Construction:
    """Rebuild using public constructor keywords."""
    if not changes.keys() <= set(e.argument_names):
        raise TypeError(f"{type(e).__name__} takes the arguments {e.argument_names}")
    return rebuild_fields(e, {e.field_named(name): value for name, value in changes.items()})


def rebuild_fields(
    e: nodes.Base, changes: Mapping[Field[Construction], Construction]
) -> Construction:
    """Replace construction arguments by field identity, preserving their positional order."""
    if not changes.keys() <= set(e.construction_fields):
        raise ValueError(f"unknown construction field for {type(e).__name__}")
    values = tuple(
        changes.get(f, v)
        for f, v in zip(e.construction_fields, e.construction_arguments, strict=True)
    )
    if construction_equal(values, e.construction_arguments):
        return e

    from ..spaces import conjugate_space, dual_space

    if isinstance(e, nodes.ConjugateSpace):
        return conjugate_space(cast("nodes.AbstractFunctionSpace", values[0]))
    if isinstance(e, nodes.DualSpace):
        return dual_space(cast("types.Argument[nodes.AbstractFunctionSpace]", values[0]))
    return type(e)(*values)


def map_construction(value: Construction, fn: Callable[[nodes.Base], Construction]) -> Construction:
    if not isinstance(value, tuple):
        return fn(value) if isinstance(value, nodes.Base) else value

    # Each parent saves its position and its copy, allocated only on the first change.
    parents: list[tuple[tuple[Construction, ...], int, list[Construction] | None]] = []
    entries = value
    i = 0
    items: list[Construction] | None = None

    while True:
        if i == len(entries):
            mapped: Construction = entries if items is None else tuple(items)
            if len(parents) == 0:
                return mapped
            entries, i, items = parents.pop()
        else:
            item = entries[i]
            if isinstance(item, tuple):
                parents.append((entries, i, items))
                entries, i, items = item, 0, None
                continue
            mapped = fn(item) if isinstance(item, nodes.Base) else item

        if mapped is not entries[i]:
            if items is None:
                items = list(entries)
            items[i] = mapped
        i += 1


def map_fields(
    e: nodes.Base,
    fn: Callable[[nodes.Base], Construction],
    names: Sequence[Field[Construction] | str] | None = None,
) -> Construction:
    """Apply fn to nodes in the selected construction fields, or all by default."""
    changes: dict[Field[Construction], Construction] = {}
    for key in e.construction_fields if names is None else names:
        field = e.field_named(key) if isinstance(key, str) else key
        if field not in e.construction_fields:
            raise ValueError(f"unknown construction field for {type(e).__name__}")
        value = construction_field(e, field)
        mapped = map_construction(value, fn)
        if mapped is not value:
            changes[field] = mapped
    return rebuild_fields(e, changes) if len(changes) != 0 else e


def map_values(
    e: _Expression,
    fn: Callable[[nodes.AbstractExpression], nodes.AbstractExpression],
    names: Sequence[Field[Construction] | str] | None = None,
) -> _Expression:
    """Map fn over the immediate value operands, including those in tuple-valued fields."""
    selected = e.value_fields if names is None else names
    mapped = map_fields(e, lambda child: fn(cast("nodes.AbstractExpression", child)), selected)
    return cast("_Expression", mapped)


def map_value_fields(
    e: _Expression,
    transforms: Mapping[
        Field[Construction], Callable[[nodes.AbstractExpression], nodes.AbstractExpression]
    ],
) -> _Expression:
    """Transform occurrences by field, rebuilding once even when operands coincide."""

    def mapped(
        field: Field[Construction],
        transform: Callable[[nodes.AbstractExpression], nodes.AbstractExpression],
    ) -> Construction:
        return map_construction(
            construction_field(e, field),
            lambda v: transform(v) if isinstance(v, nodes.AbstractExpression) else v,
        )

    return cast(
        "_Expression", rebuild_fields(e, {f: mapped(f, fn) for f, fn in transforms.items()})
    )


def rebuild_values(
    node: _Expression, done: Mapping[nodes.AbstractExpression, nodes.AbstractExpression]
) -> _Expression:
    """Reuse the node unless one of its value operands changed."""
    for child in value_operands(node):
        if done[child] is not child:
            return map_values(node, done.__getitem__)
    return node
