# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Rebuild immutable nodes from their fields or transformed operands."""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import Field
from typing import TypeVar, cast

from .. import nodes, types
from ..nodes.base import construction_equal
from ..nodes.structure import value_operands
from ..types import Construction

_Expression = TypeVar("_Expression", bound=nodes.AbstractExpression)


def rebuild_fields(
    e: nodes.Base,
    changes: Mapping[Field[Construction], Construction],
    *,
    arguments: tuple[Construction, ...] | None = None,
) -> Construction:
    """Compare against the arguments we visited, which may contain fresh names."""
    if arguments is None:
        arguments = e.construction_arguments

    if not changes.keys() <= set(e.construction_fields):
        raise ValueError(f"unknown construction field for {type(e).__name__}")

    values = tuple(changes.get(f, v) for f, v in zip(e.construction_fields, arguments, strict=True))
    if construction_equal(values, arguments):
        return e

    from ..spaces import conjugate_space, tensor_product_space

    if isinstance(e, nodes.ConjugateSpace):
        return conjugate_space(cast("nodes.AbstractSpace", values[0]))

    if isinstance(e, nodes.TensorProductSpace):
        factors = cast("tuple[nodes.AbstractSpace, ...]", values[0])
        return tensor_product_space(factors[0], factors[1], *factors[2:])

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


def map_values(
    e: _Expression,
    fn: Callable[[nodes.AbstractExpression], nodes.AbstractExpression],
    fields: Sequence[Field[Construction]] | None = None,
    *,
    arguments: tuple[Construction, ...] | None = None,
) -> _Expression:
    """Map fn over the immediate value operands, including those in tuple-valued fields."""
    selected = e.value_fields if fields is None else fields
    return map_value_fields(e, selected, lambda _, child: fn(child), arguments=arguments)


def map_value_fields(
    e: _Expression,
    fields: Collection[Field[Construction]],
    fn: Callable[[Field[Construction], nodes.AbstractExpression], nodes.AbstractExpression],
    *,
    arguments: tuple[Construction, ...] | None = None,
) -> _Expression:
    """Transform occurrences by field, rebuilding once even when operands coincide."""
    if arguments is None:
        arguments = e.construction_arguments

    if any(field not in e.construction_fields for field in fields):
        raise ValueError(f"unknown construction field for {type(e).__name__}")

    changes = {}

    for field, value in zip(e.construction_fields, arguments, strict=True):
        if field in fields:
            mapped = map_construction(
                value,
                lambda v, field=field: (
                    fn(field, v) if isinstance(v, nodes.AbstractExpression) else v
                ),
            )

            if mapped is not value:
                changes[field] = mapped

    if len(changes) == 0:
        return e

    if isinstance(e, nodes.ComponentTensor | nodes.IndexSum):
        from ..tensors import binding_axes

        body, axes = e.scope
        changes[axes] = binding_axes(
            cast("nodes.AbstractExpression", changes[body]), types.OpenAxes._make(arguments).axes
        )

    return cast("_Expression", rebuild_fields(e, changes, arguments=arguments))


def preserve_domain(
    original: nodes.AbstractExpression, result: nodes.AbstractExpression
) -> nodes.AbstractExpression:
    """Restore a field's domain when its last spatial dependence cancels."""
    if result is original or result.domain is not None or original.domain is None:
        return result

    # A user rewrite may explicitly replace a predicate with a truth value.
    # Boolean literals are domain-independent and cannot be operator bodies.
    if isinstance(result, nodes.Boolean):
        return result

    from ..calculus import constant_field

    return constant_field(result, original.domain)


def rebuild_values(
    node: _Expression,
    done: Mapping[nodes.AbstractExpression, nodes.AbstractExpression],
    arguments: tuple[Construction, ...] | None = None,
) -> _Expression:
    """Reuse the node unless one of its value operands changed."""
    # Bound outputs and supplied arguments must remain fields. Arithmetic
    # operands can lose their domain until the enclosing field is complete.
    if isinstance(node, nodes.Operator) or (
        isinstance(node, nodes.Application) and node.point is None
    ):
        return map_values(
            node, lambda child: preserve_domain(child, done[child]), arguments=arguments
        )

    if arguments is not None:
        return map_values(node, done.__getitem__, arguments=arguments)

    for child in value_operands(node):
        if done[child] is not child:
            return map_values(node, done.__getitem__)

    return node
