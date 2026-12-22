# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

"""Restore public names on the result of canonical form application."""

from __future__ import annotations

from collections.abc import Generator, Mapping
from typing import TypeAlias

from .. import nodes
from ..algorithms.reconstruction import map_construction, rebuild_fields
from ..algorithms.scheduler import resolve
from ..nodes.base import Base, construction_field
from ..nodes.structure import construction_nodes
from .locally_nameless import Name, fill_slots, is_bound
from .matching import nonlabels
from .occurrence import bound_in, occurs

_Bindings: TypeAlias = tuple[tuple[Name, Name], ...]
_Supplied: TypeAlias = tuple[tuple[nodes.Function, nodes.AbstractExpression], ...]
_View: TypeAlias = tuple[Base, Base, _Bindings, _Supplied]


def restore_names(
    original: nodes.AbstractExpression,
    opened: nodes.AbstractExpression,
    supplied: Mapping[nodes.Function, nodes.AbstractExpression],
) -> nodes.AbstractExpression:
    """Put safe public names back on the slots of a returned form.

    Walk source and result together. Two distinct source binders may have
    collapsed to one canonical node. Stop at inserted values, but follow
    the spaces of free fields when restoring a coordinate declaration.
    """
    done: dict[_View, Base] = {}

    def visit(request: _View) -> Generator[_View, None, Base]:
        source, node, outer, visible = request
        if source is node or type(source) is not type(node):
            return node
        if isinstance(source, nodes.Function) and supplied.get(source) is node:
            return node
        if isinstance(node, Name) and is_bound(node):
            return next((name for slot, name in outer if node is slot), node)

        names, active = outer, visible
        if node.bound() != ():
            active = tuple((k, v) for k, v in visible if not bound_in(k, source))
            names = _spellings(source, node, outer, active)

        changes = {}
        for field in nonlabels(node):
            # A derivative's point and direction remain outside its scope.
            context = (names, active) if field in node.scope else (outer, visible)
            before, after = construction_field(source, field), construction_field(node, field)
            children = [
                (a, b, *context)
                for a, b in zip(construction_nodes(before), construction_nodes(after), strict=True)
            ]
            yield from children
            mapped = iter(done[key] for key in children)
            value = map_construction(after, lambda _: next(mapped))
            if value is not after:
                changes[field] = value

        result = rebuild_fields(node, changes) if len(changes) != 0 else node
        assert isinstance(result, Base)
        return result

    result = resolve((original, opened, (), tuple(supplied.items())), visit, done)
    assert isinstance(result, nodes.AbstractExpression)
    return result


def _spellings(
    source: Base,
    binder: Base,
    outer: _Bindings,
    supplied: _Supplied,
) -> _Bindings:
    """Keep distinct slots distinct, and never capture free data."""
    names = {slot: name for slot, name in outer if occurs(slot, binder)}
    for previous, slot in zip(source.bound(), binder.bound(), strict=True):
        preferred: Name
        if isinstance(previous, nodes.Index):
            preferred = _axis(previous, supplied)
        else:
            assert isinstance(slot, nodes.Function)
            preferred = nodes.Function(slot.space, previous.label)
        if preferred not in names.values() and not occurs(preferred, binder):
            names[slot] = preferred
    return tuple(names.items())


def _axis(axis: nodes.Index, supplied: _Supplied) -> nodes.Index:
    """Refresh the operands recorded by derived axes. Other labels are opaque."""
    label = axis.label
    if (
        supplied == ()
        or not isinstance(label, tuple)
        or is_bound(axis)
        or label[:1] == ("uflx.rename",)
    ):
        return axis
    values: dict[Base, Base] = {k.canonical: v for k, v in supplied}

    def update(dependency: Base) -> Base:
        # Dependencies may themselves be binders. Preserve their original
        # spelling if no free occurrence was replaced.
        closed = dependency.canonical
        result = fill_slots(closed, values)
        return dependency if result is closed else result

    updated = map_construction(label, update)
    assert isinstance(updated, tuple)
    return nodes.Index(updated)
