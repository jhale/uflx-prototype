# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Simultaneous substitution on graphs with anonymous binders.

Ordinary names cannot collide with slots. Only expressions taken out of
their scope can bring in a slot that a local declaration would capture.
"""

from __future__ import annotations

from collections.abc import Callable, Generator, Mapping, Sequence
from dataclasses import Field
from typing import TypeAlias, TypeVar, cast, overload

from .. import nodes, types
from ..algorithms.reconstruction import map_construction, map_fields, rebuild_fields
from ..algorithms.scheduler import resolve
from ..nodes.base import construction_field
from ..nodes.structure import construction_nodes
from ..types import Construction
from .locally_nameless import Bound, Name, is_bound, loose_slots, next_level, nonlabels

_T = TypeVar("_T", bound=nodes.Base)
_K = TypeVar("_K", bound=nodes.Base)
_Replacement = TypeVar("_Replacement", bound=Construction)
_Fields: TypeAlias = Callable[[nodes.Base], tuple[Field[Construction], ...]]


def _structural(node: nodes.Base) -> tuple[Field[Construction], ...]:
    # User labels can have structural dependencies. Slot addresses are private.
    if isinstance(node, Name) and is_bound(node):
        return nonlabels(node)
    return node.construction_fields


def _operands(node: nodes.Base) -> tuple[Field[Construction], ...]:
    return node.operand_fields


def freshen(node: _T, avoid: Sequence[Construction]) -> _T:
    """Move a declaration above any loose slots in incoming expressions."""
    if node.scope == ():
        return node
    return _protect(node, loose_slots(tuple(construction_nodes(tuple(avoid)))))


def _protect(node: _T, avoid: frozenset[Name]) -> _T:
    names = node.bound()
    if names == ():
        return node
    if not all(map(is_bound, names)):
        node = node.canonical
        names = node.bound()
    if avoid.isdisjoint(names):
        return node

    # Only move this binder. A closed subexpression must still match its
    # original key. The point and direction of a derivative stay outside.
    new_level = next_level((node, *avoid))
    slots: dict[nodes.Base, nodes.Base] = {}
    for i, name in enumerate(names):
        label = (Bound(new_level, i),)
        slots[name] = (
            nodes.Index(label)
            if isinstance(name, nodes.Index)
            else nodes.Function(name.space, label)
        )
    return cast("_T", map_fields(node, lambda child: fill_slots(child, slots), node.scope))


def _zero_free_indices(mapped: Construction) -> tuple[tuple[nodes.Index, types.Extent], ...]:
    from ..nodes.validation import free_indices_for_entry, merge_indices

    # Zero's free-index signature changes when an index is selected or gathered.
    groups = []
    for entry, extent in cast("tuple[tuple[Construction, types.Extent], ...]", mapped):
        if not (type(entry) is int or isinstance(entry, nodes.Index | nodes.AbstractExpression)):
            raise TypeError("replacement of an index must be an index entry")
        groups.append(free_indices_for_entry(entry, extent))
    return merge_indices(*groups)


def _rewrite(
    root: nodes.Base, mapping: Mapping[_K, Construction], fields: _Fields, avoid: frozenset[Name]
) -> Construction:
    """Replace original matches once. Inserted values are already complete."""
    done: dict[nodes.Base, Construction] = dict(mapping.items())
    targets = frozenset(mapping)

    def visit(node: nodes.Base) -> Generator[nodes.Base, None, Construction]:
        if fields is nonlabels:
            known = cast("frozenset[Name] | None", vars(node).get("uflx.free_names"))
            if known is not None and targets.isdisjoint(known):
                return node
        current = _protect(node, avoid) if node.scope != () else node
        changes = {}
        for field in fields(current):
            value = construction_field(current, field)
            yield from construction_nodes(value)
            mapped = map_construction(value, done.__getitem__)
            if mapped is not value:
                if isinstance(current, nodes.Zero) and field in current.operand_fields:
                    mapped = _zero_free_indices(mapped)
                changes[field] = mapped
        result = rebuild_fields(current, changes) if len(changes) != 0 else current
        if result is not node and isinstance(result, nodes.Base) and result.scope != ():
            return result.canonical
        return result

    return resolve(root, visit, done)


def fill_slots(body: nodes.Base, values: Mapping[_K, nodes.Base]) -> nodes.Base:
    """Open slots whose addresses have already been separated from the inputs."""
    result = _rewrite(body, values, nonlabels, frozenset())
    assert isinstance(result, nodes.Base)
    return result


def substitute(
    node: nodes.Base, mapping: Mapping[_K, Construction], *, fields: _Fields = _structural
) -> Construction:
    """Keep both loose keys and loose replacement values outside local scopes."""
    if len(mapping) == 0:
        return node
    incoming = (*mapping, *construction_nodes(tuple(mapping.values())))
    return _rewrite(node, mapping, fields, loose_slots(incoming))


def replace(e: nodes.Base, mapping: Mapping[_K, Construction]) -> Construction:
    """Replace matching parts of a node, including its spaces and domains.

    Apply all replacements simultaneously to the original graph. Bound
    slots are protected and inserted free names stay free.

    **Simple** — Swap two operands in one pass.

    >>> from uflx.arithmetic import num
    >>> from uflx.binding import replace
    >>> a, b = num(2), num(3)
    >>> replace(a / b, {a: b, b: a}) == b / a
    True

    **Advanced** — Rebuild a vector expression in a larger space.

    >>> from uflx.binding import replace
    >>> from uflx.forms import function
    >>> from uflx.geometry import euclidean_space
    >>> plane, space = euclidean_space((2,)), euclidean_space((3,))
    >>> u = function(plane, "u")
    >>> replace(u + u, {plane: space}).value_shape
    (3,)
    """
    return substitute(e, mapping)


@overload
def substitute_values(
    node: nodes.AbstractExpression, mapping: Mapping[nodes.Index, Construction]
) -> nodes.AbstractExpression: ...


@overload
def substitute_values(
    node: nodes.AbstractExpression, mapping: Mapping[_K, _Replacement]
) -> nodes.AbstractExpression | _Replacement: ...


@overload
def substitute_values(node: nodes.Base, mapping: Mapping[_K, Construction]) -> Construction: ...


def substitute_values(node: nodes.Base, mapping: Mapping[_K, Construction]) -> Construction:
    """Replace free operands together while keeping spaces and labels fixed.

    The replacements may include evaluation points and index values. Free
    names in a replacement stay free inside the enclosing expression.

    **Simple** — Select a vector component by giving its index a value.

    >>> from uflx.binding import substitute_values
    >>> from uflx.forms import function
    >>> from uflx.geometry import euclidean_space
    >>> from uflx.tensors import index
    >>> v = function(euclidean_space((3,)), "v")
    >>> i = index("i")
    >>> substitute_values(v[i], {i: 1}) == v[1]
    True

    **Advanced** — Insert a free coefficient with the same name as a form argument.

    >>> from uflx.binding import alpha_equivalent, substitute_values
    >>> from uflx.forms import form, function
    >>> from uflx.geometry import euclidean_space
    >>> x, y, z = (function(euclidean_space(), name) for name in "xyz")
    >>> f = form(x * y, (y,))
    >>> result = substitute_values(f, {x: y})
    >>> alpha_equivalent(result, form(y * z, (z,)))
    True
    """
    return substitute(node, mapping, fields=_operands)
