# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Simultaneous substitution on graphs with anonymous binders.

Public rewrites open binders with fresh names. Only slot filling walks the private template.
"""

from __future__ import annotations

from collections.abc import Callable, Generator, Mapping
from dataclasses import Field
from typing import TypeAlias, TypeVar, cast, overload

from .. import nodes, types
from ..algorithms.reconstruction import map_construction, rebuild_fields
from ..algorithms.scheduler import resolve
from ..nodes.base import template
from ..nodes.structure import construction_nodes
from ..types import Construction
from .locally_nameless import Name, nonlabels

_K = TypeVar("_K", bound=nodes.Base)
_Replacement = TypeVar("_Replacement", bound=Construction)
_Fields: TypeAlias = Callable[[nodes.Base], tuple[Field[Construction], ...]]


def _structural(node: nodes.Base) -> tuple[Field[Construction], ...]:
    return node.construction_fields


def _operands(node: nodes.Base) -> tuple[Field[Construction], ...]:
    return node.operand_fields


def _zero_free_indices(mapped: Construction) -> tuple[tuple[nodes.Index, types.Extent], ...]:
    from ..nodes.validation import free_indices_for_entry, merge_indices

    # Zero's free-index signature changes when an index is selected or gathered.
    groups = []
    for entry, extent in cast("tuple[tuple[Construction, types.Extent], ...]", mapped):
        if not (type(entry) is int or isinstance(entry, nodes.Index | nodes.AbstractExpression)):
            raise TypeError("replacement of an index must be an index entry")
        groups.append(free_indices_for_entry(entry, extent))
    return merge_indices(*groups)


def _rewrite(root: nodes.Base, mapping: Mapping[_K, Construction], fields: _Fields) -> Construction:
    """Replace original matches once. Inserted values are already complete."""
    done: dict[nodes.Base, Construction] = dict(mapping.items())
    targets = frozenset(mapping)

    def visit(node: nodes.Base) -> Generator[nodes.Base, None, Construction]:
        if fields is nonlabels:
            known = cast("frozenset[Name] | None", vars(node).get("uflx.free_names"))
            if known is not None and targets.isdisjoint(known):
                return node
            arguments = template(node).construction_arguments
        else:
            arguments = node.fresh_arguments()
        selected = fields(node)
        changes = {}
        for field, value in zip(node.construction_fields, arguments, strict=True):
            if field not in selected:
                continue
            yield from construction_nodes(value)
            mapped = map_construction(value, done.__getitem__)
            if mapped is not value:
                if isinstance(node, nodes.Zero) and field in node.operand_fields:
                    mapped = _zero_free_indices(mapped)
                changes[field] = mapped
        if len(changes) == 0:
            return node
        result = rebuild_fields(node, changes, arguments=arguments)
        if isinstance(result, nodes.Base) and node.scope != () and fields is not nonlabels:
            return result.canonical
        return result

    return resolve(root, visit, done)


def fill_slots(body: nodes.Base, values: Mapping[_K, nodes.Base | int]) -> nodes.Base:
    """Supply private slots or free names in the body and its metadata."""
    result = _rewrite(body, values, nonlabels)
    assert isinstance(result, nodes.Base)
    return result


def substitute(
    node: nodes.Base, mapping: Mapping[_K, Construction], *, fields: _Fields = _structural
) -> Construction:
    """Simultaneously replace free occurrences."""
    return _rewrite(node, mapping, fields) if len(mapping) != 0 else node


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
