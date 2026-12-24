# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Simultaneous substitution on graphs with anonymous binders.

A height-preserving value substitution can walk private templates directly.
"""

from __future__ import annotations

from collections.abc import Generator, Mapping
from dataclasses import Field
from typing import TypeVar, cast, overload

from .. import nodes, types
from ..algorithms.reconstruction import map_construction, rebuild_fields
from ..algorithms.scheduler import resolve
from ..nodes.base import template
from ..nodes.structure import construction_nodes
from ..types import Construction
from . import locally_nameless

_K = TypeVar("_K", bound=nodes.Base)
_Replacement = TypeVar("_Replacement", bound=Construction)


def _zero_free_indices(mapped: Construction) -> tuple[tuple[nodes.Index, types.Extent], ...]:
    from ..nodes.validation import free_indices_for_entry, merge_indices

    # Zero's free-index signature changes when an index is selected or gathered.
    groups = []
    for entry, extent in cast("tuple[tuple[Construction, types.Extent], ...]", mapped):
        if not (type(entry) is int or isinstance(entry, nodes.Index | nodes.AbstractExpression)):
            raise TypeError("replacement of an index must be an index entry")
        groups.append(free_indices_for_entry(entry, extent))
    return merge_indices(*groups)


def _rewrite_fields(
    node: nodes.Base,
    arguments: tuple[Construction, ...],
    fields: tuple[Field[Construction], ...],
    done: Mapping[nodes.Base, Construction],
) -> Generator[nodes.Base, None, Construction]:
    """Visit selected arguments and rebuild once if any child changed."""
    changes = {}
    for field, value in zip(node.construction_fields, arguments, strict=True):
        if field not in fields:
            continue
        yield from construction_nodes(value)
        mapped = map_construction(value, done.__getitem__)
        if mapped is value:
            continue
        if isinstance(node, nodes.Zero) and field in node.operand_fields:
            mapped = _zero_free_indices(mapped)
        changes[field] = mapped
    if len(changes) == 0:
        return node
    return rebuild_fields(node, changes, arguments=arguments)


def _replace_free(
    root: nodes.Base,
    mapping: Mapping[_K, Construction],
    *,
    operands: bool,
    canonical: bool,
) -> Construction:
    """Replace matching fields, opening scopes when names could collide."""
    if len(mapping) == 0:
        return root

    # Inserted values are complete, even if they contain another replacement key.
    done: dict[nodes.Base, Construction] = dict(mapping.items())

    indices = (
        frozenset(mapping)
        if canonical and operands and all(isinstance(key, nodes.Index) for key in mapping)
        else None
    )

    def visit(node: nodes.Base) -> Generator[nodes.Base, None, Construction]:
        if indices is not None and (used := vars(node).get("uflx.indices")) is not None:
            if indices.isdisjoint(cast("frozenset[nodes.Index]", used)):
                return node
        arguments = template(node).construction_arguments if canonical else node.fresh_arguments()
        fields = node.operand_fields if operands else node.construction_fields
        return (yield from _rewrite_fields(node, arguments, fields, done))

    return resolve(root, visit, done)


def fill_slots(body: nodes.Base, values: Mapping[_K, nodes.Base | int]) -> nodes.Base:
    """Fill private slots and metadata directly, preserving labels and enclosing scopes."""
    if len(values) == 0:
        return body

    done: dict[nodes.Base, Construction] = dict(values.items())
    targets = frozenset(values)
    indices = all(isinstance(k, nodes.Index) for k in targets)

    def visit(node: nodes.Base) -> Generator[nodes.Base, None, Construction]:
        if indices and node is not body and (used := vars(node).get("uflx.indices")) is not None:
            if targets.isdisjoint(cast("frozenset[nodes.Index]", used)):
                return node
        known = cast("frozenset[locally_nameless.Name] | None", vars(node).get("uflx.free_names"))
        if known is not None and targets.isdisjoint(known):
            return node
        arguments = template(node).construction_arguments
        # For ordinary nodes every field is lexical. Map the argument tuple
        # once, leaving special constructors and opaque labels to the general path.
        if node.labels == () and not isinstance(
            node, nodes.Zero | nodes.ConjugateSpace | nodes.DualSpace
        ):
            yield from construction_nodes(arguments)
            mapped = map_construction(arguments, done.__getitem__)
            if mapped is arguments:
                return node
            assert isinstance(mapped, tuple)
            return type(node)(*mapped)
        return (yield from _rewrite_fields(node, arguments, locally_nameless.nonlabels(node), done))

    result = resolve(body, visit, done)
    assert isinstance(result, nodes.Base)
    # A deeper or shallower replacement can change enclosing slot addresses.
    if result is not body and any(
        locally_nameless.height(name) != locally_nameless.height(value)
        for name, value in values.items()
    ):
        return locally_nameless.close(result)
    return result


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

    # Structural substitution can even change the declaration's space.
    def free_index(value: Construction) -> bool:
        return isinstance(value, nodes.Index) and not locally_nameless.is_bound(value)

    fixed = all(free_index(i) and (type(v) is int or free_index(v)) for i, v in mapping.items())
    return _replace_free(e, mapping, operands=False, canonical=fixed)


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

    >>> from uflx.binding import substitute_values
    >>> from uflx.forms import form, function
    >>> from uflx.geometry import euclidean_space
    >>> x, y, z = (function(euclidean_space(), name) for name in "xyz")
    >>> f = form(x * y, (y,))
    >>> result = substitute_values(f, {x: y})
    >>> result is form(y * z, (z,))
    True
    """
    # An inserted scope of different height can move enclosing declarations.
    stable = all(
        isinstance(value, nodes.Base | int)
        and locally_nameless.height(key) == locally_nameless.height(value)
        for key, value in mapping.items()
    )
    return _replace_free(node, mapping, operands=True, canonical=stable)
