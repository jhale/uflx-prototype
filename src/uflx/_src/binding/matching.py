# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Find original substitution matches before choosing fresh binder names."""

from __future__ import annotations

from collections.abc import Callable, Generator
from dataclasses import Field
from functools import cache
from typing import TypeAlias

from .. import nodes
from ..algorithms.scheduler import resolve
from ..nodes.base import construction_field
from ..nodes.structure import nodes_in
from ..types import Construction
from .occurrence import bound_in

Fields: TypeAlias = Callable[[nodes.Base], tuple[Field[Construction], ...]]
_Keys: TypeAlias = frozenset[nodes.Base]
_Query: TypeAlias = tuple[nodes.Base, _Keys]


def operand_fields(node: nodes.Base) -> tuple[Field[Construction], ...]:
    return node.operand_fields


def nonlabels(node: nodes.Base) -> tuple[Field[Construction], ...]:
    """A lexical rename never changes a name embedded in another label."""
    if node.labels == ():
        return node.construction_fields
    return tuple(field for field in node.construction_fields if field not in node.labels)


def replacement_fields(node: nodes.Base) -> tuple[Field[Construction], ...]:
    """Explicit replacement updates derived labels but fresh names keep their identity."""
    if node.labels == ():
        return node.construction_fields
    return tuple(
        field
        for field in node.construction_fields
        if field not in node.labels or not _fixed_label(construction_field(node, field))
    )


def _fixed_label(label: Construction) -> bool:
    return isinstance(label, tuple) and label[:1] == ("uflx.rename",)


def argument_fields(node: nodes.Base) -> tuple[Field[Construction], ...]:
    """Supplying a slot preserves coefficient labels but updates derived indices."""
    return replacement_fields(node) if isinstance(node, nodes.Index) else nonlabels(node)


class Matches:
    """Separate structural reachability from free, outermost matches (SB07-SB08)."""

    def __init__(self, fields: Fields) -> None:
        self.fields = fields

        @cache
        def children(node: nodes.Base) -> tuple[nodes.Base, ...]:
            # Lexical renames can reach every non-label field, even declarations.
            # Only explicit substitutions can reach a label.
            if node.labels == ():
                return nodes_in(node, node.construction_fields)
            selected = fields(node)
            return nodes_in(
                node, [f for f in node.construction_fields if f not in node.labels or f in selected]
            )

        self.children = children
        self.active: dict[_Query, _Keys] = {}
        self.reachable: dict[tuple[nodes.Base, nodes.Base], bool] = {}
        self.matched: dict[_Query, _Keys] = {}

    def visible(self, node: nodes.Base, key: nodes.Base) -> bool:
        """Drop shadowed keys and irrelevant context before memoising a shared body."""
        return not bound_in(key, node) and resolve((node, key), self.contains, self.reachable)

    def contains(
        self, query: tuple[nodes.Base, nodes.Base]
    ) -> Generator[tuple[nodes.Base, nodes.Base], None, bool]:
        node, key = query
        if node == key:
            return True
        for child in self.children(node):
            yield child, key
            if self.reachable[child, key]:
                return True
        return False

    def eligible(self, node: nodes.Base, keys: _Keys) -> _Keys:
        query = (node, keys)
        if query not in self.active:
            self.active[query] = frozenset(key for key in keys if self.visible(node, key))
        return self.active[query]

    def in_scope(self, node: nodes.Base, keys: _Keys) -> set[nodes.Base]:
        """Collect matches in the body and selected declarations, excluding labels."""
        if len(keys) == 0:
            return set()
        found: set[nodes.Base] = set()
        selected = tuple(field for field in self.fields(node) if field in node.scope)
        for child in nodes_in(node, selected):
            found.update(resolve((child, keys), self.outermost, self.matched))
        return found

    def outermost(self, query: _Query) -> Generator[_Query, None, _Keys]:
        node, keys = query
        if node in keys:
            return frozenset((node,))
        found: set[nodes.Base] = set()
        for field in self.fields(node):
            if field in node.labels:
                continue
            active = self.eligible(node, keys) if field in node.scope else keys
            if len(active) == 0:
                continue
            for child in nodes_in(node, (field,)):
                yield child, active
                found.update(self.matched[child, active])
        return frozenset(found)
