# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Binding facts stored on the node whose graph they describe.

Height and index dependencies come from the same bottom-up traversal.
Substitution uses cached indices to skip unrelated branches. Closing a scope
records free names so later closures can reuse it. A missing cache entry
says nothing about dependencies.
"""

from __future__ import annotations

from collections.abc import Generator
from dataclasses import dataclass
from typing import cast
from weakref import WeakKeyDictionary

from .. import nodes
from ..algorithms.scheduler import resolve
from ..nodes.base import Base, template
from ..nodes.structure import dependencies_without_labels

Name = nodes.Function | nodes.Index


@dataclass(frozen=True, slots=True)
class Summary:
    """Longest binder path and unbound indices, including spaces, domains and extents."""

    height: int
    indices: frozenset[nodes.Index]


def _cached(node: Base) -> Summary | None:
    return cast("Summary | None", vars(node).get("uflx.binding"))


def analyse(root: Base) -> Summary:
    """Compute both facts once per shared node, ignoring opaque labels."""
    done: dict[Base, Summary] = {}

    def visit(node: Base) -> Generator[Base, None, Summary]:
        if (cached := _cached(node)) is not None:
            return cached

        # Storing this on the index itself would create a reference cycle.
        if isinstance(node, nodes.Index):
            return Summary(0, frozenset((node,)))

        raw = template(node)
        children = dependencies_without_labels(raw)
        yield from children

        depth = 0
        indices: set[nodes.Index] = set()
        for child in children:
            facts = done[child]
            depth = max(depth, facts.height)
            indices.update(facts.indices)

        if isinstance(node, nodes.IndexSum | nodes.ComponentTensor):
            indices.difference_update(node.canonical.indices)

        result = Summary(depth + bool(raw.bound()), frozenset(indices))
        vars(node)["uflx.binding"] = result
        return result

    return resolve(root, visit, done)


def height(node: Base | int) -> int:
    return 0 if isinstance(node, int) else analyse(node).height


def cached_indices(node: Base) -> frozenset[nodes.Index] | None:
    facts = _cached(node)
    return None if facts is None else facts.indices


def cached_free_names(node: Base) -> frozenset[Name] | None:
    return cast("frozenset[Name] | None", vars(node).get("uflx.free_names"))


def cache_free_names(node: Base, names: frozenset[Name]) -> None:
    vars(node)["uflx.free_names"] = names


def occurrence_cache(node: Base, *, construction: bool) -> WeakKeyDictionary[Base, bool]:
    """Keep structural and operand queries separate without retaining their targets."""
    key = "uflx.occurrences" if construction else "uflx.value_occurrences"
    memo = cast("WeakKeyDictionary[Base, bool] | None", vars(node).get(key))

    if memo is None:
        memo = WeakKeyDictionary[Base, bool]()
        vars(node)[key] = memo

    return memo
