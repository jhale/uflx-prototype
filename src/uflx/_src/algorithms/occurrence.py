# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Free occurrence queries over construction dependencies, values and metadata."""

from __future__ import annotations

import weakref
from collections.abc import Generator
from typing import cast

from ..nodes import Base, Function, ReferenceValue
from ..nodes.base import construction_field
from ..nodes.meshes import mapped_representation
from ..nodes.structure import construction_nodes, operands
from ..typing.nodes import Construction
from .binding import binding_signature
from .traversal import resolve


def occurs(target: Base, node: Construction) -> bool:
    """Test free occurrence through construction dependencies, excluding labels."""
    return _occurs(target, node, True)


def occurs_in_values(target: Base, node: Construction) -> bool:
    """Test free occurrence in values, holding domains and spaces fixed."""
    return _occurs(target, node, False)


def occurs_in_metadata(target: Base, node: Construction) -> bool:
    """Detect dependencies outside value/index operands, including nested metadata."""

    pending = list(construction_nodes(node))
    seen: set[Base] = set()

    while len(pending) > 0:
        current = pending.pop()
        if current in seen:
            continue
        seen.add(current)

        # A mapped function's reference coefficients are held fixed under mesh motion.
        if (
            isinstance(current, ReferenceValue)
            and isinstance(current.expression, Function)
            and current.expression.mapped_space == current.space
        ):
            if occurs(target, current.space.reference_space):
                return True
            continue

        signature = tuple(
            mapped.reference_space if (mapped := mapped_representation(s)) is not None else s
            for s in binding_signature(current)
        )
        if occurs(target, signature):
            return True

        for field in _scoped(current, True, bound_in(target, current)):
            operand = construction_field(current, field)
            if field in (*current.value_fields, *current.index_fields):
                pending.extend(construction_nodes(operand))
            elif occurs(target, operand):
                return True

    return False


def _occurs(target: Base, node: Construction, dependencies: bool) -> bool:
    cache_name = "occurrences" if dependencies else "value_occurrences"
    done: dict[tuple[Base, Base], bool] = {}

    def visit(query: tuple[Base, Base]) -> Generator[tuple[Base, Base], None, bool]:
        needle, current = query
        memo = cast("weakref.WeakKeyDictionary[Base, bool] | None", vars(current).get(cache_name))
        if memo is None:
            memo = weakref.WeakKeyDictionary[Base, bool]()
            vars(current)[cache_name] = memo
        elif needle in memo:
            return memo[needle]

        found = current == needle
        if not found and dependencies:
            for child in construction_nodes(binding_signature(current)):
                yield needle, child
                if done[needle, child]:
                    found = True
                    break

        if not found:
            shadowed = False
            for name in current.bound():
                yield name, needle
                if done[name, needle]:
                    shadowed = True
                    break

            for child in operands(current, _scoped(current, dependencies, shadowed)):
                yield needle, child
                if done[needle, child]:
                    found = True
                    break

        memo[needle] = found
        return found

    return any(resolve((target, child), visit, done) for child in construction_nodes(node))


def _scoped(node: Base, dependencies: bool, shadowed: bool) -> list[str]:
    fields = node.argument_names if dependencies else (*node.value_fields, *node.index_fields)
    return [
        name
        for name in fields
        if name not in (*node.labels, *node.binding_fields)
        and not (shadowed and name in node.scope)
    ]


def bound_in(target: Base, node: Base, dependencies: bool = True) -> bool:
    """Whether the target contains a name bound on entering this scope."""
    return any(_occurs(name, target, dependencies) for name in node.bound())
