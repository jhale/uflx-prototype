# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Free occurrence queries over construction dependencies, values and metadata."""

from __future__ import annotations

import weakref
from collections.abc import Generator
from dataclasses import Field
from typing import cast

from .. import nodes
from ..algorithms.scheduler import resolve
from ..nodes.base import construction_field, template
from ..nodes.meshes import mapped_representation
from ..nodes.structure import construction_nodes, nodes_in
from ..types import Construction
from .scope import binding_signature


def occurs(target: nodes.Base, node: Construction) -> bool:
    """Check whether a target occurs free anywhere in a node's construction.

    This includes spaces and domains and skips labels. A name is free
    where no enclosing declaration binds it.

    **Simple** — Check whether an expression uses a coefficient.

    >>> from uflx.binding import occurs
    >>> from uflx.forms import function
    >>> from uflx.forms import tensor_space
    >>> u = function(tensor_space(), "u")
    >>> occurs(u, u * u)
    True

    **Advanced** — Distinguish a bound argument from its space and a free coefficient.

    >>> from uflx.binding import occurs
    >>> from uflx.forms import form, function
    >>> from uflx.forms import tensor_space
    >>> V = tensor_space()
    >>> u, v = function(V, "u"), function(V, "v")
    >>> f = form(u * v, (v,))
    >>> occurs(v, f), occurs(V, f), occurs(u, f)
    (False, True, True)
    """
    return _occurs(target, node, construction=True)


def occurs_in_values(target: nodes.Base, node: Construction) -> bool:
    """Check whether a target occurs free in the mathematical operands.

    Follow values and evaluation points while holding spaces and domains
    fixed. Use ``occurs`` to include those spaces and domains in the search.

    **Simple** — Distinguish a function from its space.

    >>> from uflx.binding import occurs_in_values
    >>> from uflx.forms import function
    >>> from uflx.forms import tensor_space
    >>> V = tensor_space()
    >>> u = function(V, "u")
    >>> occurs_in_values(u, u * u), occurs_in_values(V, u * u)
    (True, False)

    **Advanced** — Detect a dependency on the point where a field is evaluated.

    >>> from uflx.binding import occurs_in_values
    >>> from uflx.calculus import coordinate
    >>> from uflx.forms import function
    >>> from uflx.geometry import domain_map, euclidean_space, pull_back
    >>> point, plane = euclidean_space(0), euclidean_space(2)
    >>> from uflx.forms import tensor_space
    >>> position = function(tensor_space((2,)), "position")
    >>> sample = pull_back(coordinate(plane), domain_map(point, position, plane))
    >>> occurs_in_values(position, sample)
    True
    """
    return _occurs(target, node, construction=False)


def occurs_in_metadata(target: nodes.Base, node: Construction) -> bool:
    """Detect dependencies outside the operands, including nested metadata."""

    pending = list(construction_nodes(node))
    seen: set[nodes.Base] = set()

    while len(pending) > 0:
        current = pending.pop()
        if current in seen:
            continue
        seen.add(current)

        # A mapped function's reference coefficients are held fixed under mesh motion.
        if (
            isinstance(current, nodes.ReferenceValue)
            and isinstance(current.expression, nodes.Function)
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

        for field in _scoped(current, current.construction_fields, bound_in(target, current)):
            operand = construction_field(template(current), field)
            if field in current.operand_fields:
                pending.extend(construction_nodes(operand))
            elif occurs(target, operand):
                return True

    return False


def _occurs(target: nodes.Base, node: Construction, *, construction: bool) -> bool:
    cache_name = "uflx.occurrences" if construction else "uflx.value_occurrences"
    done: dict[tuple[nodes.Base, nodes.Base], bool] = {}

    def visit(
        query: tuple[nodes.Base, nodes.Base],
    ) -> Generator[tuple[nodes.Base, nodes.Base], None, bool]:
        needle, current = query
        memo = cast(
            "weakref.WeakKeyDictionary[nodes.Base, bool] | None", vars(current).get(cache_name)
        )
        if memo is None:
            memo = weakref.WeakKeyDictionary[nodes.Base, bool]()
            vars(current)[cache_name] = memo
        elif needle in memo:
            return memo[needle]

        found = current == needle
        if not found and construction:
            for child in construction_nodes(binding_signature(current)):
                yield needle, child
                if done[needle, child]:
                    found = True
                    break

        if not found:
            shadowed = False
            for name in template(current).bound():
                yield name, needle
                if done[name, needle]:
                    shadowed = True
                    break

            fields = current.construction_fields if construction else current.operand_fields
            for child in nodes_in(template(current), _scoped(current, fields, shadowed)):
                yield needle, child
                if done[needle, child]:
                    found = True
                    break

        memo[needle] = found
        return found

    return any(resolve((target, child), visit, done) for child in construction_nodes(node))


def _scoped(
    node: nodes.Base, fields: tuple[Field[Construction], ...], shadowed: bool
) -> list[Field[Construction]]:
    return [
        field
        for field in fields
        if field not in (*node.labels, *node.binding_fields)
        and not (shadowed and field in node.scope)
    ]


def bound_in(target: nodes.Base, node: nodes.Base) -> bool:
    """Whether the target contains a name bound on entering this scope."""
    return any(occurs(name, target) for name in template(node).bound())
