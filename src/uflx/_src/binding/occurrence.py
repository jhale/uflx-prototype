# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Free occurrence queries over construction dependencies, values and metadata."""

from __future__ import annotations

from collections.abc import Generator
from dataclasses import Field

from .. import nodes
from ..algorithms.scheduler import resolve
from ..algorithms.traversal import walk_graph
from ..nodes.base import construction_field, template
from ..nodes.structure import construction_nodes, nodes_in
from ..types import Construction
from .analysis import occurrence_cache
from .scope import binding_signature


def free_variables(expression: nodes.AbstractExpression) -> tuple[nodes.Variable, ...]:
    """Collect unbound variables in value order, excluding labels and types.

    **Simple** — Repeated uses of the same variable give one entry.

    >>> from uflx.binding import free_variables
    >>> from uflx.forms import variable
    >>> from uflx.spaces import euclidean_space
    >>> u = variable("u", euclidean_space())
    >>> free_variables(u * u) == (u,)
    True

    **Advanced** — Binding the test function leaves the coefficient free.

    >>> from uflx.binding import free_variables
    >>> from uflx.forms import operator, variable
    >>> from uflx.spaces import euclidean_space
    >>> v, c = (variable(name, euclidean_space()) for name in ("v", "c"))
    >>> free_variables(operator(c * v, v)) == (c,)
    True
    """
    from .locally_nameless import is_bound

    # Canonical slots distinguish bound uses from free variables with the same label.
    return tuple(
        n
        for n in walk_graph((expression,), lambda n: nodes_in(template(n), n.operand_fields))
        if isinstance(n, nodes.Variable) and not is_bound(n)
    )


def occurs(target: nodes.Base, node: Construction) -> bool:
    """Check whether a target occurs free anywhere in a node's construction.

    This includes spaces and domains and skips labels. A name is free
    where no enclosing declaration binds it.

    **Simple** — Check whether an expression uses a coefficient.

    >>> from uflx.binding import occurs
    >>> from uflx.forms import variable
    >>> from uflx.spaces import euclidean_space
    >>> u = variable("u", euclidean_space())
    >>> occurs(u, u * u)
    True

    **Advanced** — Distinguish a bound argument from its space and a free coefficient.

    >>> from uflx.binding import occurs
    >>> from uflx.forms import operator, variable
    >>> from uflx.spaces import euclidean_space
    >>> V = euclidean_space()
    >>> u, v = variable("u", V), variable("v", V)
    >>> f = operator(u * v, v)
    >>> occurs(v, f), occurs(V, f), occurs(u, f)
    (False, True, True)
    """
    done: dict[tuple[nodes.Base, nodes.Base], bool] = {}

    def visit(
        query: tuple[nodes.Base, nodes.Base],
    ) -> Generator[tuple[nodes.Base, nodes.Base], None, bool]:
        needle, current = query
        memo = occurrence_cache(current)
        if needle in memo:
            return memo[needle]

        found = current == needle
        if not found:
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

            for child in nodes_in(template(current), _scoped(current, shadowed)):
                yield needle, child
                if done[needle, child]:
                    found = True
                    break

        memo[needle] = found
        return found

    return any(resolve((target, child), visit, done) for child in construction_nodes(node))


def occurs_in_metadata(target: nodes.Base, node: Construction) -> bool:
    """Detect dependencies outside the operands, including nested metadata."""

    pending = list(construction_nodes(node))
    seen: set[nodes.Base] = set()

    while len(pending) > 0:
        current = pending.pop()
        if current in seen:
            continue

        seen.add(current)

        if occurs(target, binding_signature(current)):
            return True

        for field in _scoped(current, bound_in(target, current)):
            operand = construction_field(template(current), field)
            if field in current.operand_fields:
                pending.extend(construction_nodes(operand))
            elif occurs(target, operand):
                return True

    return False


def _scoped(node: nodes.Base, shadowed: bool) -> list[Field[Construction]]:
    return [
        field
        for field in node.lexical_fields
        if field not in node.binding_fields and not (shadowed and field in node.scope)
    ]


def bound_in(target: nodes.Base, node: nodes.Base) -> bool:
    """Whether the target contains a name bound on entering this scope."""
    return any(occurs(name, target) for name in template(node).bound())
