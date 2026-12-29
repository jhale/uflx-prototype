# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Check whether indexed arguments would give mesh coordinates free indices."""

from __future__ import annotations

from collections.abc import Callable
from contextvars import ContextVar
from typing import TypeAlias

from . import nodes, types
from .algorithms.scheduler import resolve_requests
from .algorithms.traversal import walk_graph
from .binding.occurrence import occurs
from .nodes.arguments import argument_leaves
from .nodes.caching import cached
from .nodes.structure import nodes_in
from .rules.applications import application_retained, apply_arguments, complete_slots

_Check: TypeAlias = Callable[
    [nodes.AbstractExpression, tuple[types.Argument[nodes.AbstractExpression], ...]], None
]
_checking: ContextVar[_Check | None] = ContextVar("indexed_application_check", default=None)


@cached
def _dependencies(node: nodes.Base) -> tuple[nodes.Base, ...]:
    """Follow spaces and domains, leaving identity labels opaque."""
    return nodes_in(node, node.lexical_fields)


def _requires_geometry_check(roots: tuple[nodes.AbstractExpression, ...]) -> bool:
    """Can any bound parameter supply mesh coordinates?"""
    visited = tuple(walk_graph(roots, _dependencies))
    coordinates = tuple(
        n.parameterisation for n in visited if isinstance(n, nodes.DomainMap) and n.is_chart
    )

    return coordinates != () and any(
        occurs(slot, coordinates)
        for n in visited
        if isinstance(n, nodes.Form)
        for slot in n.bound()
    )


def validate_indexed_application(node: nodes.Partial) -> None:
    """Use ordinary application and chart validation when a family could change geometry."""
    f, args = node.form, node.arguments
    if f.is_terminal:
        return

    values = argument_leaves(args)
    symbolic_forms = tuple(v for v in values if v.argument_spaces != () and not v.is_terminal)

    if symbolic_forms == () and all(v.free_indices == () for v in values):
        return

    # Nested Partial constructors share the traversal that established the risk.
    request = _checking.get()
    if request is None:
        if not _requires_geometry_check((f, *symbolic_forms)):
            return

        request = resolve_requests(_check_application)

    if () in args:
        args, _ = complete_slots(node)

    request(f, args)


def _check_application(
    request: _Check,
    f: nodes.AbstractExpression,
    args: tuple[types.Argument[nodes.AbstractExpression], ...],
) -> None:
    if isinstance(f, nodes.Gradient | nodes.PullBack):
        return request(f.expression, args)

    if application_retained(f):
        return

    token = _checking.set(request)

    try:
        _ = apply_arguments(f, args)
    finally:
        _checking.reset(token)
