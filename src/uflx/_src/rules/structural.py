# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Movement through tensor construction and binding."""

from __future__ import annotations

from collections.abc import Callable
from contextvars import ContextVar
from functools import partial
from typing import TypeAlias

from .. import nodes, protocols, types
from ..algorithms.reconstruction import map_value_fields
from ..algorithms.scheduler import resolve_requests
from ..algorithms.traversal import walk_graph
from ..binding.occurrence import occurs
from ..binding.substitution import freshen
from ..forms import apply
from ..nodes.arguments import argument_leaves
from ..nodes.structure import bind, dependencies

_Check: TypeAlias = Callable[
    [nodes.AbstractExpression, tuple[types.Argument[nodes.AbstractExpression], ...]], None
]
_checking: ContextVar[_Check | None] = ContextVar("indexed_application_check", default=None)


def application_retained(f: nodes.AbstractExpression) -> bool:
    """Keep arguments outside transforms that change their interpretation."""

    from ..nodes.static import field_terminal

    # ST17 can only commute application with D when freshening the derivative
    # variables preserves the spaces in which the arguments were supplied.
    if isinstance(f, nodes.DirectionalDerivative):
        return any(occurs(v, f.expression.argument_spaces) for v in f.bound())
    return isinstance(f, nodes.Function | nodes.Gradient | nodes.PullBack) or field_terminal(f)


def expand_application(node: nodes.AbstractExpression) -> nodes.AbstractExpression:
    if not isinstance(node, nodes.Apply) or application_retained(node.form):
        return node
    return _expand(node.form, node.arguments)


def _expand(
    f: nodes.AbstractExpression, args: tuple[types.Argument[nodes.AbstractExpression], ...]
) -> nodes.AbstractExpression:
    if isinstance(f, protocols.SupportsApplication):
        return f.expand_application(args)

    # Structural application is defined only for signatures derived from bindings.
    if type(f).argument_spaces is not nodes.AbstractExpression.argument_spaces:
        raise TypeError(f"no application rule for {type(f).__name__}")

    # Instantiate all formal parameters simultaneously, after avoiding capture.
    supply = {field: partial(apply, arguments=values) for field, values in bind(f, args).items()}
    return map_value_fields(freshen(f, args), supply)


def validate_indexed_application(
    f: nodes.AbstractExpression, args: tuple[types.Argument[nodes.AbstractExpression], ...]
) -> None:
    """Use ordinary application and Mesh validation when a family could change geometry."""
    if f.is_terminal:
        return
    values = argument_leaves(args)
    symbolic_forms = tuple(v for v in values if v.argument_spaces != () and not v.is_terminal)
    if symbolic_forms == () and all(v.free_indices == () for v in values):
        return
    # Nested Apply constructors submit their checks to the same traversal stack.
    if (request := _checking.get()) is not None:
        return request(f, args)

    visited: tuple[nodes.Base, ...] = tuple(walk_graph((f, *symbolic_forms), dependencies))
    coordinates = tuple(n.coordinate_function for n in visited if isinstance(n, nodes.Mesh))
    if coordinates != () and any(
        occurs(slot, coordinates)
        for n in visited
        if isinstance(n, nodes.Form)
        for slot in n.bound()
    ):
        resolve_requests(_check_application)(f, args)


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
        _ = _expand(f, args)
    finally:
        _checking.reset(token)
