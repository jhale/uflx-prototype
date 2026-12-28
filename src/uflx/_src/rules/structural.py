# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Movement through tensor construction and binding."""

from __future__ import annotations

from collections.abc import Callable
from contextvars import ContextVar
from typing import TypeAlias

from .. import nodes, protocols, types
from ..algorithms.reconstruction import map_value_fields
from ..algorithms.scheduler import resolve_requests
from ..algorithms.traversal import walk_graph
from ..binding.occurrence import occurs
from ..forms import form, function, partial
from ..nodes.arguments import argument_leaves
from ..nodes.caching import cached
from ..nodes.structure import bind, nodes_in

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
        return any(occurs(v, f.opened.body.argument_spaces) for v in f.bound())

    return isinstance(f, nodes.Function | nodes.Gradient | nodes.PullBack) or field_terminal(f)


def expand_application(node: nodes.AbstractExpression) -> nodes.AbstractExpression:
    if not isinstance(node, nodes.Partial):
        return node

    if () in node.arguments:
        return _open_partial(node)

    if application_retained(node.form):
        return node

    return _expand(node.form, node.arguments)


def _open_partial(node: nodes.Partial) -> nodes.AbstractExpression:
    """Expose the remaining slots as binders when lowering a partial application."""
    from ..binding.scope import instantiate

    f = node.form
    if isinstance(f, nodes.Form):
        inherited = len(node.arguments) - f.arity
        if all(arg == () for arg in node.arguments[:inherited]):
            outer = node.arguments[inherited:]
            return instantiate(f, tuple(None if x == () else x for x in outer))

    # Composite and abstract operators have no declarations to substitute into.
    args, names = complete_slots(node)

    return form(partial(f, *args), *names)


def complete_slots(
    node: nodes.Partial,
) -> tuple[
    tuple[types.Argument[nodes.AbstractExpression], ...],
    tuple[types.Argument[nodes.Function], ...],
]:
    """Fill open positions with distinct temporary parameters of their declared spaces."""
    names = tuple(
        function(space, ("partial", node.form, node.arguments, i))
        for i, space in enumerate(node.argument_spaces)
    )
    holes = iter(names)
    args = tuple(next(holes) if x == () else x for x in node.arguments)

    return args, names


def _expand(
    f: nodes.AbstractExpression, args: tuple[types.Argument[nodes.AbstractExpression], ...]
) -> nodes.AbstractExpression:
    if isinstance(f, protocols.SupportsApplication):
        return f.expand_application(args)

    # Structural application is defined only for signatures derived from bindings.
    if type(f).argument_spaces is not nodes.AbstractExpression.argument_spaces:
        raise TypeError(f"no application rule for {type(f).__name__}")

    # Instantiate all formal parameters simultaneously, after avoiding capture.
    values = bind(f, args)
    return map_value_fields(
        f,
        values.keys(),
        lambda field, child: partial(child, *values[field]),
        arguments=f.fresh_arguments(),
    )


@cached
def _dependencies(node: nodes.Base) -> tuple[nodes.Base, ...]:
    """Reuse construction edges when validating several applications of the same form."""
    return nodes_in(node, node.construction_fields)


def validate_indexed_application(node: nodes.Partial) -> None:
    """Use ordinary application and Mesh validation when a family could change geometry."""
    f, args = node.form, node.arguments
    if f.is_terminal:
        return

    values = argument_leaves(args)
    symbolic_forms = tuple(v for v in values if v.argument_spaces != () and not v.is_terminal)

    if symbolic_forms == () and all(v.free_indices == () for v in values):
        return

    if () in args:
        args, _ = complete_slots(node)

    # Nested Partial constructors submit their checks to the same traversal stack.
    if (request := _checking.get()) is not None:
        return request(f, args)

    visited: tuple[nodes.Base, ...] = tuple(walk_graph((f, *symbolic_forms), _dependencies))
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
