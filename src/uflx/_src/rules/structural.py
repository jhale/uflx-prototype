# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Movement through tensor construction and binding."""

from __future__ import annotations

from collections.abc import Callable
from contextvars import ContextVar
from typing import TypeAlias, cast

from ..algorithms.occurrence import occurs
from ..algorithms.substitution import freshen
from ..algorithms.traversal import map_construction, rebuild, resolve_requests, walk
from ..forms import apply
from ..nodes import AbstractExpression, Apply, Base, Form, Gradient, Mesh, PullBack
from ..nodes.arguments import argument_leaves
from ..nodes.base import construction_field
from ..nodes.structure import bind, dependencies
from ..typing import Argument
from ..typing.nodes import SupportsApplication

_Arguments: TypeAlias = tuple[Argument[AbstractExpression], ...]
_Check: TypeAlias = Callable[[AbstractExpression, _Arguments], None]
_checking: ContextVar[_Check | None] = ContextVar("indexed_application_check", default=None)


def application_retained(f: AbstractExpression) -> bool:
    """Keep arguments outside transforms that change their interpretation."""
    from ..nodes import DirectionalDerivative, Function, Gradient, PullBack
    from ..nodes.static import field_terminal

    # ST17 can only commute application with D when freshening the derivative
    # variables preserves the spaces in which the arguments were supplied.
    if isinstance(f, DirectionalDerivative):
        return any(occurs(v, f.argument_spaces) for v in f.bound())
    return isinstance(f, Function | Gradient | PullBack) or field_terminal(f)


def expand_application(node: AbstractExpression) -> AbstractExpression:
    if not isinstance(node, Apply) or application_retained(node.form):
        return node
    return _expand(node.form, node.arguments)


def _expand(f: AbstractExpression, args: _Arguments) -> AbstractExpression:
    if isinstance(f, SupportsApplication):
        return f.expand_application(args)

    # Structural application is defined only for signatures derived from bindings.
    if type(f).argument_spaces is not AbstractExpression.argument_spaces:
        raise TypeError(f"no application rule for {type(f).__name__}")

    # Instantiate all formal parameters simultaneously, after avoiding capture.
    body = freshen(f, args)

    def supply(operand: Base, values: _Arguments) -> Base:
        return apply(operand, values) if isinstance(operand, AbstractExpression) else operand

    changes = {
        field: map_construction(construction_field(body, field), lambda v: supply(v, values))
        for field, values in bind(f, args).items()
    }
    return cast(AbstractExpression, rebuild(body, **changes))


def validate_indexed_application(f: AbstractExpression, args: _Arguments) -> None:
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

    nodes: tuple[Base, ...] = tuple(walk((f, *symbolic_forms), dependencies))
    coordinates = tuple(n.coordinate_function for n in nodes if isinstance(n, Mesh))
    if coordinates != () and any(
        occurs(slot, coordinates) for n in nodes if isinstance(n, Form) for slot in n.bound()
    ):
        resolve_requests(_check_application)(f, args)


def _check_application(request: _Check, f: AbstractExpression, args: _Arguments) -> None:
    if isinstance(f, Gradient | PullBack):
        return request(f.expression, args)
    if application_retained(f):
        return
    token = _checking.set(request)
    try:
        _ = _expand(f, args)
    finally:
        _checking.reset(token)
