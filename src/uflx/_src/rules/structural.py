# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Movement through tensor construction and binding."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from contextvars import ContextVar
from typing import TypeAlias, TypeVar

from ..algorithms.occurrence import occurs
from ..algorithms.substitution import freshen
from ..algorithms.traversal import map_values, resolve_requests, walk
from ..forms import apply
from ..nodes import AbstractExpression, Apply, Base, Form, Gradient, Mesh, PullBack
from ..nodes.arguments import argument_leaves
from ..nodes.structure import dependencies
from ..typing import Argument
from ..typing.nodes import Construction, SupportsApplication

_Expression = TypeVar("_Expression", bound=AbstractExpression)
_Arguments: TypeAlias = tuple[Argument[AbstractExpression], ...]
_Check: TypeAlias = Callable[[AbstractExpression, _Arguments], None]
_checking: ContextVar[_Check | None] = ContextVar("indexed_application_check", default=None)


def commute(
    f: _Expression,
    transform: Callable[[AbstractExpression], AbstractExpression],
    avoid: Sequence[Construction],
    independent: Callable[[AbstractExpression], bool],
    at: Callable[[AbstractExpression], AbstractExpression] = lambda e: e,
) -> _Expression:
    """Move an operation through the node's declared operands, keeping other values fixed."""
    from ..nodes.structure import nodes_in

    unchanged = tuple(name for name in f.value_fields if name not in f.commuting)
    if any(
        isinstance(value, AbstractExpression) and not independent(value)
        for value in nodes_in(f, unchanged)
    ):
        raise TypeError(f"cannot commute through dependent operands of {type(f).__name__}")
    fresh = freshen(f, avoid)
    return map_values(map_values(fresh, at, unchanged), transform, f.commuting)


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


def _expand(f: AbstractExpression, arguments: _Arguments) -> AbstractExpression:
    match f:
        case SupportsApplication():
            return f.expand_application(arguments)
        case _ if f.commuting != ():
            return commute(
                f,
                lambda operand: apply(operand, arguments),
                arguments,
                lambda operand: operand.argument_spaces == (),
            )
        case _:
            raise TypeError(f"no application rule for {type(f).__name__}")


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
    if application_retained(f) or (not isinstance(f, SupportsApplication) and f.commuting == ()):
        return
    token = _checking.set(request)
    try:
        _ = _expand(f, args)
    finally:
        _checking.reset(token)
