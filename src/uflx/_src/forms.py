# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

from __future__ import annotations

from collections.abc import Callable
from functools import Placeholder, _PlaceholderType
from typing import TypeAlias, cast, overload

from . import nodes, types
from .nodes.arguments import argument_leaves
from .nodes.validation import product_scalar_type
from .types import Construction

_Space: TypeAlias = nodes.AbstractSpace | tuple["_Space", ...]
_Function: TypeAlias = nodes.Function | tuple["_Function", ...]


@overload
def function(
    space: nodes.AbstractSpace, label: str | tuple[Construction, ...]
) -> nodes.Function: ...


@overload
def function(
    space: tuple[nodes.AbstractSpace, ...], label: str | tuple[Construction, ...]
) -> tuple[nodes.Function, ...]: ...


@overload
def function(
    space: _Space,
    label: str | tuple[Construction, ...],
) -> _Function: ...


def function(space: _Space, label: str | tuple[Construction, ...]) -> _Function:
    """Name a function or a tuple of functions with the same grouping as the spaces.

    Each tuple needs at least two members and all leaves must share a scalar type.
    A leaf at zero-based path p has label ``("uflx.function", label, p)``.
    """
    if not isinstance(space, tuple):
        return nodes.Function(space, label)

    _ = product_scalar_type(space)

    def visit(member: _Space, path: tuple[int, ...]) -> _Function:
        if isinstance(member, tuple):
            return tuple(visit(child, (*path, i)) for i, child in enumerate(member))

        return nodes.Function(member, ("uflx.function", label, path))

    return visit(space, ())


_Parameter: TypeAlias = nodes.Function | nodes.Conjugate | tuple["_Parameter", ...]
_Builder: TypeAlias = Callable[..., nodes.AbstractExpression]


@overload
def form(expression: nodes.AbstractExpression, /, *arguments: _Parameter) -> nodes.Form: ...


@overload
def form(builder: _Builder, /, *spaces: _Space) -> nodes.Form: ...


def form(
    expression: nodes.AbstractExpression | _Builder, /, *arguments: _Parameter | _Space
) -> nodes.Form:
    """Bind one slot per argument or call a builder once with one parameter per space.

    A tuple declares a single mixed slot, just as in partial.
    """
    if isinstance(expression, nodes.AbstractExpression):
        return nodes.Form(expression, cast(tuple[_Parameter, ...], arguments))

    from .scoped_builders import stage_form

    return nodes.Form(*stage_form(expression, cast(tuple[_Space, ...], arguments)))


def apply_slots(
    expression: nodes.AbstractExpression,
    slots: tuple[types.Argument[nodes.AbstractExpression], ...],
) -> nodes.Partial:
    """Apply a complete slot vector, with () marking an unfilled slot."""
    if isinstance(expression, nodes.Partial):
        supplied = iter(slots)
        return nodes.Partial(
            expression.form, tuple(next(supplied) if a == () else a for a in expression.arguments)
        )

    return nodes.Partial(expression, slots)


def partial(
    expression: nodes.AbstractExpression,
    /,
    *arguments: types.Argument[nodes.AbstractExpression] | _PlaceholderType,
) -> nodes.AbstractExpression:
    """Supply slots in argument_spaces order, leaving placeholders and trailing slots open.

    A tuple supplies one mixed slot. Further calls fill the open slots in order.
    Use expand_applications to substitute into explicit forms.
    """
    size = len(expression.argument_spaces)
    if len(arguments) > size:
        raise ValueError("too many arguments for application")

    if all(arg is Placeholder for arg in arguments):
        return expression

    # Empty tuples cannot be mixed slots. They encode holes in the immutable graph.
    slots: list[types.Argument[nodes.AbstractExpression]] = []

    for arg in arguments:
        if isinstance(arg, _PlaceholderType):
            slots.append(())
        elif isinstance(arg, nodes.AbstractExpression):
            slots.append(arg)
        elif isinstance(arg, tuple) and len(arg) >= 2:
            if not all(isinstance(v, nodes.AbstractExpression) for v in argument_leaves(arg)):
                raise TypeError("a placeholder must occupy a whole argument slot")

            slots.append(arg)
        else:
            raise TypeError("expected an expression, mixed argument or Placeholder")

    slots.extend([()] * (size - len(arguments)))

    return apply_slots(expression, tuple(slots))
