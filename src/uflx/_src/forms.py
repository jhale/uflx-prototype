# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import TypeAlias, cast, overload

from . import nodes, types
from .algorithms.rewriting import complete_family, promote
from .binding.locally_nameless import closed_form
from .binding.substitution import fill_slots
from .nodes.arguments import argument_pairs
from .nodes.forms import entry_function, entry_space
from .nodes.structure import construction_nodes
from .nodes.validation import admissible, merge_indices, product_scalar_type
from .types import Construction

_Space: TypeAlias = nodes.AbstractFunctionSpace | tuple["_Space", ...]
_Function: TypeAlias = nodes.Function | tuple["_Function", ...]


@overload
def function(
    space: nodes.AbstractFunctionSpace, label: str | tuple[Construction, ...]
) -> nodes.Function: ...


@overload
def function(
    space: tuple[nodes.AbstractFunctionSpace, ...], label: str | tuple[Construction, ...]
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
_Arguments: TypeAlias = tuple[_Parameter, ...]
_Builder: TypeAlias = Callable[..., nodes.AbstractExpression]


@overload
def form(expression: nodes.AbstractExpression, arguments: _Arguments) -> nodes.Form: ...


@overload
def form(expression: _Space, arguments: _Builder) -> nodes.Form: ...


def form(
    expression: nodes.AbstractExpression | _Space, arguments: _Arguments | _Builder
) -> nodes.Form:
    """Bind functions in an expression or call a builder once with one function per space."""
    from .scoped_builders import stage_form

    if isinstance(expression, nodes.AbstractExpression):
        if not isinstance(arguments, tuple):
            raise TypeError("expected a tuple of arguments for an expression")
        body, variables = expression, arguments
    else:
        if not callable(arguments):
            raise TypeError("expected a callable for the supplied spaces")
        body, variables = stage_form(expression, arguments)
    return nodes.Form(body, variables).canonical


def apply(
    form: nodes.AbstractExpression,
    arguments: tuple[types.Argument[nodes.AbstractExpression], ...],
) -> nodes.AbstractExpression:
    if arguments == () and form.argument_spaces == ():
        return form
    return nodes.Apply(form, arguments)


def partial(
    form: nodes.Form,
    mapping: Mapping[int, types.Argument[nodes.AbstractExpression]],
) -> nodes.AbstractExpression:
    """Supply outer arguments simultaneously by zero-based position.

    A grouped argument occupies one position. Remaining arguments keep their
    order and are numbered from zero again on the next call.
    """
    if not isinstance(cast("object", form), nodes.Form):
        raise TypeError("partial requires an explicit Form")
    if len(mapping) == 0:
        return form
    for position in mapping:
        if type(position) is not int:
            raise TypeError("expected an integer argument position")
        if not 0 <= position < len(form.arguments):
            raise IndexError("outer argument position out of range")

    scope = closed_form(form, tuple(construction_nodes(tuple(mapping.values()))))
    remaining = []
    values: dict[nodes.Base, nodes.Base] = {}
    indices = form.free_indices
    for position, entry in enumerate(scope.arguments):
        if position not in mapping:
            remaining.append(entry)
            continue

        value = mapping[position]
        admissible(entry_space(entry), value)
        for member, supplied in argument_pairs(entry, value):
            slot = entry_function(member)
            supplied = promote(slot, supplied)
            indices = merge_indices(indices, supplied.free_indices)
            values[slot] = (
                nodes.Conjugate(supplied) if isinstance(member, nodes.Conjugate) else supplied
            )

    body = fill_slots(scope.expression, values)
    assert isinstance(body, nodes.AbstractExpression)
    body = complete_family(indices, body)
    if len(remaining) != 0:
        return nodes.Form(body, tuple(remaining)).canonical
    return body.canonical if isinstance(body, nodes.Form) else body
