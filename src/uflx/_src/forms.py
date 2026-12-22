# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

from __future__ import annotations

from collections.abc import Mapping
from typing import TypeAlias, cast, overload

from . import nodes, types
from .algorithms.rewriting import complete_family, promote
from .binding.matching import argument_fields
from .binding.occurrence import occurs
from .binding.substitution import substitute
from .nodes.arguments import argument_leaves, argument_pairs
from .nodes.forms import entry_function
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
    space: tuple[_Space, ...],
    label: str | tuple[Construction, ...],
) -> tuple[_Function, ...]: ...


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


def form(
    expression: nodes.AbstractExpression,
    arguments: tuple[types.Argument[nodes.Function | nodes.Conjugate], ...],
) -> nodes.Form:
    return nodes.Form(expression, arguments)


def apply(
    form: nodes.AbstractExpression,
    arguments: tuple[types.Argument[nodes.AbstractExpression], ...],
) -> nodes.AbstractExpression:
    if arguments == () and form.argument_spaces == ():
        return form
    return nodes.Apply(form, arguments)


def partial(
    form: nodes.Form,
    mapping: Mapping[
        types.Argument[nodes.Function | nodes.Conjugate], types.Argument[nodes.AbstractExpression]
    ],
) -> nodes.AbstractExpression:
    """Supply values for selected outer arguments and keep the others bound."""
    if not isinstance(cast("object", form), nodes.Form):
        raise TypeError("partial requires an explicit Form")
    if len(mapping) == 0:
        return form
    replacements, remaining = prepare_arguments(form, mapping)
    values = tuple(replacements.values())
    retained = frozenset(
        entry_function(member) for entry in remaining for member in argument_leaves(entry)
    )
    if any(occurs(variable, values) for variable in retained):
        raise ValueError("partial would capture a retained argument; rebind it explicitly first")

    indices = merge_indices(form.free_indices, *(value.free_indices for value in values))
    # Free indices identify the result family even when their labels mention a slot.
    mapping_with_indices: dict[
        nodes.Function | nodes.Index, nodes.AbstractExpression | nodes.Index
    ] = {**replacements}
    mapping_with_indices.update((i, i) for i, _ in form.free_indices if isinstance(i.label, tuple))
    body = cast(
        "nodes.AbstractExpression",
        substitute(
            form.expression, mapping_with_indices, fields=argument_fields, retained=retained
        ),
    )
    body = complete_family(indices, body)
    return nodes.Form(body, remaining) if len(remaining) > 0 else body


def prepare_arguments(
    form: nodes.Form,
    mapping: Mapping[
        types.Argument[nodes.Function | nodes.Conjugate], types.Argument[nodes.AbstractExpression]
    ],
) -> tuple[
    dict[nodes.Function, nodes.AbstractExpression],
    tuple[types.Argument[nodes.Function | nodes.Conjugate], ...],
]:
    """Check selected entries and flatten grouped and conjugated values in slot order."""
    _, spaces = form.split_arguments(form.argument_spaces)
    if any(entry not in spaces for entry in mapping):
        raise ValueError("selector is not an outer argument entry")

    replacements: dict[nodes.Function, nodes.AbstractExpression] = {}
    remaining = []
    for entry, space in spaces.items():
        if entry not in mapping:
            remaining.append(entry)
            continue

        value = mapping[entry]
        admissible(space, value)

        for member, supplied in argument_pairs(entry, value):
            variable = entry_function(member)
            supplied = promote(variable, supplied)
            if isinstance(member, nodes.Conjugate):
                supplied = nodes.Conjugate(supplied)
            replacements[variable] = supplied

    return replacements, tuple(remaining)
