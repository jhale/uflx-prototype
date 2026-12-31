# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

from __future__ import annotations

from functools import Placeholder, _PlaceholderType
from typing import TypeAlias, overload

from . import nodes, types
from .nodes.arguments import argument_leaves
from .nodes.validation import product_scalar_type
from .types import Construction

_Space: TypeAlias = nodes.AbstractSpace | tuple["_Space", ...]
_Variable: TypeAlias = nodes.Variable | tuple["_Variable", ...]


@overload
def variable(
    space: nodes.AbstractSpace, label: str | tuple[Construction, ...]
) -> nodes.Variable: ...


@overload
def variable(
    space: tuple[nodes.AbstractSpace, ...], label: str | tuple[Construction, ...]
) -> tuple[nodes.Variable, ...]: ...


@overload
def variable(
    space: _Space,
    label: str | tuple[Construction, ...],
) -> _Variable: ...


def variable(space: _Space, label: str | tuple[Construction, ...]) -> _Variable:
    """Name a variable or a tuple of variables with the same grouping as the spaces.

    Each tuple needs at least two members and all leaves must share a scalar type.
    A leaf at zero-based path p has label ``("uflx.variable", label, p)``.
    """
    if not isinstance(space, tuple):
        return nodes.Variable(space, label)

    _ = product_scalar_type(space)

    def visit(member: _Space, path: tuple[int, ...]) -> _Variable:
        if isinstance(member, tuple):
            return tuple(visit(child, (*path, i)) for i, child in enumerate(member))

        return nodes.Variable(member, ("uflx.variable", label, path))

    return visit(space, ())


_Parameter: TypeAlias = nodes.Variable | nodes.Conjugate | tuple["_Parameter", ...]


def operator(expression: nodes.AbstractExpression, /, *arguments: _Parameter) -> nodes.Operator:
    """Bind the given variables in an expression, with one slot per argument.

    A tuple declares one mixed slot. Slots inherited from the expression
    come first. The body determines the result and may depend nonlinearly
    on the arguments.
    """
    if not isinstance(expression, nodes.AbstractExpression):
        raise TypeError("expected an expression for the operator body")

    return nodes.Operator(expression, arguments)


def apply_slots(
    expression: nodes.AbstractExpression,
    slots: tuple[types.Argument[nodes.AbstractExpression], ...],
) -> nodes.Application:
    """Apply a complete slot vector, with () marking an unfilled slot."""
    if isinstance(expression, nodes.Application):
        supplied = iter(slots)
        return nodes.Application(
            expression.operator,
            tuple(next(supplied) if a == () else a for a in expression.arguments),
        )

    return nodes.Application(expression, slots)


def apply(
    expression: nodes.AbstractExpression,
    /,
    *arguments: types.Argument[nodes.AbstractExpression] | _PlaceholderType,
) -> nodes.AbstractExpression:
    """Supply slots in argument_spaces order, leaving placeholders and trailing slots open.

    A tuple supplies one mixed slot. Further calls fill open slots in order
    in a single Application node. With no supplied values, return the original
    expression. Use expand_applications to substitute into explicit operators.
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


def compose(outer: nodes.Operator, /, *operators: types.Argument[nodes.Operator]) -> nodes.Operator:
    """Precompose each argument with a unary operator, preserving mixed slots.

    For instance, ``compose(a, B, B)`` takes independent inputs p and q and
    evaluates a(B(p), B(q)). Supply a tuple of operators for a mixed slot.
    """
    from .binding.scope import open_scope

    if len(operators) != len(outer.argument_spaces):
        raise ValueError("Expected one operator per argument slot")

    if operators == ():
        return outer

    def opened(
        op: types.Argument[nodes.Operator],
    ) -> tuple[
        types.Argument[nodes.AbstractExpression], types.Argument[nodes.Variable | nodes.Conjugate]
    ]:
        if isinstance(op, tuple):
            parts = tuple(map(opened, op))
            return tuple(v for v, _ in parts), tuple(d for _, d in parts)

        if not isinstance(op, nodes.Operator) or op.arity != 1 or len(op.argument_spaces) != 1:
            raise ValueError("Expected a unary operator")

        # Open each occurrence separately, even when the same operator is used twice.
        value, (argument,) = open_scope(op)
        return value, argument

    pairs = tuple(map(opened, operators))
    body = outer.expand_application(tuple(v for v, _ in pairs))
    return operator(body, *(d for _, d in pairs))
