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
    label: str | tuple[Construction, ...], space: nodes.AbstractSpace
) -> nodes.Variable: ...


@overload
def variable(
    label: str | tuple[Construction, ...], space: tuple[nodes.AbstractSpace, ...]
) -> tuple[nodes.Variable, ...]: ...


@overload
def variable(
    label: str | tuple[Construction, ...],
    space: _Space,
) -> _Variable: ...


def variable(label: str | tuple[Construction, ...], space: _Space) -> _Variable:
    """Name a variable or a tuple of variables with the same grouping as the spaces.

    Each tuple needs at least two members and all leaves must share a scalar type.
    A leaf at zero-based path p has label ``("uflx.variable", label, p)``.
    """
    if not isinstance(space, tuple):
        return nodes.Variable(label, space)

    _ = product_scalar_type(space)

    def visit(member: _Space, path: tuple[int, ...]) -> _Variable:
        if isinstance(member, tuple):
            return tuple(visit(child, (*path, i)) for i, child in enumerate(member))

        return nodes.Variable(("uflx.variable", label, path), member)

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


def as_operator(matrix: nodes.AbstractExpression) -> nodes.Operator:
    """Represent a matrix M by the linear operator x ↦ M @ x."""
    from .nodes.scalar_types import numerical_type
    from .spaces import euclidean_space

    if matrix.argument_spaces != () or len(matrix.value_shape) != 2:
        raise ValueError("Expected a matrix with no open arguments")

    _, n = matrix.value_shape
    X = euclidean_space(n, scalar_type=numerical_type(matrix.scalar_type))
    x = variable(("uflx.as_operator", matrix), X)
    return operator(matrix @ x, x)


def inverse(A: nodes.AbstractExpression) -> nodes.Operator:
    """Invert a square linear map between Euclidean vector spaces in coordinates.

    Invertibility is assumed. Use tensors.inverse for pointwise matrix
    inversion and for the left pseudoinverse of a tall matrix.
    """
    from . import tensors

    if A.domain is not None:
        raise ValueError("Expected a map between Euclidean vector spaces")

    matrix = tensors.as_matrix(A)
    m, n = matrix.value_shape
    if m != n:
        raise ValueError("Expected a square linear map")

    return as_operator(tensors.inverse(matrix))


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
