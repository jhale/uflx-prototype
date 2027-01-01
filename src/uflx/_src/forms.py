# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

from __future__ import annotations

from functools import Placeholder, _PlaceholderType
from math import prod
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


def operator(
    expression: nodes.AbstractExpression,
    /,
    *arguments: _Parameter,
    target: nodes.AbstractSpace | tuple[()] = (),
) -> nodes.Operator:
    """Bind the given variables in an expression, with one slot per argument.

    A tuple declares one mixed slot. Slots inherited from the expression
    come first. The body determines the result and may depend nonlinearly
    on the arguments. Specify a target when the output shape alone does
    not identify its coordinate space.
    """
    if not isinstance(expression, nodes.AbstractExpression):
        raise TypeError("expected an expression for the operator body")

    return nodes.Operator(expression, arguments, target)


def as_operator(
    T: nodes.AbstractExpression, X: nodes.EuclideanSpace | nodes.Image
) -> nodes.Operator:
    """Contract the trailing axes of T against one argument from X."""
    from .indices import derived_indices
    from .tensors import component_tensor, index_sum, indexed

    if not isinstance(X, nodes.EuclideanSpace | nodes.Image) or X.domain is not None:
        raise TypeError("Expected a Euclidean input space or a domain-free image")

    split = len(T.value_shape) - len(X.value_shape)
    if T.argument_spaces != () or split < 0 or T.value_shape[split:] != X.value_shape:
        raise ValueError("Expected a tensor with trailing axes matching the input space")

    x = variable(("uflx.as_operator", T), X)
    axes = derived_indices("uflx.as_operator", (T, x), len(T.value_shape))
    rows, columns = axes[:split], axes[split:]
    entry = indexed(T, *axes) * indexed(x, *columns)
    return operator(component_tensor(index_sum(entry, *columns), *rows), x)


def map_target(A: nodes.AbstractExpression) -> nodes.AbstractSpace:
    """Use the declared codomain when a map has one."""
    from .nodes.scalar_types import numerical_type
    from .spaces import euclidean_space

    match A:
        case nodes.Variable(space=nodes.LinearMapSpace(target=Y)):
            return Y
        case nodes.Inverse(target=nodes.AbstractSpace() as Y):
            return Y
        case nodes.Operator(target=Y) if isinstance(Y, nodes.AbstractSpace):
            return Y
        case _:
            return euclidean_space(*A.value_shape, scalar_type=numerical_type(A.scalar_type))


def _inverse_coefficients(
    A: nodes.AbstractExpression, source: tuple[int, ...], target: tuple[int, ...]
) -> nodes.AbstractExpression:
    """Flatten only for inversion, then exchange the two groups of axes."""
    from . import tensors

    matrix = tensors.reshape(tensors.tensor(A), (prod(target), prod(source)))
    return tensors.reshape(tensors.inverse(matrix), source + target)


def _coordinates(Y: nodes.Image) -> nodes.Operator:
    """Recover coefficients with the left inverse of the expansion."""
    from . import spaces

    E = spaces.expansion(Y)
    source = spaces.fixed_shape(spaces.coordinate_space(Y))
    target = spaces.fixed_shape(spaces.euclidean_space(*Y.value_shape))
    return as_operator(_inverse_coefficients(E, source, target), Y)


def inverse_operator(
    A: nodes.AbstractExpression, X: nodes.AbstractSpace, Y: nodes.AbstractSpace
) -> nodes.Operator:
    """Realise an inverse in independent coordinates when expanding its application."""
    from . import spaces

    source = spaces.fixed_shape(spaces.coordinate_space(X))
    coordinates = spaces.coordinate_space(Y)
    target = spaces.fixed_shape(coordinates)

    B = as_operator(_inverse_coefficients(A, source, target), coordinates)
    if isinstance(Y, nodes.Image):
        B = _precompose(B, (_coordinates(Y),))

    if isinstance(X, nodes.Image):
        y = variable(("uflx.inverse", A), Y)
        value = apply(spaces.expansion(X), apply(B, y))
        return operator(value, y, target=X)

    return B


def apply_slots(
    expression: nodes.AbstractExpression,
    slots: tuple[types.Argument[nodes.AbstractExpression], ...],
) -> nodes.Application:
    """Apply a complete slot vector, with () marking an unfilled slot."""
    if isinstance(expression, nodes.Application) and expression.argument_spaces != ():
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

    For a field with no open slots, one coordinate argument evaluates the field.
    A tuple supplies one mixed slot. Further calls fill open slots in order
    in a single Application node. With no supplied values, return the original
    expression. Use expand_applications to substitute into explicit operators.
    """
    size = len(expression.argument_spaces)
    if size == 0 and expression.domain is not None and len(arguments) == 1:
        point = arguments[0]
        if isinstance(point, nodes.AbstractExpression):
            return apply_slots(expression, (point,))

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


def explicit_operator(op: nodes.AbstractExpression) -> nodes.Operator:
    """Expose the arguments of an operator or the point argument of a field."""
    if isinstance(op, nodes.Operator):
        return op

    if isinstance(op, nodes.Restriction):
        return op.operator

    if op.argument_spaces == () and op.domain is not None:
        from .nodes.domains import coordinate_shape
        from .spaces import euclidean_space

        point = variable(("uflx.point", op), euclidean_space(*coordinate_shape(op.domain)))
        return operator(apply(op, point), point)

    if len(op.argument_spaces) != 1:
        raise ValueError("Expected a unary operator")

    x = variable(("uflx.compose", op), op.argument_spaces[0])
    return operator(apply(op, x), x, target=map_target(op))


def compose(
    outer: nodes.AbstractExpression, /, *operators: types.Argument[nodes.AbstractExpression]
) -> nodes.AbstractExpression:
    """Compose with a field on its domain or precompose independent operator slots.

    For a field F on K, compose(f, F) represents X ↦ f(F(X)) on K.
    For an operator a, compose(a, B, B) takes independent inputs p and q and
    evaluates a(B(p), B(q)). Supply a tuple of operators for a mixed slot.
    """
    from .calculus import restrict

    match operators:
        case (nodes.AbstractExpression(argument_spaces=()) as field,):
            domain = field.domain
            if outer.argument_spaces == () and outer.domain is not None:
                if domain is None:
                    raise ValueError("Expected a coordinate field for composition")

                return apply(outer, field)

        case _:
            domain = None

    result = _precompose(explicit_operator(outer), operators)
    if domain is not None and outer.domain is None:
        # f ∘ (g restricted to K) = (f ∘ g) restricted to K.
        return restrict(result, domain)

    return result


def _precompose(
    outer: nodes.Operator, operators: tuple[types.Argument[nodes.AbstractExpression], ...]
) -> nodes.Operator:
    """Bind the input of each inner operator independently."""
    from .binding.scope import open_scope

    if len(operators) != len(outer.argument_spaces):
        raise ValueError("Expected one operator per argument slot")

    if operators == ():
        return outer

    def opened(
        op: types.Argument[nodes.AbstractExpression],
    ) -> tuple[
        types.Argument[nodes.AbstractExpression], types.Argument[nodes.Variable | nodes.Conjugate]
    ]:
        if isinstance(op, tuple):
            parts = tuple(map(opened, op))
            return tuple(v for v, _ in parts), tuple(d for _, d in parts)

        op = explicit_operator(op)
        if op.arity != 1 or len(op.argument_spaces) != 1:
            raise ValueError("Expected a unary operator")

        # Open each occurrence separately, even when the same operator is used twice.
        value, (argument,) = open_scope(op)
        return value, argument

    pairs = tuple(map(opened, operators))
    body = outer.expand_application(tuple(v for v, _ in pairs))
    return operator(body, *(d for _, d in pairs), target=outer.target)
