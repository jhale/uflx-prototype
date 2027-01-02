# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Forward rules shared by directional and spatial differentiation."""

from __future__ import annotations

from collections.abc import Callable

from .. import nodes, protocols
from ..algorithms.completion import zero_like
from ..algorithms.reconstruction import map_value_fields
from ..arithmetic import total
from ..forms import apply_slots
from ..linearity import application_groups, linear_operands
from ..nodes.arguments import map_argument
from ..tensors import determinant, tensor
from .applications import evaluation_derivative


def _variation(
    f: nodes.AbstractExpression,
    i: int,
    at: Callable[[nodes.AbstractExpression], nodes.AbstractExpression],
    d: Callable[[nodes.AbstractExpression], nodes.AbstractExpression],
) -> nodes.AbstractExpression:
    """Rebuild the expression with its ith group varied, by occurrence."""
    match f:
        case nodes.Application(op, args):
            values = tuple(map_argument(d if j == i else at, arg) for j, arg in enumerate(args, 1))
            return apply_slots(d(op) if i == 0 else at(op), values)
        case nodes.Determinant(nodes.Tensor(rows)):
            return determinant(
                tensor(tuple((d if j == i else at)(row) for j, row in enumerate(rows)))
            )
        case _:
            block = f.linear_in[i]
            return map_value_fields(
                f, f.value_fields, lambda field, x: d(x) if field in block else at(x)
            )


def _matrix_derivative(
    f: nodes.Determinant,
    at: Callable[[nodes.AbstractExpression], nodes.AbstractExpression],
    d: Callable[[nodes.AbstractExpression], nodes.AbstractExpression],
) -> nodes.AbstractExpression:
    """Differentiate the matrix once before projecting individual rows."""
    n = f.matrix.value_shape[0]
    assert isinstance(n, int)
    if n == 0:
        return zero_like(f, f.argument_spaces)

    if n == 1:
        return d(f.matrix)[0, 0]

    matrix, change = at(f.matrix), d(f.matrix)
    rows = tuple(matrix[i] for i in range(n))
    return total(determinant(tensor((*rows[:i], change[i], *rows[i + 1 :]))) for i in range(n))


def derivative_of_node(
    f: nodes.AbstractExpression,
    at: Callable[[nodes.AbstractExpression], nodes.AbstractExpression],
    d: Callable[[nodes.AbstractExpression], nodes.AbstractExpression],
    depends: Callable[[nodes.AbstractExpression], bool],
) -> nodes.AbstractExpression:
    """Sum the variations of the dependent groups."""
    match f:
        case protocols.SupportsForwardDerivative():
            return f.forward_derivative(at, d, depends)
        case nodes.Application(op, point=nodes.AbstractExpression() as point):
            return evaluation_derivative(op, point, at, d, depends)
        case nodes.Application():
            # The operator can vary even when its own dependence is nonlinear.
            groups = application_groups(f)
        case nodes.Determinant(A) if not isinstance(A, nodes.Tensor) or A.value_shape[0] == 1:
            return _matrix_derivative(f, at, d)
        case _ if len(f.linear_in) == 1:
            return _variation(f, 0, at, d)
        case _:
            groups, _ = linear_operands(f)
            if groups == ():
                raise TypeError(f"no derivative rule for {type(f).__name__}")

    terms = [_variation(f, i, at, d) for i, group in enumerate(groups) if any(map(depends, group))]

    # Only a fixed field may depend on the variable. Preserve the result signature.
    return total(terms) if len(terms) > 0 else _variation(f, 0, at, d)
