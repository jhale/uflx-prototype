# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

from __future__ import annotations

from itertools import combinations
from typing import TYPE_CHECKING

from .algorithms.names import derived_indices
from .arithmetic import multiply
from .nodes import (
    AbstractExpression,
    BroadcastTo,
    ComponentTensor,
    Determinant,
    Indexed,
    IndexSum,
    Integer,
    Inverse,
    ScalarType,
    Tensor,
    Zero,
)
from .nodes.scalar_types import numerical_type

if TYPE_CHECKING:
    from types import EllipsisType

    from .nodes.indices import AbstractExtent, Index
    from .typing.nodes import IndexEntry


def broadcast_to(
    value: AbstractExpression, value_shape: tuple[int | AbstractExtent, ...]
) -> BroadcastTo:
    return BroadcastTo(value, value_shape)


def tensor(entries: tuple[AbstractExpression, ...]) -> Tensor:
    return Tensor(entries)


def indexed(
    expression: AbstractExpression,
    indices: tuple[IndexEntry, ...],
) -> AbstractExpression:
    """Select a scalar using one entry per axis. Empty indices select the scalar itself."""
    if type(indices) is not tuple:
        raise TypeError("indices must be a tuple")
    if indices == ():
        if expression.value_shape != ():
            raise IndexError("full indexing must cover every axis")
        return expression
    return Indexed(expression, indices)


def component_tensor(
    expression: AbstractExpression, indices: tuple[Index, ...]
) -> AbstractExpression:
    if indices == ():
        if expression.value_shape != ():
            raise ValueError("empty indices require a scalar")
        return expression
    return ComponentTensor(expression, indices)


def index_sum(expression: AbstractExpression, indices: tuple[Index, ...]) -> AbstractExpression:
    """Sum over free indices, preserving the value axes of the summand."""
    return expression if indices == () else IndexSum(expression, indices)


def inverse(matrix: AbstractExpression) -> Inverse:
    return Inverse(matrix)


def identity(n: int) -> AbstractExpression:
    """Construct the n-by-n identity tensor, including the empty (0, 0) tensor."""
    if n == 0:
        return Zero((0, 0), (), (), ScalarType.real)
    rows: list[Tensor] = []
    for row in range(n):
        entries = tuple(Integer(1 if row == column else 0) for column in range(n))
        rows.append(Tensor(entries))
    return Tensor(tuple(rows))


def permutation_tensor(n: int) -> AbstractExpression:
    # The Levi-Civita symbol of rank n, the sign of each permutation and 0 elsewhere.
    def entries(prefix: tuple[int, ...]) -> AbstractExpression:
        if len(prefix) == n:
            return Integer(_sign(prefix) if len(set(prefix)) == n else 0)
        return Tensor(tuple(entries((*prefix, k)) for k in range(n)))

    return entries(())


def transpose(matrix: AbstractExpression) -> ComponentTensor:
    _ = numerical_type(matrix.scalar_type)
    k, l = derived_indices("uflx.transpose", (matrix,), 2)
    return ComponentTensor(Indexed(matrix, (k, l)), (l, k))


def matrix_product(first: AbstractExpression, second: AbstractExpression) -> AbstractExpression:
    i, k, j = derived_indices("uflx.matrix_product", (first, second), 3)
    a = (i,) if len(first.value_shape) == 2 else ()
    b = (j,) if len(second.value_shape) == 2 else ()
    contracted = IndexSum(multiply(Indexed(first, (*a, k)), Indexed(second, (k, *b))), (k,))
    return component_tensor(contracted, a + b)


def component(
    expression: AbstractExpression,
    entries: tuple[IndexEntry | EllipsisType, ...],
) -> AbstractExpression:
    """Keep the axes covered by a single ellipsis, implicit at the end."""
    if type(entries) is not tuple:
        raise TypeError("entries must be a tuple")
    explicit = tuple(entry for entry in entries if entry is not Ellipsis)
    if len(entries) > len(explicit) + 1:
        raise IndexError("only one ellipsis is allowed")
    if explicit == ():
        return expression
    remaining = len(expression.value_shape) - len(explicit)
    if remaining <= 0:
        return indexed(expression, explicit)

    split = entries.index(Ellipsis) if len(entries) != len(explicit) else len(explicit)
    before, after = explicit[:split], explicit[split:]
    operands = (expression, before, after) if after != () else (expression, before)
    axes = derived_indices("uflx.component", operands, remaining)
    return ComponentTensor(indexed(expression, (*before, *axes, *after)), axes)


def determinant(matrix: AbstractExpression) -> Determinant:
    return Determinant(matrix)


def _sign(p: tuple[int, ...]) -> int:
    pairs = combinations(range(len(p)), 2)
    inversions = sum(p[first] > p[second] for first, second in pairs)
    return -1 if inversions % 2 == 1 else 1
