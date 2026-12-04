# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

from __future__ import annotations

from itertools import combinations
from typing import TYPE_CHECKING, TypeVar

from .algorithms.names import derived_indices
from .arithmetic import multiply
from .indices import as_index_entry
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
    from .nodes.indices import AbstractExtent, GatheredIndex, Index


_Expression = TypeVar("_Expression", bound=AbstractExpression)


def broadcast_to(
    value: AbstractExpression, value_shape: tuple[int | AbstractExtent, ...]
) -> BroadcastTo:
    return BroadcastTo(value, value_shape)


def tensor(entries: tuple[AbstractExpression, ...]) -> Tensor:
    return Tensor(entries)


def indexed(
    expression: AbstractExpression,
    indices: tuple[int | Index | GatheredIndex | AbstractExpression, ...],
) -> AbstractExpression:
    """Select a scalar using one entry per axis. Empty indices select the scalar itself."""
    if type(indices) is not tuple:
        raise TypeError("indices must be a tuple")
    if indices == ():
        if expression.value_shape != ():
            raise IndexError("full indexing must cover every axis")
        return expression
    return Indexed(expression, tuple(as_index_entry(i) for i in indices))


def component_tensor(
    expression: AbstractExpression, indices: tuple[Index, ...]
) -> AbstractExpression:
    return _empty_indices(expression) if indices == () else ComponentTensor(expression, indices)


def index_sum(expression: AbstractExpression, indices: tuple[Index, ...]) -> AbstractExpression:
    return _empty_indices(expression) if indices == () else IndexSum(expression, indices)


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
    entries: tuple[int | Index | GatheredIndex | AbstractExpression, ...],
) -> AbstractExpression:
    if type(entries) is not tuple:
        raise TypeError("entries must be a tuple")
    if entries == ():
        return expression
    indices = tuple(as_index_entry(i) for i in entries)
    if len(entries) < len(expression.value_shape):
        K = derived_indices(
            "uflx.component", (expression, entries), len(expression.value_shape) - len(entries)
        )
        return ComponentTensor(Indexed(expression, (*indices, *K)), K)
    return Indexed(expression, indices)


def determinant(matrix: AbstractExpression) -> Determinant:
    return Determinant(matrix)


def expand_small_determinant(matrix: AbstractExpression) -> AbstractExpression:
    """Write a 2-by-2 or 3-by-3 determinant as a scalar polynomial."""
    if matrix.value_shape == (2, 2):
        return matrix[0, 0] * matrix[1, 1] - matrix[0, 1] * matrix[1, 0]
    if matrix.value_shape != (3, 3):
        raise ValueError("expected a 2-by-2 or 3-by-3 matrix")

    cofactor_00 = matrix[1, 1] * matrix[2, 2] - matrix[1, 2] * matrix[2, 1]
    cofactor_01 = matrix[1, 2] * matrix[2, 0] - matrix[1, 0] * matrix[2, 2]
    cofactor_02 = matrix[1, 0] * matrix[2, 1] - matrix[1, 1] * matrix[2, 0]
    return matrix[0, 0] * cofactor_00 + matrix[0, 1] * cofactor_01 + matrix[0, 2] * cofactor_02


def _sign(p: tuple[int, ...]) -> int:
    pairs = combinations(range(len(p)), 2)
    inversions = sum(p[first] > p[second] for first, second in pairs)
    return -1 if inversions % 2 == 1 else 1


def _empty_indices(expression: _Expression) -> _Expression:
    if expression.value_shape != ():
        raise ValueError("empty indices require a scalar")
    return expression
