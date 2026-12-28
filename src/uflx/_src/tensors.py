# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

from __future__ import annotations

from itertools import combinations
from math import prod
from typing import TYPE_CHECKING, TypeAlias, overload

from . import nodes, types
from .arithmetic import multiply
from .indices import derived_indices
from .literals import num, zero
from .nodes.caching import cached
from .nodes.scalar_types import numerical_type
from .spaces import fixed_shape, value_space

if TYPE_CHECKING:
    from types import EllipsisType

_Axis: TypeAlias = nodes.Index | types.Extent


def broadcast_to(
    value: nodes.AbstractExpression, value_shape: tuple[int | nodes.AbstractExtent, ...]
) -> nodes.AbstractExpression:
    """Repeat a value along leading and singleton axes."""
    from .nodes.validation import extent

    for n in value_shape:
        extent(n)

    source = value.value_shape

    # Keep the lazy component construction when the result could be empty.
    if source == value_shape and all(isinstance(n, int) and n > 0 for n in source):
        return value

    offset = len(value_shape) - len(source)
    if offset < 0:
        raise ValueError("broadcast target has too few axes")

    axes: list[nodes.Index | types.Extent] = list(value_shape)
    selectors: list[nodes.Index | int] = []
    indices = derived_indices("uflx.broadcast_to", (value, value_shape), len(source))

    for k, (n, i) in enumerate(zip(source, indices, strict=True), offset):
        if n == value_shape[k]:
            axes[k] = i
            selectors.append(i)
        elif n == 1:
            selectors.append(0)
        else:
            raise ValueError("broadcast axes must match or have source extent one")

    return component_tensor(indexed(value, *selectors), *axes)


def tensor(entries: tuple[nodes.AbstractExpression, ...]) -> nodes.Tensor:
    return nodes.Tensor(entries)


def indexed(
    expression: nodes.AbstractExpression,
    /,
    *indices: types.IndexEntry,
) -> nodes.AbstractExpression:
    """Select a scalar using one entry per axis. Empty indices select the scalar itself."""
    if indices == ():
        if expression.value_shape != ():
            raise IndexError("full indexing must cover every axis")

        return expression

    return nodes.Indexed(expression, indices)


def repetition_axes(
    body: nodes.AbstractExpression,
    axes: tuple[_Axis, ...],
    shape: tuple[types.Extent, ...],
) -> tuple[_Axis, ...]:
    """Turn a lost component index into repetition over its original extent."""
    free = dict(body.free_indices)
    return tuple(
        i if isinstance(i, nodes.Index) and i in free else n
        for i, n in zip(axes, shape, strict=True)
    )


@overload
def component_tensor(
    expression: nodes.AbstractExpression, /, *axes: *tuple[_Axis, *tuple[_Axis, ...]]
) -> nodes.ComponentTensor: ...


@overload
def component_tensor(
    expression: nodes.AbstractExpression, /, *axes: _Axis
) -> nodes.AbstractExpression: ...


def component_tensor(
    expression: nodes.AbstractExpression, /, *axes: _Axis
) -> nodes.AbstractExpression:
    """Build one axis per index or repetition extent."""
    if not isinstance(expression, nodes.AbstractExpression):
        raise TypeError("expected a tensor component expression")

    if axes == ():
        if expression.value_shape != ():
            raise ValueError("empty axes require a scalar")

        return expression

    return nodes.ComponentTensor(expression, axes)


@overload
def index_sum(
    expression: nodes.AbstractExpression, /, *indices: *tuple[nodes.Index, *tuple[nodes.Index, ...]]
) -> nodes.IndexSum: ...


@overload
def index_sum(
    expression: nodes.AbstractExpression, /, *indices: nodes.Index
) -> nodes.AbstractExpression: ...


def index_sum(
    expression: nodes.AbstractExpression, /, *indices: nodes.Index
) -> nodes.AbstractExpression:
    """Sum over the supplied indices, preserving the value axes of the summand."""
    if not isinstance(expression, nodes.AbstractExpression):
        raise TypeError("expected a summand expression")

    if indices == ():
        return expression

    free = dict(expression.free_indices)
    try:
        extents = tuple(free[i] for i in indices)
    except KeyError:
        raise ValueError("bound index is not free") from None

    return sum_over(expression, indices, extents)


def sum_over(
    body: nodes.AbstractExpression,
    indices: tuple[nodes.Index, ...],
    extents: tuple[types.Extent, ...],
) -> nodes.IndexSum:
    """Retain the declared ranges even when a rewrite removes an index from the body."""
    return nodes.IndexSum(body, indices, extents)


def inverse(matrix: nodes.AbstractExpression) -> nodes.Inverse:
    return nodes.Inverse(matrix)


@cached
def value_basis(space: nodes.ValueSpace) -> nodes.AbstractExpression:
    """Canonical basis with a leading axis in row-major component order."""
    values = fixed_shape(space)
    size = prod(values)
    if size == 0:
        return zero((0, *values), (), (), "real")

    def column(k: int, axis: int, offset: int) -> nodes.AbstractExpression:
        if axis == len(values):
            return num(int(k == offset))

        n = values[axis]
        return tensor(tuple(column(k, axis + 1, offset * n + i) for i in range(n)))

    return tensor(tuple(column(k, 0, 0) for k in range(size)))


def identity(n: int) -> nodes.AbstractExpression:
    """Construct the n-by-n identity tensor, including the empty (0, 0) tensor."""
    return value_basis(value_space((n,)))


def permutation_tensor(n: int) -> nodes.AbstractExpression:
    # The Levi-Civita symbol of rank n, the sign of each permutation and 0 elsewhere.
    def entries(prefix: tuple[int, ...]) -> nodes.AbstractExpression:
        if len(prefix) == n:
            return num(_sign(prefix) if len(set(prefix)) == n else 0)

        return tensor(tuple(entries((*prefix, k)) for k in range(n)))

    return entries(())


def transpose(matrix: nodes.AbstractExpression) -> nodes.ComponentTensor:
    _ = numerical_type(matrix.scalar_type)
    k, l = derived_indices("uflx.transpose", (matrix,), 2)
    return component_tensor(indexed(matrix, k, l), l, k)


def gram(matrix: nodes.AbstractExpression) -> nodes.AbstractExpression:
    """Return AᵀA for a real matrix A."""
    return transpose(matrix) @ matrix


def matrix_product(
    first: nodes.AbstractExpression, second: nodes.AbstractExpression
) -> nodes.AbstractExpression:
    i, k, j = derived_indices("uflx.matrix_product", (first, second), 3)
    a = (i,) if len(first.value_shape) == 2 else ()
    b = (j,) if len(second.value_shape) == 2 else ()
    contracted = index_sum(multiply(indexed(first, *a, k), indexed(second, k, *b)), k)
    return component_tensor(contracted, *a, *b)


def getitem(
    expression: nodes.AbstractExpression,
    entries: tuple[types.IndexEntry | EllipsisType, ...],
) -> nodes.AbstractExpression:
    """Keep the axes covered by a single ellipsis, implicit at the end."""
    explicit = tuple(entry for entry in entries if entry is not Ellipsis)
    if len(entries) > len(explicit) + 1:
        raise IndexError("only one ellipsis is allowed")

    if explicit == ():
        return expression

    remaining = len(expression.value_shape) - len(explicit)
    if remaining <= 0:
        return indexed(expression, *explicit)

    # Include every operand so the new axes cannot capture a free index.
    axes = derived_indices("uflx.component", (expression, *explicit), remaining)
    split = entries.index(Ellipsis) if Ellipsis in entries else len(explicit)
    body = indexed(expression, *explicit[:split], *axes, *explicit[split:])

    return component_tensor(body, *axes)


def determinant(matrix: nodes.AbstractExpression) -> nodes.Determinant:
    return nodes.Determinant(matrix)


def _sign(p: tuple[int, ...]) -> int:
    pairs = combinations(range(len(p)), 2)
    inversions = sum(p[first] > p[second] for first, second in pairs)
    return -1 if inversions % 2 == 1 else 1
