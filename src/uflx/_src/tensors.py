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
from .nodes.caching import cached
from .nodes.scalar_types import numerical_type
from .spaces import component_index, fixed_coefficient_shape, fixed_shape, value_space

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
    return nodes.ComponentTensor(indexed(value, tuple(selectors)), tuple(axes))


def tensor(entries: tuple[nodes.AbstractExpression, ...]) -> nodes.Tensor:
    return nodes.Tensor(entries)


def indexed(
    expression: nodes.AbstractExpression,
    indices: tuple[types.IndexEntry, ...],
) -> nodes.AbstractExpression:
    """Select a scalar using one entry per axis. Empty indices select the scalar itself."""
    if type(indices) is not tuple:
        raise TypeError("indices must be a tuple")
    if indices == ():
        if expression.value_shape != ():
            raise IndexError("full indexing must cover every axis")
        return expression
    return nodes.Indexed(expression, indices)


@overload
def component_tensor(
    expression: nodes.AbstractExpression, indices: tuple[_Axis, *tuple[_Axis, ...]]
) -> nodes.ComponentTensor: ...


@overload
def component_tensor(
    expression: nodes.AbstractExpression, indices: tuple[_Axis, ...]
) -> nodes.AbstractExpression: ...


def component_tensor(
    expression: nodes.AbstractExpression, indices: tuple[_Axis, ...]
) -> nodes.AbstractExpression:
    """Build axes from free indices or repeat the component along explicit extents."""
    if indices == ():
        if expression.value_shape != ():
            raise ValueError("empty indices require a scalar")
        return expression
    return nodes.ComponentTensor(expression, indices)


@overload
def index_sum(
    expression: nodes.AbstractExpression, indices: tuple[nodes.Index, *tuple[nodes.Index, ...]]
) -> nodes.IndexSum: ...


@overload
def index_sum(
    expression: nodes.AbstractExpression, indices: tuple[nodes.Index, ...]
) -> nodes.AbstractExpression: ...


def index_sum(
    expression: nodes.AbstractExpression, indices: tuple[nodes.Index, ...]
) -> nodes.AbstractExpression:
    """Sum over free indices, preserving the value axes of the summand."""
    return expression if indices == () else nodes.IndexSum(expression, indices)


def inverse(matrix: nodes.AbstractExpression) -> nodes.Inverse:
    return nodes.Inverse(matrix)


@cached
def value_basis(space: types.CoefficientSpace) -> nodes.AbstractExpression:
    """Canonical basis with a leading axis of independent coefficients.

    Each basis tensor has ones at every entry sharing its coefficient.
    In particular, symmetric off-diagonal basis tensors have two ones.
    """
    values = fixed_shape(space)
    shape = (prod(fixed_coefficient_shape(space)), *values)
    if shape[0] == 0:
        return nodes.Zero(shape, (), (), types.ScalarType.real)

    def build(indices: tuple[int, ...]) -> nodes.AbstractExpression:
        if len(indices) == len(shape):
            return nodes.Integer(int(indices[0] == component_index(space, indices[1:])))
        return tensor(tuple(build((*indices, k)) for k in range(shape[len(indices)])))

    return build(())


def identity(n: int) -> nodes.AbstractExpression:
    """Construct the n-by-n identity tensor, including the empty (0, 0) tensor."""
    return value_basis(value_space((n,)))


def permutation_tensor(n: int) -> nodes.AbstractExpression:
    # The Levi-Civita symbol of rank n, the sign of each permutation and 0 elsewhere.
    def entries(prefix: tuple[int, ...]) -> nodes.AbstractExpression:
        if len(prefix) == n:
            return nodes.Integer(_sign(prefix) if len(set(prefix)) == n else 0)
        return nodes.Tensor(tuple(entries((*prefix, k)) for k in range(n)))

    return entries(())


def transpose(matrix: nodes.AbstractExpression) -> nodes.ComponentTensor:
    _ = numerical_type(matrix.scalar_type)
    k, l = derived_indices("uflx.transpose", (matrix,), 2)
    return nodes.ComponentTensor(nodes.Indexed(matrix, (k, l)), (l, k))


def gram(matrix: nodes.AbstractExpression) -> nodes.AbstractExpression:
    """Return AᵀA for a real matrix A."""
    return transpose(matrix) @ matrix


def matrix_product(
    first: nodes.AbstractExpression, second: nodes.AbstractExpression
) -> nodes.AbstractExpression:
    i, k, j = derived_indices("uflx.matrix_product", (first, second), 3)
    a = (i,) if len(first.value_shape) == 2 else ()
    b = (j,) if len(second.value_shape) == 2 else ()
    contracted = nodes.IndexSum(
        multiply(nodes.Indexed(first, (*a, k)), nodes.Indexed(second, (k, *b))), (k,)
    )
    return component_tensor(contracted, a + b)


def component(
    expression: nodes.AbstractExpression,
    entries: tuple[types.IndexEntry | EllipsisType, ...],
) -> nodes.AbstractExpression:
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
    return nodes.ComponentTensor(indexed(expression, (*before, *axes, *after)), axes)


def determinant(matrix: nodes.AbstractExpression) -> nodes.Determinant:
    return nodes.Determinant(matrix)


def _sign(p: tuple[int, ...]) -> int:
    pairs = combinations(range(len(p)), 2)
    inversions = sum(p[first] > p[second] for first, second in pairs)
    return -1 if inversions % 2 == 1 else 1
