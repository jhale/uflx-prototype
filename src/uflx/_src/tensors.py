# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

from __future__ import annotations

from functools import reduce
from itertools import combinations, product
from math import prod
from operator import mul
from typing import TYPE_CHECKING, TypeAlias, cast, overload

from . import nodes, types
from .arithmetic import multiply
from .indices import derived_indices
from .literals import num, zero
from .nodes.caching import cached
from .nodes.scalar_types import numerical_type
from .spaces import euclidean_space, fixed_shape

if TYPE_CHECKING:
    from types import EllipsisType

_Axis: TypeAlias = nodes.Index | types.Extent
_Binding: TypeAlias = _Axis | tuple[nodes.Index, types.Extent]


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


def basis_columns(
    shape: tuple[types.Extent, ...], axes: tuple[nodes.Index, ...]
) -> nodes.AbstractExpression:
    """Select one canonical basis per axis without a flattened identity."""
    if axes == ():
        return num(1)

    inner = derived_indices("column", axes, len(axes))
    factors = []
    for n, i, j in zip(shape, axes, inner, strict=True):
        if not isinstance(n, int):
            raise ValueError("Basis columns require fixed extents")

        factors.append(identity(n)[i, j])

    return component_tensor(reduce(mul, factors), *inner)


@overload
def tensor(entries: tuple[nodes.AbstractExpression, ...]) -> nodes.Tensor: ...


@overload
def tensor(entries: nodes.AbstractExpression) -> nodes.AbstractExpression: ...


def tensor(
    entries: tuple[nodes.AbstractExpression, ...] | nodes.AbstractExpression,
) -> nodes.AbstractExpression:
    """Stack entries or express a multilinear map in canonical coordinates.

    Output axes come first, followed by the input axes in argument order.
    """
    if not isinstance(entries, nodes.AbstractExpression):
        return nodes.Tensor(entries)

    from . import forms, spaces
    from .linearity import check_multilinear

    A = entries
    if A.argument_spaces == ():
        raise ValueError("Expected a tuple of entries or an operator")

    axes = []
    columns = []
    for k, space in enumerate(A.argument_spaces):
        if isinstance(space, tuple):
            raise ValueError("Use extract_blocks for mixed slots")

        shape = spaces.coordinate_space(space).value_shape
        indices = derived_indices("uflx.tensor", (A, k), len(shape))
        column = basis_columns(shape, indices)
        if isinstance(space, nodes.Image):
            column = forms.apply(spaces.expansion(space), column)

        columns.append(column)
        axes.extend(indices)

    check_multilinear(A)
    value = forms.apply(A, *columns)
    Y = forms.map_target(A)
    if isinstance(Y, nodes.Image) and Y.domain is None:
        value = forms.apply(spaces.coordinates(Y), value)

    return component_tensor(value, *axes)


def pack_tensor(
    shape: tuple[int, ...], entries: tuple[nodes.AbstractExpression, ...]
) -> nodes.AbstractExpression:
    """Group row-major entries under the given leading axes."""
    if len(entries) != prod(shape):
        raise ValueError("Wrong number of tensor entries")

    values = iter(entries)

    def pack(axis: int) -> nodes.AbstractExpression:
        if axis == len(shape):
            return next(values)

        return tensor(tuple(pack(axis + 1) for _ in range(shape[axis])))

    return pack(0)


def reshape(value: nodes.AbstractExpression, shape: tuple[int, ...]) -> nodes.AbstractExpression:
    """Regroup fixed tensor axes in row-major order."""
    if value.value_shape == shape:
        return value

    old = fixed_shape(euclidean_space(*value.value_shape))
    if prod(old) == prod(shape) == 0:
        return zero(shape, value.free_indices, (), numerical_type(value.scalar_type))

    indices = product(*(range(n) for n in old))
    return pack_tensor(shape, tuple(indexed(value, *i) for i in indices))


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
    """Turn a lost index into repetition over its original extent."""
    free = dict(body.free_indices)
    return tuple(
        i if isinstance(i, nodes.Index) and i in free else n
        for i, n in zip(axes, shape, strict=True)
    )


def _binding_axes(body: nodes.AbstractExpression, axes: tuple[_Binding, ...]) -> tuple[_Axis, ...]:
    """Resolve explicit ranges to bound indices or anonymous repetitions."""
    if not any(isinstance(axis, tuple) for axis in axes):
        return cast("tuple[_Axis, ...]", axes)

    from .nodes.validation import extent

    free = dict(body.free_indices)
    seen = set()
    result: list[_Axis] = []

    for axis in axes:
        match axis:
            case (nodes.Index() as i, (int() | nodes.AbstractExtent()) as n):
                extent(n)
                if i in free and free[i] != n:
                    raise ValueError("one index has inconsistent extents")

                result.append(i if i in free else n)
            case tuple():
                raise TypeError("expected an (index, extent) pair")
            case nodes.Index() as i:
                result.append(i)
            case _:
                result.append(axis)
                continue

        if i in seen:
            raise ValueError("bound indices must be distinct")

        seen.add(i)

    return tuple(result)


@overload
def component_tensor(
    expression: nodes.AbstractExpression, /, *axes: *tuple[_Binding, *tuple[_Binding, ...]]
) -> nodes.ComponentTensor: ...


@overload
def component_tensor(
    expression: nodes.AbstractExpression, /, *axes: _Binding
) -> nodes.AbstractExpression: ...


def component_tensor(
    expression: nodes.AbstractExpression, /, *axes: _Binding
) -> nodes.AbstractExpression:
    """Append one axis per bound index or repetition extent after the value axes."""
    if not isinstance(expression, nodes.AbstractExpression):
        raise TypeError("expected a tensor component expression")

    if axes == ():
        return expression

    bound = _binding_axes(expression, axes)
    if expression.value_shape != ():
        # Keep the node scalar by binding the existing components first.
        components = derived_indices(
            "uflx.component_tensor", (expression, *bound), len(expression.value_shape)
        )
        return nodes.ComponentTensor(indexed(expression, *components), (*components, *bound))

    return nodes.ComponentTensor(expression, bound)


@overload
def index_sum(
    expression: nodes.AbstractExpression, /, *axes: *tuple[_Binding, *tuple[_Binding, ...]]
) -> nodes.IndexSum: ...


@overload
def index_sum(
    expression: nodes.AbstractExpression, /, *axes: _Binding
) -> nodes.AbstractExpression: ...


def index_sum(expression: nodes.AbstractExpression, /, *axes: _Binding) -> nodes.AbstractExpression:
    """Sum over named indices and repeat the summand once per anonymous axis entry."""
    if not isinstance(expression, nodes.AbstractExpression):
        raise TypeError("expected a summand expression")

    if axes == ():
        return expression

    return nodes.IndexSum(expression, _binding_axes(expression, axes))


def inverse(operand: nodes.AbstractExpression) -> nodes.Inverse:
    """Invert a matrix pointwise or reverse a linear map symbolically."""
    return nodes.Inverse(operand)


@cached
def value_basis(space: nodes.EuclideanSpace) -> nodes.AbstractExpression:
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
    return value_basis(euclidean_space(n))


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
