# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

from __future__ import annotations

from collections.abc import Iterator
from functools import singledispatch
from itertools import product
from typing import TypeGuard, overload

from . import nodes, types
from .nodes.arguments import argument_leaves, map_argument
from .nodes.caching import cached


def value_space(
    shape: tuple[types.Extent, ...] = (),
    *,
    scalar_type: types.NumericalScalarType = types.ScalarType.real,
) -> nodes.ValueSpace:
    """Declare domain-independent values with fixed or runtime axes."""
    return nodes.ValueSpace(shape, scalar_type)


def _fixed(shape: tuple[types.Extent, ...]) -> TypeGuard[tuple[int, ...]]:
    return all(isinstance(n, int) for n in shape)


@cached
def fixed_shape(space: types.CoefficientSpace) -> tuple[int, ...]:
    """Require concrete sizes only for operations that enumerate entries."""
    shape = space.value_shape
    if not _fixed(shape):
        raise ValueError("enumerating components requires fixed extents")
    return shape


def fixed_coefficient_shape(space: types.CoefficientSpace) -> tuple[int, ...]:
    shape = fixed_shape(space)
    if isinstance(space, nodes.SymmetricSpace):
        n = shape[0]
        return (n * (n + 1) // 2,)
    return shape


def coefficient_shape(space: types.CoefficientSpace) -> tuple[types.Extent, ...]:
    """Dense coefficients follow the value axes. Symmetric matrices store one triangle."""
    if isinstance(space, nodes.SymmetricSpace):
        return fixed_coefficient_shape(space)
    return space.value_shape


def independent_components(space: types.CoefficientSpace) -> Iterator[tuple[int, ...]]:
    """Enumerate independent entries in coefficient order."""
    shape = fixed_shape(space)
    if isinstance(space, nodes.SymmetricSpace):
        return ((i, j) for i in range(shape[0]) for j in range(i + 1))
    return product(*(range(n) for n in shape))


def component_index(space: types.CoefficientSpace, component: tuple[int, ...]) -> int:
    """Return the flat coefficient index for an entry, identifying symmetric pairs."""
    index = 0
    for i, size in zip(component, fixed_shape(space), strict=True):
        if not 0 <= i < size:
            raise IndexError("component outside the value shape")
        index = index * size + i
    if isinstance(space, nodes.SymmetricSpace):
        i, j = component
        i, j = max(i, j), min(i, j)
        return i * (i + 1) // 2 + j
    return index


@singledispatch
def tensor_product(
    left: nodes.AbstractSpace,
    /,
    right: nodes.AbstractSpace,
    *others: nodes.AbstractSpace,
) -> nodes.AbstractSpace:
    """Take the ordered tensor product of two or more spaces."""
    return nodes.TensorProductSpace((left, right, *others))


@tensor_product.register(nodes.MappedSpace)
def _mapped_product(
    left: nodes.MappedSpace, right: nodes.AbstractSpace, *others: nodes.AbstractSpace
) -> nodes.AbstractSpace:
    if len(others) == 0 and isinstance(right, types.CoefficientSpace):
        reference = tensor_product(left.reference_space, right)
        if not isinstance(reference, nodes.TensorProductSpace):
            return nodes.MappedSpace(reference, left.mesh, left.law)
    return nodes.TensorProductSpace((left, right, *others))


def symmetric(space: nodes.ValueSpace | nodes.SymmetricSpace) -> nodes.SymmetricSpace:
    """Declare the symmetric subspace of a square matrix space."""
    return space if isinstance(space, nodes.SymmetricSpace) else nodes.SymmetricSpace(space)


def trivial_conjugation(space: nodes.AbstractSpace) -> bool:
    return space.scalar_type == types.ScalarType.real and all(
        trivial_conjugation(member)
        for slot in space.argument_spaces
        for member in argument_leaves(slot)
    )


def conjugate_space(space: nodes.AbstractSpace) -> nodes.AbstractSpace:
    if isinstance(space, nodes.ConjugateSpace):
        return space.space
    if trivial_conjugation(space):
        return space
    return nodes.ConjugateSpace(space)


def dual_space(
    space: types.Argument[nodes.AbstractSpace],
) -> types.Argument[nodes.AbstractSpace]:
    return space.space if isinstance(space, nodes.DualSpace) else nodes.DualSpace(space)


@overload
def conjugated(S: nodes.AbstractSpace) -> nodes.AbstractSpace: ...
@overload
def conjugated(
    S: tuple[types.Argument[nodes.AbstractSpace], ...],
) -> tuple[types.Argument[nodes.AbstractSpace], ...]: ...
def conjugated(
    S: types.Argument[nodes.AbstractSpace],
) -> types.Argument[nodes.AbstractSpace]:
    # The conjugate of an argument space, so that conjugating twice gives the space back.
    return map_argument(conjugate_space, S)
