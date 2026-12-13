# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

from __future__ import annotations

from typing import overload

from . import nodes, types
from .nodes.arguments import argument_leaves, map_argument


def tensor_product(
    left: nodes.AbstractFunctionSpace,
    right: nodes.AbstractFunctionSpace,
    *others: nodes.AbstractFunctionSpace,
) -> nodes.AbstractFunctionSpace:
    """Take the ordered tensor product of two or more spaces."""
    if len(others) == 0 and isinstance(left, nodes.AbstractFunctionSpace):
        result = left.tensor_product_with(right)
        if result is not None:
            return result
    return nodes.TensorProductSpace((left, right, *others))


def symmetric(space: nodes.EuclideanSpace | nodes.SymmetricSpace) -> nodes.SymmetricSpace:
    """Declare the symmetric subspace of a square matrix space."""
    return space if isinstance(space, nodes.SymmetricSpace) else nodes.SymmetricSpace(space)


def trivial_conjugation(space: nodes.AbstractFunctionSpace) -> bool:
    return space.scalar_type == types.ScalarType.real and all(
        trivial_conjugation(member)
        for slot in space.argument_spaces
        for member in argument_leaves(slot)
    )


def conjugate_space(space: nodes.AbstractFunctionSpace) -> nodes.AbstractFunctionSpace:
    if isinstance(space, nodes.ConjugateSpace):
        return space.space
    if trivial_conjugation(space):
        return space
    return nodes.ConjugateSpace(space)


def dual_space(
    space: types.Argument[nodes.AbstractFunctionSpace],
) -> types.Argument[nodes.AbstractFunctionSpace]:
    return space.space if isinstance(space, nodes.DualSpace) else nodes.DualSpace(space)


@overload
def conjugated(S: nodes.AbstractFunctionSpace) -> nodes.AbstractFunctionSpace: ...
@overload
def conjugated(
    S: tuple[types.Argument[nodes.AbstractFunctionSpace], ...],
) -> tuple[types.Argument[nodes.AbstractFunctionSpace], ...]: ...
def conjugated(
    S: types.Argument[nodes.AbstractFunctionSpace],
) -> types.Argument[nodes.AbstractFunctionSpace]:
    # The conjugate of an argument space, so that conjugating twice gives the space back.
    return map_argument(conjugate_space, S)
