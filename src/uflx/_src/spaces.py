# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

from __future__ import annotations

from typing import Protocol, overload, runtime_checkable

from .nodes import (
    AbstractFunctionSpace,
    ConjugateSpace,
    DualSpace,
    EuclideanSpace,
    ScalarType,
    SymmetricSpace,
    TensorProductSpace,
)
from .nodes.arguments import argument_leaves, map_argument
from .typing import Argument


@runtime_checkable
class _ConcreteProduct(Protocol):
    def tensor_product_with(
        self, left: AbstractFunctionSpace, right: AbstractFunctionSpace
    ) -> AbstractFunctionSpace | None: ...


def tensor_product(
    left: AbstractFunctionSpace, right: AbstractFunctionSpace, *others: AbstractFunctionSpace
) -> AbstractFunctionSpace:
    """Take the ordered tensor product of two or more spaces."""
    from .nodes import MappedSpace

    if len(others) == 0:
        ref = left.reference_space if isinstance(left, MappedSpace) else left
        if isinstance(ref, _ConcreteProduct):
            result = ref.tensor_product_with(left, right)
            if result is not None:
                return result
    return TensorProductSpace((left, right, *others))


def symmetric(space: EuclideanSpace | SymmetricSpace) -> SymmetricSpace:
    """Declare the symmetric subspace of a real square matrix space."""
    return space if isinstance(space, SymmetricSpace) else SymmetricSpace(space)


def trivial_conjugation(space: AbstractFunctionSpace) -> bool:
    return space.scalar_type == ScalarType.real and all(
        trivial_conjugation(member)
        for slot in space.argument_spaces
        for member in argument_leaves(slot)
    )


def conjugate_space(space: AbstractFunctionSpace) -> AbstractFunctionSpace:
    if isinstance(space, ConjugateSpace):
        return space.space
    if trivial_conjugation(space):
        return space
    return ConjugateSpace(space)


def dual_space(
    space: Argument[AbstractFunctionSpace],
) -> Argument[AbstractFunctionSpace]:
    return space.space if isinstance(space, DualSpace) else DualSpace(space)


@overload
def conjugated(S: AbstractFunctionSpace) -> AbstractFunctionSpace: ...
@overload
def conjugated(
    S: tuple[Argument[AbstractFunctionSpace], ...],
) -> tuple[Argument[AbstractFunctionSpace], ...]: ...
def conjugated(
    S: Argument[AbstractFunctionSpace],
) -> Argument[AbstractFunctionSpace]:
    # The conjugate of an argument space, so that conjugating twice gives the space back.
    return map_argument(conjugate_space, S)
