# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Type aliases for UFLx expressions, product arguments and algorithms."""

from __future__ import annotations

from collections.abc import Callable
from typing import TypeAlias

from typing_extensions import Protocol, runtime_checkable

from ..nodes import (
    AbstractExpression,
    AbstractExtent,
    AbstractFunctionSpace,
    Base,
    CellMap,
    Conjugate,
    DomainMap,
    Function,
    Index,
    SideMap,
)
from .base import Argument

# Values stored on nodes and their index signatures.
Construction: TypeAlias = Base | int | float | str | tuple["Construction", ...]
Extent: TypeAlias = int | AbstractExtent
IndexEntry: TypeAlias = int | Index | AbstractExpression

# One argument can be a single leaf or an ordered product of arguments.
ArgumentSpaces: TypeAlias = tuple[Argument[AbstractFunctionSpace], ...]
FormEntry: TypeAlias = Argument[Function | Conjugate]
BindingEntry: TypeAlias = FormEntry | Index

# Rewriting and lowering.
Transform: TypeAlias = Callable[[AbstractExpression], AbstractExpression]
ContractViolation: TypeAlias = tuple[AbstractExpression, str]


@runtime_checkable
class SupportsApplication(Protocol):
    """A local rule for applying a form to all its argument slots."""

    def expand_application(
        self, arguments: tuple[Argument[AbstractExpression], ...], /
    ) -> AbstractExpression: ...


@runtime_checkable
class SupportsForwardDerivative(Protocol):
    """A directional derivative rule, also used for spatial partials of pointwise nodes."""

    def forward_derivative(self, at: Transform, derivative: Transform, /) -> AbstractExpression:
        """Build the action using each operand's point value and directional derivative."""
        ...


@runtime_checkable
class SupportsForwardDerivativeWithDependencies(Protocol):
    """A forward rule whose choice of formula depends on which operands vary."""

    def forward_derivative_with_dependencies(
        self,
        at: Transform,
        derivative: Transform,
        depends_on_variable: Callable[[AbstractExpression], bool],
        /,
    ) -> AbstractExpression: ...


@runtime_checkable
class SupportsSpatialPartial(Protocol):
    """A component derivative for an operation that changes the spatial domain."""

    def spatial_partial(self, partial: Transform, /) -> AbstractExpression: ...


@runtime_checkable
class SupportsGradientExpansion(Protocol):
    """A rule expressing a differential operator in terms of gradients."""

    def expand_in_gradients(self) -> AbstractExpression: ...


@runtime_checkable
class SupportsPullback(Protocol):
    """A local pullback rule for an expression."""

    def expand_pullback(
        self, mapping: DomainMap | CellMap | SideMap, /
    ) -> AbstractExpression | None:
        """Return the pulled-back expression, or None to continue with the shared rules."""
        ...


@runtime_checkable
class SupportsPullbackWithOperands(Protocol):
    """A pullback rule that can inspect an operand's expanded pullback under the same map."""

    def expand_pullback_with_operands(
        self, mapping: DomainMap | CellMap | SideMap, pull_back_operand: Transform, /
    ) -> AbstractExpression | None: ...


@runtime_checkable
class SupportsReverseDerivative(Protocol):
    """A local adjoint rule over the node's ordered value operands."""

    def reverse_derivative(
        self, slot: int, points: tuple[AbstractExpression, ...], cotangent: AbstractExpression, /
    ) -> AbstractExpression:
        """Return the input cotangent for one slot, given all operand values at the point."""
        ...


# Internal lexical environments and keys for alpha-equivalence.
BoundName: TypeAlias = Function | Index
Bindings: TypeAlias = tuple[tuple[BoundName, tuple[int, int]], ...]
Renames: TypeAlias = tuple[tuple[Base, BoundName], ...]
AlphaEnvironment: TypeAlias = tuple[tuple[BoundName, int], ...]
AlphaKey: TypeAlias = tuple[object, ...]
