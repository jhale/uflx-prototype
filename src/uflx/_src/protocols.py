# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Structural contracts for local rules on UFLx nodes."""

from __future__ import annotations

from collections.abc import Callable

from typing_extensions import Protocol, runtime_checkable

from . import nodes, types


@runtime_checkable
class SupportsApplication(Protocol):
    """A local rule for applying a form to all its argument slots."""

    def expand_application(
        self, arguments: tuple[types.Argument[nodes.AbstractExpression], ...], /
    ) -> nodes.AbstractExpression: ...


@runtime_checkable
class SupportsForwardDerivative(Protocol):
    """A directional derivative rule, also used for spatial partials of pointwise nodes."""

    def forward_derivative(
        self,
        at: Callable[[nodes.AbstractExpression], nodes.AbstractExpression],
        derivative: Callable[[nodes.AbstractExpression], nodes.AbstractExpression],
        /,
    ) -> nodes.AbstractExpression:
        """Build the action using each operand's point value and directional derivative."""
        ...


@runtime_checkable
class SupportsForwardDerivativeWithDependencies(Protocol):
    """A forward rule whose choice of formula depends on which operands vary."""

    def forward_derivative_with_dependencies(
        self,
        at: Callable[[nodes.AbstractExpression], nodes.AbstractExpression],
        derivative: Callable[[nodes.AbstractExpression], nodes.AbstractExpression],
        depends_on_variable: Callable[[nodes.AbstractExpression], bool],
        /,
    ) -> nodes.AbstractExpression: ...


@runtime_checkable
class SupportsGradientExpansion(Protocol):
    """A rule expressing a differential operator in terms of gradients."""

    def expand_in_gradients(self) -> nodes.AbstractExpression: ...


@runtime_checkable
class SupportsPullback(Protocol):
    """A local pullback rule for an expression."""

    def expand_pullback(
        self, mapping: nodes.DomainMap | nodes.CellMap | nodes.SideMap, /
    ) -> nodes.AbstractExpression | None:
        """Return the pulled-back expression, or None to continue with the shared rules."""
        ...


@runtime_checkable
class SupportsPullbackWithOperands(Protocol):
    """A pullback rule that can inspect an operand's expanded pullback under the same map."""

    def expand_pullback_with_operands(
        self,
        mapping: nodes.DomainMap | nodes.CellMap | nodes.SideMap,
        pull_back_operand: Callable[[nodes.AbstractExpression], nodes.AbstractExpression],
        /,
    ) -> nodes.AbstractExpression | None: ...


@runtime_checkable
class SupportsReverseDerivative(Protocol):
    """A local adjoint rule over the node's ordered value operands."""

    def reverse_derivative(
        self,
        slot: int,
        points: tuple[nodes.AbstractExpression, ...],
        cotangent: nodes.AbstractExpression,
        /,
    ) -> nodes.AbstractExpression:
        """Return the input cotangent for one slot, given all operand values at the point."""
        ...
