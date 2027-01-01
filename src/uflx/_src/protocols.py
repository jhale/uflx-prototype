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
from .nodes.maps import Coordinates


@runtime_checkable
class SupportsApplication(Protocol):
    """A local rule for applying an operator to all its argument slots."""

    def expand_application(
        self, arguments: tuple[types.Argument[nodes.AbstractExpression], ...], /
    ) -> nodes.AbstractExpression: ...


@runtime_checkable
class SupportsForwardDerivative(Protocol):
    """A directional derivative rule, also used for spatial partials of pointwise nodes."""

    def forward_derivative(
        self,
        at: Callable[[nodes.AbstractExpression], nodes.AbstractExpression],
        d: Callable[[nodes.AbstractExpression], nodes.AbstractExpression],
        depends: Callable[[nodes.AbstractExpression], bool],
        /,
    ) -> nodes.AbstractExpression:
        """Build the action from point values and directional derivatives.

        Call ``depends(e)`` on the original operand to test for dependence
        before point substitution. For spatial partials it tests whether
        the operand has a domain.
        """
        ...


@runtime_checkable
class SupportsGradientExpansion(Protocol):
    """A rule expressing a differential operator in terms of gradients."""

    def expand_in_gradients(self) -> nodes.AbstractExpression: ...


@runtime_checkable
class SupportsPullback(Protocol):
    """A local pullback rule for an expression."""

    def expand_pullback(
        self, mapping: Coordinates | nodes.Inclusion, /
    ) -> nodes.AbstractExpression | tuple[nodes.AbstractExpression, types.TransformationLaw] | None:
        """Return a replacement or None to try the shared rules.

        For a mesh cell, a rule can return a reference expression and its
        transformation law. The pass expands the expression before transport.
        """
        ...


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
