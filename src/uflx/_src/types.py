# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Type aliases and annotation vocabulary for UFLx."""

from __future__ import annotations

from typing import NamedTuple, TypeAlias, TypeVar

from . import nodes
from .nodes.scalar_types import ExpressionScalarType as ExpressionScalarType
from .nodes.scalar_types import NumericalScalarType as NumericalScalarType
from .nodes.structure import ArgumentBlock as ArgumentBlock

_Leaf = TypeVar("_Leaf", bound=nodes.Base | int)
Argument: TypeAlias = _Leaf | tuple["Argument[_Leaf]", ...]

Map: TypeAlias = nodes.DomainMap | nodes.CellMap
CoordinateDomain: TypeAlias = nodes.CoordinateDomain
SpatialDomain: TypeAlias = Argument[CoordinateDomain | nodes.Mesh]
FieldDomain: TypeAlias = Argument[CoordinateDomain | nodes.Mesh | nodes.AbstractTopology]

# Values stored on nodes and their index signatures.
Construction: TypeAlias = nodes.Base | int | float | str | tuple["Construction", ...]
Extent: TypeAlias = int | nodes.AbstractExtent
IndexEntry: TypeAlias = int | nodes.Index | nodes.AbstractExpression


Binder: TypeAlias = (
    nodes.Form | nodes.ComponentTensor | nodes.IndexSum | nodes.DirectionalDerivative
)


class OpenForm(NamedTuple):
    """The body and grouped arguments of one opening of a form."""

    body: nodes.AbstractExpression
    arguments: tuple[Argument[nodes.Function | nodes.Conjugate], ...]


class OpenIndexSum(NamedTuple):
    """The summand and its ordered summation indices."""

    body: nodes.AbstractExpression
    indices: tuple[nodes.Index, ...]


class OpenComponentTensor(NamedTuple):
    """A scalar component and its axes, including explicit repetition extents."""

    body: nodes.AbstractExpression
    axes: tuple[nodes.Index | Extent, ...]

    @property
    def indices(self) -> tuple[nodes.Index, ...]:
        """Only axes that bind indices."""
        return tuple(i for i in self.axes if isinstance(i, nodes.Index))


class OpenDerivative(NamedTuple):
    """The differentiated body and its variable. The point and direction stay outside."""

    body: nodes.AbstractExpression
    variable: Argument[nodes.Function]
