# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Type aliases and annotation vocabulary for UFLx."""

from __future__ import annotations

from typing import Literal, NamedTuple, TypeAlias, TypeAliasType, TypeVar

from . import nodes
from .nodes.arguments import argument_leaves
from .nodes.forms import entry_variable
from .nodes.scalar_types import ExpressionScalarType as ExpressionScalarType
from .nodes.scalar_types import NumericalScalarType as NumericalScalarType
from .nodes.structure import ArgumentBlock as ArgumentBlock

_Leaf = TypeVar("_Leaf", bound=nodes.Base | int)
Argument = TypeAliasType("Argument", _Leaf | tuple["Argument[_Leaf]", ...], type_params=(_Leaf,))

TransformationLaw: TypeAlias = tuple[tuple[Literal["covariant", "contravariant"], ...], int]
CoordinateDomain: TypeAlias = nodes.CoordinateDomain
SpatialDomain: TypeAlias = Argument[CoordinateDomain | nodes.Domain | nodes.ParametrisedDomain]
FieldDomain: TypeAlias = Argument[
    CoordinateDomain | nodes.Domain | nodes.ParametrisedDomain | nodes.DisjointUnion
]

# Values stored on nodes and their index signatures.
Construction = TypeAliasType(
    "Construction", nodes.Base | int | float | str | bytes | tuple["Construction", ...]
)
Extent: TypeAlias = int | nodes.AbstractExtent
IndexEntry: TypeAlias = int | nodes.Index | nodes.AbstractExpression


Binder: TypeAlias = (
    nodes.Operator | nodes.ComponentTensor | nodes.IndexSum | nodes.DirectionalDerivative
)


class OpenOperator(NamedTuple):
    """The body and grouped arguments of one opening of an operator."""

    body: nodes.AbstractExpression
    arguments: tuple[Argument[nodes.Variable | nodes.Conjugate], ...]

    @property
    def slots(self) -> tuple[tuple[nodes.Variable, ...], ...]:
        """Return the underlying variables in declaration order within each explicit slot."""
        return tuple(tuple(map(entry_variable, argument_leaves(slot))) for slot in self.arguments)


class OpenAxes(NamedTuple):
    """A body and its ordered axes, including anonymous repetitions."""

    body: nodes.AbstractExpression
    axes: tuple[nodes.Index | Extent, ...]

    @property
    def indices(self) -> tuple[nodes.Index, ...]:
        """Only axes that bind indices."""
        return tuple(i for i in self.axes if isinstance(i, nodes.Index))


class OpenDerivative(NamedTuple):
    """The differentiated body and its variable. The point and direction stay outside."""

    body: nodes.AbstractExpression
    variable: Argument[nodes.Variable]
