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
from .nodes.scalar_types import ScalarType as ScalarType
from .nodes.structure import ArgumentBlock as ArgumentBlock

_Leaf = TypeVar("_Leaf", bound=nodes.Base | int)
Argument: TypeAlias = _Leaf | tuple["Argument[_Leaf]", ...]

FieldDomain: TypeAlias = Argument[nodes.AbstractDomain | nodes.AbstractTopology]
SpatialDomain: TypeAlias = Argument[nodes.AbstractDomain]
ValueSpace: TypeAlias = nodes.EuclideanSpace | nodes.SymmetricSpace

# Values stored on nodes and their index signatures.
Construction: TypeAlias = nodes.Base | int | float | str | tuple["Construction", ...]
Extent: TypeAlias = int | nodes.AbstractExtent
IndexEntry: TypeAlias = int | nodes.Index | nodes.AbstractExpression


class OpenForm(NamedTuple):
    """The body and grouped arguments of one opening of a form."""

    body: nodes.AbstractExpression
    arguments: tuple[Argument[nodes.Function | nodes.Conjugate], ...]
