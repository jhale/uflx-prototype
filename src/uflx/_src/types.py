# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Type aliases and annotation vocabulary for UFLx."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import Field
from typing import TypeAlias, TypeVar

from . import nodes
from .nodes.meshes import Variance as Variance
from .nodes.scalar_types import ExpressionScalarType as ExpressionScalarType
from .nodes.scalar_types import NumericalScalarType as NumericalScalarType
from .nodes.scalar_types import ScalarType as ScalarType
from .nodes.scalar_types import dtype_kind as dtype_kind
from .nodes.structure import ArgumentBlock as ArgumentBlock

_Leaf = TypeVar("_Leaf", bound=nodes.Base | int)
Argument: TypeAlias = _Leaf | tuple["Argument[_Leaf]", ...]

FieldDomain: TypeAlias = Argument[nodes.AbstractDomain | nodes.AbstractTopology]
SpatialDomain: TypeAlias = Argument[nodes.AbstractDomain]
ValueSpace: TypeAlias = nodes.EuclideanSpace | nodes.SymmetricSpace

# Values stored on nodes and their index signatures.
Construction: TypeAlias = nodes.Base | int | float | str | tuple["Construction", ...]
NodeField: TypeAlias = Field[Construction]
Extent: TypeAlias = int | nodes.AbstractExtent
IndexEntry: TypeAlias = int | nodes.Index | nodes.AbstractExpression

# One argument can be a single leaf or an ordered product of arguments.
ArgumentSpaces: TypeAlias = tuple[Argument[nodes.AbstractFunctionSpace], ...]
FormEntry: TypeAlias = Argument[nodes.Function | nodes.Conjugate]
BindingEntry: TypeAlias = FormEntry | nodes.Index

# Rewriting and lowering.
Transform: TypeAlias = Callable[[nodes.AbstractExpression], nodes.AbstractExpression]
ContractViolation: TypeAlias = tuple[nodes.AbstractExpression, str]

# Internal lexical environments and keys for alpha-equivalence.
BoundName: TypeAlias = nodes.Function | nodes.Index
Bindings: TypeAlias = tuple[tuple[BoundName, tuple[int, int]], ...]
Renames: TypeAlias = tuple[tuple[nodes.Base, BoundName], ...]
AlphaEnvironment: TypeAlias = tuple[tuple[BoundName, int], ...]
AlphaKey: TypeAlias = tuple[object, ...]
