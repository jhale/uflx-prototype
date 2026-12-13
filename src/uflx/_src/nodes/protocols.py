# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Structural contracts used while defining node classes."""

from __future__ import annotations

from typing_extensions import Protocol, runtime_checkable

from .. import nodes


@runtime_checkable
class CellType(Protocol):
    """Topological dimension and vertex count of a cell descriptor."""

    @property
    def dimension(self) -> int: ...

    @property
    def num_vertices(self) -> int: ...


@runtime_checkable
class MappedFunctionSpace(Protocol):
    """A function space whose physical values are push-forwards of reference values."""

    @property
    def domain(self) -> nodes.Mesh: ...

    @property
    def reference_space(self) -> nodes.AbstractFunctionSpace: ...

    @property
    def law(self) -> nodes.TransformationLaw: ...

    @property
    def value_shape(self) -> tuple[int | nodes.AbstractExtent, ...]: ...
