# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Structural contracts used while defining node classes."""

from __future__ import annotations

from typing import TYPE_CHECKING

from typing_extensions import Protocol, runtime_checkable

from .. import nodes

if TYPE_CHECKING:
    from .. import types


@runtime_checkable
class MappedFunctionSpace(Protocol):
    """A function space whose physical values are push-forwards of reference values."""

    @property
    def domain(self) -> nodes.ParametrisedDomain: ...

    @property
    def reference_space(self) -> nodes.AbstractSpace: ...

    @property
    def law(self) -> types.TransformationLaw: ...

    @property
    def value_shape(self) -> tuple[int | nodes.AbstractExtent, ...]: ...
