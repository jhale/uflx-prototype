# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Structural interfaces for UFLx extensions.

A cell descriptor supplies the properties of ``CellType``. A mapped space
satisfies ``MappedFunctionSpace`` by exposing its mesh, reference space,
transformation law and value shape. The ``Supports...`` protocols describe
optional local rules. Implement the corresponding members directly.
"""

from ._src.nodes.protocols import CellType, MappedFunctionSpace
from ._src.protocols import (
    SupportsApplication,
    SupportsForwardDerivative,
    SupportsForwardDerivativeWithDependencies,
    SupportsGradientExpansion,
    SupportsPullback,
    SupportsPullbackWithOperands,
    SupportsReverseDerivative,
)

__all__ = [
    "CellType",
    "MappedFunctionSpace",
    "SupportsApplication",
    "SupportsForwardDerivative",
    "SupportsForwardDerivativeWithDependencies",
    "SupportsGradientExpansion",
    "SupportsPullback",
    "SupportsPullbackWithOperands",
    "SupportsReverseDerivative",
]
