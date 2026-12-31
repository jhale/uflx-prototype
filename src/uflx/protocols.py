# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Structural interfaces for UFLx extensions.

Implement the corresponding members directly to supply optional local rules.
"""

from ._src.protocols import (
    SupportsApplication,
    SupportsForwardDerivative,
    SupportsGradientExpansion,
    SupportsPullback,
    SupportsReverseDerivative,
)

__all__ = [
    "SupportsApplication",
    "SupportsForwardDerivative",
    "SupportsGradientExpansion",
    "SupportsPullback",
    "SupportsReverseDerivative",
]
