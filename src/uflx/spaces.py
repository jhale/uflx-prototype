# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Spaces of values, fields and linear maps.

Use a space to declare a variable with ``uflx.forms.variable``.
The expansion of a function space is itself a UFLx operator.
"""

from ._src.spaces import (
    conjugate_space,
    dual_space,
    euclidean_space,
    expansion,
    function_space,
    linear_map_space,
    tensor_product_space,
    transport,
)

__all__ = [
    "conjugate_space",
    "dual_space",
    "euclidean_space",
    "expansion",
    "function_space",
    "linear_map_space",
    "tensor_product_space",
    "transport",
]
