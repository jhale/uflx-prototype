# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Spaces of values, fields and linear maps.

Use a space to declare a variable with ``uflx.forms.variable``.
Use image to describe a space by a linear expansion.
"""

from ._src.spaces import (
    conjugate_space,
    coordinates,
    dual_space,
    euclidean_space,
    expansion,
    function_space,
    image,
    linear_map_space,
    tensor_product_space,
)

__all__ = [
    "conjugate_space",
    "coordinates",
    "dual_space",
    "euclidean_space",
    "expansion",
    "function_space",
    "image",
    "linear_map_space",
    "tensor_product_space",
]
