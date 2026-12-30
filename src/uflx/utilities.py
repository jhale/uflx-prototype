# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Inspect UFLx expressions.

>>> from uflx.forms import form, function, value_space
>>> u, w = (function(value_space(), name) for name in ("u", "w"))
>>> print(form(u * w, u))
Form(v0)
└── Product
    ├── v0
    └── w
"""

from ._src.utilities import tree

__all__ = ["tree"]
