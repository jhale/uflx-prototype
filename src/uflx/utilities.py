# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Inspect UFLx expressions and spaces.

>>> from uflx.forms import operator, variable, value_space
>>> u, w = (variable(value_space(), name) for name in ("u", "w"))
>>> print(operator(u * w, u))
Operator(v0)
└── Product
    ├── v0
    └── w

>>> from uflx.forms import tensor_product
>>> print(tensor_product(value_space((2,)), value_space((3,))))
TensorProductSpace
├── ValueSpace(2)
└── ValueSpace(3)

>>> a = operator(variable(value_space(), "v0"), u)
>>> labels(a)[a.bound()[0]]
'v1'
"""

from ._src.utilities import labels, space_label, tree

__all__ = ["labels", "space_label", "tree"]
