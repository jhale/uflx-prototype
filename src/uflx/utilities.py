# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Inspect UFLx expressions and spaces.

>>> from uflx.forms import operator, variable
>>> from uflx.spaces import euclidean_space
>>> u, w = (variable(euclidean_space(), name) for name in ("u", "w"))
>>> print(operator(u * w, u))
Operator(v0)
└── Product
    ├── v0
    └── w

>>> from uflx.spaces import tensor_product
>>> print(tensor_product(euclidean_space(2), euclidean_space(3)))
TensorProductSpace
├── EuclideanSpace(2)
└── EuclideanSpace(3)

>>> a = operator(variable(euclidean_space(), "v0"), u)
>>> labels(a)[a.bound()[0]]
'v1'
"""

from ._src.utilities import labels, space_label, tree

__all__ = ["labels", "space_label", "tree"]
