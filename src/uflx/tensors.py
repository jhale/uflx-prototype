# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Tensor construction, indexing and contractions.

One positional entry selects or binds one axis. Supply indices in the
order in which the axes should appear in the result. Brackets select a
scalar when all axes are specified. An ellipsis or omitted trailing
indices preserve the corresponding axes.

>>> from uflx.forms import function, value_space
>>> A = function(value_space((2, 2)), "A")
>>> i, j = index("i"), index("j")
>>> A[i, j].value_shape
()
>>> A[i] is component_tensor(A[i, j], j)
True
>>> index_sum(A[i, i], i) is index_sum(A[j, j], j)
True
>>> component_tensor(A[i, j], j, i) is component_tensor(A[j, i], i, j)
True
"""

from ._src.indices import index
from ._src.tensors import (
    broadcast_to,
    component_tensor,
    determinant,
    identity,
    index_sum,
    inverse,
    matrix_product,
    tensor,
    transpose,
    value_basis,
)

__all__ = [
    "broadcast_to",
    "component_tensor",
    "determinant",
    "identity",
    "index",
    "index_sum",
    "inverse",
    "matrix_product",
    "tensor",
    "transpose",
    "value_basis",
]
