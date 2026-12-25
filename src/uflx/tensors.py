# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Tensor construction, indexing and contractions.

One positional entry selects or binds one axis. A callable supplies the body
of a sum or a tensor using one fresh index per parameter.

>>> from uflx.forms import function, value_space
>>> A = function(value_space((2, 2)), "A")
>>> i, j = index("i"), index("j")
>>> indexed(A, i, j) is A[i, j]
True
>>> component(A, i) is A[i]
True
>>> index_sum(A[i, i], i) is index_sum(lambda k: A[k, k])
True
>>> component_tensor(A[i, j], j, i) is component_tensor(lambda a, b: A[b, a])
True
"""

from ._src.indices import index
from ._src.tensors import (
    broadcast_to,
    component,
    component_tensor,
    determinant,
    identity,
    index_sum,
    indexed,
    inverse,
    matrix_product,
    tensor,
    transpose,
    value_basis,
)

__all__ = [
    "broadcast_to",
    "component",
    "component_tensor",
    "determinant",
    "identity",
    "index",
    "index_sum",
    "indexed",
    "inverse",
    "matrix_product",
    "tensor",
    "transpose",
    "value_basis",
]
