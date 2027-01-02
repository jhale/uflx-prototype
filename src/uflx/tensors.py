# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Tensor construction, indexing and contractions.

One positional entry selects or binds one axis. Supply indices in the
order in which the axes should appear in the result. Brackets select a
scalar when all axes are specified. An ellipsis or omitted trailing
indices preserve the corresponding axes. component_tensor keeps existing
value axes first and appends the specified axes. With no axes it returns
the original expression.

In either binder, an index alone takes its extent from the expression.
A pair (i, n) specifies the range explicitly. The extent must match if i
occurs in the expression. If i is absent, the binder repeats the expression
n times, just as it does for a bare extent n.

The opened view records each range in order in .axes, using (i, n)
for a bound index and ((), n) for repetition. Its .indices gives the
bound names and .repetitions gives the extents of anonymous ranges.

>>> from uflx.forms import variable
>>> from uflx.spaces import euclidean_space
>>> A = variable("A", euclidean_space(2, 2))
>>> i, j = index("i"), index("j")
>>> component_tensor(A[i, j], (i, 2), (j, 2)) is component_tensor(A[i, j], i, j)
True
>>> index_sum(A, (i, 3)) is index_sum(A, 3)
True
>>> A[i, j].value_shape
()
>>> A[i] is component_tensor(A[i, j], j)
True
>>> B = variable("B", euclidean_space(2, 3))
>>> component_tensor(B[i], i).value_shape
(3, 2)
>>> component_tensor(B, 4).value_shape
(2, 3, 4)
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
