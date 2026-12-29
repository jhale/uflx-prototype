# SPDX-License-Identifier: MIT
"""Explicit lower-triangle conventions for numerical comparisons."""

from uflx.tensors import tensor


def symmetric(v):
    if v.value_shape == (3,):
        entries = ((0, 1), (1, 2))
    else:
        assert v.value_shape == (6,)
        entries = ((0, 1, 3), (1, 2, 4), (3, 4, 5))
    return tensor(tuple(tensor(tuple(v[k] for k in row)) for row in entries))


def lower_triangle(A):
    n, _ = A.value_shape
    return tensor(tuple(A[i, j] for i in range(n) for j in range(i + 1)))
