# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

import pytest

from uflx.algorithms import alpha_equivalent, replace
from uflx.arithmetic import num
from uflx.tensors import component, component_tensor, index, index_sum, indexed

from .library import runtime_array, runtime_extent


def test_scalar_empty_index_identities():
    scalar = num(2)
    assert indexed(scalar, ()) is scalar
    assert component_tensor(scalar, ()) is scalar
    assert index_sum(scalar, ()) is scalar


def test_ellipsis_is_partial_indexing_with_one_gap():
    n = runtime_extent("n")
    A = runtime_array("A", (2, n, 4))
    i, j, k = map(index, "ijk")
    assert A[...] is A[()] is A
    assert num(2)[...] is num(2)
    assert A[i, ...] is A[i]
    assert A[i, ..., j, k] is A[i, j, k]
    assert A[..., k] is component(A, (..., k))
    assert alpha_equivalent(A[..., k], component_tensor(A[i, j, k], (i, j)))
    assert alpha_equivalent(A[i, ..., k], component_tensor(A[i, j, k], (j,)))
    assert A[i, ..., k].value_shape == (n,)
    assert A[i, ..., k].free_indices == ((i, 2), (k, 4))
    B = runtime_array("B", A.value_shape)
    assert replace(A[i, ..., k], {A: B}) is B[i, ..., k]


def test_ellipsis_respects_full_index_validation():
    A = runtime_array("A", (2, 3))
    i = index("i")
    with pytest.raises(IndexError, match="ellipsis"):
        A[..., ...]
    with pytest.raises(IndexError):
        A[0, ..., 1, 0]
    with pytest.raises(IndexError):
        A[..., 3]
    with pytest.raises(ValueError, match="inconsistent extents"):
        A[i, ..., i]
    with pytest.raises(TypeError):
        indexed(A, (..., i))


def test_tensor_summation_only_binds_the_named_free_indices():
    A = runtime_array("A", (2, 3, 4, 2))
    i, j = index("i"), index("j")
    body = A[i, ..., j]
    assert index_sum(body, ()) is body
    result = index_sum(body, (j,))
    assert result.value_shape == (3, 4)
    assert result.free_indices == ((i, 2),)
    with pytest.raises(ValueError, match="not free"):
        index_sum(result, (j,))
    with pytest.raises(ValueError, match="distinct"):
        index_sum(body, (j, j))
    with pytest.raises(ValueError, match="scalar"):
        component_tensor(body, (j,))
