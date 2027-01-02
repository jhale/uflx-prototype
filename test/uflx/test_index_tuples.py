# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

import pytest

from uflx._src.binding.scope import instantiate
from uflx._src.tensors import indexed
from uflx.algorithms import rewrite
from uflx.arithmetic import num
from uflx.binding import open_scope, replace
from uflx.nodes import Indexed
from uflx.tensors import component_tensor, index, index_sum

from .library import runtime_array, runtime_extent


@pytest.mark.parametrize("bind", [index_sum, component_tensor])
def test_mixed_ranges_survive_opening_and_rewriting(bind):
    n = runtime_extent("n")
    a = runtime_array("a", (5,))
    i, j, k = map(index, "ijk")
    mixed = bind(a[i], (j, n), i, (k, 4))
    assert mixed is bind(a[j], n, j, 4)

    (live,) = mixed.bound()
    assert mixed.opened.axes == (((), n), (live, 5), ((), 4))
    assert mixed.opened.repetitions == (n, 4)

    view = open_scope(mixed)
    assert bind(view.body, *view.axes) is mixed
    assert instantiate(mixed, (2,)) is a[2]
    assert replace(mixed, {n: 0}) is bind(a[i], 0, i, 4)

    reduced = rewrite(mixed, lambda e: num(7) if isinstance(e, Indexed) else e)
    assert reduced is bind(num(7), n, 5, 4)
    assert reduced.bound() == ()


def test_scalar_empty_index_identities():
    scalar = num(2)
    assert indexed(scalar) is scalar
    assert component_tensor(scalar) is scalar
    assert index_sum(scalar) is scalar


def test_ellipsis_is_partial_indexing_with_one_gap():
    n = runtime_extent("n")
    A = runtime_array("A", (2, n, 4))
    i, j, k = map(index, "ijk")
    assert A[...] is A[()] is A
    assert num(2)[...] is num(2)
    assert A[i, ...] is A[i]
    assert A[i, ..., j, k] is A[i, j, k]
    entries = (..., k)
    assert A[entries] is A[..., k]
    assert A[..., k] is component_tensor(A[i, j, k], i, j)
    assert A[i, ..., k] is component_tensor(A[i, j, k], j)
    assert A[i, ..., k].value_shape == (n,)
    assert A[i, ..., k].free_indices == ((i, 2), (k, 4))
    B = runtime_array("B", A.value_shape)
    assert replace(A[i, ..., k], {A: B}) is B[i, ..., k]


def test_partial_selection_preserves_free_indices_in_the_source_and_selectors():
    A = runtime_array("A", (3, 3, 3))
    i = index("i")
    row = A[i]
    j = index(("uflx.component", row, 0))

    assert row[j].free_indices == ((i, 3), (j, 3))
    assert row[j] is A[i][j, ...]
    assert row[j].value_shape == (3,)


def test_full_indexing_requires_every_axis():
    A = runtime_array("A", (2, 3))
    i, j = index("i"), index("j")

    assert indexed(A, i, j) is A[i, j]
    assert A[i] is component_tensor(A[i, j], j)

    with pytest.raises(IndexError):
        indexed(A, i)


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
        indexed(A, ..., i)


@pytest.mark.parametrize("bind", [index_sum, component_tensor])
@pytest.mark.parametrize("n", [0, 1, 3, runtime_extent("n")])
def test_explicit_ranges_bind_or_repeat(bind, n):
    i, j = index("i"), index("j")
    a = runtime_array("a", (n, 4))
    axes = a[i, j].free_indices
    b = runtime_array("b", (4,))

    assert bind(a[i, j], *axes) is bind(a[i, j], i, j)
    assert bind(b[j], *axes) is bind(b[j], n, j)
    assert bind(b, (i, n)) is bind(b, n)
    assert bind(b[j], (i, n), 2, j) is bind(b[j], n, 2, j)


@pytest.mark.parametrize("bind", [index_sum, component_tensor])
def test_explicit_range_validation(bind):
    i = index("i")
    a = runtime_array("a", (3,))

    with pytest.raises(ValueError, match="inconsistent extents"):
        bind(a[i], (i, 4))
    with pytest.raises(ValueError, match="distinct"):
        bind(num(2), (i, 3), (i, 3))
    with pytest.raises(ValueError, match="distinct"):
        bind(a[i], i, (i, 3))
    with pytest.raises(ValueError, match="nonnegative"):
        bind(num(2), (i, -1))
    with pytest.raises(TypeError):
        bind(num(2), (i, True))
    with pytest.raises(TypeError):
        bind(num(2), (3, i))


def test_tensor_summation_only_binds_the_named_free_indices():
    A = runtime_array("A", (2, 3, 4, 2))
    i, j = index("i"), index("j")
    body = A[i, ..., j]
    assert index_sum(body) is body
    result = index_sum(body, j)
    assert result.value_shape == (3, 4)
    assert result.free_indices == ((i, 2),)
    with pytest.raises(ValueError, match="not free"):
        index_sum(result, j)
    with pytest.raises(ValueError, match="distinct"):
        index_sum(body, j, j)


def test_tensor_body_keeps_value_axes_first():
    from uflx.nodes import ComponentTensor

    n = runtime_extent("n")
    A = runtime_array("A", (2, n, 4, 5))
    i, j, k, l = map(index, "ijkl")
    body = A[i, ..., j]
    result = component_tensor(body, j, 3)
    assert result is component_tensor(body[k, l], k, l, j, 3)
    assert result.value_shape == (n, 4, 5, 3)
    assert result.free_indices == ((i, 2),)
    assert result.opened.body.value_shape == ()
    assert replace(result, {n: 7}).value_shape == (7, 4, 5, 3)

    with pytest.raises(ValueError, match="scalar"):
        ComponentTensor(body, (j,))

    with pytest.raises(ValueError, match="not free"):
        component_tensor(body, k)

    with pytest.raises(ValueError, match="distinct"):
        component_tensor(body, j, j)


def test_componentwise_operator_application():
    from uflx.forms import apply, variable
    from uflx.spaces import euclidean_space, linear_map_space

    T = variable("T", linear_map_space(euclidean_space(), euclidean_space(2)))
    A = runtime_array("A", (3, 4))
    i, j, side = map(index, "ijs")
    entry = apply(T, A[i, j])
    result = component_tensor(entry, i, j)

    assert result is component_tensor(entry[side], side, i, j)
    assert result.value_shape == (2, 3, 4)
    assert result.free_indices == ()


def test_summation_bounds_survive_opening_and_replacement():
    from uflx._src.binding.scope import binding_signature, instantiate
    from uflx.binding import open_scope

    n = runtime_extent("n")
    A = runtime_array("A", (n, 3))
    i, j = index("i"), index("j")
    total = index_sum(A[i, j], j, i)

    assert total.extents == binding_signature(total) == (3, n)
    view = open_scope(total)
    assert index_sum(view.body, *view.axes) is total
    assert replace(total, {n: 4}).extents == (3, 4)

    constant = index_sum(num(7), 3)
    assert constant.opened.axes == (((), 3),)
    assert constant.bound() == ()
    assert instantiate(constant, ()) is num(7)

    mixed = index_sum(A[i, j], 2, j, n)
    assert mixed.extents == (2, 3, n)
    assert replace(mixed, {n: 4}).extents == (2, 3, 4)
    assert len(mixed.bound()) == 1
    assert instantiate(mixed, (2,)) is A[i, 2]

    with pytest.raises(IndexError):
        instantiate(mixed, (3,))


def test_repeated_summands():
    from uflx.nodes import Zero
    from uflx.optimisation import optimise

    x = runtime_array("x", ())
    assert optimise(index_sum(x, 2, 3)) is num(6) * x
    assert optimise(index_sum(x, 1)) is x

    assert isinstance(optimise(index_sum(x, 0)), Zero)

    with pytest.raises(ValueError, match="nonnegative"):
        index_sum(x, -1)


def test_diagonal_identity_retains_live_reductions():
    from uflx.optimisation import optimise, simplify
    from uflx.tensors import identity

    i, j = map(index, "ij")
    v = runtime_array("v", (3,))
    I = identity(3)
    n = runtime_extent("count")

    for transform in (simplify, optimise):
        assert transform(index_sum(I[i, i] * v[i], i)) is index_sum(v[i], i)
        assert transform(index_sum(I[i, i], i)) is num(3)
        assert transform(index_sum(I[i, j], i, j)) is num(3)
        assert transform(index_sum(I[i, i] * v[i], n, i)) is index_sum(index_sum(v[i], i), n)


def test_rebuilding_a_sum_can_drop_the_last_index_use():
    from uflx import nodes
    from uflx.algorithms import bottom_up
    from uflx.optimisation import optimise, reduce_tensors

    i = index("i")
    A = runtime_array("A", (3, 2))
    v = runtime_array("v", (2,))
    total = index_sum(A[i], i)
    result = bottom_up(total, lambda e: v if isinstance(e, nodes.ComponentTensor) else e)

    assert result.opened.body is v
    assert result.extents == (3,)
    assert result.value_shape == (2,)
    assert optimise(result) is num(3) * v
    assert reduce_tensors(result[0]).extents == (3,)
