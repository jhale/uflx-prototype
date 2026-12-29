# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Free-index axes, tensor value axes and the boundaries between them."""

import jax
import jax.numpy as jnp
import numpy as np

from uflx.arithmetic import conditional, less_than, num
from uflx.calculus import coordinate, gradient
from uflx.forms import form, function, value_space
from uflx.geometry import domain_map, pull_back
from uflx.passes import lower
from uflx.tensors import broadcast_to, component_tensor, index, index_sum, tensor
from uflx_extensions.runtime_arrays import RuntimeExtent, runtime_array
from uflx_jax_compiler.interpreter import trace

from ..uflx.spaces import space


def test_rewrite_restores_a_missing_leading_index_before_the_live_axis():
    from uflx import algorithms, nodes

    i, j = index("i"), index("j")
    a = runtime_array("a", (2,), dtype=np.float64)
    b = runtime_array("b", (3,), dtype=np.float64)

    def constant(entry):
        if isinstance(entry, nodes.Indexed) and entry.expression is a:
            return num(1)

        return entry

    original = a[i] + b[j]
    result = algorithms.rewrite(original, constant)
    assert result.free_indices == original.free_indices
    values = np.arange(3.0)
    np.testing.assert_array_equal(trace(result, b)(values), np.broadcast_to(values + 1, (2, 3)))


def test_contraction_retains_free_axes_in_order_and_differentiates():
    i, j, k = map(index, "ijk")
    A, B = (
        runtime_array("A", (2, 3), dtype=np.float64),
        runtime_array("B", (4, 3), dtype=np.float64),
    )
    b = runtime_array("b", (3,), dtype=np.float64)
    expr = index_sum(A[i, j] * B[k, j] * b[j], j)
    a, m, v = jnp.arange(6.0).reshape(2, 3), jnp.arange(12.0).reshape(4, 3), jnp.arange(3.0)
    expected = jnp.einsum("ij,kj,j->ik", a, m, v)
    np.testing.assert_allclose(trace(expr, A, B, b)(a, m, v), expected)
    np.testing.assert_allclose(trace(expr, A, B, b, k)(a, m, v, 2), expected[:, 2])
    # Rebinding i as a tensor axis shadows the caller's selection.
    np.testing.assert_allclose(trace(component_tensor(expr, i), A, B, b, i)(a, m, v, 1), expected.T)

    def evaluate(v):
        return trace(expr, A, B, b)(a, m, v)

    np.testing.assert_allclose(jax.jit(jax.jacrev(evaluate))(v), jnp.einsum("ij,kj->ikj", a, m))


def test_value_axes_follow_free_axes_during_broadcasts_and_gathers():
    i, j = map(index, "ij")
    a, b = runtime_array("a", (2,), dtype=np.float64), runtime_array("b", (3,), dtype=np.float64)
    first, second = np.array([1.0, 2.0]), np.array([3.0, 4.0, 5.0])
    pair = tensor((a[i], b[j]))
    scaled = b[j] * broadcast_to(pair, (4, 2))
    expected = np.empty((3, 2, 4, 2))
    for y, x in np.ndindex(3, 2):
        expected[y, x] = (y + 3) * np.array([x + 1, y + 3])
    np.testing.assert_array_equal(trace(scaled, a, b)(first, second), expected)
    permutation = runtime_array("permutation", (2,), dtype=np.int32)
    np.testing.assert_array_equal(
        trace(pair[permutation[i]], a, b, permutation)(
            first, second, np.array([1, 0], dtype=np.int32)
        ),
        [[3, 4, 5], [2, 2, 2]],
    )


def test_empty_runtime_contraction_does_not_read_the_body():
    i, j = map(index, "ij")
    n = RuntimeExtent("n")
    a = runtime_array("a", (3, n), dtype=np.float64)
    expr = a[i, j] * a[i, j]
    np.testing.assert_array_equal(trace(index_sum(expr, j), n)(0), np.zeros(3))
    assert trace(component_tensor(expr, j, i), n)(0).shape == (0, 3)


def test_family_of_pullbacks_and_lazy_conditionals():
    i = index("i")
    line = value_space((1,))
    a = runtime_array("a", (3,), dtype=np.float64)
    points = domain_map(value_space((0,)), tensor((a[i],)), line)
    x = coordinate(line)[0]
    expr = pull_back(gradient(x * x, line), points)
    values = np.array([-1.0, 2.0, 3.0])
    np.testing.assert_allclose(trace(lower(expr), a)(values), [[-2.0], [4.0], [6.0]])
    missing = runtime_array("unused", (), dtype=np.float64)
    selected = conditional(less_than(a[i], num(10)), a[i], missing)
    np.testing.assert_array_equal(trace(selected, a)(values), [-1.0, 2.0, 3.0])
    field = conditional(less_than(x, num(10)), x, missing)
    np.testing.assert_array_equal(trace(pull_back(field, points), a)(values), [-1.0, 2.0, 3.0])
    u = function(space("field", line, scalar_type="real"), "u")
    np.testing.assert_array_equal(
        trace(pull_back(u, points), a, u)(values, field), [-1.0, 2.0, 3.0]
    )


def test_indexed_pullback_preserves_shared_axes_under_jit_and_ad():
    i, j, k = map(index, "ijk")
    line = value_space((1,))
    a, b = (
        runtime_array("a", (2, 3), dtype=np.float64),
        runtime_array("b", (4, 3), dtype=np.float64),
    )
    points = domain_map(value_space((0,)), tensor((a[i, j],)), line)
    x = coordinate(line)[0]
    field = tensor((b[k, j] * x, b[k, j] + x))
    expr = pull_back(field, points)
    locations, weights = jnp.arange(6.0).reshape(2, 3), jnp.arange(12.0).reshape(4, 3)

    def sample(locations):
        return trace(expr, a, b)(locations, weights)

    # Field axes (k, j), then the additional map axis i, then the two components.
    w, p = weights[:, :, None], locations.T[None, :, :]
    expected = jnp.stack((w * p, w + p), axis=-1)
    np.testing.assert_allclose(jax.jit(sample)(locations), expected)
    derivative = jax.grad(lambda a: sample(a).sum())(locations)
    np.testing.assert_allclose(derivative, jnp.broadcast_to((weights + 1).sum(axis=0), (2, 3)))
    partial = trace(expr, a, b, j)(locations, weights, 1)
    np.testing.assert_allclose(partial, expected[:, 1])


def test_real_contraction_of_integer_storage():
    i = index("i")
    a = runtime_array("a", (3,), dtype=np.float64)
    contraction = trace(index_sum(a[i] * a[i], i), a)
    kernel = jax.jit(lambda values: contraction(values.astype(np.float64)))
    for entry in (8, 16):
        result = kernel(np.full(3, entry, dtype=np.int8))
        assert result.dtype == np.float64
        assert result == 3 * entry**2


def test_contracted_forms_receive_their_own_slots():
    i = index("i")
    V = space("scalar", None, scalar_type="real")
    u, v = function(V, "u"), function(V, "v")
    a = runtime_array("weights", (3,), dtype=np.float64)
    left, right = form(a[i] * u, u), form(v, v)
    total = index_sum(left * right, i)
    assert trace(total, a)(np.array([1.0, 2.0, 3.0]), 2.0, 5.0) == 60.0
    weighted = index_sum(left * form(v * a[i], v), i)
    assert trace(weighted, a)(np.array([1.0, 2.0, 3.0]), 2.0, 5.0) == 140.0


def test_broadcast_mixes_symbolic_repetition_and_bound_indices():
    n = RuntimeExtent("n")
    a = runtime_array("a", (2, 1, 3), dtype=np.float64)
    values = np.arange(6.0).reshape(2, 1, 3)
    expr = broadcast_to(a, (4, 2, n, 3))
    np.testing.assert_array_equal(
        trace(expr, a, n)(values, 5), np.broadcast_to(values, (4, 2, 5, 3))
    )
    assert trace(expr, n)(0).shape == (4, 2, 0, 3)

    empty = runtime_array("empty", (n,), dtype=np.float64)
    assert trace(broadcast_to(empty, (n,)), n)(0).shape == (0,)


def test_constant_sum_respects_empty_and_runtime_bounds():
    i, j = map(index, "ij")
    n = RuntimeExtent("n")
    a = runtime_array("a", (2, 3, 4), dtype=np.float64)
    total = index_sum(a[i, j], n, j)
    values = np.arange(24.0).reshape(2, 3, 4)

    np.testing.assert_array_equal(trace(total, n)(0), np.zeros((2, 4)))
    np.testing.assert_array_equal(trace(total, n, a)(5, values), 5 * values.sum(axis=1))

    repeated = index_sum(a[i, j], 2, j, 2)
    np.testing.assert_array_equal(trace(repeated, a)(values), 4 * values.sum(axis=1))
