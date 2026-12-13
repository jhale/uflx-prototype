# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

import numpy as np
import pytest

from uflx._src.algorithms.substitution import substitute
from uflx._src.passes import derivatives
from uflx._src.passes.contracts import in_core_normal_form
from uflx.arithmetic import multiply, num
from uflx.calculus import coordinate, curl, directional_derivative, divergence, gradient
from uflx.forms import apply, form, function
from uflx.geometry import euclidean_space
from uflx.passes import lower
from uflx.tensors import component_tensor, index, index_sum, indexed, tensor
from uflx_jax_compiler.interpreter import trace

from ..uflx.spaces import space

r = tuple(index(f"r{n}") for n in range(3))
s = tuple(index(f"s{n}") for n in range(3))
i, k = index("i"), index("k")


def array(values):
    # A tensor of literals with the values of a NumPy array.
    values = np.asarray(values)
    if values.ndim == 0:
        return num(float(values))
    return tensor(tuple(array(v) for v in values))


RNG = np.random.default_rng(0)
U, V = RNG.normal(size=2), RNG.normal(size=3)
A, B, T = RNG.normal(size=(2, 3)), RNG.normal(size=(3, 2)), RNG.normal(size=(2, 3, 2))


def value(e, ienv=None):
    ienv = {} if ienv is None else ienv
    return np.real(np.asarray(trace(e, *ienv)(*ienv.values())))


def test_one_index_per_axis_retains_extents_in_order():
    t = array(T)
    assert indexed(t, r).free_indices == tuple(zip(r, T.shape, strict=True))
    scaled = component_tensor(num(2) * indexed(t, r), r)
    assert scaled.value_shape == T.shape and scaled.free_indices == ()
    assert np.allclose(value(scaled), 2 * T)
    assert np.isclose(value(index_sum(indexed(t, r), r)), T.sum())


def test_a_directional_derivative_through_index_tuples():
    x, h = function(space("V", None), "x"), function(space("V", None), "h")
    F = component_tensor(multiply(x, multiply(x, indexed(array(T), r))), r)
    f = index_sum(multiply(indexed(F, r), indexed(F, r)), r)
    e = directional_derivative(f, x, x, h)
    out = derivatives.apply_derivatives(e)
    env = {x: 0.7, h: 0.3}
    assert np.isclose(trace(out, *env)(*env.values()), 4 * 0.7**3 * 0.3 * np.sum(T * T))


def test_substitution_renames_a_bound_index_tuple():
    # The replacement brings a free r, which the binder of r must not capture.
    y = function(space("V", None), "y")
    e = component_tensor(multiply(y, indexed(array(T), r)), r)
    out = substitute(e, {y: indexed(array(U), (r[0],))})
    assert out.value_shape == (2, 3, 2) and out.free_indices == ((r[0], 2),)
    for m in range(2):
        assert np.allclose(value(out, {r[0]: m}), U[m] * T)


@pytest.mark.parametrize("slot_in_free_label", [False, True])
def test_lowering_keeps_a_free_index_distinct_from_a_rebuilt_sum_index(slot_in_free_label):
    u = function(space("scalar", None, scalar_type="real"), "u")
    one = num(1)
    i = index(("example.axis", u, 0))
    j = index(("example.axis", one, 0))
    if slot_in_free_label:
        i, j = j, i
    a, b = array((2, 3)), array((7, 11))
    f = form(u * index_sum(a[i] * b[j], (i,)), (u,))

    out = lower(apply(f, (one,)))
    assert out.free_indices == ((j, 2),)
    np.testing.assert_array_equal(value(component_tensor(out, (j,))), (35, 55))


def test_a_gradient_of_a_tensor_built_with_index_tuples():
    from uflx._src.passes import gradients
    from uflx.calculus import integral

    from ..uflx_basix.integrals import K

    X = coordinate(K)
    xy = multiply(indexed(X, (0,)), indexed(X, (1,)))
    f = component_tensor(multiply(xy, indexed(array(T), r)), r)
    e = integral(indexed(gradient(f, K), (1, 2, 0, 1)), K)
    out = gradients.apply_gradients(e)
    assert in_core_normal_form(out) and not in_core_normal_form(e)
    rule = K.quadrature(1)
    assert np.isclose(trace(out, out)(rule), T[1, 2, 0] / 6, rtol=1e-6)


def test_ellipsis_contraction_matches_explicit_components():
    t = array(T)
    j = index("j")
    motion = index_sum(t[..., j] * array(U)[j], (j,))
    explicit = component_tensor(index_sum(t[i, k, j] * array(U)[j], (j,)), (i, k))
    for expression in (motion, lower(motion), explicit):
        np.testing.assert_allclose(value(expression), T @ U, rtol=1e-5)
    np.testing.assert_allclose(value(index_sum(t[i, ..., i], (i,))), np.einsum("iji->j", T))


def test_ellipsis_in_tensor_divergence_and_three_dimensional_curl():
    P = euclidean_space((3,))
    x = coordinate(P)
    field = tensor((x[1] * x[2], x[0] * x[0], x[1]))
    stress = tensor((field, x))
    point = [2.0, 3.0, 5.0]
    div = index_sum(gradient(stress, P)[..., i, i], (i,))
    for expression in (div, divergence(stress, P)):
        np.testing.assert_allclose(trace(lower(expression), P)(point), [0, 3])
    np.testing.assert_allclose(trace(lower(curl(field, P)), P)(point), [1, 3, -1])
