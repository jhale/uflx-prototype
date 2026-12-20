# SPDX-License-Identifier: MIT
"""Numerical regressions found while comparing UFLx with classic UFL."""

import jax
import numpy as np
import pytest

from uflx.algorithms import lower_optimised, simplify
from uflx.arithmetic import conditional, logarithm, num
from uflx.calculus import coordinate
from uflx.geometry import density, domain_map, euclidean_space
from uflx.passes import lower
from uflx.tensors import index, index_sum, tensor
from uflx_extensions.runtime_arrays import runtime_array
from uflx_jax_compiler.interpreter import trace


@pytest.mark.xfail(
    strict=True, raises=AssertionError, reason="Hoisting drops promotion before summation"
)
def test_hoisted_float_factor_preserves_sum():
    a = runtime_array("a", (2,), dtype=np.int8)
    b = runtime_array("b", (), dtype=np.float32)
    i = index("i")
    total = index_sum(a[i] * b, (i,))
    values = np.array([100, 100], dtype=np.int8)
    kernel = jax.jit(trace(lower_optimised(total), a, b))
    assert kernel(values, np.float32(0.5)) == 100


@pytest.mark.xfail(
    strict=True, raises=AssertionError, reason="Removing a floating unit drops promotion"
)
def test_floating_unit_preserves_sum():
    a = runtime_array("a", (2,), dtype=np.int8)
    i = index("i")
    total = index_sum(a[i] * num(1.0), (i,))
    assert float(trace(simplify(total), a)(np.array([100, 100], dtype=np.int8))) == 200


@pytest.mark.xfail(
    strict=True, raises=AssertionError, reason="Gram determinant loses rank information"
)
@pytest.mark.parametrize("projection", [True, False])
def test_chart_density(projection):
    plane = euclidean_space((2,))
    x, y = coordinate(plane)[0], coordinate(plane)[1]
    if projection:
        point = tensor((num(1.1) * x + num(1.3) * y,))
        expected = 0.0
    else:
        point = tensor((x + y, num(1e-8) * y, num(0)))
        expected = 1e-8
    chart = domain_map(plane, point, euclidean_space(point.value_shape))
    actual = trace(lower(density(chart)), plane)([0.3, 0.6])
    np.testing.assert_allclose(actual, expected, atol=0)


@pytest.mark.xfail(
    strict=True, raises=TypeError, reason="Untyped tensor component defaults to float64"
)
def test_float32_tensor_literal():
    a = runtime_array("a", (), dtype=np.float32)
    value = trace(tensor((a, num(0.0))), a)(np.float32(23))
    np.testing.assert_array_equal(value, np.array([23, 0], dtype=np.float32), strict=True)


@pytest.mark.xfail(
    strict=True, raises=TypeError, reason="Untyped conditional branch defaults to float64"
)
def test_float32_conditional_literal():
    a = runtime_array("a", (), dtype=np.float32)
    p = runtime_array("p", (), dtype=np.bool_)
    kernel = jax.jit(trace(conditional(p, a, num(0.0)), p, a))
    assert kernel(np.bool_(False), np.float32(23)) == 0


@pytest.mark.xfail(
    strict=True,
    raises=(TypeError, AssertionError),
    reason="Integer power cannot represent reciprocals",
)
@pytest.mark.parametrize("dynamic", [False, True])
def test_negative_integer_power(dynamic):
    a = runtime_array("a", (), dtype=np.int32)
    exponent = a if dynamic else num(-1)
    kernel = jax.jit(trace(a**exponent, a))
    assert kernel(np.int32(-2)) == (0.25 if dynamic else -0.5)


@pytest.mark.xfail(
    strict=True, raises=AssertionError, reason="Complex power overflows for a finite square root"
)
def test_complex_power_at_large_magnitude():
    z = runtime_array("z", (), dtype=np.complex128)
    value = np.complex128(complex(1.7e308, 1.7e308))
    actual = trace(z ** num(0.5 + 0j), z)(value)
    np.testing.assert_allclose(actual, np.sqrt(value))


@pytest.mark.xfail(
    strict=True, raises=AssertionError, reason="Complex logarithm loses the infinite real part"
)
def test_logarithm_of_infinite_complex_value():
    z = runtime_array("z", (), dtype=np.complex128)
    actual = trace(logarithm(z), z)(np.complex128(complex(np.inf, np.nan)))
    assert np.isposinf(actual.real) and np.isnan(actual.imag)
