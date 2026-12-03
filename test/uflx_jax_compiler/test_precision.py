"""Explicit floating-point format conversions in a JAX kernel."""

import jax
import numpy as np
import pytest

from uflx.calculus import integral
from uflx.nodes import EuclideanSpace
from uflx.tensors import index, index_sum
from uflx_extensions.precision import Convert, convert_format
from uflx_extensions.runtime_arrays import runtime_array, runtime_extent
from uflx_jax_compiler import trace


def test_product_and_accumulation_round_independently():
    a, b = (runtime_array(name, (2,), dtype=np.float32) for name in "ab")
    i = index("i")
    product = a[i] * b[i]
    wide = convert_format(product, np.float64)
    assert convert_format(wide, np.dtype("float64")) is wide
    wide_product = convert_format(a[i], np.float64) * convert_format(b[i], np.float64)

    # The first exact product is 1 - 2**-26, which rounds to 1 in float32.
    x = np.array([1 + 2**-13, 2**-25], dtype=np.float32)
    y = np.array([1 - 2**-13, 1], dtype=np.float32)
    for summand, dtype, expected in (
        (product, np.float32, 1),
        (wide, np.float64, 1 + 2**-25),
        (wide_product, np.float64, 1 + 2**-26),
    ):
        s = index_sum(summand, (i,))
        assert s.dtype == dtype
        kernel = trace(s, a, b)
        for evaluate in (kernel, jax.jit(kernel)):
            result = evaluate(x, y)
            assert result.dtype == dtype
            assert result == expected

    with pytest.raises(TypeError, match="requires dtype float32"):
        kernel(x.astype(np.float64), y)


def test_widening_preserves_the_rounded_value_of_a_narrowing_cast():
    a = runtime_array("a", (), dtype=np.float64)
    rounded = convert_format(a, np.float32)
    kernel = trace(convert_format(rounded, np.float64), a)
    for evaluate in (kernel, jax.jit(kernel)):
        result = evaluate(np.float64(1 + 2**-25))
        assert result.dtype == np.float64
        assert result == 1


@pytest.mark.parametrize("extent", [0, runtime_extent("n")])
def test_empty_sum_has_summand_dtype(extent):
    a = runtime_array("a", (extent,), dtype=np.float32)
    i = index("i")
    s = index_sum(convert_format(a[i], np.float64), (i,))
    result = jax.jit(trace(s, a))(np.empty(0, dtype=np.float32))
    assert result.dtype == np.float64
    assert result == 0


def test_quadrature_with_converted_operands():
    a = runtime_array("a", (), dtype=np.float32)
    wide = convert_format(a, np.float64)
    f = integral(wide * wide, EuclideanSpace(1))
    kernel = trace(f, a, f)
    x = np.float32(1 + 2**-13)
    rule = np.array([[0.5]]), np.array([1.0])
    assert kernel.inputs == (a, f)
    assert jax.jit(kernel)(x, rule) == np.float64(x) ** 2


def test_invalid_destination_format():
    a = runtime_array("a", (), dtype=np.float32)
    for invalid in (np.int64, np.complex128, None):
        with pytest.raises(TypeError, match="float32 or float64"):
            convert_format(a, invalid)


@pytest.mark.parametrize("reference_precision", [False], indirect=True)
def test_symbolic_cast_is_independent_of_backend_precision(reference_precision):
    a = runtime_array("a", (), dtype=np.float32)
    wide = convert_format(a, np.float64)
    assert isinstance(wide, Convert)
    assert wide.dtype == np.float64
    with pytest.raises(TypeError, match="x64"):
        trace(wide, a)
