"""Explicit floating-point format conversions in a JAX kernel."""

import jax
import ml_dtypes
import numpy as np
import pytest

from uflx.arithmetic import conditional, less_than, num
from uflx.calculus import directional_derivative, integral
from uflx.forms import apply, form, function
from uflx.nodes import EuclideanSpace
from uflx.optimisation import simplify
from uflx.passes import apply_derivatives, expand_applications
from uflx.tensors import index, index_sum
from uflx_extensions.precision import Convert, convert_format
from uflx_extensions.runtime_arrays import runtime_array, runtime_extent
from uflx_jax_compiler.interpreter import trace


def test_conversion_shares_form_arguments_without_assuming_a_derivative():
    V = EuclideanSpace((), "real")
    u, v = function(V, "u"), function(V, "v")
    cast_form = convert_format(form(u, (u,)), np.float32)
    result = expand_applications(apply(cast_form, (v,)))
    assert result is convert_format(v, np.float32)
    with pytest.raises(TypeError, match="no derivative rule for Convert"):
        apply_derivatives(directional_derivative(result, v, u))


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


def test_bfloat16_storage_with_float32_product():
    a = runtime_array("a", (), dtype=np.float32)
    rounded = convert_format(a, ml_dtypes.bfloat16)
    wide = convert_format(rounded, np.float32)
    kernel = jax.jit(trace(wide * wide, a))
    # 1 + 3/256 is halfway between adjacent BF16 values and rounds up to even.
    # Its square has a low bit that a BF16 multiplication would discard.
    result = kernel(np.float32(1 + 3 / 256))
    assert result.dtype == np.float32
    assert result == (1 + 1 / 64) ** 2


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
    f = integral(wide * wide, EuclideanSpace((1,), "real"))
    kernel = trace(f, a, f)
    x = np.float32(1 + 2**-13)
    rule = np.array([[0.5]]), np.array([1.0])
    assert jax.jit(kernel)(x, rule) == np.float64(x) ** 2


@pytest.mark.parametrize(
    ("dtype", "weight_dtype"), [(np.complex64, np.float32), (np.complex128, np.float64)]
)
def test_complex_integral_with_real_weights(dtype, weight_dtype):
    a = runtime_array("a", (), dtype=dtype)
    f = integral(a, EuclideanSpace((1,), "real"))
    kernel = trace(f, a, f)
    points = np.array([[0.25], [0.75]], dtype=weight_dtype)
    weights = np.array([0.25, 0.75], dtype=weight_dtype)
    for evaluate in (kernel, jax.jit(kernel)):
        for n in (0, 1, 2):
            result = evaluate(dtype(2j), (points[:n], weights[:n]))
            assert result.dtype == dtype
            assert result == 2j * weights[:n].sum()


def test_invalid_destination_format():
    a = runtime_array("a", (), dtype=np.float32)
    for invalid in (np.int64, ml_dtypes.int4, np.complex128, None):
        with pytest.raises(TypeError, match="real floating-point format"):
            convert_format(a, invalid)


@pytest.mark.parametrize("dtype", [np.float16, ml_dtypes.float8_e4m3fn])
def test_round_trip_through_storage_format(dtype):
    a = runtime_array("a", (3,), dtype=np.float32)
    values = np.array([0.3, 1.1, -2.7], dtype=np.float32)
    result = convert_format(convert_format(a, dtype), np.float32)
    np.testing.assert_array_equal(
        jax.jit(trace(result, a))(values), values.astype(dtype).astype(np.float32)
    )


@pytest.mark.parametrize("reference_precision", [False], indirect=True)
def test_symbolic_cast_is_independent_of_backend_precision(reference_precision):
    a = runtime_array("a", (), dtype=np.float32)
    wide = convert_format(a, np.float64)
    assert isinstance(wide, Convert)
    assert wide.dtype == np.float64
    with pytest.raises(TypeError, match="x64"):
        trace(wide, a)


def test_conditional_zero_after_simplification():
    x = runtime_array("x", (2,), dtype=np.float32)
    expr = conditional(less_than(x[0], x[1]), num(0) * x, x)
    original, simplified = trace(expr, x), trace(simplify(expr), x)
    for values in ([1, 2], [2, 1]):
        data = np.array(values, dtype=np.float32)
        expected = original(data)
        for evaluate in (simplified, jax.jit(simplified)):
            result = evaluate(data)
            assert result.dtype == np.float32
            np.testing.assert_array_equal(result, expected)


def test_complex_conditional_promotes_after_branch_evaluation():
    x = runtime_array("x", (2,), dtype=np.float32)
    expr = conditional(less_than(x[0], x[1]), x[0], num(2j))
    kernel = trace(expr, x)
    for evaluate in (kernel, jax.jit(kernel)):
        for values, expected in (([1, 2], 1 + 0j), ([2, 1], 2j)):
            result = evaluate(np.array(values, dtype=np.float32))
            assert result.dtype == np.complex64
            assert result == expected
