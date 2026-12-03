"""Operation-local precision in a contraction of float32 buffers."""

import jax
import numpy as np
import pytest

from uflx.calculus import integral
from uflx.nodes import EuclideanSpace
from uflx.tensors import index, index_sum
from uflx_extensions.precision import Convert, apply_precision, convert_precision
from uflx_extensions.runtime_arrays import runtime_array, runtime_extent
from uflx_jax_compiler import trace


def test_product_and_accumulation_round_independently():
    a, b = (runtime_array(name, (2,), dtype=np.float32) for name in "ab")
    i = index("i")
    product = a[i] * b[i]
    s = index_sum(product, (i,))
    # The first exact product is 1 - 2**-26, which rounds to 1 in float32.
    x = np.array([1 + 2**-13, 2**-25], dtype=np.float32)
    y = np.array([1 - 2**-13, 1], dtype=np.float32)
    wide_sum = {s: {"accumulator_dtype": np.float64}}
    wide_product = {a[i] * b[i]: {"compute_dtype": np.float64}}
    wide = convert_precision(product, np.float64)
    assert convert_precision(wide, np.dtype("float64")) is wide
    assert apply_precision(s, wide_sum) is index_sum(wide, (i,))
    for properties, dtype, expected in (
        ({}, np.float32, 1),
        (wide_sum, np.float64, 1 + 2**-25),
        (wide_sum | wide_product, np.float64, 1 + 2**-26),
        (wide_product, np.float64, 1 + 2**-26),
    ):
        rewritten = apply_precision(s, properties)
        assert rewritten.dtype == dtype
        kernel = trace(rewritten, a, b)
        for evaluate in (kernel, jax.jit(kernel)):
            result = evaluate(x, y)
            assert result.dtype == dtype
            assert result == expected

    with pytest.raises(TypeError, match="requires dtype float32"):
        kernel(x.astype(np.float64), y)


@pytest.mark.parametrize("extent", [0, runtime_extent("n")])
def test_empty_sum_has_accumulator_dtype(extent):
    a = runtime_array("a", (extent,), dtype=np.float32)
    i = index("i")
    s = index_sum(a[i], (i,))
    rewritten = apply_precision(s, {s: {"accumulator_dtype": np.float64}})
    kernel = trace(rewritten, a)
    result = jax.jit(kernel)(np.empty(0, dtype=np.float32))
    assert result.dtype == np.float64
    assert result == 0


def test_quadrature_input_binds_to_rewritten_integral():
    a = runtime_array("a", (), dtype=np.float32)
    p = a * a
    f = integral(p, EuclideanSpace(1))
    f = apply_precision(f, {p: {"compute_dtype": np.float64}})
    kernel = trace(f, a, f)
    x = np.float32(1 + 2**-13)
    rule = np.array([[0.5]]), np.array([1.0])
    assert kernel.inputs == (a, f)
    assert jax.jit(kernel)(x, rule) == np.float64(x) ** 2


def test_invalid_precision_choices():
    a = runtime_array("a", (), dtype=np.float32)
    p = a * a
    with pytest.raises(ValueError, match="outside the expression"):
        apply_precision(a, {p: {"compute_dtype": np.float64}})
    with pytest.raises(ValueError, match="accepts only compute_dtype"):
        apply_precision(p, {p: {"accumulator_dtype": np.float64}})
    for invalid in (np.int64, np.complex128, None):
        with pytest.raises(TypeError, match="float32 or float64"):
            apply_precision(p, {p: {"compute_dtype": invalid}})


@pytest.mark.parametrize("reference_precision", [False], indirect=True)
def test_symbolic_pass_is_independent_of_backend_precision(reference_precision):
    a = runtime_array("a", (), dtype=np.float32)
    p = a * a
    rewritten = apply_precision(p, {p: {"compute_dtype": np.float64}})
    assert isinstance(rewritten, Convert)
    assert rewritten.dtype == np.float64
    with pytest.raises(TypeError, match="x64"):
        trace(rewritten, a)
