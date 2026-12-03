"""Fixed-width runtime inputs and explicit conversions through the JAX kernel."""

import jax
import numpy as np
import pytest

from uflx.arithmetic import less_than, num
from uflx.tensors import index, index_sum
from uflx_extensions.runtime_arrays import runtime_array
from uflx_jax_compiler import trace


@pytest.mark.parametrize(
    "dtype",
    [
        np.bool_,
        np.int8,
        np.int16,
        np.int32,
        np.int64,
        np.uint8,
        np.uint16,
        np.uint32,
        np.uint64,
        np.float16,
        np.float32,
        np.float64,
        np.complex64,
        np.complex128,
    ],
)
def test_declared_dtype_is_preserved(dtype):
    a = runtime_array("a", (2,), dtype=dtype)
    values = np.array([0, 1], dtype=dtype)
    assert a is runtime_array("a", (2,), dtype=values.dtype)
    assert a.dtype == a[0].dtype == values.dtype
    result = jax.jit(trace(a[1], a))(values)
    assert result.dtype == values.dtype
    assert result == values[1]


@pytest.mark.parametrize("spec", ["float64", float, int, None, np.object_, np.dtype("S2")])
def test_declaration_requires_a_numeric_numpy_type(spec):
    with pytest.raises(TypeError):
        runtime_array("a", (), dtype=spec)


def test_checks_buffer_dtypes_and_shapes():
    a = runtime_array("a", (2,), dtype=np.int16)
    b = runtime_array("b", (2,), dtype=np.uint16)
    with pytest.raises(TypeError, match="matching dtypes"):
        a + b
    with pytest.raises(TypeError, match="selector"):
        a[runtime_array("selector", (), dtype=np.float32)]
    c = runtime_array("c", (2,), dtype=np.int16)
    f = trace(a + c, a, c)
    left = np.array([-4, 12], dtype=np.int16)
    right = np.array([6, 9], dtype=np.uint16)
    for kernel in (f, jax.jit(f)):
        result = kernel(left, right.astype(np.int16))
        assert result.dtype == np.int16
        np.testing.assert_array_equal(result, [2, 21])
        with pytest.raises(TypeError, match="int16"):
            kernel(right, right)
        with pytest.raises(ValueError, match="shape"):
            kernel(left[:1], right)
    with pytest.raises(TypeError, match="int16"):
        f([-4, 12], right)


def test_integer_reductions_and_untyped_operands():
    i = index("i")
    a = runtime_array("a", (3,), dtype=np.int8)
    data = np.full(3, 8, dtype=np.int8)
    for body, expected in ((a[i], 24), (a[i] * a[i], -64)):
        result = jax.jit(trace(index_sum(body, (i,)), a))(data)
        assert result.dtype == np.int8
        assert result == expected

    for expr in (a[0] + num(1), less_than(a[0], num(1)), index_sum(a[i] * num(1), (i,))):
        with pytest.raises(TypeError, match="requires int8"):
            trace(expr, a)(data)


@pytest.mark.parametrize("reference_precision", [False], indirect=True)
def test_disabled_backend_precision_rejects_wide_types(reference_precision):
    a = runtime_array("a", (), dtype=np.uint64)
    with pytest.raises(TypeError, match="x64"):
        trace(a, a)
