"""Fixed-width runtime inputs and explicit conversions through the JAX kernel."""

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
import pytest

from uflx.arithmetic import less_than, num, real_part
from uflx.forms import apply, form, function, partial
from uflx.passes import lower
from uflx.tensors import broadcast_to, index, index_sum, tensor
from uflx_extensions.precision import convert_format
from uflx_extensions.runtime_arrays import runtime_array
from uflx_jax_compiler.interpreter import trace

from ..uflx.spaces import space


def test_concrete_dtype_for_deeply_nested_application():
    u = function(space("deep-identity", None, scalar_type="real"), "u")
    a = runtime_array("a", (), dtype=np.float32)
    f = form(u, (u,))
    for _ in range(1200):
        f = form(f, ())
    expr = apply(f, (a,))
    assert expr.dtype == a.dtype
    assert lower(expr) is a
    assert trace(expr, a)(np.float32(3)) == 3


def test_trace_and_evaluate_deep_sum():
    u = function(space("deep-sum", None, scalar_type="real"), "u")
    expr = u
    for _ in range(1200):
        expr = expr + u
    kernel = trace(lower(expr), u)
    assert kernel(np.float32(2)) == 2402
    assert jax.jit(kernel)(np.float32(2)) == 2402


def test_deeply_forwarded_form_slot():
    u = function(space("scalar", None, scalar_type="real"), "u")
    f = form(u, (u,))
    for _ in range(1200):
        f = form(apply(f, (u,)), (u,))
    assert trace(f)(3.0) == 3.0


def test_slot_substitution_preserves_runtime_array_identity():
    V = space("real", None, scalar_type="real")
    u, v, w = (function(V, name) for name in "uvw")
    a = runtime_array(("coefficient", u), (2,), dtype=np.float32)
    i = index(("test.axis", u, 0))
    summed = index_sum(a[i], (i,))
    f = form(u * v * summed, (u, v))
    assert f is form(w * v * summed, (w, v))

    two, three = num(2), num(3)
    staged = partial(f, {0: two})
    assert staged.opened.expression.second is f.canonical.opened.expression.second
    assert staged.opened.expression.second.opened.expression.expression is a
    direct = lower(apply(f, (two, three)))
    assert lower(apply(staged, (three,))) is direct
    assert trace(direct, a)(np.array([4, 5], dtype=np.float32)) == 54


def test_real_linear_form_can_return_complex_values():
    r = function(space("real", None, scalar_type="real"), "r")
    a = runtime_array("a", (), dtype=np.float32)
    applied = apply(form(num(1j) * r, (r,)), (a,))
    pair = tensor((applied, applied))
    for expr in (pair, lower(pair)):
        kernel = trace(expr, a)
        for evaluate in (kernel, jax.jit(kernel)):
            result = evaluate(np.float32(2))
            assert result.dtype == np.complex64
            np.testing.assert_array_equal(result, [2j, 2j])


def test_unused_product_slot_member_does_not_widen_a_form_result():
    V = space("real", None, scalar_type="real")
    r, s = function(V, "r"), function(V, "s")
    a = runtime_array("a", (), dtype=np.float32)
    b = runtime_array("b", (), dtype=np.float64)
    projected = apply(form(r, ((r, s),)), ((a, b),))
    assert projected.dtype == a.dtype
    for expr in (projected, broadcast_to(projected, (0,))):
        for representation in (expr, lower(expr)):
            result = trace(representation, a, b)(np.float32(2), np.float64(3))
            assert result.dtype == np.float32


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_complex_identity_preserves_argument_dtype(dtype):
    a = runtime_array("a", (), dtype=dtype)
    z = function(space("complex", None), "z")
    pair = tensor((apply(form(z, (z,)), (a,)), a))
    for expression in (pair, lower(pair)):
        kernel = trace(expression, a)
        for evaluate in (kernel, jax.jit(kernel)):
            result = evaluate(dtype(1 + 2j))
            assert result.dtype == dtype
            np.testing.assert_array_equal(result, [1 + 2j, 1 + 2j])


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
        ml_dtypes.bfloat16,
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


@pytest.mark.parametrize(
    "dtype",
    [
        t
        for name in ml_dtypes.__all__
        if isinstance(t := getattr(ml_dtypes, name), type) and issubclass(t, np.generic)
    ],
)
def test_ml_dtypes_declarations(dtype):
    a = runtime_array("a", (2,), dtype=dtype)
    assert a is runtime_array("a", (2,), dtype=np.dtype(dtype))
    assert a.dtype == a[0].dtype == np.dtype(dtype)
    try:
        component = ml_dtypes.finfo(dtype).dtype
    except ValueError:
        assert a[a[0]].value_shape == ()
        assert a.scalar_type == "real"
    else:
        with pytest.raises(TypeError, match="integer"):
            a[a[0]]
        if component == a.dtype:
            assert a.scalar_type == "real"
            assert convert_format(num(1), dtype).dtype == a.dtype
        else:
            assert a.scalar_type == "complex"
            assert real_part(a[0]).dtype == component


def test_low_bit_integer_table_as_selector():
    a = runtime_array("a", (3,), dtype=np.float32)
    indices = runtime_array("indices", (2,), dtype=ml_dtypes.int4)
    values = np.array([2, 4, 8], dtype=np.float32)
    select = jax.jit(trace(a[indices[index("i")]], a, indices))
    np.testing.assert_array_equal(select(values, np.array([2, 0], dtype=ml_dtypes.int4)), [8, 2])


@pytest.mark.parametrize("spec", ["float64", float, int, None, np.object_, np.dtype("S2")])
def test_declaration_requires_a_numeric_numpy_type(spec):
    with pytest.raises(TypeError):
        runtime_array("a", (), dtype=spec)


def test_checks_buffer_dtypes_and_shapes():
    a = runtime_array("a", (2,), dtype=np.int16)
    b = runtime_array("b", (2,), dtype=np.uint16)
    with pytest.raises(TypeError, match="selector"):
        a[runtime_array("selector", (), dtype=np.float32)]
    f = trace(a + b, a, b)
    left = np.array([-4, 12], dtype=np.int16)
    right = np.array([6, 9], dtype=np.uint16)
    for kernel in (f, jax.jit(f)):
        result = kernel(left, right)
        assert result.dtype == jnp.result_type(left, right)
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

    for expr, expected in (
        (a[0] + num(1), np.int8(9)),
        (less_than(a[0], num(1)), np.bool_(False)),
        (index_sum(a[i] * num(1), (i,)), np.int8(24)),
    ):
        result = trace(expr, a)(data)
        assert result.dtype == expected.dtype
        assert result == expected


@pytest.mark.parametrize("size", [0, 3])
def test_mixed_arithmetic_uses_jax_promotion(size):
    a = runtime_array("a", (size,), dtype=np.int32)
    b = runtime_array("b", (size,), dtype=np.float32)
    x, y = jnp.arange(size, dtype=a.dtype), jnp.arange(size, dtype=b.dtype)
    i = index("i")
    product = a[i] * (b[i] + num(0.5))
    expected = jnp.sum(x * (y + 0.5))
    kernel = trace(index_sum(product, (i,)), a, b)
    for run in (kernel, jax.jit(kernel)):
        result = run(x, y)
        assert result.dtype == expected.dtype == np.float32
        assert result == expected

    quotient = trace(index_sum(a[i] / num(2), (i,)), a)(x)
    assert quotient.dtype == (x / 2).dtype
    assert quotient == jnp.sum(x / 2)


def test_contraction_preserves_product_before_promotion():
    a = runtime_array("a", (2,), dtype=np.int8)
    b = runtime_array("b", (2,), dtype=np.float32)
    i = index("i")
    total = index_sum((a[i] * a[i]) * b[i], (i,))
    x = jnp.array([16, 2], dtype=jnp.int8)
    y = jnp.ones(2, dtype=jnp.float32)
    # 16 squared already wrapped to zero in int8 before the float32 multiply.
    assert jax.jit(trace(total, a, b))(x, y) == jnp.sum((x * x) * y) == 4


@pytest.mark.parametrize("reference_precision", [False], indirect=True)
def test_disabled_backend_precision_rejects_wide_types(reference_precision):
    a = runtime_array("a", (), dtype=np.uint64)
    with pytest.raises(TypeError, match="x64"):
        trace(a, a)
