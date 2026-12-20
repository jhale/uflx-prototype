# SPDX-License-Identifier: MIT
"""Expression cases adapted from the classic UFL suite.

The source test files are recorded beside each group. NumPy and scalar
formulas supply the expected values independently of UFLx lowering.
"""

import jax
import numpy as np
import pytest

from uflx.algorithms import reduce_tensors, simplify
from uflx.arithmetic import (
    conditional,
    conjugate,
    imaginary_part,
    less_than,
    logarithm,
    num,
    real_part,
    square_root,
)
from uflx.calculus import coordinate
from uflx.forms import function
from uflx.geometry import euclidean_space
from uflx.nodes import Boolean, Zero
from uflx.passes import lower
from uflx.tensors import (
    component_tensor,
    determinant,
    identity,
    index,
    index_sum,
    inverse,
    tensor,
    transpose,
)
from uflx_jax_compiler.interpreter import trace

from ..testutil import table


# test_arithmetic.py, test_literals.py and test_evaluate.py.
@pytest.mark.parametrize(
    "a,b", [(7, 2), (-7, 2), (7.0, 2), (7, 2.0), (7.0, 2.0), (1 + 1j, -3 + 2j)]
)
def test_literal_division(a, b):
    expr = num(a) / num(b)
    for value in (expr, simplify(expr)):
        np.testing.assert_allclose(trace(value)(), a / b)


@pytest.mark.parametrize("value", [0, 123, 3.125, -2 + 3j])
def test_literal_value(value):
    assert trace(num(value))() == value


@pytest.mark.parametrize("row,col,value", [(0, 0, 123), (1, 0, 0)])
def test_fixed_identity_components(row, col, value):
    assert trace(num(123) * identity(2)[row, col])() == value


def test_coordinate_algebra_and_elementary_functions():
    plane = euclidean_space((2,))
    X = coordinate(plane)
    x, y = X[0], X[1]
    algebra = num(3) * (x + y) - num(7) + x ** (y / num(2))
    kernel = jax.jit(trace(algebra, plane))
    np.testing.assert_allclose(kernel(np.array([5.0, 7.0])), 29 + 5.0**3.5)
    for operator, expected in ((logarithm, np.log(5)), (square_root, np.sqrt(5))):
        np.testing.assert_allclose(trace(operator(x), plane)([5.0, 7.0]), expected)


# test_evaluate.py, test_indices.py, test_indexing.py and test_expand_indices.py.
def test_explicit_coordinate_contractions():
    plane = euclidean_space((2,))
    x = coordinate(plane)
    i, j = index("i"), index("j")
    for expr in (index_sum(x[i] * x[i], (i,)), index_sum(x[i] * x[j] * identity(2)[i, j], (i, j))):
        assert expr.free_indices == ()
        np.testing.assert_allclose(trace(expr, plane)([5.0, 7.0]), 74)


def test_list_tensor_and_component_tensor_fixed_indexing():
    plane = euclidean_space((2,))
    X = coordinate(plane)
    x, y = X[0], X[1]
    i, j = index("i"), index("j")
    vector = component_tensor(coordinate(plane)[i], (i,))
    outer = component_tensor(vector[i] * vector[j], (i, j))
    product = outer[0, 0] * outer[1, 0] * outer[0, 1] * outer[1, 1]
    matrix = tensor((tensor((x, y)), tensor((-y, -x))))
    for expr, expected in (
        (vector[0] * vector[1], 35),
        (outer[0, 0] + outer[0, 1] + outer[1, 0] + outer[1, 1], 144),
        (product, 5**4 * 7**4),
        (matrix[0, 0] + matrix[1, 0] + matrix[0, 1] + matrix[1, 1], 0),
        (matrix[0, 0] * matrix[1, 0] * matrix[0, 1] * matrix[1, 1], 5**2 * 7**2),
    ):
        for value in (expr, reduce_tensors(expr)):
            np.testing.assert_allclose(trace(value, plane)([5.0, 7.0]), expected)


def test_zero_with_free_index_annotations():
    i, j = index("i"), index("j")
    z = Zero((2,), ((j, 5), (i, 3)), (), "real")
    assert z.free_indices == ((j, 5), (i, 3))
    np.testing.assert_array_equal(trace(z)(), np.zeros((5, 3, 2)))


# test_tensoralgebra.py and test_evaluate.py.
def test_dot_products_transpose_and_outer():
    a, b = np.array([[2, 3], [4, 5]]), np.array([[6, 7], [8, 9]])
    u, v = np.array([10, 20]), np.array([30, 40])
    A, B, U, V = (table(value.tolist()) for value in (a, b, u, v))
    i, j, k = (index(axis) for axis in "ijk")
    for expr, expected in (
        (U @ V, u @ v),
        (A @ V, a @ v),
        (U @ B, u @ b),
        (A @ B, a @ b),
        (transpose(A), a.T),
        (index_sum(A[i, j] * B[i, j], (i, j)), np.sum(a * b)),
        (component_tensor(U[i] * V[j], (i, j)), np.outer(u, v)),
        (component_tensor(A[i, j] * V[k], (i, j, k)), a[:, :, None] * v),
    ):
        np.testing.assert_allclose(trace(lower(expr))(), expected)


# test_apply_algebra_lowering.py. Rectangular geometric volume is tested separately.
@pytest.mark.parametrize("rows", [[[5]], [[2, 3], [4, 5]], [[5, 7, 9], [6.5, -4, 3], [2, 3, 4]]])
def test_square_matrix_determinant_and_inverse(rows):
    a = np.array(rows, dtype=float)
    A = table(a.tolist())
    np.testing.assert_allclose(trace(lower(determinant(A)))(), np.linalg.det(a))
    np.testing.assert_allclose(trace(lower(inverse(A)))(), np.linalg.inv(a))


# test_complex.py and test_evaluate.py::testConstant.
def test_complex_algebra_and_parts():
    a, b = np.complex128(1 + 1j), np.complex128(-3 + 2j)
    A, B = num(complex(a)), num(complex(b))
    vector = table([complex(a), complex(b)])
    i = index("i")
    for expr, expected in (
        (A / B, a / b),
        (A**B, a**b),
        (logarithm(A), np.log(a)),
        (square_root(A), np.sqrt(a)),
        (conjugate(A), np.conj(a)),
        (real_part(vector), np.real([a, b])),
        (imaginary_part(vector), np.imag([a, b])),
        (index_sum(vector[i] * conjugate(vector[i]), (i,)), np.vdot([a, b], [a, b])),
    ):
        np.testing.assert_allclose(trace(lower(expr))(), expected)


# test_conditionals.py and test_complex.py::test_comparison_checker.
@pytest.mark.parametrize("point", [[1.0, 2.0], [2.0, 1.0], [2.0, 2.0]])
def test_runtime_less_than_and_structural_equality(point):
    plane = euclidean_space((2,))
    X = coordinate(plane)
    x, y = X[0], X[1]
    assert (x == y) is False
    assert (x == coordinate(plane)[0]) is True
    expr = conditional(less_than(x, y), coordinate(plane), table([0, 0]))
    expected = point if point[0] < point[1] else [0, 0]
    np.testing.assert_allclose(jax.jit(trace(expr, plane))(np.array(point)), expected)


def test_conditional_accepts_symbolic_bool_and_ordering_requires_real_operands():
    with pytest.raises((TypeError, ValueError)):
        less_than(num(1j), num(2))
    assert trace(conditional(Boolean(True), num(1), num(0)))() == 1


def test_numpy_complex_value_inputs_preserve_imaginary_part_in_division():
    # test_evaluate.py::testConstant supplied NumPy scalars through a custom constant.
    space = euclidean_space((), scalar_type="complex")
    a, b = (function(space, label) for label in "ab")
    inputs = (np.complex128(1 + 1j), np.complex128(-3 + 2j))
    expected = inputs[0] / inputs[1]
    divide = trace(a / b, a, b)
    np.testing.assert_allclose(divide(*inputs), expected)
    np.testing.assert_allclose(jax.jit(divide)(*inputs), expected)
