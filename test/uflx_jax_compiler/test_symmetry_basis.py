# SPDX-License-Identifier: MIT
"""Matrix expressions built from ordinary vector arguments."""

import numpy as np

from uflx.calculus import directional_derivative
from uflx.forms import form, function, value_space
from uflx.passes import lower
from uflx.tensors import determinant, index, index_sum
from uflx_extensions.literals import array
from uflx_extensions.symmetry import symmetry_basis
from uflx_jax_compiler.interpreter import trace


def test_packed_matrix_and_mixed_form():
    V = value_space((6,), scalar_type="complex")
    c = function(V, "c")
    B = array(symmetry_basis((3, 3), [((1, 0), 1)]))
    a = index("a")
    A = index_sum(c[a] * B[a], (a,))
    data = np.arange(6) + 1j
    np.testing.assert_array_equal(trace(A, c)(data), data[[[0, 1, 3], [1, 2, 4], [3, 4, 5]]])
    Q = value_space(scalar_type="complex")
    p = function(Q, "p")
    f = form(A[1, 2] * p, (c, p))
    assert f.argument_spaces == (V, Q)


def test_packed_shear_derivative():
    V = value_space((3,))
    c, h = function(V, "c"), function(V, "h")
    B = array(symmetry_basis((2, 2), [((1, 0), 1)]))
    a = index("a")
    d = directional_derivative(determinant(index_sum(c[a] * B[a], (a,))), c, h)
    assert trace(lower(d), c, h)(np.array([2.0, 3.0, 5.0]), np.array([0.0, 1.0, 0.0])) == -6
