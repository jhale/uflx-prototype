# SPDX-License-Identifier: MIT
"""Fixed-shape coordinate domains and their component derivatives."""

import numpy as np
import pytest

from uflx import algorithms, nodes
from uflx.arithmetic import num
from uflx.calculus import coordinate, gradient, integral
from uflx.forms import value_space
from uflx.geometry import (
    coordinate_shape,
    density,
    domain_map,
    intrinsic_dimension,
    jacobian,
    pull_back,
)
from uflx.passes import lower
from uflx.tensors import index, index_sum, tensor
from uflx_jax_compiler.interpreter import trace


@pytest.mark.parametrize("shape", [(), (2, 3), (2, 1, 2), (2, 0)])
def test_coordinate_identity(shape):
    D = value_space(shape)
    x = coordinate(D)
    assert coordinate_shape(D) == x.value_shape == shape
    n = intrinsic_dimension(D)
    point = np.arange(n, dtype=float).reshape(shape)
    J = gradient(x, D)
    assert J.value_shape == shape + shape
    np.testing.assert_array_equal(trace(lower(J), D)(point), np.eye(n).reshape(shape + shape))


def test_matrix_energy():
    M = value_space((2, 2))
    F = coordinate(M)
    i, j = index("i"), index("j")
    energy = index_sum(F[i, j] * F[i, j], i, j) / num(2)
    stress = gradient(energy, M)
    tangent = gradient(stress, M)
    A = np.arange(4, dtype=float).reshape((2, 2))
    np.testing.assert_array_equal(trace(lower(stress), M)(A), A)
    np.testing.assert_array_equal(trace(lower(tangent), M)(A), np.eye(4).reshape((2,) * 4))
    total = integral(energy, M)
    assert trace(total, total)((np.stack([A, 2 * A]), [0.5, 0.5])) == pytest.approx(17.5)


def test_scalar_and_matrix_chain_rule():
    R, M = value_space(), value_space((2, 2))
    t, F = coordinate(R), coordinate(M)
    phi = domain_map(R, tensor((tensor((t, num(2) * t)), tensor((num(3) * t, num(4) * t)))), M)
    assert jacobian(phi).value_shape == (2, 2)
    assert trace(lower(density(phi)), R)(2.0) == pytest.approx(np.sqrt(30))
    slope = gradient(pull_back(F[0, 1] * F[1, 0], phi), R)
    assert trace(lower(slope), R)(2.0) == pytest.approx(24)
    psi = domain_map(M, F[0, 1] * F[1, 0], R)
    G = gradient(pull_back(t * t, psi), M)
    np.testing.assert_array_equal(trace(lower(G), M)([[0.0, 1.0], [2.0, 3.0]]), [[0, 8], [4, 0]])
    total = integral(t * t, R)
    assert trace(total, total)(([2.0, 3.0], [0.5, 0.5])) == pytest.approx(6.5)


def test_product_coordinates_pack_factors_in_row_major_order():
    R, M = value_space(), value_space((2, 2))
    D = (R, M)
    x = coordinate(D)
    A = np.arange(4, dtype=float).reshape(2, 2)
    np.testing.assert_array_equal(trace(x, D)((5.0, A)), [5.0, 0.0, 1.0, 2.0, 3.0])
    f = integral(x[0] * x[3], R)
    rule = ([2.0, 3.0], [0.5, 0.5])
    assert trace(f, M, f)(A, rule) == pytest.approx(5.0)
    slope = lower(gradient(f, M))
    (df,) = (node for node in algorithms.walk(slope) if isinstance(node, nodes.Integral))
    np.testing.assert_array_equal(trace(slope, M, df)(A, rule), [[0, 0], [2.5, 0]])
    t = coordinate(R)
    change = domain_map(R, t * t, R)
    mapped = lower(pull_back(x, change))
    np.testing.assert_array_equal(trace(mapped, D)((5.0, A)), [25.0, 0.0, 1.0, 2.0, 3.0])
