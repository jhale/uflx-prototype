# SPDX-License-Identifier: MIT
"""Signed permutation bases for constant tensors."""

import numpy as np
import pytest

from uflx_extensions.symmetry import symmetry_basis


def test_signed_symmetries():
    skew = symmetry_basis((3, 3), [((1, 0), -1)])
    assert skew.shape == (3, 3, 3)
    np.testing.assert_array_equal(skew, -skew.transpose(0, 2, 1))
    np.testing.assert_array_equal(skew[:, 2, 1], [0, 0, 1])
    cubic = symmetry_basis((3,) * 3, [((1, 0, 2), 1), ((0, 2, 1), 1)])
    assert cubic.shape == (10, 3, 3, 3)
    np.testing.assert_array_equal(cubic.sum(axis=0), 1)
    assert symmetry_basis((1, 1), [((1, 0), -1)]).shape == (0, 1, 1)


def test_symmetry_requires_shape_preserving_signed_permutations():
    for perm, sign in [((1, 0), 1), ((0, 0), 1), ((0, 1), 0)]:
        with pytest.raises(ValueError):
            symmetry_basis((2, 3), [(perm, sign)])

    with pytest.raises(ValueError, match="dimensions"):
        symmetry_basis((-1, 3), [])


def test_matrix_component_order():
    for n in range(4):
        B = symmetry_basis((n, n), [((1, 0), 1)])
        slots = n * (n + 1) // 2
        assert B.shape == (slots, n, n)
        i, j = np.tril_indices(n)
        np.testing.assert_array_equal(B[:, i, j], np.eye(slots))
        np.testing.assert_array_equal(B[:, j, i], np.eye(slots))


def test_symmetric_operator_coordinates():
    from uflx import forms, spaces, tensors
    from uflx_extensions.literals import array

    B = symmetry_basis((3, 3), [((1, 0), 1)])
    E = forms.as_operator(array(B.transpose(1, 2, 0)), spaces.euclidean_space(6))
    S = spaces.image(E)
    C = forms.variable("C", spaces.linear_map_space(S, S))
    stress = forms.variable("stress", S)
    compliance = forms.inverse(C)

    assert stress.value_shape == (3, 3)
    assert forms.apply(compliance, stress).value_shape == (3, 3)
    assert tensors.tensor(C).value_shape == (6, 6)
    assert tensors.tensor(compliance).value_shape == (6, 6)
