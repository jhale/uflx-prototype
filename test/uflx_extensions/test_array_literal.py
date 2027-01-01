# SPDX-License-Identifier: MIT
"""Fixed arrays remain single immutable terminals under UFLx transformations."""

import pickle
from functools import Placeholder

import numpy as np
import pytest

from uflx.algorithms import walk
from uflx.forms import apply, operator, variable
from uflx.passes import expand_applications
from uflx.spaces import euclidean_space
from uflx_extensions.literals import ArrayLiteral, array, literal_values


def test_snapshot_identity():
    source = np.arange(24, dtype=float).reshape(4, 6)[:, ::2]
    expected = source.copy()
    literal = array(source)
    assert literal.data == expected.astype("<f8").tobytes()
    assert np.shares_memory(literal.values, literal.values)
    source.fill(0)
    assert literal is array(np.asfortranarray(expected))
    assert literal is array(expected.astype(">f8"))
    assert literal is pickle.loads(pickle.dumps(literal))
    assert literal != array(source)
    assert literal != array(expected.reshape(2, 6))
    assert list(walk(literal)) == [literal]
    np.testing.assert_array_equal(literal_values(literal), expected)
    with pytest.raises(ValueError):
        literal.values.setflags(write=True)


def test_array_labels():
    a = array(np.ones((2, 3)))
    b = array(np.zeros((2, 3)))
    output = str((a + b) + a)
    assert output.count("ArrayLiteral(C0, 2\N{MULTIPLICATION SIGN}3)") == 2
    assert output.count("ArrayLiteral(C1, 2\N{MULTIPLICATION SIGN}3)") == 1


@pytest.mark.parametrize("shape", [(), (2, 0), (3, 4, 5)])
def test_shape(shape):
    a = array(np.ones(shape))
    assert a.value_shape == a.values.shape == shape


@pytest.mark.parametrize("values", [[np.inf], [np.nan], [1j]])
def test_invalid(values):
    with pytest.raises(ValueError):
        array(values)


def test_partial_is_compact():
    A = variable(euclidean_space(128, 128), "A")
    x = variable(euclidean_space(128), "x")
    kernel = operator(A @ x, x, A)
    literal = array(np.eye(128))
    fixed = expand_applications(apply(kernel, Placeholder, literal))
    assert fixed.argument_spaces == (x.space,)
    assert [n for n in walk(fixed) if isinstance(n, ArrayLiteral)] == [literal]
    assert len(list(walk(fixed))) == len(list(walk(kernel)))
