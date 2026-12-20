# SPDX-License-Identifier: MIT
"""Fixed arrays remain single immutable terminals under UFLx transformations."""

import pickle

import numpy as np
import pytest

from uflx.algorithms import preorder
from uflx.forms import form, function, partial
from uflx.geometry import euclidean_space
from uflx_extensions.literals import ArrayLiteral, array, literal_values


def test_snapshot_identity():
    source = np.arange(24, dtype=float).reshape(4, 6)[:, ::2]
    expected = source.copy()
    literal = array(source)
    source.fill(0)
    assert literal is array(np.asfortranarray(expected))
    assert literal is array(expected.astype(">f8"))
    assert literal is pickle.loads(pickle.dumps(literal))
    assert literal != array(source)
    assert literal != array(expected.reshape(2, 6))
    assert list(preorder(literal)) == [literal]
    np.testing.assert_array_equal(literal_values(literal), expected)
    with pytest.raises(ValueError):
        literal.values.setflags(write=True)


@pytest.mark.parametrize("shape", [(), (2, 0), (3, 4, 5)])
def test_shape(shape):
    a = array(np.ones(shape))
    assert a.value_shape == a.values.shape == shape


@pytest.mark.parametrize("values", [[np.inf], [np.nan], [1j]])
def test_invalid(values):
    with pytest.raises(ValueError):
        array(values)


def test_partial_is_compact():
    A = function(euclidean_space((128, 128)), "A")
    x = function(euclidean_space((128,)), "x")
    kernel = form(A @ x, (x, A))
    literal = array(np.eye(128))
    fixed = partial(kernel, {A: literal})
    assert fixed.arguments == (x,)
    assert [n for n in preorder(fixed) if isinstance(n, ArrayLiteral)] == [literal]
    assert len(list(preorder(fixed))) == len(list(preorder(kernel)))
