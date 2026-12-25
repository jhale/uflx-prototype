# SPDX-License-Identifier: MIT
"""Runtime lengths in ordinary array forms."""

import pytest

from uflx.calculus import coordinate
from uflx.forms import coefficient_shape, form, function, symmetric, tensor_space
from uflx.geometry import create_mesh
from uflx.tensors import index, value_basis
from uflx_extensions.runtime_arrays import runtime_extent


def test_extent_as_scalar_and_axis() -> None:
    n = runtime_extent("n")
    x = function(tensor_space((2, n)), "x")
    i = index("i")
    assert dict(x[0, i].free_indices) == {i: n}
    kernel = form(x / n, (x,))
    assert kernel.value_shape == (2, n)
    assert kernel.opened.body == kernel.bound()[0] / n
    with pytest.raises(ValueError, match="nonnegative"):
        _ = tensor_space((-1, n))


def test_symbolic_values_require_fixed_extents_for_geometry_and_basis() -> None:
    n = runtime_extent("n")
    space = tensor_space((n, n))
    S = symmetric(space)
    assert S.value_shape == (n, n)
    assert coefficient_shape(space) == (n, n)
    with pytest.raises(TypeError):
        _ = coordinate(space)
    with pytest.raises(ValueError, match="fixed length"):
        _ = create_mesh(function(tensor_space((n,)), "position"))
    with pytest.raises(ValueError, match="square"):
        _ = symmetric(tensor_space((n, runtime_extent("m"))))
    with pytest.raises(ValueError, match="fixed extents"):
        _ = value_basis(space)
    with pytest.raises(ValueError, match="fixed extents"):
        _ = coefficient_shape(S)
