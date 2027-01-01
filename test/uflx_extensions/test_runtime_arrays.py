# SPDX-License-Identifier: MIT
"""Runtime lengths in ordinary array forms."""

import pytest

from uflx.calculus import coordinate
from uflx.domains import parametrised_domain
from uflx.forms import operator, variable
from uflx.spaces import euclidean_space
from uflx.tensors import index, value_basis
from uflx_extensions.runtime_arrays import runtime_extent


def test_extent_as_scalar_and_axis() -> None:
    n = runtime_extent("n")
    x = variable("x", euclidean_space(2, n))
    i = index("i")
    assert dict(x[0, i].free_indices) == {i: n}
    kernel = operator(x / n, x)
    assert kernel.value_shape == (2, n)
    assert kernel.opened.body == kernel.bound()[0] / n
    with pytest.raises(ValueError, match="nonnegative"):
        _ = euclidean_space(-1, n)


def test_symbolic_values_require_fixed_extents_for_geometry_and_basis() -> None:
    n = runtime_extent("n")
    space = euclidean_space(n, n)
    assert space.value_shape == (n, n)
    with pytest.raises(TypeError):
        _ = coordinate(space)
    with pytest.raises(ValueError, match="fixed length"):
        _ = parametrised_domain(variable("position", euclidean_space(n)))
    with pytest.raises(ValueError, match="fixed extents"):
        _ = value_basis(space)


@pytest.mark.parametrize("shape", [(runtime_extent("n"),), (2, runtime_extent("n"))])
def test_invalid_coordinate_spaces(shape):
    from uflx._src.nodes.domains import ambient_domain
    from uflx.calculus import gradient, integral
    from uflx.geometry import Coordinates, ambient_dimension, intrinsic_dimension

    V = euclidean_space(*shape)
    R = euclidean_space(2)
    u = variable("u", R)
    for query in (coordinate, intrinsic_dimension, ambient_dimension, ambient_domain):
        with pytest.raises(TypeError):
            query(V)
    with pytest.raises(TypeError):
        coordinate((R, V))
    with pytest.raises(TypeError):
        gradient(u, V)
    with pytest.raises(TypeError):
        integral(u, V)
    with pytest.raises(TypeError):
        Coordinates(V, u, R)
    with pytest.raises(TypeError):
        Coordinates(R, u, V)
