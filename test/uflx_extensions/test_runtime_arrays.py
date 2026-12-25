# SPDX-License-Identifier: MIT
"""Runtime lengths in ordinary array forms."""

import pytest

from uflx.calculus import coordinate
from uflx.forms import coefficient_shape, form, function, symmetric, value_space
from uflx.geometry import create_mesh
from uflx.tensors import index, value_basis
from uflx_extensions.runtime_arrays import runtime_extent


def test_extent_as_scalar_and_axis() -> None:
    n = runtime_extent("n")
    x = function(value_space((2, n)), "x")
    i = index("i")
    assert dict(x[0, i].free_indices) == {i: n}
    kernel = form(x / n, (x,))
    assert kernel.value_shape == (2, n)
    assert kernel.opened.body == kernel.bound()[0] / n
    with pytest.raises(ValueError, match="nonnegative"):
        _ = value_space((-1, n))


def test_symbolic_values_require_fixed_extents_for_geometry_and_basis() -> None:
    n = runtime_extent("n")
    space = value_space((n, n))
    S = symmetric(space)
    assert S.value_shape == (n, n)
    assert coefficient_shape(space) == (n, n)
    with pytest.raises(TypeError):
        _ = coordinate(space)
    with pytest.raises(ValueError, match="fixed length"):
        _ = create_mesh(function(value_space((n,)), "position"))
    with pytest.raises(ValueError, match="square"):
        _ = symmetric(value_space((n, runtime_extent("m"))))
    with pytest.raises(ValueError, match="fixed extents"):
        _ = value_basis(space)
    with pytest.raises(ValueError, match="fixed extents"):
        _ = coefficient_shape(S)


@pytest.mark.parametrize("shape", [(runtime_extent("n"),), (2, runtime_extent("n"))])
def test_invalid_coordinate_spaces(shape):
    from uflx.calculus import gradient, integral
    from uflx.geometry import ambient_domain, coordinate_dimension, dimension, domain_map

    V = value_space(shape)
    R = value_space((2,))
    u = function(R, "u")
    for query in (coordinate, dimension, coordinate_dimension, ambient_domain):
        with pytest.raises(TypeError):
            query(V)
    with pytest.raises(TypeError):
        coordinate((R, V))
    with pytest.raises(TypeError):
        gradient(u, V)
    with pytest.raises(TypeError):
        integral(u, V)
    with pytest.raises(TypeError):
        domain_map(V, u, R)
    with pytest.raises(TypeError):
        domain_map(R, u, V)
