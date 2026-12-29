# SPDX-License-Identifier: MIT
"""Named domains distinguish fields from ambient vector parameters."""

import pytest

from uflx.binding import replace
from uflx.calculus import coordinate, gradient, integral
from uflx.forms import form, function, function_space, value_space
from uflx.geometry import ambient_dimension, domain, intrinsic_dimension


def test_specialise_domain_preserves_parameter():
    fluid = domain("fluid", 2, 3)
    solid = domain("solid", 2, 3)
    assert intrinsic_dimension(fluid) == 2
    assert ambient_dimension(fluid) == 3
    assert coordinate(fluid).value_shape == (3,)

    V = function_space("V", fluid, (3,))
    u = function(V, "u")
    p = function(value_space((3,)), "p")
    a = form(integral(u @ p, fluid), u)
    b = replace(a, {fluid: solid})
    assert b != a
    assert b.argument_spaces == (function_space("V", solid, (3,)),)
    assert b.free_functions == (p,)
    assert gradient(u).value_shape == (3, 3)


def test_distinct_spaces_on_one_domain():
    D = domain("D", 2, 2)
    assert function_space("V", D, ()) != function_space("Q", D, ())
    assert function_space("V", D, ()) is function_space("V", D, ())


@pytest.mark.parametrize("k,n", [(-1, 2), (3, 2)])
def test_invalid_dimensions(k, n):
    with pytest.raises(ValueError, match="dimensions"):
        domain("D", k, n)
