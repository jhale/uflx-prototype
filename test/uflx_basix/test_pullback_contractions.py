# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Shared transformation laws preserve canonical cell geometry and gradient values."""

from uflx._src.maps import cell_map
from uflx._src.nodes import Inclusion
from uflx.binding import replace
from uflx.domains import parametrised_domain
from uflx.forms import variable
from uflx.geometry import covariant_piola, jacobian, transform_components
from uflx.nodes import Zero
from uflx.tensors import index

from ..uflx.spaces import space
from .cells import reference_simplex


def geometry():
    T = reference_simplex(1)
    V = space("canonical-coordinates", T, value_shape=(2,), scalar_type="real")
    x, y = variable("x", V), variable("y", V)
    return T, x, y, parametrised_domain(x)


def test_cell_construction_and_coordinate_replacement_keep_one_representation():
    _T, x, y, D = geometry()
    C = D[0]
    manual = cell_map(D, 0)
    assert isinstance(C, Inclusion)
    assert manual is C
    assert manual.target is D and manual.slot == 0
    assert jacobian(manual) is jacobian(C)
    E = parametrised_domain(y)
    assert replace(C, {x: y}) is E[0]
    assert replace(jacobian(C), {x: y}) is jacobian(E[0])


def test_inverse_map_of_zero_has_reference_shape():
    _, _, _, mesh = geometry()
    family = ((index("i"), 3),)
    physical = Zero((2,), family, (), "complex")
    assert transform_components(
        physical, covariant_piola, jacobian(mesh[0]), inverse_map=True
    ) is Zero((1,), family, (), "complex")
