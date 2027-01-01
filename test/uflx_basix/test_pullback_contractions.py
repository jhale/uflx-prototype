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
from uflx.forms import operator, variable
from uflx.geometry import covariant_piola, jacobian, push_forward, reference_components
from uflx.nodes import Zero
from uflx.optimisation import simplify
from uflx.spaces import function_space
from uflx.tensors import index

from ..uflx.spaces import space
from .cells import reference_simplex


def geometry():
    T = reference_simplex(1)
    V = space("canonical-coordinates", T, value_shape=(2,), scalar_type="real")
    x, y = variable(V, "x"), variable(V, "y")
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


def test_zero_reference_value_has_reference_shape():
    T, _, _, mesh = geometry()
    w = variable(space("tangent", T, (1,)), "w")
    V = function_space("V", mesh, operator(push_forward(w, mesh, covariant_piola), w))
    family = ((index("i"), 3),)
    physical = Zero((2,), family, (), "complex")
    assert simplify(reference_components(physical, V)) is Zero((1,), family, (), "complex")
