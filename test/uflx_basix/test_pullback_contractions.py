# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Shared transformation laws preserve canonical cell geometry and gradient values."""

from uflx import types
from uflx._src.algorithms.substitution import substitute
from uflx._src.nodes import CellMap
from uflx.forms import function
from uflx.geometry import cell_map, create_mesh, jacobian, transformation_law
from uflx.nodes import EuclideanSpace, MappedSpace, ReferenceValue, Zero
from uflx.optimisation import simplify
from uflx.tensors import index

from ..uflx.spaces import space
from .cells import reference_simplex
from .meshes import grouped_topology


def geometry():
    K = reference_simplex(1)
    T = grouped_topology((K,), (((0, 1),),), ())
    V = space("canonical-coordinates", T, value_shape=(2,), scalar_type=types.ScalarType.real)
    x, y = function(V, "x"), function(V, "y")
    return T, x, y, create_mesh(x, EuclideanSpace((2,), "real"))


def test_cell_construction_and_coordinate_replacement_keep_one_representation():
    _T, x, y, D = geometry()
    C = cell_map(D, 0)
    manual = cell_map(D, 0)
    assert isinstance(C, CellMap)
    assert manual is C
    assert manual.target is D and manual.cell_slot == 0
    assert jacobian(manual) is jacobian(C)
    E = create_mesh(y, EuclideanSpace((2,), "real"))
    assert substitute(C, {x: y}) is cell_map(E, 0)
    assert substitute(jacobian(C), {x: y}) is jacobian(cell_map(E, 0))


def test_zero_reference_value_has_reference_shape():
    T, _, _, mesh = geometry()
    V = MappedSpace(space("tangent", T, (1,)), mesh, transformation_law(("covariant",), 0))
    family = ((index("i"), 3),)
    physical = Zero((2,), family, (), "complex")
    assert simplify(ReferenceValue(physical, V)) is Zero((1,), family, (), "complex")
