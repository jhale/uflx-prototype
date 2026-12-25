# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT


import basix
import pytest

from uflx.forms import tensor_product, value_space
from uflx_basix.cells import create_topology
from uflx_basix.spaces import function_space
from uflx_extensions.runtime_arrays import runtime_extent

from .meshes import single_cell_mesh


def test_value_factors_are_independent_of_element():
    triangle = basix.CellType.triangle
    T = create_topology(triangle)
    scalar = function_space(T, basix.create_element(basix.ElementFamily.P, triangle, 1))
    with pytest.raises(ValueError, match="numerical"):
        function_space(T, scalar.elements[0], scalar_type="boolean")
    for n in (0, runtime_extent("n"), 3):
        value = value_space((n,))
        assert tensor_product(scalar, value).factors == (scalar, value)
    rt = function_space(T, basix.create_element(basix.ElementFamily.RT, triangle, 1))
    space = tensor_product(rt, value_space((2,)))
    assert space.domain == T
    assert space.value_shape == (2, 2)


def test_mapped_tensor_survives_scalar_extension():
    mesh = single_cell_mesh(basix.CellType.triangle)
    p1 = basix.create_element(basix.ElementFamily.P, basix.CellType.triangle, 1)
    field = tensor_product(function_space(mesh, p1), value_space((3, 3)))
    complex_scalars = value_space(scalar_type="complex")
    promoted = tensor_product(field, complex_scalars)
    assert promoted.mesh is mesh and promoted.law is field.law
    assert promoted.scalar_type == "complex"
    assert promoted.value_shape == (3, 3)
    assert promoted.reference_space.factors == (field.reference_space, complex_scalars)
