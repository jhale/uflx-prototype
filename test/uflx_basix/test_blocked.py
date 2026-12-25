# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

import pickle

import basix
import numpy as np
import pytest

from uflx.forms import value_space
from uflx_basix._elements import component_element
from uflx_basix.cells import create_topology
from uflx_basix.spaces import function_space, tensor_product
from uflx_extensions.runtime_arrays import runtime_extent

from .meshes import single_cell_mesh


def test_value_factors_are_independent_of_element():
    triangle = basix.CellType.triangle
    T = create_topology(triangle)
    scalar = function_space(T, basix.create_element(basix.ElementFamily.P, triangle, 1))
    with pytest.raises(ValueError, match="numerical"):
        function_space(T, scalar.element(0), scalar_type="boolean")
    for n in (0, runtime_extent("n"), 3):
        value = value_space((n,))
        assert tensor_product(scalar, value).factors == (scalar, value)
    rt = function_space(T, basix.create_element(basix.ElementFamily.RT, triangle, 1))
    space = tensor_product(rt, value_space((2,)))
    assert space.domain == T
    assert space.value_shape == (2, 2)


def test_symmetric_block_layout():
    triangle = basix.CellType.triangle
    topology = create_topology(triangle, triangle)
    p1 = basix.create_element(basix.ElementFamily.P, triangle, 1)
    element = component_element(p1, [[0, 1, 3], [1, 2, 4], [3, 4, 5]])
    space = function_space(topology, element, element)
    assert space.value_shape == (3, 3)
    assert space != tensor_product(function_space(topology, p1, p1), value_space((3, 3)))
    assert pickle.loads(pickle.dumps(space)) is space
    tabulation = space[1].element(0).tabulate(0, p1.points)[0, 0, :6, :]
    np.testing.assert_allclose(tabulation, np.eye(6)[:, [0, 1, 3, 1, 2, 4, 3, 4, 5]], atol=1e-14)
    assert space.cell_dofs == (range(18), range(18, 36))

    for positions in ([0, 2], [-1, 0], [1, 1]):
        with pytest.raises(ValueError, match="contiguous"):
            component_element(p1, positions)


def test_mapped_symmetric_block_survives_scalar_extension():
    mesh = single_cell_mesh(basix.CellType.triangle)
    p1 = basix.create_element(basix.ElementFamily.P, basix.CellType.triangle, 1)
    slots = [[0, 1, 3], [1, 2, 4], [3, 4, 5]]
    field = function_space(mesh, component_element(p1, slots))

    complex_scalars = value_space(scalar_type="complex")
    promoted = tensor_product(field, complex_scalars)
    assert promoted.mesh is mesh and promoted.law is field.law
    assert promoted.scalar_type == "complex"
    assert promoted.value_shape == (3, 3)
    assert promoted.reference_space.factors == (field.reference_space, complex_scalars)
