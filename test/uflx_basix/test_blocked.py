# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

import pickle

import basix
import numpy as np
import pytest

from uflx.forms import component_index, symmetric, tensor_space
from uflx_basix.cells import create_topology
from uflx_basix.spaces import function_space, tensor_product
from uflx_extensions.runtime_arrays import runtime_extent

from .meshes import single_cell_mesh


def test_invalid_block_shapes():
    triangle = basix.CellType.triangle
    T = create_topology(triangle)
    with pytest.raises(ValueError, match="positive"):
        tensor_product(
            function_space(T, basix.create_element(basix.ElementFamily.P, triangle, 1)),
            tensor_space((0,)),
        )
    with pytest.raises(ValueError, match="fixed extents"):
        tensor_product(
            function_space(T, basix.create_element(basix.ElementFamily.P, triangle, 1)),
            tensor_space((runtime_extent("n"),)),
        )
    rt = function_space(T, basix.create_element(basix.ElementFamily.RT, triangle, 1))
    space = tensor_product(rt, tensor_space((2,)))
    assert space.domain == T
    assert space.value_shape == (2, 2)


def test_symmetric_block_layout():
    triangle = basix.CellType.triangle
    topology = create_topology(triangle, triangle)
    p1 = basix.create_element(basix.ElementFamily.P, triangle, 1)
    space = tensor_product(function_space(topology, p1, p1), symmetric(tensor_space((3, 3))))
    assert space.value_shape == (3, 3)
    assert space != tensor_product(function_space(topology, p1, p1), tensor_space((3, 3)))
    assert pickle.loads(pickle.dumps(space)) is space
    np.testing.assert_array_equal(space[1].block_components, [[0, 1, 3], [1, 2, 4], [3, 4, 5]])
    assert not space[1].block_components.flags.writeable
    assert space.cell_dofs == (range(18), range(18, 36))

    for shape in ((), (3,), (2, 3), (2, 2, 2)):
        with pytest.raises(ValueError, match="square rank-two"):
            tensor_product(function_space(topology, p1, p1), symmetric(tensor_space(shape)))


def test_mapped_symmetric_block_survives_scalar_extension():
    mesh = single_cell_mesh(basix.CellType.triangle)
    p1 = basix.create_element(basix.ElementFamily.P, basix.CellType.triangle, 1)
    scalar = function_space(mesh, p1)
    matrices = symmetric(tensor_space((3, 3)))
    field = tensor_product(scalar, matrices)
    assert field.reference_space.block_space is matrices

    complex_scalars = tensor_space(scalar_type="complex")
    promoted = tensor_product(field, complex_scalars)
    assert promoted is tensor_product(tensor_product(scalar, complex_scalars), matrices)
    assert promoted.mesh is mesh and promoted.law is field.law
    block = promoted.reference_space[0].block_space
    assert block is symmetric(tensor_space((3, 3), scalar_type="complex"))
    assert component_index(block, (0, 2)) == component_index(block, (2, 0)) == 3
    assert promoted.reference_space.num_dofs == p1.dim * 6
