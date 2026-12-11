# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

import pickle

import basix
import pytest

from uflx.forms import symmetric
from uflx.geometry import euclidean_space
from uflx_basix.cells import create_topology
from uflx_basix.spaces import function_space, tensor_product


def test_invalid_block_shapes():
    triangle = basix.CellType.triangle
    T = create_topology(triangle)
    with pytest.raises(ValueError, match="positive"):
        tensor_product(
            function_space(T, basix.create_element(basix.ElementFamily.P, triangle, 1)),
            euclidean_space((0,)),
        )
    with pytest.raises(ValueError, match="scalar base"):
        tensor_product(
            function_space(T, basix.create_element(basix.ElementFamily.RT, triangle, 1)),
            euclidean_space((2,)),
        )


def test_symmetric_block_layout():
    triangle = basix.CellType.triangle
    topology = create_topology(triangle, triangle)
    p1 = basix.create_element(basix.ElementFamily.P, triangle, 1)
    space = tensor_product(function_space(topology, p1, p1), symmetric(euclidean_space((3, 3))))
    assert space.value_shape == (3, 3)
    assert space != tensor_product(function_space(topology, p1, p1), euclidean_space((3, 3)))
    assert pickle.loads(pickle.dumps(space)) is space
    assert space[1].block_components == (0, 1, 3, 1, 2, 4, 3, 4, 5)
    assert space.cell_dofs == (range(18), range(18, 36))

    for shape in ((), (3,), (2, 3), (2, 2, 2)):
        with pytest.raises(ValueError, match="square rank-two"):
            tensor_product(function_space(topology, p1, p1), symmetric(euclidean_space(shape)))
