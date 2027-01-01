# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Local element coefficients and library continuity are independent choices."""

import basix
import numpy as np
import pytest

from uflx.spaces import euclidean_space, tensor_product_space
from uflx_basix._layout import coefficient_shape
from uflx_basix.cells import cell
from uflx_basix.spaces import cell_space, function_space

from .meshes import square


@pytest.mark.parametrize("shape", [(2,), (2, 2)])
def test_product_fields_keep_cell_and_component_order(shape):
    D = square(cell(basix.CellType.triangle))[0]
    p1 = basix.create_element(basix.ElementFamily.P, basix.CellType.triangle, 1)
    V = tensor_product_space(function_space(D.source, p1, p1), euclidean_space(*shape))

    assert coefficient_shape(V.factors) == (6, int(np.prod(shape)))
    for i in range(2):
        local = cell_space(V, i)
        assert coefficient_shape(local.factors) == (3, int(np.prod(shape)))
