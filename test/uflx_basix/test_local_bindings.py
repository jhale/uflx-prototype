# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Local element coefficients and library continuity are independent choices."""

import basix
import numpy as np
import pytest

from uflx.forms import value_space
from uflx_basix.cells import cell
from uflx_basix.spaces import function_space, tensor_product

from .meshes import square


@pytest.mark.parametrize("shape", [(2,), (2, 2)])
def test_blocked_fields_keep_cell_and_component_order(shape):
    D = square(cell(basix.CellType.triangle))[0]
    p1 = basix.create_element(basix.ElementFamily.P, basix.CellType.triangle, 1)
    V = tensor_product(function_space(D.topology, p1, p1), value_space(shape))
    from uflx_basix._layout import coefficient_shape
    from uflx_basix.spaces import as_basix_space

    assert coefficient_shape(V.factors, as_basix_space) == (6, int(np.prod(shape)))
    V, _ = V.factors
    per_cell = 3
    assert V.cell_dofs == (range(per_cell), range(per_cell, 2 * per_cell))
    assert V.num_dofs == 2 * per_cell
