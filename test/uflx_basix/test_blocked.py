# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

import basix
import pytest

from uflx_basix.cells import create_topology
from uflx_basix.spaces import function_space


def test_invalid_block_shapes():
    triangle = basix.CellType.triangle
    T = create_topology(triangle)
    with pytest.raises(ValueError, match="positive"):
        function_space(T, basix.create_element(basix.ElementFamily.P, triangle, 1), shape=(0,))
    with pytest.raises(ValueError, match="scalar base"):
        function_space(T, basix.create_element(basix.ElementFamily.RT, triangle, 1), shape=(2,))
