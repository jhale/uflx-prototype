# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

import numpy as np

from uflx._src.extension import is_coordinate_domain
from uflx._src.maps import cell_map
from uflx._src.nodes import Coordinate, Indexed
from uflx._src.passes import pullbacks
from uflx.geometry import cell_coordinates, pull_back
from uflx.spaces import euclidean_space
from uflx_extensions.runtime_arrays import runtime_array

from .cells import reference_simplex
from .integrals import D, c


def test_the_static_type_is_computed_once():
    e = Indexed(Coordinate(D.target), (0,))
    assert e.value_shape is e.value_shape
    assert e.free_indices is e.free_indices


def test_a_pull_back_leaves_a_gathered_entry_unchanged():
    g = runtime_array("permutation", (2,), dtype=np.int32)[c]
    out = pullbacks.expand_pull_backs(pull_back(Indexed(Coordinate(D.target), (g,)), D[0]))
    assert isinstance(out, Indexed) and out.indices == (g,) and out.indices[0] is g
    # The coordinates of a cell of a mesh are the read of its coordinate function on the cell.
    assert out.expression == cell_coordinates(D[0])


def test_a_reference_cell_is_a_coordinate_domain_and_a_topology():
    K = reference_simplex(2)
    assert is_coordinate_domain(K) and K.cell_types == (K,)
    assert K.dimension == 2 and K.num_vertices == 3 and K.vertices.value_shape == (3, 2)
    assert reference_simplex(0).vertices.value_shape == (1, 0)
    assert K != euclidean_space(2) and reference_simplex(0) != euclidean_space(0)


def test_cell_maps_select_local_slots_of_the_mesh():
    cell = D[0]
    assert cell == cell_map(D.target, 0, D.expression)
    assert cell.free_indices == ()
    assert cell.source == D.source.cell_types[0]
    x = D.expression
    assert cell_coordinates(cell) == pull_back(x, cell_map(x.domain, 0))
    assert cell_coordinates(D[1]) == pull_back(x, cell_map(x.domain, 1))
