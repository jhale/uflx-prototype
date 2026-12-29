# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""The map contracts use fixed local slots, independently of physical coordinates."""

import numpy as np

from uflx.forms import function
from uflx.geometry import induced_chart, pull_back
from uflx.passes import expand_pull_backs
from uflx_jax_compiler.interpreter import trace

from ..uflx.spaces import space
from ..uflx_basix.meshes import side_data
from ..uflx_basix.test_map_slots import configuration


def test_restriction_resolves_both_parent_slots_without_indices():
    K, F, T, S = configuration()
    f = function(space("field", T), "f")
    for side, slot, expected in (("+", 0, (0.6, 0.4)), ("-", 1, (0.0, 0.4))):
        A, _ = side_data(S, 0, side)
        assert A.source is F and A.target is K and A.free_indices == ()
        mapped = pull_back(pull_back(f, T[slot]), A)
        assert mapped.domain is F
        out = expand_pull_backs(mapped)
        assert out is pull_back(pull_back(f, T[slot]), A)
        value = trace(A.parameterisation, F)(np.array([0.4]))
        np.testing.assert_allclose(value, expected)


def test_reversing_an_edge_exchanges_its_physical_endpoints():
    import basix

    from uflx.calculus import coordinate
    from uflx.geometry import coordinate_chart
    from uflx.passes import lower
    from uflx_basix.cells import cell
    from uflx_basix.facets import subentity

    K = cell(basix.CellType.triangle)
    D = coordinate_chart(coordinate(K))
    for permutation, expected in enumerate(((1.0, 0.0), (0.0, 1.0))):
        parent, edge, _ = subentity(D, dimension=1, local_entity=0, permutation=permutation)
        E = induced_chart(parent, edge)
        parent, point, _ = subentity(E, dimension=0, local_entity=0)
        value = trace(lower(induced_chart(parent, point).parameterisation), point.source)(
            np.empty(0)
        )
        np.testing.assert_allclose(value, expected)
