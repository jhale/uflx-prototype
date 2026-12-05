# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

import basix
import numpy as np
import pytest

from uflx.arithmetic import num
from uflx.calculus import coordinate
from uflx.tensors import component_tensor, index, inverse, tensor
from uflx_basix.cells import cell
from uflx_basix.facets import reference_facet_normal, subentity_inclusion
from uflx_extensions.runtime_arrays import runtime_array

from ..uflx.inclusions import affine_map
from .cells import reference_simplex

# The affine maps and normals of the library of the toy, which side tables are built from.


def table(rows):
    return tensor(tuple(tensor(tuple(num(x) for x in row)) for row in rows))


def test_the_affine_map_is_the_composition_of_the_example():
    F = reference_simplex(2)
    points = table([(1, 0, 0), (0, 1, 0), (0, 0, 1)])
    l = index(("toy.affine_map", F, points, 0))
    V = F.vertices
    E = tensor(tuple(tensor(tuple(V[d + 1, r] - V[0, r] for d in range(2))) for r in range(2)))
    Y = inverse(E) @ (coordinate(F) - V[0])
    terms = (
        points[0, l] + (points[1, l] - points[0, l]) * Y[0] + (points[2, l] - points[0, l]) * Y[1]
    )
    assert affine_map(F, points) == component_tensor(terms, (l,))
    P = reference_simplex(0)
    m = index(("toy.affine_map", P, points, 0))
    assert affine_map(P, points) == component_tensor(points[0, m], (m,))


def test_subentity_validates_the_facet_domain_and_orientation():
    with pytest.raises(ValueError, match="proper subentity dimension"):
        subentity_inclusion(cell(basix.CellType.point), dimension=0, local_entity=0)
    triangle = cell(basix.CellType.triangle)
    for facet in (-1, 3):
        with pytest.raises(IndexError, match="local facet"):
            subentity_inclusion(triangle, dimension=1, local_entity=facet)
    with pytest.raises(IndexError, match="permutation"):
        subentity_inclusion(triangle, dimension=1, local_entity=0, permutation=2)
    runtime_facet = runtime_array("facets", (1,), dtype=np.int32)[0]
    with pytest.raises(ValueError, match="facet type"):
        subentity_inclusion(cell(basix.CellType.prism), dimension=2, local_entity=runtime_facet)


def test_reference_normal_requires_a_valid_facet():
    triangle = cell(basix.CellType.triangle)
    for facet in (-1, 3):
        with pytest.raises(IndexError, match="local facet"):
            reference_facet_normal(triangle, facet)
    with pytest.raises(ValueError, match="no facets"):
        reference_facet_normal(cell(basix.CellType.point), 0)
