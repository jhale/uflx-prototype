# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Selected entity integrals share mesh expansion without introducing a binder."""

import numpy as np
import pytest

from uflx._src.nodes import IndexSum, Integral
from uflx.arithmetic import num
from uflx.binding import replace
from uflx.calculus import coordinate, integral, reference_integral
from uflx.geometry import conormal, create_mesh, density
from uflx.passes import expand_integrals, lower
from uflx.tensors import index, indexed, tensor

from ..uflx_basix.integrals import GEOMETRY, D, K
from ..uflx_basix.meshes import grouped_topology, vertex_mesh
from .quadrature import integrate_at
from .test_facets import BOUNDARY_EDGES, INTERIOR

(sides_int,) = INTERIOR
E_int = create_mesh(sides_int["+"].parameterisation)
E_bnd = tuple(create_mesh(pair["inside"].parameterisation) for pair in BOUNDARY_EDGES)


@pytest.mark.parametrize("domain", [D, *E_bnd, E_int])
@pytest.mark.parametrize("support", ["constant", "mesh", "ambient"])
def test_selected_entities_sum_to_the_mesh_integral(domain, support):
    f = (
        num(2)
        if support == "constant"
        else coordinate(domain if support == "mesh" else domain.ambient_domain)[0]
    )
    whole = integrate_at(lower(integral(f, domain)), GEOMETRY, degree=12)
    pieces = [
        integrate_at(lower(reference_integral(f, cell)), GEOMETRY, degree=12) for cell in domain
    ]
    assert np.allclose(sum(pieces), whole)


def test_selected_group_and_tensor_value():
    topology = grouped_topology((K, K), (((0, 1, 2),), ((0, 2, 3),)), ())
    mesh, geometry = vertex_mesh(topology, [(0, 0), (2, 0), (2, 1), (0, 3)])
    f = tensor((num(1), num(2)))
    pieces = tuple(reference_integral(f, cell) for cell in mesh)
    assert expand_integrals(integral(f, mesh)) == pieces[0] + pieces[1]
    for piece, area in zip(pieces, (1, 3), strict=True):
        assert isinstance(piece, Integral)
        assert piece.value_shape == (2,)
        assert np.allclose(integrate_at(lower(piece), geometry, degree=12), (area, 2 * area))


def test_expansion_preserves_array_indices_without_a_cell_binder():
    c = index("load-entry")
    f = indexed(tensor((num(2), num(3))), c)
    piece = reference_integral(f, D[0])
    assert dict(piece.free_indices) == {c: 2}
    expanded = expand_integrals(integral(f, D))
    assert not isinstance(expanded, IndexSum)
    assert dict(expanded.free_indices) == {c: 2}
    for entry in (0, 1):
        expected = integrate_at(lower(integral(replace(f, {c: entry}), D)), GEOMETRY, degree=12)
        assert np.isclose(integrate_at(lower(expanded), GEOMETRY | {c: entry}, degree=12), expected)


def test_interior_facet_keeps_both_cell_traces():
    jump = conormal(sides_int["+"])[0] - conormal(sides_int["-"])[0]
    piece = integral((jump * jump) * density(sides_int["+"]), sides_int["+"].reference)
    assert np.allclose(integrate_at(lower(piece), GEOMETRY, degree=12), 2 * np.sqrt(2))


def test_fixed_slot_selects_the_requested_cell():
    mesh, geometry = vertex_mesh(D.topology, [(0, 0), (2, 0), (2, 1), (0, 3)])
    for slot, area in ((1, 3), (0, 1)):
        piece = reference_integral(num(1), mesh[slot])
        assert piece.free_indices == ()
        assert np.allclose(integrate_at(lower(piece), geometry, degree=12), area)


def test_reference_integral_requires_a_physical_cell():
    with pytest.raises(TypeError, match="physical cell"):
        reference_integral(num(1), K[0])
