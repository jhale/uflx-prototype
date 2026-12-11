# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Concrete checks of mesh support versus explicit integration geometry."""

import numpy as np

from uflx._src.algorithms.substitution import substitute
from uflx._src.passes.lowering import lower_spatial
from uflx.arithmetic import num
from uflx.calculus import coordinate, integral
from uflx.forms import function
from uflx.geometry import density, domain_map, pull_back
from uflx.nodes import EuclideanSpace
from uflx.tensors import index, index_sum, tensor

from ..testutil import table
from ..uflx.spaces import space
from ..uflx_basix.cells import reference_simplex
from ..uflx_basix.meshes import grouped_topology, vertex_mesh
from .quadrature import integrate_at


def test_area_of_thin_triangle_in_both_orientations():
    P = reference_simplex(2)
    s, t = coordinate(P)[0], coordinate(P)[1]
    # The determinant of J is representable even when JᵀJ rounds to a singular matrix.
    for height in (2.0**-32, -(2.0**-32)):
        x = tensor((s + t, num(height) * t))
        chart = domain_map(P, x, EuclideanSpace((2,), "real"))
        area = integrate_at(lower_spatial(integral(density(chart), P)), {}, degree=0)
        np.testing.assert_allclose(area, abs(height) / 2, atol=0)


def test_integrate_members_then_sum_only_the_selected_index():
    P = reference_simplex(1)
    i, configuration = index("segment"), index("configuration")
    lengths = table([[2, 4], [3, 6], [5, 10]])
    M = domain_map(
        P, tensor((lengths[i, configuration] * coordinate(P)[0],)), EuclideanSpace((1,), "real")
    )
    members = integral(pull_back(num(1), M) * density(M), P)
    total = index_sum(members, (i,))
    assert dict(members.free_indices) == {i: 3, configuration: 2}
    assert dict(total.free_indices) == {configuration: 2}
    for c, expected in enumerate((10, 20)):
        assert np.isclose(
            integrate_at(lower_spatial(total), {configuration: c}, degree=12), expected
        )


def test_integration_patches_need_no_field_domain():
    P = reference_simplex(1)
    t = coordinate(P)[0]
    patches = (
        domain_map(P, tensor((num(2) * t,)), EuclideanSpace((1,), "real")),
        domain_map(P, tensor((num(2) + num(3) * t,)), EuclideanSpace((1,), "real")),
    )
    f = coordinate(EuclideanSpace((1,), "real"))[0]
    expression = sum((integral(pull_back(f, M) * density(M), P) for M in patches), num(0))
    assert np.isclose(integrate_at(lower_spatial(expression), {}, degree=12), 12.5)


def test_mesh_integral_retains_integrand_indices_across_substitution():
    from uflx._src.passes.integrals import expand_integrals

    K = reference_simplex(1)
    T = grouped_topology((K,), (((0, 1), (2, 3)),), ())
    D, geometry = vertex_mesh(T, [(0,), (1,), (0,), (1,)])
    c = index("load-entry")
    r = function(space("load", None), "r")
    load = table([2, 7])[c]
    expression = integral(r, D)
    inserted = substitute(expression, {r: load})
    first = expand_integrals(inserted)
    second = substitute(expand_integrals(expression), {r: load})
    assert inserted.free_indices == first.free_indices == second.free_indices == ((c, 2),)
    for n, expected in enumerate((4, 14)):
        for form in (inserted, first, second):
            assert np.isclose(
                integrate_at(lower_spatial(form), geometry | {c: n}, degree=12), expected
            )
    assert expand_integrals(inserted) is first
