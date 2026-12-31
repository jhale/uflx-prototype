# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

from uflx.forms import function
from uflx.geometry import ambient_domain, induced_domain, intrinsic_dimension, pull_back

from ..uflx.spaces import space
from .integrals import DIAGONAL, SQUARE, D, K
from .integrals import I as interval
from .meshes import grouped_topology, restrictions


def test_a_mesh_and_its_sides_have_topologies():
    assert D.source == SQUARE
    ((parent, inclusion, _),) = restrictions(D, DIAGONAL, "+")
    E = induced_domain(parent, inclusion)
    assert (
        E.source == interval
        and intrinsic_dimension(E) == 1
        and ambient_domain(E) == ambient_domain(D)
    )


def test_a_restriction_is_a_pull_back_by_an_inclusion():
    ((parent, inclusion, _),) = restrictions(D, DIAGONAL, "+")
    u = function(space("V", D), "u")
    f = pull_back(pull_back(u, parent), inclusion)
    assert f.map is inclusion and f.domain is interval and f.free_indices == ()


def test_a_side_domain_takes_the_side_on_the_topology_of_the_domain():
    # As for a mesh and a submesh, the first side is on another topology.
    other = grouped_topology((K,), (((0, 1, 2),),), ())
    S = grouped_topology(
        (interval,), (((0, 1), (1, 2)),), ((("submesh", other, 0), ("mesh", SQUARE, 0)),)
    )
    for parent, inclusion, _ in restrictions(D, S, "mesh"):
        E = induced_domain(parent, inclusion)
        assert E.source == interval and ambient_domain(E) == ambient_domain(D)
