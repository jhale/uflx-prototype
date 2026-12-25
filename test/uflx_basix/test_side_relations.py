# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Explicit side relations, independent orientation, and nested restrictions."""

import basix
import pytest

from uflx._src.nodes import AbstractTopology, SideMap
from uflx.arithmetic import num
from uflx.binding import replace
from uflx.calculus import coordinate
from uflx.geometry import (
    conormal,
    create_mesh,
    domain_map,
    induced_side,
    side_map,
)
from uflx.tensors import index, tensor
from uflx_basix.cells import cell
from uflx_basix.facets import reference_facet_normal, subentity, subentity_inclusion

from ..uflx.library import StaticTopology, TabulatedTopology
from .meshes import vertex_mesh


def configuration():
    K = cell(basix.CellType.triangle)
    F = cell(basix.CellType.interval)
    T = StaticTopology((K, K), ((0, 1, 2), (1, 3, 2)))
    S = TabulatedTopology("edge", (F,))
    D, geometry = vertex_mesh(T, ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)))
    A0 = subentity_inclusion(K, dimension=1, local_entity=0)  # vertices (1, 2)
    A1 = subentity_inclusion(K, dimension=1, local_entity=1)  # vertices (0, 2)
    assert subentity(T[1], dimension=1, local_entity=1).entry == (T[1], A1)
    E = induced_side(S, subentity(D[0], dimension=1, local_entity=0)).source
    return K, F, T, S, D, E, A0, A1, geometry


def test_topology_requires_only_reference_cells():
    class Cells(AbstractTopology):
        identifier = "test.only_cells"
        cell_types = (cell(basix.CellType.triangle),)

    T = Cells()
    assert T.dimension == 2
    assert not hasattr(T, "sides") and not hasattr(T, "side_data")
    assert T[0].source == T.cell_types[0]


def test_entries_and_conormals_validate_their_reference_domains():
    K, F, T, S, D, E, A0, _, _ = configuration()
    with pytest.raises(ValueError, match="per source slot"):
        side_map(E, (D[0], A0), (D[1], A0))
    with pytest.raises(ValueError, match="inclusion target"):
        side_map(S, (T[0], domain_map(F, coordinate(F), F)))
    relation = side_map(E, (D[0], A0))
    m = tensor((num(1), num(1)))
    with pytest.raises(ValueError, match="per source slot"):
        conormal(relation)
    with pytest.raises(ValueError, match="wrong shape"):
        conormal(relation, num(1))
    with pytest.raises(ValueError, match="wrong domain"):
        conormal(relation, coordinate(K))
    with pytest.raises(ValueError, match="real field"):
        conormal(relation, num(1j) * m)
    with pytest.raises(ValueError, match="mesh side"):
        conormal(side_map(S, (T[0], A0)), m)


def test_reconstruction_and_fixed_relation_data():
    K, F, _T, S, D, _, A0, A1, _ = configuration()
    i = index("relation-data")
    factors = tensor((num(1), num(2)))[i]
    A = domain_map(F, factors * A0.parameterisation, K)
    with pytest.raises(ValueError, match="no free indices"):
        side_map(S, (D[0], A))
    relation = side_map(S, (D[0], A0))
    m = tensor((num(1), num(1)))
    with pytest.raises(ValueError, match="no free indices"):
        conormal(relation, factors * m)
    n = conormal(relation, m)
    assert relation.free_indices == n.free_indices == ()
    assert replace(relation, {A0: A1}) is side_map(S, (D[0], A1))
    assert replace(n, {m: -m}).side_map is relation


def test_side_factory_uses_cell_handles_and_requires_a_common_parent():
    _, F, T, _, D, E, A0, A1, _ = configuration()
    left, right = D[0], D[1]
    source = TabulatedTopology("three-source-slots", (F, F, F))
    relation = side_map(source, (right, A1), (left, A0), (right, A1))
    entries = ((right, A1), (left, A0), (right, A1))
    assert relation is SideMap(source, entries)
    assert relation.construction_arguments == (source, entries)
    assert relation.target is D
    other = create_mesh(num(2) * D.coordinate_function, D.ambient_domain)
    for wrong_parent in (T[0], other[0]):
        with pytest.raises(ValueError, match="common parent"):
            side_map(source, (left, A0), (wrong_parent, A0), (right, A1))
    with pytest.raises(TypeError, match="CellMap handles"):
        side_map(E, (0, A0))
    with pytest.raises(ValueError, match="at least one"):
        side_map(E)


def test_induced_side_infers_geometry_from_the_common_physical_parent():
    _, F, T, S, D, _, A0, A1, _ = configuration()
    source = TabulatedTopology("two-source-slots", (F, F))
    other = create_mesh(num(2) * D.coordinate_function, D.ambient_domain)
    for parent in (D, other):
        entries = ((parent[1], A1), (parent[0], A0))
        relation = induced_side(source, *entries)
        side = relation.source
        assert relation is side_map(side, *entries)
        assert relation.target is parent
        assert side.topology is source
        assert side.coordinate_function.expression is parent.coordinate_function
        assert side.coordinate_function.map is side_map(source, (T[1], A1), (T[0], A0))
        assert side.ambient_domain is parent.ambient_domain
    with pytest.raises(ValueError, match="at least one"):
        induced_side(S)
    with pytest.raises(ValueError, match="common parent"):
        induced_side(source, (D[0], A0), (other[1], A1))
    with pytest.raises(ValueError, match="physical mesh"):
        induced_side(S, (T[0], A0))
    with pytest.raises(TypeError, match="CellMap handles"):
        induced_side(S, (0, A0))


def test_whole_cells_and_reference_positions_use_the_source_slots():
    K, F, T, S, D, _, _, _, _ = configuration()
    identity = domain_map(K, coordinate(K), K)
    whole_cells = induced_side(T, (D[1], identity), (D[0], identity)).source
    assert whole_cells.coordinate_function.map.entries == ((T[1], identity), (T[0], identity))
    with pytest.raises(ValueError, match="source"):
        side_map(S, (D[1], identity))

    P = cell(basix.CellType.point)
    points = TabulatedTopology("two points", (P, P))
    xi = tensor((num(0.25), num(0.5)))
    A = domain_map(P, xi, K)
    same_position = tuple((cell, A) for cell in D)
    relation = induced_side(points, *same_position)
    point_mesh = relation.source
    assert relation.entries == ((D[0], A), (D[1], A))
    assert point_mesh.coordinate_function.map.entries == ((T[0], A), (T[1], A))

    chart = tensor((coordinate(F)[0], num(0.25)))
    cut = (D[1], domain_map(F, chart, K))
    assert side_map(S, cut).entries == (cut,)
    with pytest.raises(ValueError, match="inclusion source"):
        side_map(points, cut, same_position[0])
    with pytest.raises(ValueError, match="invalid coordinate expression"):
        domain_map(F, num(1), K)


def test_conormal_uses_reference_normals_in_source_slot_order():
    K, F, _, _, mesh, _, _, _, _ = configuration()
    boundary = TabulatedTopology("two edges", (F, F))
    entries = (
        subentity(mesh[1], dimension=1, local_entity=1, permutation=1),
        subentity(mesh[0], dimension=1, local_entity=2),
    )
    assert entries[0].entry == (
        mesh[1],
        subentity_inclusion(K, dimension=1, local_entity=1, permutation=1),
    )
    side = induced_side(boundary, *entries)
    normals = (reference_facet_normal(K, 1), reference_facet_normal(K, 2))
    n = conormal(side, *normals)
    assert n.side_map is side
    assert n.reference_conormals == normals


def test_local_facet_and_physical_side_have_the_same_integrals():
    from uflx.calculus import gradient, integral
    from uflx.geometry import density, jacobian, pull_back
    from uflx.passes import lower

    K, _, _, S, D, _, _, _, _ = configuration()
    facet = subentity(D[0], dimension=1, local_entity=0, permutation=1)
    side = induced_side(S, facet)
    E = create_mesh(facet.parameterisation)
    assert E.topology is facet.reference
    assert jacobian(facet) is jacobian(E[0])
    assert density(facet) is density(E[0])
    assert lower(E[0].parameterisation) is lower(side.source[0].parameterisation)
    g = gradient(coordinate(D)[0], D)
    direct = integral(pull_back(g, facet) @ conormal(facet), facet)
    local_side = side_map(facet.reference, facet)
    assert lower(pull_back(g, local_side)) is lower(pull_back(g, facet))
    n = conormal(side, reference_facet_normal(K, 0))
    physical = integral(pull_back(g, side) @ n, side.source)
    assert lower(direct) is lower(physical)
    with pytest.raises(ValueError, match="physical facet"):
        conormal(subentity(D[0], dimension=0, local_entity=0))


def test_subentity_of_one_cell_needs_no_slot():
    from uflx.calculus import integral

    K, _, _, _, D, _, _, _, _ = configuration()
    M = create_mesh(coordinate(K))
    for parent in (K, M):
        assert subentity(parent, dimension=1, local_entity=0) == subentity(
            parent[0], dimension=1, local_entity=0
        )
    with pytest.raises(ValueError, match="select a parent cell"):
        subentity(D, dimension=1, local_entity=0)
    A, B = (subentity(M, dimension=1, local_entity=i) for i in (0, 1))
    one = num(1)
    assert sum(integral(one, facet) for facet in (A, B)) is integral(one, A) + integral(one, B)


def test_tuple_restrictions_preserve_repeated_and_reordered_parent_cells():
    """Compare fluxes before and after splitting a packed boundary into facets."""
    from uflx.calculus import gradient, integral
    from uflx.forms import function
    from uflx.geometry import pull_back
    from uflx.passes import lower
    from uflx_basix.spaces import function_space

    K, F, _, _, mesh, _, _, _, _ = configuration()
    p2 = basix.create_element(basix.ElementFamily.P, K.cell_type, 2)
    u = function(function_space(mesh, p2, p2), "u")
    facets = (
        subentity(mesh[1], dimension=1, local_entity=2, permutation=1),
        subentity(mesh[0], dimension=1, local_entity=1),
        subentity(mesh[1], dimension=1, local_entity=0),
    )
    boundary = TabulatedTopology("boundary", (F, F, F))
    side = induced_side(boundary, *facets)
    n = conormal(side, *(f.reference_conormal for f in facets))
    grad_u = gradient(u, mesh)
    packed = integral(pull_back(grad_u, side) @ n, side.source)
    local = sum(integral(pull_back(grad_u, f) @ conormal(f), f) for f in facets)
    assert lower(local) is lower(packed)
