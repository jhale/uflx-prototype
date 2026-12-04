# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Explicit side relations, independent orientation, and nested restrictions."""

import basix
import pytest

from uflx._src.algorithms.substitution import substitute
from uflx._src.nodes import AbstractTopology, SideMap
from uflx.arithmetic import num
from uflx.calculus import coordinate
from uflx.geometry import (
    cell_inclusion,
    cell_map,
    conormal,
    create_mesh,
    domain_map,
    side_domain,
    side_map,
)
from uflx.tensors import index, tensor
from uflx_basix.cells import BasixCell
from uflx_basix.facets import conormal as facet_conormal
from uflx_basix.facets import reference_facet_normal, subentity

from ..uflx.library import StaticTopology, TabulatedTopology
from .meshes import vertex_mesh


def configuration():
    K = BasixCell(basix.CellType.triangle.value)
    F = BasixCell(basix.CellType.interval.value)
    T = StaticTopology((K, K), ((0, 1, 2), (1, 3, 2)))
    S = TabulatedTopology("edge", (F,))
    D, geometry = vertex_mesh(T, ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)))
    facet_on_plus = subentity(D[0], dimension=1, local_entity=0)  # vertices (1, 2)
    A0 = facet_on_plus.inclusion
    A1 = subentity(D[1], dimension=1, local_entity=1).inclusion  # vertices (0, 2)
    E = side_domain(S, facet_on_plus)
    assert side_map(E, facet_on_plus) is SideMap(E, ((D[0], A0),))
    return K, F, T, S, D, E, A0, A1, geometry


def test_topology_requires_only_reference_cells():
    class Cells(AbstractTopology):
        identifier = "test.only_cells"
        value_fields = index_fields = labels = binding_fields = scope = ()
        cell_types = (BasixCell(basix.CellType.triangle.value),)

    T = Cells()
    assert T.dimension == 2
    assert not hasattr(T, "sides") and not hasattr(T, "side_data")
    assert cell_map(T, 0).reference_cell == T.cell_types[0]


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
    assert substitute(relation, {A0: A1}) is side_map(S, (D[0], A1))
    assert substitute(n, {m: -m}).side_map is relation


def test_side_factory_uses_cell_handles_and_requires_a_common_parent():
    _, F, T, _, D, E, A0, A1, _ = configuration()
    left, right = D[0], D[1]
    source = TabulatedTopology("three-source-slots", (F, F, F))
    relation = side_map(source, (right, A1), (left, A0), (right, A1))
    entries = ((right, A1), (left, A0), (right, A1))
    assert relation is SideMap(source, entries)
    assert relation.construction_arguments == (source, entries)
    assert relation.parent is D
    other = create_mesh(num(2) * D.coordinate_function, D.ambient_domain)
    for wrong_parent in (T[0], other[0]):
        with pytest.raises(ValueError, match="common parent"):
            side_map(source, (left, A0), (wrong_parent, A0), (right, A1))
    with pytest.raises(TypeError, match="CellMap handles"):
        side_map(E, (0, A0))
    with pytest.raises(ValueError, match="at least one"):
        side_map(E)


def test_side_domain_infers_geometry_from_the_common_physical_parent():
    _, F, T, S, D, _, A0, A1, _ = configuration()
    source = TabulatedTopology("two-source-slots", (F, F))
    other = create_mesh(num(2) * D.coordinate_function, D.ambient_domain)
    for parent in (D, other):
        side = side_domain(source, (parent[1], A1), (parent[0], A0))
        assert side.coordinate_function.expression is parent.coordinate_function
        assert side.coordinate_function.map is side_map(source, (T[1], A1), (T[0], A0))
        assert side.ambient_domain is parent.ambient_domain
    with pytest.raises(ValueError, match="at least one"):
        side_domain(S)
    with pytest.raises(ValueError, match="common parent"):
        side_domain(source, (D[0], A0), (other[1], A1))
    with pytest.raises(ValueError, match="physical mesh"):
        side_domain(S, (T[0], A0))
    with pytest.raises(TypeError, match="CellMap handles"):
        side_domain(S, (0, A0))


def test_whole_cells_and_reference_positions_use_the_source_slots():
    K, F, T, S, D, _, _, _, _ = configuration()
    identity = domain_map(K, coordinate(K), K)
    assert side_domain(T, D[1], D[0]) is side_domain(T, (D[1], identity), (D[0], identity))
    with pytest.raises(ValueError, match="source"):
        side_map(S, D[1])

    P = BasixCell(basix.CellType.point.value)
    points = TabulatedTopology("two points", (P, P))
    xi = tensor((num(0.25), num(0.5)))
    same_position = tuple(cell_inclusion(cell, xi) for cell in D)
    point_mesh = side_domain(points, *same_position)
    relation = side_map(point_mesh, *same_position)
    A = domain_map(P, xi, K)
    assert relation.entries == ((D[0], A), (D[1], A))
    assert point_mesh.coordinate_function.map.entries == ((T[0], A), (T[1], A))

    chart = tensor((coordinate(F)[0], num(0.25)))
    assert side_map(S, cell_inclusion(D[1], chart)).entries == ((D[1], domain_map(F, chart, K)),)
    with pytest.raises(ValueError, match="parameterisation domain"):
        side_map(points, cell_inclusion(D[1], chart), same_position[0])
    with pytest.raises(ValueError, match="invalid coordinate expression"):
        side_map(S, cell_inclusion(D[0], num(1)))


def test_facet_conormal_composes_the_core_operation_in_source_slot_order():
    _, F, _, _, mesh, _, _, _, _ = configuration()
    boundary = TabulatedTopology("two edges", (F, F))
    facets = (
        subentity(mesh[1], dimension=1, local_entity=1, permutation=1),
        subentity(mesh[0], dimension=1, local_entity=2),
    )
    E = side_domain(boundary, *facets)
    expected = conormal(side_map(E, *facets), *(reference_facet_normal(f) for f in facets))
    assert facet_conormal(E, *facets) is expected
