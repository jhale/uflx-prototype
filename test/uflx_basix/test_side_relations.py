# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Explicit side relations, independent orientation, and nested restrictions."""

import basix
import pytest

from uflx._src.extension import as_domain
from uflx._src.nodes import AbstractTopology
from uflx.arithmetic import num
from uflx.binding import replace
from uflx.calculus import coordinate
from uflx.geometry import (
    Subentity,
    ambient_dimension,
    conormal,
    coordinate_shape,
    create_mesh,
    density,
    domain_map,
    intrinsic_dimension,
    jacobian,
    pull_back,
    restrict,
)
from uflx.tensors import index, tensor
from uflx_basix.cells import cell
from uflx_basix.facets import reference_facet_normal, subentity, subentity_inclusion

from ..uflx.library import StaticTopology
from .meshes import vertex_mesh


def configuration():
    K = cell(basix.CellType.triangle)
    F = cell(basix.CellType.interval)
    T = StaticTopology((K, K), ((0, 1, 2), (1, 3, 2)))

    D, _ = vertex_mesh(T, ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)))
    A0 = subentity_inclusion(K, dimension=1, local_entity=0)  # vertices (1, 2)
    A1 = subentity_inclusion(K, dimension=1, local_entity=1)  # vertices (0, 2)
    assert subentity(T[1], dimension=1, local_entity=1).inclusion is A1
    return K, F, T, D, A0, A1


def test_topology_requires_only_reference_cells():
    class Cells(AbstractTopology):
        identifier = "test.only_cells"
        cell_types = (cell(basix.CellType.triangle),)

    T = Cells()
    assert T.dimension == 2
    assert not hasattr(T, "sides") and not hasattr(T, "side_data")
    assert T[0].source == T.cell_types[0]


def test_local_inclusion_and_conormal_validation():
    K, F, T, D, A, _ = configuration()
    m = tensor((num(1), num(1)))
    with pytest.raises(ValueError, match="target"):
        Subentity(D[0], domain_map(F, coordinate(F), F))
    with pytest.raises(ValueError, match="proper"):
        Subentity(D[0], domain_map(K, coordinate(K), K))
    for normal, message in (
        (num(1), "wrong shape"),
        (coordinate(K), "wrong domain"),
        (num(1j) * m, "real field"),
        (tensor((num(1), num(2)))[index("i")] * m, "no free indices"),
    ):
        with pytest.raises(ValueError, match=message):
            Subentity(D[0], A, normal)
    for f in (
        Subentity(T[0], A, m),
        Subentity(D[0], A),
        subentity(D[0], dimension=0, local_entity=0),
    ):
        with pytest.raises(ValueError, match="physical facet"):
            conormal(f)
    assert replace(conormal(Subentity(D[0], A, m)), {m: -m}) is conormal(Subentity(D[0], A, -m))


def test_arbitrary_reference_positions_and_cuts():
    K, F, _, D, _, _ = configuration()
    P = cell(basix.CellType.point)
    xi = tensor((num(0.25), num(0.5)))
    point = domain_map(P, xi, K)
    positions = tuple(Subentity(c, point).parameterisation for c in D)
    assert positions == tuple(pull_back(c.parameterisation, point) for c in D)
    assert positions[0] != positions[1]
    chart = tensor((coordinate(F)[0], num(0.25)))
    cut = Subentity(D[1], domain_map(F, chart, K))
    assert cut.reference is F
    with pytest.raises(ValueError, match="invalid coordinate expression"):
        domain_map(F, num(1), K)


def test_nested_restriction_of_an_oriented_facet():
    from uflx.passes import lower

    K, _, _, D, _, _ = configuration()
    facet = subentity(D[0], dimension=1, local_entity=0, permutation=1)
    assert facet.reference_conormal is reference_facet_normal(K, 0)
    E = create_mesh(facet.parameterisation)
    assert E.topology is facet.reference
    chart = domain_map(facet.reference, facet.parameterisation, facet.ambient_domain)
    assert jacobian(facet) is jacobian(E[0]) is jacobian(chart)
    assert density(facet) is density(E[0]) is density(chart)
    end = subentity(facet, dimension=0, local_entity=0)
    assert lower(end.parameterisation) is lower(pull_back(facet.parameterisation, end.inclusion))


def test_subentity_of_one_cell_needs_no_slot():
    from uflx.calculus import integral

    K, _, _, D, _, _ = configuration()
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
    """Compare physical fluxes with explicit reference integrals."""
    from uflx.calculus import gradient, integral
    from uflx.forms import function
    from uflx.passes import lower
    from uflx_basix.spaces import function_space

    K, _, _, mesh, _, _ = configuration()
    p2 = basix.create_element(basix.ElementFamily.P, K.cell_type, 2)
    u = function(function_space(mesh, p2, p2), "u")
    facets = (
        subentity(mesh[1], dimension=1, local_entity=2, permutation=1),
        subentity(mesh[0], dimension=1, local_entity=1),
        subentity(mesh[1], dimension=1, local_entity=0),
    )
    grad_u = gradient(u, mesh)
    local = sum(integral(restrict(grad_u, f) @ conormal(f), f) for f in facets)
    explicit = sum(
        integral(
            (
                pull_back(pull_back(grad_u, mesh[slot]), f.inclusion)
                @ pull_back(conormal(f), as_domain(f)[0])
            )
            * density(f),
            f.reference,
        )
        for slot, f in zip((1, 0, 1), facets, strict=True)
    )
    assert lower(local) is lower(explicit)


def test_facet_as_physical_domain():
    from uflx.calculus import gradient, integral
    from uflx.forms import function
    from uflx_basix.spaces import function_space

    K, _, _, D, _, _ = configuration()
    F = subentity(D[0], dimension=1, local_entity=0)
    E = create_mesh(F.parameterisation)
    P = basix.ElementFamily.P
    element = basix.create_element(P, basix.CellType.interval, 1)
    p = function(function_space(F, element), "p")
    assert as_domain(F) is E and as_domain(E) is E
    assert intrinsic_dimension(F) == 1 and ambient_dimension(F) == 2
    assert coordinate_shape(F) == (2,)
    assert p.domain is E and coordinate(F) is coordinate(E)
    assert gradient(p, F) is gradient(p, E)
    u = coordinate(D)[0]
    mismatch = restrict(u, F) - p
    assert integral(mismatch, F) is integral(mismatch, E)
    with pytest.raises(ValueError):
        integral(pull_back(u, F), F)
    with pytest.raises(TypeError):
        integral(num(1), subentity(K, dimension=1, local_entity=0))


def test_interface_shares_geometry_but_preserves_each_parent_trace():
    from uflx.calculus import integral
    from uflx.passes import lower
    from uflx_basix.spaces import function_space

    _, _, _, D, _, _ = configuration()
    plus = subentity(D[0], dimension=1, local_entity=0)
    minus = subentity(D[1], dimension=1, local_entity=1)
    interface = plus, minus
    E = as_domain(interface)
    assert intrinsic_dimension(interface) == 1 and ambient_dimension(interface) == 2
    assert E is as_domain(plus) and E is not as_domain(minus)
    element = basix.create_element(basix.ElementFamily.P, basix.CellType.interval, 1)
    assert function_space(interface, element).domain is E
    u = coordinate(D)
    traces = restrict(u, interface)
    assert traces == restrict((u, u), interface)
    for f, value, normal in zip(interface, traces, conormal(interface), strict=True):
        assert value.domain is normal.domain is E
        assert lower(pull_back(value, E[0])) is lower(pull_back(u, f))
        assert lower(pull_back(normal, E[0])) is lower(pull_back(conormal(f), as_domain(f)[0]))
    assert integral(num(1), interface) is integral(num(1), plus)
    product = D, E
    assert as_domain(product) is product
    assert intrinsic_dimension(product) == 3 and ambient_dimension(product) == 4


def test_interface_rejects_incompatible_selections():

    K, _, _, D, _, _ = configuration()
    edge = subentity(D[0], dimension=1, local_entity=0)
    point = subentity(D[0], dimension=0, local_entity=0)
    X = coordinate(K)
    surface = create_mesh(tensor((X[0], X[1], num(0))))
    other = subentity(surface, dimension=1, local_entity=0)
    for invalid in ((edge, point), (edge, other), ()):
        with pytest.raises(ValueError):
            as_domain(invalid)
    with pytest.raises(TypeError):
        as_domain((edge, D))
    with pytest.raises(ValueError):
        restrict((coordinate(D),), (edge, edge))
