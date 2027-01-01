# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Explicit side relations, independent orientation, and nested restrictions."""

import basix
import pytest

from uflx._src.nodes import DisjointUnion, Domain
from uflx.arithmetic import num
from uflx.binding import replace
from uflx.calculus import coordinate
from uflx.domains import disjoint_union, parametrised_domain
from uflx.geometry import (
    Coordinates,
    ambient_dimension,
    ambient_domain,
    cell_coordinates,
    compose,
    conormal,
    coordinate_shape,
    density,
    induced_domain,
    intrinsic_dimension,
    jacobian,
    pull_back,
    restrict,
)
from uflx.tensors import index, tensor
from uflx_basix.cells import cell
from uflx_basix.facets import (
    interface_domain,
    interface_normals,
    interface_values,
    measure_substitution,
    reference_facet_area_vector,
    subentity,
    subentity_inclusion,
)

from .meshes import vertex_mesh


def configuration():
    K = cell(basix.CellType.triangle)
    F = cell(basix.CellType.interval)
    T = disjoint_union(K, K)

    D, _ = vertex_mesh(T, ((0, 1, 2), (1, 3, 2)), ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)))
    A0 = subentity_inclusion(K, dimension=1, local_entity=0)  # vertices (1, 2)
    A1 = subentity_inclusion(K, dimension=1, local_entity=1)  # vertices (0, 2)
    _, mapping, _ = subentity(T[1], dimension=1, local_entity=1)
    assert mapping == A1
    assert mapping.expression is A1.expression
    return K, F, T, D, A0, A1


def test_disjoint_union_keeps_copies_distinct():
    K = cell(basix.CellType.triangle)
    T = disjoint_union(K, K)
    assert isinstance(T, DisjointUnion)
    assert T.dimension == K.dimension
    assert T[0].source is T[1].source is K
    assert T[0] != T[1]
    assert not hasattr(T, "sides") and not hasattr(T, "side_data")


def test_local_inclusion_and_conormal_validation():
    K, F, T, D, A, _ = configuration()
    m = tensor((num(1), num(1)))
    with pytest.raises(ValueError, match="target"):
        induced_domain(D[0], Coordinates(F, coordinate(F), F))
    with pytest.raises(ValueError, match="proper"):
        induced_domain(D[0], Coordinates(K, coordinate(K), K))
    for normal, message in (
        (num(1), "wrong shape"),
        (coordinate(K), "wrong domain"),
        (num(1j) * m, "real field"),
        (tensor((num(1), num(2)))[index("i")] * m, "no free indices"),
    ):
        with pytest.raises(ValueError, match=message):
            conormal(D[0], A, normal)
    with pytest.raises(ValueError, match="physical facet"):
        conormal(T[0], A, m)
    with pytest.raises(ValueError, match="physical facet"):
        conormal(D[0], A, None)
    with pytest.raises(ValueError, match="physical facet"):
        conormal(*subentity(D[0], dimension=0, local_entity=0))

    assert replace(conormal(D[0], A, m), {m: -m}) is conormal(D[0], A, -m)


def test_arbitrary_reference_positions_and_cuts():
    K, F, _, D, _, _ = configuration()
    P = cell(basix.CellType.point)
    xi = tensor((num(0.25), num(0.5)))
    point = Coordinates(P, xi, K)
    positions = tuple(induced_domain(c, point).coordinates for c in D)
    assert positions == tuple(pull_back(cell_coordinates(c), point) for c in D)
    assert positions[0] != positions[1]
    mapping = tensor((coordinate(F)[0], num(0.25)))
    cut = induced_domain(D[1], Coordinates(F, mapping, K))
    assert cut.source is F
    with pytest.raises(ValueError, match="invalid coordinate expression"):
        Coordinates(F, num(1), K)


def test_nested_restriction_of_an_oriented_facet():
    from uflx.passes import lower

    K, _, _, D, _, _ = configuration()
    parent, inclusion, area = subentity(D[0], dimension=1, local_entity=0, permutation=1)
    assert area is reference_facet_area_vector(K, 0)
    E = induced_domain(parent, inclusion)
    assert E.source is inclusion.source
    mapping = Coordinates(inclusion.source, E.coordinates, ambient_domain(E))
    assert jacobian(E[0]) is jacobian(mapping)
    assert density(E[0]) is density(mapping)
    cell, end, _ = subentity(E, dimension=0, local_entity=0)
    point = induced_domain(cell, end)
    assert lower(point.coordinates) is lower(pull_back(E.coordinates, end))


def test_subentity_of_one_cell_needs_no_slot():
    from uflx.calculus import integral

    K, _, _, D, _, _ = configuration()
    M = parametrised_domain(coordinate(K))
    for parent in (K, M):
        assert subentity(parent, dimension=1, local_entity=0) == subentity(
            parent[0], dimension=1, local_entity=0
        )
    with pytest.raises(ValueError, match="select a parent cell"):
        subentity(D, dimension=1, local_entity=0)
    A, B = (
        induced_domain(M[0], subentity_inclusion(K, dimension=1, local_entity=i)) for i in (0, 1)
    )
    one = num(1)
    assert sum(integral(one, facet) for facet in (A, B)) is integral(one, A) + integral(one, B)


def test_tuple_restrictions_preserve_repeated_and_reordered_parent_cells():
    """Compare physical fluxes with explicit reference integrals."""
    from uflx.calculus import gradient, integral
    from uflx.forms import variable
    from uflx.passes import lower
    from uflx_basix.spaces import function_space

    K, _, _, mesh, _, _ = configuration()
    p2 = basix.create_element(basix.ElementFamily.P, K.cell_type, 2)
    u = variable("u", function_space(mesh, p2, p2))
    facets = (
        subentity(mesh[1], dimension=1, local_entity=2, permutation=1),
        subentity(mesh[0], dimension=1, local_entity=1),
        subentity(mesh[1], dimension=1, local_entity=0),
    )
    grad_u = gradient(u, mesh)
    local = sum(
        integral(restrict(grad_u, c, A) @ conormal(c, A, m), induced_domain(c, A))
        for c, A, m in facets
    )
    explicit = sum(
        integral(
            (
                pull_back(pull_back(grad_u, mesh[slot]), A)
                @ pull_back(conormal(c, A, m), induced_domain(c, A)[0])
            )
            * density(induced_domain(c, A)[0]),
            A.source,
        )
        for slot, (c, A, m) in zip((1, 0, 1), facets, strict=True)
    )
    assert lower(local) is lower(explicit)


def test_facet_as_physical_domain():
    from uflx.calculus import gradient, integral
    from uflx.forms import variable
    from uflx_basix.spaces import function_space

    K, _, _, D, _, _ = configuration()
    parent, A, _ = subentity(D[0], dimension=1, local_entity=0)
    F = induced_domain(parent, A)
    E = parametrised_domain(pull_back(cell_coordinates(parent), A))
    P = basix.ElementFamily.P
    element = basix.create_element(P, basix.CellType.interval, 1)
    p = variable("p", function_space(F, element))
    assert F is E
    assert intrinsic_dimension(F) == 1 and ambient_dimension(F) == 2
    assert coordinate_shape(F) == (2,)
    assert p.domain is E and coordinate(F) is coordinate(E)
    assert gradient(p, F) is gradient(p, E)
    u = coordinate(D)[0]
    mismatch = restrict(u, parent, A) - p
    assert integral(mismatch, F) is integral(mismatch, E)
    with pytest.raises(ValueError):
        integral(pull_back(pull_back(u, parent), A), F)
    with pytest.raises(TypeError):
        induced_domain(K[0], A)


def test_interface_shares_geometry_but_preserves_each_parent_trace():
    from uflx.calculus import integral
    from uflx.passes import lower
    from uflx_basix.spaces import function_space

    _, _, _, D, _, _ = configuration()
    plus = subentity(D[0], dimension=1, local_entity=0)
    minus = subentity(D[1], dimension=1, local_entity=1)
    interface = plus, minus
    E = interface_domain(interface)
    assert intrinsic_dimension(E) == 1 and ambient_dimension(E) == 2
    assert E is interface_domain((plus,)) and E is not interface_domain((minus,))
    element = basix.create_element(basix.ElementFamily.P, basix.CellType.interval, 1)
    assert function_space(E, element).domain is E
    u = coordinate(D)
    traces = interface_values(u, interface)
    assert traces == interface_values((u, u), interface)
    normals = interface_normals(interface)
    for (c, A, m), value, normal in zip(interface, traces, normals, strict=True):
        assert value.domain is normal.domain is E
        assert lower(pull_back(value, E[0])) is lower(pull_back(pull_back(u, c), A))
        assert lower(pull_back(normal, E[0])) is lower(
            pull_back(conormal(c, A, m), induced_domain(c, A)[0])
        )
    assert integral(num(1), E) is integral(num(1), interface_domain((plus,)))
    product = D, E
    assert intrinsic_dimension(product) == 3 and ambient_dimension(product) == 4


def test_interface_rejects_incompatible_selections():

    K, _, _, D, _, _ = configuration()
    edge = subentity(D[0], dimension=1, local_entity=0)
    point = subentity(D[0], dimension=0, local_entity=0)
    X = coordinate(K)
    surface = parametrised_domain(tensor((X[0], X[1], num(0))))
    other = subentity(surface, dimension=1, local_entity=0)
    for invalid in ((edge, point), (edge, other), ()):
        with pytest.raises(ValueError):
            interface_normals(invalid)
    with pytest.raises(ValueError, match="physical facet"):
        interface_normals((point,))
    with pytest.raises(ValueError, match="physical facet"):
        measure_substitution((point,))
    with pytest.raises(TypeError):
        interface_values(coordinate(D), (edge, D))
    with pytest.raises(ValueError):
        interface_values((coordinate(D),), (edge, edge))


def test_nested_facet_integrals_share_the_first_conormal_measure():
    from uflx.calculus import integral
    from uflx.passes import expand_integrals
    from uflx_extensions.reference_geometry import conormal_density

    _, _, _, mesh, _, _ = configuration()
    plus = subentity(mesh[0], dimension=1, local_entity=0, permutation=1)
    minus = subentity(mesh[1], dimension=1, local_entity=1)
    sides = plus, minus
    edge = interface_domain(sides)
    n, _ = interface_normals(sides)

    length = integral(num(1), edge)
    physical = integral(n / length, edge)
    integrals = expand_integrals(physical)
    assert replace(integrals, measure_substitution(sides[::-1])) is integrals

    cell, inclusion, area = plus
    _, scale = conormal_density(cell_coordinates(cell), area)
    weight = pull_back(scale, inclusion)
    h = integral(pull_back(num(1), edge[0]) * weight, edge.source)
    expected = integral(pull_back(n / h, edge[0]) * weight, edge.source)
    assert replace(integrals, measure_substitution(sides)) is expected


def test_reference_facet_in_the_parent_domain_and_its_image_parametrisation():
    from uflx.binding import occurs_in_values
    from uflx.geometry import reference_topology
    from uflx.passes import expand_pull_backs

    _, F, T, M, A, _ = configuration()
    xf = pull_back(cell_coordinates(M[1]), A)
    side = Coordinates(F, xf, M.unparametrised)
    image = induced_domain(M[1], A)

    assert reference_topology(M) is T
    assert side.target is M.unparametrised
    assert isinstance(side, Coordinates)
    assert isinstance(image, Domain) and image.source is F
    assert image.coordinates is side.expression
    assert occurs_in_values(M.coordinates, side.expression)
    assert not occurs_in_values(M.coordinates, image)
    assert expand_pull_backs(pull_back(coordinate(M.unparametrised), side)) is expand_pull_backs(xf)

    with pytest.raises(TypeError):
        side[0]
    with pytest.raises(TypeError, match="invalid construction argument"):
        coordinate(side)


@pytest.mark.parametrize("slot,orientation", [(0, 0), (1, 1)])
def test_composed_coordinates_on_an_oriented_side(slot, orientation):
    from uflx.forms import variable
    from uflx.passes import lower
    from uflx.spaces import euclidean_space, function_space

    K, F, T, M, _, _ = configuration()
    c, edge, _ = subentity(M[slot], dimension=1, local_entity=0, permutation=orientation)
    parent = compose(M, T[slot])
    side = compose(parent, edge)
    mesh = induced_domain(c, edge)

    assert parent.source is K and parent.expression is cell_coordinates(c)
    assert side.source is F and side.target is M.unparametrised
    assert side.expression is mesh.coordinates
    assert jacobian(side) is jacobian(mesh[0])
    assert density(side) is density(mesh[0])

    u = variable("u", function_space("V", M.unparametrised, euclidean_space()))
    t = variable("t", euclidean_space(1))
    sample = Coordinates(euclidean_space(0), t, F)
    direct = pull_back(u, compose(parent, compose(edge, sample)))
    staged = pull_back(pull_back(u, side), sample)
    assert lower(direct) is lower(staged)


def test_composed_side_keeps_runtime_orientation_and_cell_slot_independent():
    import numpy as np

    from uflx.binding import occurs_in_values
    from uflx_extensions.runtime_arrays import runtime_array

    K, F, T, M, _, _ = configuration()
    sides = runtime_array("sides", (4, 2), dtype=np.int32)
    i = index("side")
    edge = subentity_inclusion(K, dimension=1, local_entity=sides[i, 0], permutation=sides[i, 1])
    side = compose(compose(M, T[1]), edge)

    assert side.source is F and side.target is M.unparametrised
    assert side.free_indices == ((i, 4),)
    assert occurs_in_values(sides, side.expression)
    assert side.expression is pull_back(cell_coordinates(M[1]), edge)
    assert M[1].free_indices == ()
