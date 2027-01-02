# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Explicit side relations, independent orientation, and nested restrictions."""

import basix
import pytest

from uflx._src.nodes import DisjointUnion
from uflx.arithmetic import num
from uflx.binding import replace, value_substitution
from uflx.calculus import coordinate, reference_integral
from uflx.domains import disjoint_union
from uflx.geometry import (
    Coordinates,
    ambient_dimension,
    ambient_domain,
    cell_coordinates,
    compose,
    conormal,
    coordinate_shape,
    density,
    induced_map,
    intrinsic_dimension,
    jacobian,
    parametrisation,
    pull_back,
    restrict,
)
from uflx.tensors import index, tensor
from uflx_basix.cells import cell
from uflx_basix.facets import (
    interface_map,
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
        induced_map(D[0], Coordinates(F, coordinate(F), F))
    with pytest.raises(ValueError, match="proper"):
        induced_map(D[0], Coordinates(K, coordinate(K), K))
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
    positions = tuple(induced_map(c, point).expression for c in D)
    assert positions == tuple(pull_back(cell_coordinates(c), point) for c in D)
    assert positions[0] != positions[1]
    mapping = tensor((coordinate(F)[0], num(0.25)))
    cut = induced_map(D[1], Coordinates(F, mapping, K))
    assert cut.source is F
    with pytest.raises(ValueError, match="invalid coordinate expression"):
        Coordinates(F, num(1), K)


def test_nested_restriction_of_an_oriented_facet():
    from uflx.passes import lower

    K, _, _, D, _, _ = configuration()
    parent, inclusion, area = subentity(D[0], dimension=1, local_entity=0, permutation=1)
    assert area is reference_facet_area_vector(K, 0)
    E = induced_map(parent, inclusion)
    assert E.source is inclusion.source
    mapping = Coordinates(inclusion.source, E.expression, ambient_domain(E.target))
    assert jacobian(E[0]) is jacobian(mapping)
    assert density(E[0]) is density(mapping)
    cell, end, _ = subentity(E, dimension=0, local_entity=0)
    point = induced_map(cell, end)
    assert lower(point.expression) is lower(pull_back(E.expression, end))


def test_subentity_of_one_cell_needs_no_slot():

    K, _, _, D, _, _ = configuration()
    M = parametrisation(coordinate(K))
    for parent in (K, M):
        assert subentity(parent, dimension=1, local_entity=0) == subentity(
            parent[0], dimension=1, local_entity=0
        )
    with pytest.raises(ValueError, match="select a parent cell"):
        subentity(D, dimension=1, local_entity=0)
    A, B = (induced_map(M[0], subentity_inclusion(K, dimension=1, local_entity=i)) for i in (0, 1))
    one = num(1)
    assert sum(reference_integral(one, facet) for facet in (A, B)) is reference_integral(
        one, A
    ) + reference_integral(one, B)


def test_tuple_restrictions_preserve_repeated_and_reordered_parent_cells():
    """Compare physical fluxes with explicit reference integrals."""
    from uflx.calculus import gradient, integral
    from uflx.forms import variable
    from uflx.passes import lower
    from uflx_basix.spaces import function_space

    K, _, _, mesh, _, _ = configuration()
    p2 = basix.create_element(basix.ElementFamily.P, K.cell_type, 2)
    u = variable("u", function_space(mesh.target, p2, p2))
    facets = (
        subentity(mesh[1], dimension=1, local_entity=2, permutation=1),
        subentity(mesh[0], dimension=1, local_entity=1),
        subentity(mesh[1], dimension=1, local_entity=0),
    )
    grad_u = gradient(u, mesh.target)
    local = sum(
        reference_integral(restrict(grad_u, c, A) @ conormal(c, A, m), induced_map(c, A))
        for c, A, m in facets
    )
    explicit = sum(
        integral(
            (
                pull_back(pull_back(grad_u, mesh[slot]), A)
                @ pull_back(conormal(c, A, m), induced_map(c, A)[0])
            )
            * density(induced_map(c, A)[0]),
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
    F = induced_map(parent, A)
    E = parametrisation(pull_back(cell_coordinates(parent), A))
    P = basix.ElementFamily.P
    element = basix.create_element(P, basix.CellType.interval, 1)
    p = variable("p", function_space(F.target, element))
    assert F == E
    assert intrinsic_dimension(F.target) == 1 and ambient_dimension(F.target) == 2
    assert coordinate_shape(F.target) == (2,)
    assert p.domain is E.target and coordinate(F.target) is coordinate(E.target)
    assert gradient(p, F.target) is gradient(p, E.target)
    u = coordinate(D.target)[0]
    mismatch = restrict(u, parent, A) - p
    assert reference_integral(mismatch, F) is reference_integral(mismatch, E)
    with pytest.raises(ValueError):
        integral(pull_back(pull_back(u, parent), A), F.target)
    with pytest.raises(TypeError):
        induced_map(K[0], A)


def test_interface_shares_geometry_but_preserves_each_parent_trace():
    from uflx.passes import lower
    from uflx_basix.spaces import function_space

    _, _, _, D, _, _ = configuration()
    plus = subentity(D[0], dimension=1, local_entity=0)
    minus = subentity(D[1], dimension=1, local_entity=1)
    interface = plus, minus
    E = interface_map(interface)
    assert intrinsic_dimension(E.target) == 1 and ambient_dimension(E.target) == 2
    assert E == interface_map((plus,)) and E != interface_map((minus,))
    element = basix.create_element(basix.ElementFamily.P, basix.CellType.interval, 1)
    assert function_space(E.target, element).domain is E.target
    u = coordinate(D.target)
    traces = interface_values(u, interface)
    assert traces == interface_values((u, u), interface)
    normals = interface_normals(interface)
    for (c, A, m), value, normal in zip(interface, traces, normals, strict=True):
        assert value.domain is normal.domain is E.target
        assert lower(pull_back(value, E[0])) is lower(pull_back(pull_back(u, c), A))
        assert lower(pull_back(normal, E[0])) is lower(
            pull_back(conormal(c, A, m), induced_map(c, A)[0])
        )
    assert reference_integral(num(1), E) is reference_integral(num(1), interface_map((plus,)))
    product = D.target, E.target
    assert intrinsic_dimension(product) == 3 and ambient_dimension(product) == 4


def test_interface_rejects_incompatible_selections():

    K, _, _, D, _, _ = configuration()
    edge = subentity(D[0], dimension=1, local_entity=0)
    point = subentity(D[0], dimension=0, local_entity=0)
    X = coordinate(K)
    surface = parametrisation(tensor((X[0], X[1], num(0))))
    other = subentity(surface, dimension=1, local_entity=0)
    for invalid in ((edge, point), (edge, other), ()):
        with pytest.raises(ValueError):
            interface_normals(invalid)
    with pytest.raises(ValueError, match="physical facet"):
        interface_normals((point,))
    with pytest.raises(ValueError, match="physical facet"):
        measure_substitution((point,))
    with pytest.raises(TypeError):
        interface_values(coordinate(D.target), (edge, D))
    with pytest.raises(ValueError):
        interface_values((coordinate(D.target),), (edge, edge))


def test_nested_facet_integrals_share_the_first_conormal_measure():
    from uflx.calculus import integral
    from uflx_extensions.reference_geometry import conormal_density

    _, _, _, mesh, _, _ = configuration()
    plus = subentity(mesh[0], dimension=1, local_entity=0, permutation=1)
    minus = subentity(mesh[1], dimension=1, local_entity=1)
    sides = plus, minus
    edge = interface_map(sides)
    n, _ = interface_normals(sides)

    length = reference_integral(num(1), edge)
    physical = reference_integral(n / length, edge)
    integrals = physical
    assert replace(integrals, measure_substitution(sides[::-1])) is integrals

    cell, inclusion, area = plus
    _, scale = conormal_density(cell_coordinates(cell), area)
    weight = pull_back(scale, inclusion)
    h = integral(pull_back(num(1), edge[0]) * weight, edge.source)
    expected = integral(pull_back(n / h, edge[0]) * weight, edge.source)
    assert replace(integrals, measure_substitution(sides)) is expected


def test_reference_facet_in_the_parent_domain_and_its_image_parametrisation():
    from uflx.algorithms import walk
    from uflx.geometry import reference_topology
    from uflx.passes import expand_pull_backs

    _, F, T, M, A, _ = configuration()
    xf = pull_back(cell_coordinates(M[1]), A)
    side = Coordinates(F, xf, M.target)
    image = induced_map(M[1], A)

    assert reference_topology(M.source) is T
    assert side.target is M.target
    assert isinstance(side, Coordinates)
    assert isinstance(image, Coordinates) and image.source is F
    assert image.expression is side.expression
    assert M.expression in walk(side.expression)
    assert value_substitution({M.expression: num(0)})(image.target) is image.target
    assert expand_pull_backs(pull_back(coordinate(M.target), side)) is expand_pull_backs(xf)

    with pytest.raises(ValueError):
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
    mesh = induced_map(c, edge)

    assert parent.source is K and parent.expression is cell_coordinates(c)
    assert side.source is F and side.target is M.target
    assert side.expression is mesh.expression
    assert jacobian(side) is jacobian(mesh[0])
    assert density(side) is density(mesh[0])

    u = variable("u", function_space("V", M.target, euclidean_space()))
    t = variable("t", euclidean_space(1))
    sample = Coordinates(euclidean_space(0), t, F)
    direct = pull_back(u, compose(parent, compose(edge, sample)))
    staged = pull_back(pull_back(u, side), sample)
    assert lower(direct) is lower(staged)


def test_composed_side_keeps_runtime_orientation_and_cell_slot_independent():
    import numpy as np

    from uflx_extensions.runtime_arrays import runtime_array

    K, F, T, M, _, _ = configuration()
    sides = runtime_array("sides", (4, 2), dtype=np.int32)
    i = index("side")
    edge = subentity_inclusion(K, dimension=1, local_entity=sides[i, 0], permutation=sides[i, 1])
    side = compose(compose(M, T[1]), edge)

    assert side.source is F and side.target is M.target
    assert side.free_indices == ((i, 4),)
    other = runtime_array("other", (4, 2), dtype=np.int32)
    assert value_substitution({sides: other})(side.expression) is not side.expression
    assert side.expression is pull_back(cell_coordinates(M[1]), edge)
    assert M[1].free_indices == ()
