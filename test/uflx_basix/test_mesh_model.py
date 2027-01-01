# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Concrete checks of mesh support versus explicit integration geometry."""

from uflx._src.nodes import Domain, Inclusion
from uflx.arithmetic import num
from uflx.binding import replace
from uflx.calculus import coordinate
from uflx.domains import disjoint_union, domain
from uflx.forms import variable
from uflx.geometry import Coordinates, cell_coordinates, jacobian, parametrisation, pull_back
from uflx.spaces import euclidean_space
from uflx.tensors import index

from ..testutil import table
from ..uflx.spaces import space
from .cells import reference_simplex
from .meshes import vertex_mesh


def test_mesh_identity_and_geometry_follow_coordinate_replacement():
    K = reference_simplex(1)
    V = space("coordinate", K, value_shape=(1,), scalar_type="real")
    x, y = variable("x", V), variable("y", V)
    D, E = (
        parametrisation(x),
        parametrisation(y),
    )
    assert isinstance(D.target, Domain)
    assert D.expression is x
    assert parametrisation(x) == D
    line = domain("line", 1, euclidean_space(1))
    mesh = parametrisation(x, line)
    assert mesh.target is line and mesh.expression is x
    assert cell_coordinates(mesh[0]) is cell_coordinates(D[0])
    assert replace(D[0], {x: y}) is E[0]
    assert replace(jacobian(D[0]), {x: y}) is jacobian(E[0])


def test_parametrising_a_facet_preserves_side_identity():
    import pytest

    from uflx import domains

    D = domain("Ω", 2, euclidean_space(2))
    F = domains.facet("F", D, D)
    K = reference_simplex(1)
    x = variable("x", space("coordinates", K, value_shape=(2,), scalar_type="real"))
    M = parametrisation(x, F)

    assert type(M.target) is type(F) is Domain
    assert M.target.parents == (D, D)
    assert M.target is F
    assert M.source is K
    assert M.expression is x
    assert not hasattr(F, "coordinates")

    with pytest.raises(TypeError, match="named domain"):
        parametrisation(x, M)


def test_mesh_rejects_free_coordinate_indices_but_keeps_symbolic_coordinates():
    import pytest

    K = reference_simplex(1)
    D, _ = vertex_mesh(K, ((0, 1),), [(0,), (1,)])
    q = index("configuration")
    coordinates = table([2, 3])[q] * D.expression
    with pytest.raises(ValueError, match="no free indices"):
        parametrisation(coordinates)
    with pytest.raises(ValueError, match="no free indices"):
        parametrisation(coordinates, D.target)
    assert Coordinates(K, coordinates, D.target).free_indices == ((q, 2),)
    # A symbolic scalar parameter is fine; only an unbound family index is excluded.
    scale = variable("scale", space("scale", None, scalar_type="real"))
    symbolic = parametrisation(scale * D.expression)
    assert replace(symbolic[0], {scale: num(2)}) is parametrisation(num(2) * D.expression)[0]
    with pytest.raises(ValueError, match="no free indices"):
        replace(symbolic[0], {scale: table([2, 3])[q]})


def test_embedded_mesh_and_grouped_ambient_domains():
    from uflx.geometry import ambient_dimension, ambient_domain, intrinsic_dimension

    K = reference_simplex(1)
    curve, _ = vertex_mesh(K, ((0, 1),), [(0, 0), (1, 1)])
    plane = euclidean_space(2)
    point = euclidean_space(0)
    domain = (curve.target, (K, point))
    assert intrinsic_dimension(curve.target) == 1 and ambient_dimension(curve.target) == 2
    assert intrinsic_dimension(domain) == 2 and ambient_dimension(domain) == 3
    assert ambient_domain(domain) == (plane, (K, point))
    assert ambient_domain(curve.target) is plane


def test_vertex_mesh_is_not_a_point_domain():
    from uflx._src.extension import is_point_domain
    from uflx.geometry import coordinate_shape, intrinsic_dimension

    point = reference_simplex(0)
    topology = disjoint_union(point, point)
    coordinates = space("vertices", topology, value_shape=(3,), scalar_type="real")
    mesh = parametrisation(variable("x", coordinates))
    assert intrinsic_dimension(mesh.target) == intrinsic_dimension(point) == 0
    assert coordinate_shape(mesh.target) == (3,)
    assert is_point_domain(point)
    assert not is_point_domain(mesh.target)


def test_parametrisation_and_coordinate_substitution_have_distinct_dependencies():
    from uflx.binding import occurs_in_values, value_substitution

    K = reference_simplex(2)
    V = space("coordinates", K, value_shape=(2,), scalar_type="real")
    x, y = variable("x", V), variable("y", V)
    mesh = parametrisation(x, domain("Ω", 2, euclidean_space(2)))
    point_map = pull_back(coordinate(mesh.target), x)
    assert mesh is not point_map

    assert not occurs_in_values(x, mesh[0])
    assert occurs_in_values(x, point_map)
    assert replace(mesh[0], {x: y}).coordinates is y
    substitute = value_substitution({x: y})
    assert substitute(mesh[0]) is mesh[0]
    assert substitute(point_map).map is y


def test_parametrisation_and_moving_point_can_share_a_named_target():
    from uflx.binding import value_substitution

    D = domain("Ω", 1, euclidean_space(2))
    K = reference_simplex(1)
    X = space("coordinates", K, value_shape=(2,), scalar_type="real")
    x = variable("x", X)
    mesh = parametrisation(x, D)

    p = variable("p", euclidean_space(2))
    q = variable("q", euclidean_space(2))
    point = pull_back(coordinate(D), p)

    assert isinstance(mesh.target, Domain)
    assert isinstance(point.mapping, Coordinates)
    assert isinstance(mesh[0], Inclusion) and cell_coordinates(mesh[0]) is x
    assert point.mapping.target is mesh.target
    assert value_substitution({p: q})(point).map is q


def test_parametrisation_coordinates_depend_on_the_selected_role():
    from uflx._src.binding.occurrence import occurs_in_metadata
    from uflx.binding import occurs_in_values, value_substitution
    from uflx.geometry import ambient_domain

    K = reference_simplex(2)
    T = disjoint_union(K, K)
    V = space("coordinates", T, value_shape=(3,), scalar_type="real")
    x, y = variable("x", V), variable("y", V)
    M = parametrisation(x)
    cell = M[1]
    local = cell_coordinates(cell)
    point = pull_back(coordinate(ambient_domain(M.target)), local)
    substitute = value_substitution({x: y})

    assert not occurs_in_values(x, cell)
    assert occurs_in_metadata(x, cell)
    assert substitute(cell) is cell
    assert replace(cell, {x: y}) is parametrisation(y)[1]
    assert not occurs_in_values(x, T[1])
    assert not occurs_in_metadata(x, T[1])

    for value in (local, point):
        assert occurs_in_values(x, value)
        assert not occurs_in_metadata(x, value)
        assert substitute(value) is replace(value, {x: y})


def test_composition_into_a_named_domain_does_not_declare_a_parametrisation():
    from uflx.calculus import coordinate
    from uflx.geometry import compose, pull_back
    from uflx.passes import lower
    from uflx.spaces import function_space

    K = reference_simplex(2)
    D = domain("Ω", 2, euclidean_space(2))
    plane = euclidean_space(2)
    inner = Coordinates(K, coordinate(K), plane)
    outer = Coordinates(plane, coordinate(plane), D)
    mapping = compose(outer, inner)
    u = variable("u", function_space("V", D, euclidean_space()))

    assert mapping == Coordinates(K, mapping.expression, D)
    assert mapping == parametrisation(mapping.expression, D)
    assert lower(pull_back(pull_back(u, outer), inner)) is lower(pull_back(u, mapping))
    assert lower(pull_back(u, mapping)) is pull_back(u, Coordinates(K, coordinate(K), D))


def test_named_parametrisation_requires_a_matching_reference_topology():
    import pytest

    K = reference_simplex(1)
    x = variable("x", space("X", K, (2,), "real"))
    with pytest.raises(ValueError, match="dimensions differ"):
        parametrisation(x, domain("Ω", 2, euclidean_space(2)))
    with pytest.raises(TypeError, match="named domain"):
        parametrisation(x, euclidean_space(2))
    with pytest.raises(ValueError, match="coordinate expression"):
        parametrisation(x, domain("Ω", 1, euclidean_space(3)))
