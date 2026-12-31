# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Concrete checks of mesh support versus explicit integration geometry."""

from uflx._src.nodes import DomainMap, Inclusion, ParametrisedDomain
from uflx.arithmetic import num
from uflx.binding import replace
from uflx.forms import function, value_space
from uflx.geometry import cell_coordinates, domain, domain_map, jacobian, parametrised_domain
from uflx.tensors import index

from ..testutil import table
from ..uflx.spaces import space
from .cells import reference_simplex
from .meshes import grouped_topology, vertex_mesh


def test_mesh_identity_and_geometry_follow_coordinate_replacement():
    K = reference_simplex(1)
    T = grouped_topology((K,), (((0, 1),),), ())
    V = space("coordinate", T, value_shape=(1,), scalar_type="real")
    x, y = function(V, "x"), function(V, "y")
    D, E = (
        parametrised_domain(x),
        parametrised_domain(y),
    )
    assert isinstance(D, ParametrisedDomain)
    assert D.construction_arguments == (x, D.target)
    assert parametrised_domain(x) is D
    line = domain("line", 1, 1)
    mesh = parametrised_domain(x, line)
    assert mesh.target is line and mesh.expression is x
    assert cell_coordinates(mesh[0]) is cell_coordinates(D[0])
    assert replace(D, {x: y}) is E
    assert replace(jacobian(D[0]), {x: y}) is jacobian(E[0])


def test_mesh_rejects_free_coordinate_indices_but_keeps_symbolic_coordinates():
    import pytest

    K = reference_simplex(1)
    T = grouped_topology((K,), (((0, 1),),), ())
    D, _ = vertex_mesh(T, [(0,), (1,)])
    q = index("configuration")
    coordinates = table([2, 3])[q] * D.expression
    with pytest.raises(ValueError, match="no free indices"):
        parametrised_domain(coordinates)
    with pytest.raises(ValueError, match="no free indices"):
        parametrised_domain(coordinates, D.target)
    assert domain_map(T, coordinates, D.target).free_indices == ((q, 2),)
    # A symbolic scalar parameter is fine; only an unbound family index is excluded.
    scale = function(space("scale", None, scalar_type="real"), "scale")
    symbolic = parametrised_domain(scale * D.expression)
    assert replace(symbolic, {scale: num(2)}) is parametrised_domain(num(2) * D.expression)
    with pytest.raises(ValueError, match="no free indices"):
        replace(symbolic, {scale: table([2, 3])[q]})


def test_embedded_mesh_and_grouped_ambient_domains():
    from uflx.geometry import ambient_dimension, ambient_domain, intrinsic_dimension

    K = reference_simplex(1)
    T = grouped_topology((K,), (((0, 1),),), ())
    curve, _ = vertex_mesh(T, [(0, 0), (1, 1)])
    plane = value_space((2,))
    point = value_space((0,))
    domain = (curve, (K, point))
    assert intrinsic_dimension(curve) == 1 and ambient_dimension(curve) == 2
    assert intrinsic_dimension(domain) == 2 and ambient_dimension(domain) == 3
    assert ambient_domain(domain) == (plane, (K, point))
    assert ambient_domain(curve) is plane


def test_vertex_mesh_is_not_a_point_domain():
    from uflx._src.extension import is_point_domain
    from uflx.geometry import coordinate_shape, intrinsic_dimension

    point = reference_simplex(0)
    topology = grouped_topology((point, point), (((0,),), ((1,),)), ())
    coordinates = space("vertices", topology, value_shape=(3,), scalar_type="real")
    mesh = parametrised_domain(function(coordinates, "x"))
    assert intrinsic_dimension(mesh) == intrinsic_dimension(point) == 0
    assert coordinate_shape(mesh) == (3,)
    assert is_point_domain(point)
    assert not is_point_domain(mesh)


def test_parametrisation_and_coordinate_substitution_have_distinct_dependencies():
    from uflx.binding import occurs_in_values, value_substitution

    K = reference_simplex(2)
    V = space("coordinates", K, value_shape=(2,), scalar_type="real")
    x, y = function(V, "x"), function(V, "y")
    mesh = parametrised_domain(x, domain("Ω", 2, 2))
    point_map = domain_map(K, x, mesh.target)
    assert mesh is not point_map

    assert not occurs_in_values(x, mesh)
    assert occurs_in_values(x, point_map)
    assert replace(mesh, {x: y}).expression is y
    substitute = value_substitution({x: y})
    assert substitute(mesh) is mesh
    assert substitute(point_map).expression is y


def test_parametrisation_and_moving_point_can_share_a_named_target():
    from uflx.binding import value_substitution

    D = domain("Ω", 1, 2)
    K = reference_simplex(1)
    X = space("coordinates", K, value_shape=(2,), scalar_type="real")
    x = function(X, "x")
    mesh = parametrised_domain(x, D)

    p = function(value_space((2,)), "p")
    q = function(value_space((2,)), "q")
    point = domain_map(value_space((0,)), p, D)

    assert isinstance(mesh, ParametrisedDomain)
    assert isinstance(point, DomainMap)
    assert isinstance(mesh[0], Inclusion) and cell_coordinates(mesh[0]) is x
    assert point.target is mesh.target
    assert value_substitution({p: q})(point).expression is q


def test_parametrisation_coordinates_depend_on_the_selected_role():
    from uflx._src.binding.occurrence import occurs_in_metadata
    from uflx.binding import occurs_in_values, value_substitution
    from uflx.geometry import ambient_domain

    K = reference_simplex(2)
    T = grouped_topology((K,), (((0, 1, 2), (1, 3, 2)),), ())
    V = space("coordinates", T, value_shape=(3,), scalar_type="real")
    x, y = function(V, "x"), function(V, "y")
    M = parametrised_domain(x)
    cell = M[1]
    local = cell_coordinates(cell)
    point = domain_map(K, local, ambient_domain(M))
    substitute = value_substitution({x: y})

    assert not occurs_in_values(x, cell)
    assert occurs_in_metadata(x, cell)
    assert substitute(cell) is cell
    assert replace(cell, {x: y}) is parametrised_domain(y)[1]
    assert not occurs_in_values(x, T[1])
    assert not occurs_in_metadata(x, T[1])

    for value in (local, point):
        assert occurs_in_values(x, value)
        assert not occurs_in_metadata(x, value)
        assert substitute(value) is replace(value, {x: y})


def test_composition_into_a_named_domain_does_not_declare_a_parametrisation():
    from uflx.calculus import coordinate
    from uflx.forms import function_space
    from uflx.geometry import compose, pull_back
    from uflx.passes import lower

    K = reference_simplex(2)
    D = domain("Ω", 2, 2)
    plane = value_space((2,))
    inner = domain_map(K, coordinate(K), plane)
    outer = domain_map(plane, coordinate(plane), D)
    mapping = compose(outer, inner)
    u = function(function_space("V", D, ()), "u")

    assert mapping is domain_map(K, mapping.expression, D)
    assert mapping is not parametrised_domain(mapping.expression, D)
    assert lower(pull_back(pull_back(u, outer), inner)) is lower(pull_back(u, mapping))
    assert lower(pull_back(u, mapping)) is pull_back(u, domain_map(K, coordinate(K), D))


def test_named_parametrisation_requires_a_matching_reference_topology():
    import pytest

    K = reference_simplex(1)
    x = function(space("X", K, (2,), "real"), "x")
    with pytest.raises(ValueError, match="dimensions differ"):
        parametrised_domain(x, domain("Ω", 2, 2))
    with pytest.raises(TypeError, match="named domain"):
        parametrised_domain(x, value_space((2,)))
    with pytest.raises(ValueError, match="coordinate expression"):
        parametrised_domain(x, domain("Ω", 1, 3))
