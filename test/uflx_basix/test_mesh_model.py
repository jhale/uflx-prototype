# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Concrete checks of mesh support versus explicit integration geometry."""

from uflx._src.nodes import DomainMap
from uflx.arithmetic import num
from uflx.binding import replace
from uflx.forms import function, value_space
from uflx.geometry import coordinate_chart, domain, domain_map, jacobian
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
        coordinate_chart(x),
        coordinate_chart(y),
    )
    assert isinstance(D, DomainMap) and D.is_chart
    assert D.construction_arguments == (T, x, D.target)
    assert coordinate_chart(x) is D
    line = domain("line", 1, 1)
    chart = domain_map(T, x, line)
    assert chart.target is line and chart.parameterisation is x
    assert chart[0].parameterisation is D[0].parameterisation
    assert replace(D, {x: y}) is E
    assert replace(jacobian(D[0]), {x: y}) is jacobian(E[0])


def test_mesh_rejects_free_coordinate_indices_but_keeps_symbolic_coordinates():
    import pytest

    K = reference_simplex(1)
    T = grouped_topology((K,), (((0, 1),),), ())
    D, _ = vertex_mesh(T, [(0,), (1,)])
    q = index("configuration")
    coordinates = table([2, 3])[q] * D.parameterisation
    with pytest.raises(ValueError, match="no free indices"):
        coordinate_chart(coordinates)
    with pytest.raises(ValueError, match="no free indices"):
        domain_map(T, coordinates, D.target)
    # A symbolic scalar parameter is fine; only an unbound family index is excluded.
    scale = function(space("scale", None, scalar_type="real"), "scale")
    symbolic = coordinate_chart(scale * D.parameterisation)
    assert replace(symbolic, {scale: num(2)}) is coordinate_chart(num(2) * D.parameterisation)
    with pytest.raises(ValueError, match="no free indices"):
        replace(symbolic, {scale: table([2, 3])[q]})


def test_embedded_mesh_and_grouped_ambient_domains():
    from uflx._src.nodes.domains import ambient_domain
    from uflx.geometry import ambient_dimension, intrinsic_dimension

    K = reference_simplex(1)
    T = grouped_topology((K,), (((0, 1),),), ())
    curve, _ = vertex_mesh(T, [(0, 0), (1, 1)])
    plane = value_space((2,))
    point = value_space((0,))
    domain = (curve, (K, point))
    assert intrinsic_dimension(curve) == 1 and ambient_dimension(curve) == 2
    assert intrinsic_dimension(domain) == 2 and ambient_dimension(domain) == 3
    assert ambient_domain(domain) == (plane, (K, point))
    assert curve.ambient_domain is plane


def test_vertex_mesh_is_not_a_point_domain():
    from uflx._src.extension import is_point_domain
    from uflx.geometry import coordinate_shape, intrinsic_dimension

    point = reference_simplex(0)
    topology = grouped_topology((point, point), (((0,),), ((1,),)), ())
    coordinates = space("vertices", topology, value_shape=(3,), scalar_type="real")
    mesh = coordinate_chart(function(coordinates, "x"))
    assert intrinsic_dimension(mesh) == intrinsic_dimension(point) == 0
    assert coordinate_shape(mesh) == (3,)
    assert is_point_domain(point)
    assert not is_point_domain(mesh)


def test_chart_and_coordinate_substitution_have_distinct_dependencies():
    from uflx.binding import occurs_in_values, value_substitution

    K = reference_simplex(2)
    V = space("coordinates", K, value_shape=(2,), scalar_type="real")
    x, y = function(V, "x"), function(V, "y")
    chart = domain_map(K, x, domain("Ω", 2, 2))
    point_map = domain_map(K, x, value_space((2,)))

    assert not occurs_in_values(x, chart)
    assert occurs_in_values(x, point_map)
    assert replace(chart, {x: y}).parameterisation is y
    substitute = value_substitution({x: y})
    assert substitute(chart) is chart
    assert substitute(point_map).parameterisation is y
