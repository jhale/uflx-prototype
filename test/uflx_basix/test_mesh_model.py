# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Concrete checks of mesh support versus explicit integration geometry."""

from uflx import types
from uflx._src.meshes import cell_map
from uflx._src.nodes import Mesh
from uflx.arithmetic import num
from uflx.binding import replace
from uflx.forms import function, value_space
from uflx.geometry import create_mesh, jacobian
from uflx.tensors import index

from ..testutil import table
from ..uflx.spaces import space
from .cells import reference_simplex
from .meshes import grouped_topology, vertex_mesh


def test_mesh_identity_and_geometry_follow_coordinate_replacement():
    K = reference_simplex(1)
    T = grouped_topology((K,), (((0, 1),),), ())
    V = space("coordinate", T, value_shape=(1,), scalar_type=types.ScalarType.real)
    x, y = function(V, "x"), function(V, "y")
    D, E = (
        create_mesh(x, value_space((1,))),
        create_mesh(y, value_space((1,))),
    )
    assert isinstance(D, Mesh)
    assert D.construction_arguments == (x, value_space((1,)))
    assert create_mesh(x) is create_mesh(x, value_space((1,))) is D
    assert replace(D, {x: y}) is E
    assert replace(jacobian(cell_map(D, 0)), {x: y}) is jacobian(cell_map(E, 0))


def test_mesh_rejects_free_coordinate_indices_but_keeps_symbolic_coordinates():
    import pytest

    K = reference_simplex(1)
    T = grouped_topology((K,), (((0, 1),),), ())
    D, _ = vertex_mesh(T, [(0,), (1,)])
    q = index("configuration")
    coordinates = table([2, 3])[q] * D.coordinate_function
    with pytest.raises(ValueError, match="no free indices"):
        create_mesh(coordinates, value_space((1,)))
    with pytest.raises(ValueError, match="no free indices"):
        Mesh(coordinates, value_space((1,)))
    # A symbolic scalar parameter is fine; only an unbound family index is excluded.
    scale = function(space("scale", None, scalar_type=types.ScalarType.real), "scale")
    symbolic = create_mesh(scale * D.coordinate_function, value_space((1,)))
    assert replace(symbolic, {scale: num(2)}) is create_mesh(
        num(2) * D.coordinate_function, value_space((1,))
    )
    with pytest.raises(ValueError, match="no free indices"):
        replace(symbolic, {scale: table([2, 3])[q]})


def test_embedded_mesh_and_grouped_ambient_domains():
    from uflx.geometry import ambient_domain, coordinate_dimension, dimension

    K = reference_simplex(1)
    T = grouped_topology((K,), (((0, 1),),), ())
    curve, _ = vertex_mesh(T, [(0, 0), (1, 1)])
    plane = value_space((2,))
    point = value_space((0,))
    domain = (curve, (K, point))
    assert dimension(curve) == 1 and coordinate_dimension(curve) == 2
    assert dimension(domain) == 2 and coordinate_dimension(domain) == 3
    assert ambient_domain(domain) == (plane, (K, point))
    assert ambient_domain(curve) is plane
