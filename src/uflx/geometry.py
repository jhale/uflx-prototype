# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Meshes, geometric maps and transformations between domains.

On a named domain D, use facet("B", D) for a boundary or facet("F", D, D)
for an interior facet. Integrate directly over the resulting domain. For a
field u on D, traces(u, F) and normals(F) follow the declared side order.
Both sides of a common trace must belong to the same named domain.

Select a cell map with mesh[i] or topology[i]. On an embedded mesh,
intrinsic_dimension(mesh) counts independent directions on the mesh.
ambient_dimension(mesh) counts scalar coordinates in the surrounding space.
coordinate_shape(mesh) gives the shape of one point in that space.

A physical subentity F denotes its induced mesh in calculus and function spaces.
Use restrict(u, F) there. For reference expressions use pull_back(u, F) and
integrate over F.reference with density(F) for physical measure.

A tuple of aligned subentities denotes one physical interface. For example,
up, um = restrict(u, sides) and np, nm = conormal(sides) give ordered traces
and outward conormals. The first side supplies the integration measure.
Tuples of ordinary domains retain their Cartesian product meaning.
"""

from ._src.geometry import (
    ambient_dimension,
    conormal,
    coordinate_shape,
    density,
    intrinsic_dimension,
    jacobian,
    normals,
    traces,
)
from ._src.maps import Interface, Subentity, domain_map, pull_back, restrict
from ._src.meshes import (
    create_mesh,
    dual_law,
    push_forward,
    reference_value,
    transformation_law,
)
from ._src.nodes.meshes import mapped_shape
from ._src.spaces import domain, facet

__all__ = [
    "Interface",
    "Subentity",
    "ambient_dimension",
    "conormal",
    "coordinate_shape",
    "create_mesh",
    "density",
    "domain",
    "domain_map",
    "dual_law",
    "facet",
    "intrinsic_dimension",
    "jacobian",
    "mapped_shape",
    "normals",
    "pull_back",
    "push_forward",
    "reference_value",
    "restrict",
    "traces",
    "transformation_law",
]
