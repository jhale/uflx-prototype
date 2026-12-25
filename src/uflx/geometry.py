# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Meshes, geometric maps and transformations between domains.

Select a cell map with mesh[i] or topology[i]. On an embedded mesh,
dimension(mesh) counts intrinsic directions and coordinate_shape(mesh)
describes one point in mesh.ambient_domain.

A physical subentity F denotes its induced mesh in calculus and function spaces.
Use restrict(u, F) there. For reference expressions use pull_back(u, F) and
integrate over F.reference with density(F) for physical measure.

A tuple of aligned subentities denotes one physical interface. For example,
up, um = restrict(u, sides) and np, nm = conormal(sides) give ordered traces
and outward conormals. The first side supplies the integration measure.
Tuples of ordinary domains retain their Cartesian product meaning.
"""

from ._src.geometry import (
    conormal,
    coordinate_dimension,
    coordinate_shape,
    density,
    dimension,
    jacobian,
)
from ._src.maps import Interface, Subentity, as_domain, domain_map, pull_back, restrict
from ._src.meshes import (
    create_mesh,
    push_forward,
    transformation_law,
)

__all__ = [
    "Interface",
    "Subentity",
    "as_domain",
    "conormal",
    "coordinate_dimension",
    "coordinate_shape",
    "create_mesh",
    "density",
    "dimension",
    "domain_map",
    "jacobian",
    "pull_back",
    "push_forward",
    "restrict",
    "transformation_law",
]
