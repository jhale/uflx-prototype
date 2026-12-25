# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Meshes, geometric maps and transformations between domains.

Select a cell map with mesh[i] or topology[i]. On an embedded mesh,
dimension(mesh) counts intrinsic directions and coordinate_shape(mesh)
describes one point in mesh.ambient_domain.
"""

from ._src.geometry import conormal, density, jacobian
from ._src.maps import Subentity, domain_map, pull_back, restrict
from ._src.meshes import (
    create_mesh,
    push_forward,
    transformation_law,
)
from ._src.nodes.domains import (
    coordinate_dimension,
    coordinate_shape,
    dimension,
)

__all__ = [
    "Subentity",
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
