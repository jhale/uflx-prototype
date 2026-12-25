# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Meshes, geometric maps and transformations between domains."""

from ._src.geometry import density, jacobian
from ._src.maps import domain_map, pull_back
from ._src.meshes import (
    cell_map,
    conormal,
    create_mesh,
    push_forward,
    side_domain,
    side_map,
    transformation_law,
)
from ._src.nodes.domains import (
    ambient_domain,
    coordinate_dimension,
    coordinate_shape,
    dimension,
    is_coordinate_domain,
    is_point,
)

__all__ = [
    "ambient_domain",
    "cell_map",
    "conormal",
    "coordinate_dimension",
    "coordinate_shape",
    "create_mesh",
    "density",
    "dimension",
    "domain_map",
    "is_coordinate_domain",
    "is_point",
    "jacobian",
    "pull_back",
    "push_forward",
    "side_domain",
    "side_map",
    "transformation_law",
]
