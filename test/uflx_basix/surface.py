# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT


from uflx.spaces import euclidean_space

from .integrals import SQUARE
from .meshes import vertex_mesh

R3 = euclidean_space(3)

# A surface folded along its diagonal: two triangles that are not coplanar.
M, GEOMETRY = vertex_mesh(
    SQUARE,
    ((0, 1, 2), (0, 2, 3)),
    ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.5), (0.0, 1.0, 1.0)),
    label="fold",
)
FOLD = M.coordinates
