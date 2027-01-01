# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

from uflx.domains import disjoint_union
from uflx.forms import variable
from uflx.tensors import index

from ..uflx.spaces import space
from .cells import reference_simplex
from .meshes import diagonal, vertex_mesh

K = reference_simplex(2)
# The cells of the square, which the folded surface of test_surface shares.
SQUARE = disjoint_union(K, K)
I = reference_simplex(1)
# The diagonal, seen from both triangles, and the boundary, seen from inside.
DIAGONAL = diagonal(SQUARE, I)
c = index("load-entry")

# The square as a mesh of the coordinates of its vertices, with the cell index c of SQUARE.
D, GEOMETRY = vertex_mesh(SQUARE, ((0, 1, 2), (0, 2, 3)), [(0, 0), (1, 0), (1, 1), (0, 1)])

V = space("V", D.target)
u = variable("u", V)
