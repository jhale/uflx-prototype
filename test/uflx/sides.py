# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Library constructors for explicit relations and separately chosen orientation."""

from uflx.geometry import Coordinates

from .inclusions import affine_map, reference_normal, vertex_rows


def restriction(parent, F, positions):
    """Orient an affine facet away from its convex parent's centroid."""
    K = parent.source
    inclusion = Coordinates(F, affine_map(F, positions), K)
    normal = reference_normal(inclusion, positions, K) if F.dimension == K.dimension - 1 else None
    return parent, inclusion, normal


def side(parent, facet, *selections):
    """Give each facet by its parent slot and ordered local vertex numbers."""
    return tuple(
        restriction(parent[j], facet, vertex_rows(parent.cell_types[j], local))
        for j, local in selections
    )
