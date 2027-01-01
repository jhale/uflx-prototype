# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Library constructors for explicit relations and separately chosen orientation."""

from .inclusions import affine_map, reference_normal, vertex_rows


def restriction(parent, F, positions):
    """Orient an affine facet away from its convex parent's centroid."""
    K = parent.domain
    inclusion = affine_map(F, positions)
    normal = reference_normal(inclusion, positions, K) if F.dimension == K.dimension - 1 else None
    return parent, inclusion, normal


def side(coordinates, facet, *selections):
    """Select a coordinate field and order the vertices of its reference facet."""
    return tuple(
        restriction(coordinates[j], facet, vertex_rows(coordinates[j].domain, local))
        for j, local in selections
    )
