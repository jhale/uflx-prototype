# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Library constructors for explicit relations and separately chosen orientation."""

from uflx.calculus import integral
from uflx.geometry import Subentity, density, domain_map

from .inclusions import affine_map, reference_normal, vertex_rows


def restriction(parent, F, positions):
    """Orient an affine facet away from its convex parent's centroid."""
    K = parent.source
    inclusion = domain_map(F, affine_map(F, positions), K)
    normal = reference_normal(inclusion, positions, K) if F.dimension == K.dimension - 1 else None
    return Subentity(parent, inclusion, normal)


def static_restrictions(parent, source, *parent_slots):
    """Match source vertices to the explicitly selected parent cells."""
    result = []
    for vertices, F, j in zip(source.cells, source.cell_types, parent_slots, strict=True):
        local = tuple(parent.cells[j].index(v) for v in vertices)
        result.append(restriction(parent[j], F, vertex_rows(parent.cell_types[j], local)))
    return tuple(result)


def tabulated_restrictions(parent, source, *entries):
    """Build inclusions from (parent_slot, reference_vertex_positions) entries."""
    return tuple(
        restriction(parent[j], F, positions)
        for F, (j, positions) in zip(source.cell_types, entries, strict=True)
    )


def facet_integral(g, facet):
    """Integrate test data expressed on the reference facet with physical measure."""
    return integral(g * density(facet), facet.reference)
