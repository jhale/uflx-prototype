# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Interior facet geometry for the mixed-cell DG example."""

from uflx.geometry import conormal, side_domain, side_map
from uflx_basix.cells import create_topology
from uflx_basix.facets import reference_facet_normal, reference_inclusion


def interior_facet(mesh, local_facets, permutations):
    """Build the shared domain, its two restrictions, and the physical plus normal."""
    plus_cell = mesh[0]
    minus_cell = mesh[1]
    into_plus = reference_inclusion(
        plus_cell.reference_cell, mesh.dimension - 1, local_facets[0], permutations[0]
    )
    into_minus = reference_inclusion(
        minus_cell.reference_cell, mesh.dimension - 1, local_facets[1], permutations[1]
    )

    facet_topology = create_topology(into_plus.parameter_domain)
    facet = side_domain(mesh, facet_topology, (plus_cell, into_plus))
    plus = side_map(facet, (plus_cell, into_plus))
    minus = side_map(facet, (minus_cell, into_minus))
    ref_normal = reference_facet_normal(plus_cell.reference_cell, local_facets[0])
    return facet, plus, minus, conormal(plus, ref_normal)
