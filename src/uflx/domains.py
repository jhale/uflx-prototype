# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Construct integration domains and their parametrisations.

On a named domain D, use facet("B", D) for a boundary or facet("F", D, D)
for an interior facet. The order of the parents determines the order of
the traces and normals on the facet.

Use a reference cell K directly for a single cell. For two incident cells,
T = disjoint_union(K, K) provides distinct inclusions T[0] and T[1].

A coordinate field x on the reference cells parametrises a physical domain.
Use M = parametrised_domain(x, D) to parametrise D, or parametrised_domain(x)
when only the image of x matters. Both M and D are domains. M.coordinates
is x and M.unparametrised is D.
"""

from ._src.domains import disjoint_union, domain, facet, parametrised_domain
from ._src.nodes.domains import is_parametrised

__all__ = [
    "disjoint_union",
    "domain",
    "facet",
    "is_parametrised",
    "parametrised_domain",
]
