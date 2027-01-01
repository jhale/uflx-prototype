# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Construct integration domains and reference topologies.

On a named domain D, use facet("B", D) for a boundary or facet("F", D, D)
for an interior facet. The order of the parents determines the order of
the traces and normals on the facet.

Use a reference cell K directly for a single cell. For two incident cells,
T = disjoint_union(K, K) provides distinct inclusions T[0] and T[1].

Geometry is supplied separately through geometry.change_variables.
"""

from ._src.domains import disjoint_union, domain, facet

__all__ = ["disjoint_union", "domain", "facet"]
