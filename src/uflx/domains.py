# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Construct named integration domains.

On a named domain D, use facet("B", D) for a boundary or facet("F", D, D)
for an interior facet. The order of the parents determines the order of
the traces and normals on the facet.

For two incident cells with the same local space V, use a grouped
argument on (V, V) and compose each field with its facet coordinates.

A reference triangle can be declared as domain("triangle", 2, R2), with
R2 = spaces.euclidean_space(2). For a square with independent quadrature
axes, use (I, I) where I = domain("I", 1, spaces.euclidean_space(1)).
The label distinguishes regions and does not prescribe their geometry.

Geometry is supplied separately through geometry.change_variables.
"""

from ._src.domains import domain, facet

__all__ = ["domain", "facet"]
