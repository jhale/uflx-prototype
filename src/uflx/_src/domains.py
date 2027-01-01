# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

from __future__ import annotations

from . import nodes, types


def domain(
    label: types.Construction, dimension: int, ambient: nodes.EuclideanSpace
) -> nodes.Domain:
    """Declare a named domain of the given intrinsic dimension in a real vector space."""
    return nodes.Domain(label, dimension, ambient, ())


def facet(label: types.Construction, parent: nodes.Domain, *others: nodes.Domain) -> nodes.Domain:
    """Declare a codimension-one domain with one parent entry per incident side.

    Use facet("B", D) on a boundary and facet("F", D, D) between cells of D.
    Repeated parents represent distinct sides in the declared order.
    """
    return nodes.Domain(label, parent.dimension - 1, parent.ambient, (parent, *others))


def disjoint_union(
    *cells: nodes.AbstractReferenceCell,
) -> nodes.AbstractReferenceCell | nodes.DisjointUnion:
    """Join reference cells in order, keeping repeated copies distinct.

    All cells must have the same dimension. A single cell represents itself.
    For T = disjoint_union(K, K), the inclusions T[0] and T[1] select the
    two copies. Their vertices and facet orientations are independent.
    """
    if len(cells) == 0:
        raise ValueError("expected at least one cell")

    if len(cells) == 1:
        if not isinstance(cells[0], nodes.AbstractReferenceCell):
            raise TypeError("expected a reference cell")

        return cells[0]

    return nodes.DisjointUnion(cells)
