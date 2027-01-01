# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

from __future__ import annotations

from . import nodes, types
from .spaces import euclidean_space


def domain(
    label: types.Construction, dimension: int, ambient: nodes.EuclideanSpace
) -> nodes.Domain:
    """Declare a named domain of the given intrinsic dimension in a real vector space."""
    return nodes.Domain(label, dimension, ambient, (), ())


def facet(label: types.Construction, parent: nodes.Domain, *others: nodes.Domain) -> nodes.Domain:
    """Declare a codimension-one domain with one parent entry per incident side.

    Use facet("B", D) on a boundary and facet("F", D, D) between cells of D.
    Repeated parents represent distinct sides in the declared order.
    """
    return nodes.Domain(label, parent.dimension - 1, parent.ambient, (parent, *others), ())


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


def parametrised_domain(
    x: nodes.AbstractExpression, target: nodes.Domain | None = None
) -> nodes.Domain:
    """Parametrise a named domain or use the image of x as the physical domain.

    The coordinate field must be regular on each cell. UFLx checks the
    dimensions symbolically and assumes full rank of the cell Jacobian.
    """
    shape = x.value_shape
    if len(shape) != 1 or not isinstance(shape[0], int):
        raise ValueError("domain coordinates require a vector of fixed length")

    source = x.domain
    if not isinstance(source, nodes.AbstractReferenceCell | nodes.DisjointUnion):
        raise TypeError("coordinate domain must be a reference topology")

    if target is None:
        return nodes.Domain("image", source.dimension, euclidean_space(shape[0]), (), x)

    if not isinstance(target, nodes.Domain) or nodes.is_parametrised(target):
        raise TypeError("a parametrisation requires a named domain")

    return nodes.Domain(target.label, target.dimension, target.ambient, target.parents, x)
