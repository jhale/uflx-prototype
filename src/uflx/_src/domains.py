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
