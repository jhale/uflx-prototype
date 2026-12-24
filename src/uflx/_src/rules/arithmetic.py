# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Local rules for tensor arithmetic."""

from __future__ import annotations

from .. import nodes
from ..indices import derived_indices


def expand_arithmetic_node(node: nodes.AbstractExpression) -> nodes.AbstractExpression:
    """Express one tensor sum, scaled tensor or quotient in components."""
    if not isinstance(node, nodes.Sum | nodes.Product | nodes.Division) or node.value_shape == ():
        return node

    indices = derived_indices("uflx.expand_arithmetic", (node,), len(node.value_shape))
    first, second = (
        (node.numerator, node.denominator)
        if isinstance(node, nodes.Division)
        else (node.first, node.second)
    )
    if first.value_shape != ():
        first = nodes.Indexed(first, indices)
    if second.value_shape != ():
        second = nodes.Indexed(second, indices)

    scalar = type(node)(first, second)
    return nodes.ComponentTensor(scalar, indices)
