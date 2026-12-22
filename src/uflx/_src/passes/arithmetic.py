# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Expand tensor arithmetic into scalar components after spatial lowering."""

from __future__ import annotations

from .. import nodes
from ..algorithms.rewriting import rewrite
from ..indices import derived_indices


def _rule(node: nodes.AbstractExpression) -> nodes.AbstractExpression:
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
    return nodes.ComponentTensor(scalar, indices).canonical


def expand_arithmetic(f: nodes.AbstractExpression) -> nodes.AbstractExpression:
    """ST13-ST16. Expand tensor sums, scalar products and quotients."""
    return rewrite(f, _rule)
