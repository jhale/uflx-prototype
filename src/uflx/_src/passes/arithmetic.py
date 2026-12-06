# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Expand tensor arithmetic into scalar components after spatial lowering."""

from __future__ import annotations

from ..algorithms.names import derived_indices
from ..algorithms.rewriting import rewrite
from ..nodes import AbstractExpression, ComponentTensor, Division, Indexed, Product, Sum


def _rule(node: AbstractExpression) -> AbstractExpression:
    if not isinstance(node, Sum | Product | Division) or node.value_shape == ():
        return node

    indices = derived_indices("uflx.expand_arithmetic", (node,), len(node.value_shape))
    first, second = (
        (node.numerator, node.denominator)
        if isinstance(node, Division)
        else (node.first, node.second)
    )
    if first.value_shape != ():
        first = Indexed(first, indices)
    if second.value_shape != ():
        second = Indexed(second, indices)

    scalar = type(node)(first, second)
    return ComponentTensor(scalar, indices)


def expand_arithmetic(f: AbstractExpression) -> AbstractExpression:
    """ST13-ST16. Expand tensor sums, scalar products and quotients."""
    return rewrite(f, _rule)
