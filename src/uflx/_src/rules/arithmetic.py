# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Local rules for tensor arithmetic."""

from __future__ import annotations

from typing import TypeGuard

from .. import nodes
from ..indices import derived_indices


def tensor_arithmetic(
    node: nodes.AbstractExpression,
) -> TypeGuard[nodes.Sum | nodes.Product | nodes.Division]:
    return isinstance(node, nodes.Sum | nodes.Product | nodes.Division) and node.value_shape != ()


def expand_arithmetic_node(node: nodes.AbstractExpression) -> nodes.AbstractExpression:
    """Express one tensor sum, scaled tensor or quotient in components."""
    from ..tensors import component_tensor, indexed

    if not tensor_arithmetic(node):
        return node

    indices = derived_indices("uflx.expand_arithmetic", (node,), len(node.value_shape))

    first, second = (
        (node.numerator, node.denominator)
        if isinstance(node, nodes.Division)
        else (node.first, node.second)
    )

    if first.value_shape != ():
        first = indexed(first, *indices)

    if second.value_shape != ():
        second = indexed(second, *indices)

    if isinstance(node, nodes.Division):
        scalar = first / second
    elif isinstance(node, nodes.Product):
        scalar = first * second
    else:
        scalar = first + second

    return component_tensor(scalar, *indices)
