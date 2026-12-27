# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Expand tensor arithmetic into scalar components after spatial lowering."""

from __future__ import annotations

from .. import nodes
from ..algorithms.rewriting import rewrite
from ..algorithms.traversal import canonical_values
from ..rules.arithmetic import expand_arithmetic_node, tensor_arithmetic


def expand_arithmetic(f: nodes.AbstractExpression) -> nodes.AbstractExpression:
    """ST13-ST16. Expand tensor sums, scalar products and quotients."""
    if not any(map(tensor_arithmetic, canonical_values(f))):
        return f

    return rewrite(f, expand_arithmetic_node)
