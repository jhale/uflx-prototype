# SPDX-License-Identifier: MIT
"""Analyse polynomial degrees, multilinearity and the structure of finite sums.

Use check_multilinear to validate an operator, extract_blocks to obtain
its array components and group_reductions to separate contributions by
summation bounds. Use degree to bound a Cartesian integrand.
"""

from ._src.blocks import extract_blocks, group_reductions
from ._src.linearity import check_multilinear
from ._src.polynomial_degree import degree

__all__ = [
    "check_multilinear",
    "degree",
    "extract_blocks",
    "group_reductions",
]
