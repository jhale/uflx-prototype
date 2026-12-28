# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Traverse and transform expression values.

Use walk for inspection and analyse for bottom-up analysis. Use top_down
to skip selected subtrees, bottom_up to transform operands first, or
rewrite to check and visit replacements too. All follow value operands.
"""

from ._src.algorithms.rewriting import bottom_up, rewrite, top_down
from ._src.algorithms.traversal import analyse, walk

__all__ = [
    "analyse",
    "bottom_up",
    "rewrite",
    "top_down",
    "walk",
]
