# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Optional algebraic transformations and optimised lowering.

Choose a transformation according to the numerical assumptions it permits.
Use uflx.passes.lower to preserve the explicit arithmetic.
"""

from ._src.linearity import check_multilinear
from ._src.optimisation.blocks import extract_blocks, group_reductions
from ._src.optimisation.lowering import lower_optimised
from ._src.optimisation.simplification import optimise, reduce_tensors, simplify

__all__ = [
    "check_multilinear",
    "extract_blocks",
    "group_reductions",
    "lower_optimised",
    "optimise",
    "reduce_tensors",
    "simplify",
]
