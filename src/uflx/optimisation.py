# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Optional algebraic transformations and optimised lowering.

Choose a transformation according to the numerical assumptions it permits.
Use uflx.passes.lower to preserve the explicit arithmetic.
"""

from ._src.algorithms.simplification import (
    expand_pseudoinverses,
    lower_optimised,
    optimise,
    reduce_tensors,
    simplify,
)

__all__ = [
    "expand_pseudoinverses",
    "lower_optimised",
    "optimise",
    "reduce_tensors",
    "simplify",
]
