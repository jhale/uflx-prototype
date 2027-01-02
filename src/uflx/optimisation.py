# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Optional algebraic transformations and optimised lowering.

Choose a transformation according to the numerical assumptions it permits.
Use uflx.passes.lower to preserve the explicit arithmetic.

A field that simplifies to a constant keeps its domain. For example,
optimising u - u returns a zero field that can still be evaluated at a
point, differentiated or supplied to a functional on the same domain.
"""

from ._src.optimisation.lowering import lower_optimised
from ._src.optimisation.simplification import optimise, reduce_tensors, simplify

__all__ = [
    "lower_optimised",
    "optimise",
    "reduce_tensors",
    "simplify",
]
