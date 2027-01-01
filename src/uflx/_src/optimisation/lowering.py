# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Lower expressions with algebraic optimisation before and after reference expansion."""

from .. import nodes
from .simplification import optimise


def lower_optimised(f: nodes.AbstractExpression) -> nodes.AbstractExpression:
    """Expand an expression into checked core operations with algebraic optimisation.

    Optimise after differentiation and again after expansion to the reference
    cell. This assumes finite, defined operands and nonzero divisors and can
    change rounding. Use ``uflx.passes.lower`` to preserve explicit arithmetic.

    **Simple** — Differentiate a square in the unit direction.

    >>> from uflx.arithmetic import num
    >>> from uflx.calculus import directional_derivative
    >>> from uflx.forms import variable
    >>> from uflx.spaces import euclidean_space
    >>> from uflx.optimisation import lower_optimised
    >>> x = variable("x", euclidean_space())
    >>> lower_optimised(directional_derivative(x * x, x, num(1))) == num(2.0) * x
    True

    **Advanced** — Differentiate a quadratic energy twice to get a dot product.

    >>> from uflx.arithmetic import num
    >>> from uflx.calculus import directional_derivative
    >>> from uflx.forms import variable
    >>> from uflx.spaces import euclidean_space
    >>> from uflx.optimisation import lower_optimised
    >>> from uflx.tensors import index, index_sum
    >>> V = euclidean_space(3)
    >>> u, v, h = (variable(name, V) for name in "uvh")
    >>> i = index("i")
    >>> energy = num(0.5) * index_sum(u[i] * u[i], i)
    >>> residual = directional_derivative(energy, u, v)
    >>> tangent = directional_derivative(residual, u, h)
    >>> lower_optimised(tangent) == index_sum(v[i] * h[i], i)
    True
    """
    from ..passes.derivatives import apply_derivatives
    from ..passes.lowering import already_lowered, checked_core, expand_to_core

    physical = optimise(apply_derivatives(f))
    expanded = physical if already_lowered(physical) else expand_to_core(physical)
    return checked_core(optimise(expanded))
