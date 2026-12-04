# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Public JAX tracing for UFLx expressions and forms."""

from functools import partial

from uflx.algorithms import expression_operands, is_statically_empty_sum
from uflx.nodes import Absolute, AbstractExpression, Determinant, Division, Gradient, Inverse

from ._evaluation.finite_elements.tables import basis_tables as basis_tables
from ._evaluation.kernel import build_kernel, check_inputs
from ._specializations.reference_tensor import reference_tensor_kernel


def _shared_jacobians(expression):
    # Find the pair before reference-tensor specialization separates the cell factors.
    densities, inverse_factors = set(), set()
    pending, seen = [expression], set()
    while pending:
        node = pending.pop()
        if node in seen or is_statically_empty_sum(node):
            continue
        seen.add(node)
        pending.extend(expression_operands(node))
        match node:
            case Absolute(Determinant(Gradient() as J)) if (
                J.value_shape in ((2, 2), (3, 3)) and J.scalar_type == "real"
            ):
                densities.add(J)
            case Inverse(J) | Division(_, Determinant(J)):
                inverse_factors.add(J)
    return frozenset(densities & inverse_factors)


def trace(expression: AbstractExpression, *inputs):
    """Return a JAX-traceable function for an expression or form.
    """
    check_inputs(expression, inputs)
    ordinary = partial(build_kernel, shared_jacobians=_shared_jacobians(expression))
    kernel = reference_tensor_kernel(expression, inputs, ordinary) or ordinary(expression, inputs)
    kernel.inputs = inputs
    return kernel
