# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Public JAX tracing for UFLx expressions and forms."""

from uflx.nodes import AbstractExpression

from ._evaluation.finite_elements.tables import basis_table_requests as basis_table_requests
from ._evaluation.kernel import ordinary_kernel_builder
from ._specializations.reference_tensor import reference_tensor_kernel


def trace(expression: AbstractExpression, *inputs):
    """Return a JAX-traceable function for an expression or a lowered form."""
    build_ordinary = ordinary_kernel_builder(expression, inputs)
    specialized = reference_tensor_kernel(expression, inputs, build_ordinary=build_ordinary)
    if specialized is None:
        return build_ordinary(expression, inputs)
    return specialized
