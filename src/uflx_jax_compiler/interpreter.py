# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Public JAX tracing for UFLx expressions and forms."""

from uflx.nodes import AbstractExpression

from ._evaluation.finite_elements.tables import basis_tables as basis_tables
from ._evaluation.kernel import ordinary_kernel_builder
from ._specializations.reference_tensor import reference_tensor_kernel


def trace(expression: AbstractExpression, *inputs):
    """Return a JAX-traceable function for an expression or form."""
    ordinary = ordinary_kernel_builder(expression, inputs)
    kernel = reference_tensor_kernel(expression, inputs, ordinary) or ordinary(expression, inputs)
    kernel.inputs = inputs
    return kernel
