# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Public JAX tracing for UFLx expressions and forms."""

from uflx.nodes import AbstractExpression

from ._evaluation.finite_elements.tables import basis_table_requests as basis_table_requests
from ._evaluation.kernel import build_kernel


def trace(expression: AbstractExpression, *inputs):
    """Return a JAX-traceable function for an expression or a lowered form."""
    return build_kernel(expression, inputs)
