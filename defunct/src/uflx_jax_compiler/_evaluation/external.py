# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Supply field callables and domain-independent values to JAX external functions."""

import jax.numpy as jnp

from uflx_extensions.external_operators import PullbackComponent

from .context import as_argument


def evaluate_external(node, bindings, site, read, memo):
    def call(op):
        return bindings[op](*(as_argument(expr, site, read) for expr in node.operands))

    op = node.operation
    if isinstance(op, PullbackComponent):
        key = (op.pullback, node.operands)
        if key not in memo:
            result = call(op.pullback)
            count = len(node.operands) - 1  # The final operand is the output seed.
            if not isinstance(result, tuple) or len(result) != count:
                raise ValueError(f"external pullback must return a tuple of {count} cotangents")

            memo[key] = result

        result = memo[key][op.operand]
    else:
        result = call(op)

    if callable(result) and node.domain is not None:
        result = result(site.points[node.domain])

    return jnp.asarray(result)
