# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Shared spatial fixed point, with derivative evaluation supplied by its caller."""

from collections.abc import Callable

from .. import nodes
from .gradients import apply_gradients
from .pullbacks import expand_pull_backs


def lower_spatial(
    f: nodes.AbstractExpression,
    evaluate_derivatives: Callable[[nodes.AbstractExpression], nodes.AbstractExpression],
) -> nodes.AbstractExpression:
    """Require convergence within eight rounds, including the final unchanged round."""
    # Extension rules can keep producing distinct expressions without cycling.
    max_rounds = 8
    seen = {f}

    for _ in range(max_rounds):
        # Resolve cell identities before expanding the remaining differential operators.
        pulled_back = expand_pull_backs(f)
        gradients = apply_gradients(pulled_back)
        out = evaluate_derivatives(gradients)

        if pulled_back == f and gradients == pulled_back and out == gradients:
            return out

        if out in seen:
            raise ValueError("spatial lowering cycle", out)

        seen.add(out)
        f = out

    raise ValueError(f"spatial lowering did not converge after {max_rounds} rounds", f)
