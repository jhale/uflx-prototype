# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

from __future__ import annotations

from functools import cache
from typing import TYPE_CHECKING

from ..algorithms.rewriting import rewrite
from ..algorithms.substitution import occurs_in_metadata
from ..algorithms.traversal import everywhere
from ..nodes import DirectionalDerivative
from ..nodes.arguments import argument_leaves
from ..rules.differentiation import expand_directional_derivative
from .applications import expand_applications

if TYPE_CHECKING:
    from ..nodes.expressions import AbstractExpression


def apply_derivatives(f: AbstractExpression) -> AbstractExpression:
    """Expand directional derivatives using node, linear and structural rules."""
    differentiate = cache(expand_directional_derivative)

    def rule(node: AbstractExpression) -> AbstractExpression:
        match node:
            case DirectionalDerivative(g, x, a, h):
                variables = argument_leaves(x)
                if any(occurs_in_metadata(variable, g) for variable in variables):
                    # The bottom-up rewrite has resolved inner derivatives.
                    # Expose only this body's geometry before selecting a
                    # constant or chain rule; point and direction stay outside.
                    from .integrals import expand_integrals
                    from .spatial import lower_spatial

                    g = lower_spatial(expand_integrals(expand_applications(g)), apply_derivatives)
                    if any(occurs_in_metadata(variable, g) for variable in variables):
                        raise ValueError(
                            "differentiation has unresolved geometry or space dependence; "
                            "an explicit reference representation or derivative rule is required"
                        )
                return differentiate(g, x, a, h)
            case _:
                return node

    # Applying a newly exposed action can reveal another derivative.
    seen: set[AbstractExpression] = set()
    while f not in seen:
        seen.add(f)
        f = expand_applications(rewrite(f, rule))
        if _derivatives_complete(f):
            return f
    raise ValueError("derivative rewriting made no progress", f)


def _derivatives_complete(e: AbstractExpression) -> bool:
    return everywhere(e, lambda n: not isinstance(n, DirectionalDerivative))
