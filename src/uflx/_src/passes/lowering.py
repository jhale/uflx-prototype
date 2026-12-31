# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""The standard core lowering recipe and its checked output boundary."""

from __future__ import annotations

from .. import nodes, protocols
from ..algorithms.traversal import canonical_values
from ..rules.normal_form import allowed_in_core_normal_form
from .arithmetic import expand_arithmetic
from .contracts import core_normal_form
from .derivatives import apply_derivatives
from .integrals import expand_integrals
from .spatial import lower_spatial


def lower(f: nodes.AbstractExpression) -> nodes.AbstractExpression:
    """Lower to checked core normal form without optional algebraic rewrites.

    Geometry exposed during lowering must satisfy the geometry precondition of
    the specification. Extension operations require their own recipe before
    entering this operation. Retained library terminals are not evaluated here.

    Raises:
        TypeError: A rewrite is unsupported.
        ValueError: A stable core output violates the contract. Both report offending nodes
            in the exception's second argument.
    """
    if already_lowered(f):
        return f

    return checked_core(expand_to_core(apply_derivatives(f)))


def already_lowered(f: nodes.AbstractExpression) -> bool:
    """Certify ordinary core arithmetic in one walk.

    Retained reads may hide maps, and extensions may still request expansion.
    Leave these decisions to the spatial passes.
    """
    for node in canonical_values(f):
        if isinstance(
            node, (nodes.PullBack, nodes.Application, protocols.SupportsGradientExpansion)
        ):
            return False

        if not allowed_in_core_normal_form(node):
            return False

    return True


def expand_to_core(physical: nodes.AbstractExpression) -> nodes.AbstractExpression:
    """Expand a differentiated expression into reference-cell scalar arithmetic."""
    reference = expand_integrals(physical)
    spatial = lower_spatial(reference)
    return expand_arithmetic(spatial)


def checked_core(out: nodes.AbstractExpression) -> nodes.AbstractExpression:
    """Return a completed recipe's output if it satisfies the core contract."""
    violations = core_normal_form(out)
    if violations != ():
        reasons = "; ".join(dict.fromkeys(reason for _, reason in violations))
        reducible = (
            nodes.Application,
            nodes.Curl,
            nodes.DirectionalDerivative,
            nodes.Divergence,
            nodes.Division,
            nodes.Gradient,
            nodes.Integral,
            nodes.Product,
            nodes.PullBack,
            nodes.Sum,
        )

        if any(not isinstance(node, reducible) for node, _ in violations):
            raise TypeError(f"unsupported core lowering: {reasons}", violations)

        raise ValueError(f"stable output violates core normal form: {reasons}", violations)

    return out
