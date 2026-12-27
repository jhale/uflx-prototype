# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Optional structural checks at existing lowering boundaries.

These checks assume valid input nodes. They neither run transformations nor
check mathematical declarations or downstream compiler capabilities. A contract
is simply a function returning violations; an empty tuple means it is satisfied.
Stored geometry, spaces and labels are outside the expression traversal and must
be checked separately when exposed. Each shared expression is reported once.
"""

from __future__ import annotations

from collections.abc import Callable

from .. import nodes
from ..algorithms.traversal import canonical_values, walk
from ..rules.normal_form import allowed_in_core_normal_form
from ..rules.normal_form import in_core_normal_form as in_core_normal_form


def _violations(
    expression: nodes.AbstractExpression, rule: Callable[[nodes.AbstractExpression], str | None]
) -> tuple[tuple[nodes.AbstractExpression, str], ...]:
    # Only failures need concrete names. Never report private slots to the caller.
    if all(rule(node) is None for node in canonical_values(expression)):
        return ()

    return tuple((node, reason) for node in walk(expression) if (reason := rule(node)) is not None)


def _derivative(node: nodes.AbstractExpression) -> str | None:
    return (
        "directional derivative remains" if isinstance(node, nodes.DirectionalDerivative) else None
    )


def _reference_integral(node: nodes.AbstractExpression) -> str | None:
    if (reason := _derivative(node)) is not None:
        return reason

    if (
        isinstance(node, nodes.Integral)
        and isinstance(node.integration_domain, nodes.Mesh)
        and node.domain is None
    ):
        return "mesh integral remains"

    return None


def derivatives_expanded(
    expression: nodes.AbstractExpression,
) -> tuple[tuple[nodes.AbstractExpression, str], ...]:
    """Check that no directional derivatives remain in expression operands.

    Actions, spatial operators and mesh integrals are permitted. This does not
    certify preservation of an input's original spatial notation or domains.
    """
    return _violations(expression, _derivative)


def reference_integration(
    expression: nodes.AbstractExpression,
) -> tuple[tuple[nodes.AbstractExpression, str], ...]:
    """Check the derivative-free boundary after mesh integral expansion.

    Full mesh integrals and directional derivatives must be expanded. Partial
    integrals over mesh factors, actions, gradients and pull-backs are permitted. No quadrature rule
    or basis tabulation capability is required. This is a cumulative recipe
    boundary, not the postcondition of integral expansion on arbitrary input.
    """
    return _violations(expression, _reference_integral)


def core_normal_form(
    expression: nodes.AbstractExpression,
) -> tuple[tuple[nodes.AbstractExpression, str], ...]:
    """Diagnose violations of the interpreter's existing core normal form.

    Delegate allowed-node patterns to the existing predicate. Accepted terminal
    operations may need later compiler/library processing; that is not checked.
    """
    return _violations(
        expression,
        lambda node: (
            None
            if allowed_in_core_normal_form(node)
            else f"{type(node).__name__} is outside core normal form"
        ),
    )
