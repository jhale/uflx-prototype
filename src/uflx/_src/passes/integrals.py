# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

from __future__ import annotations

from .. import nodes
from ..algorithms.rewriting import rewrite
from ..algorithms.traversal import canonical_values, contains_operation
from ..arithmetic import total
from ..rules.integration import reference_integral, reference_product
from ..rules.normal_form import requires_reference_integration
from .gradients import apply_gradients


def expand_integrals(f: nodes.AbstractExpression) -> nodes.AbstractExpression:
    """Expand inner mesh integrals first, preserving free integrand indices."""
    return expand_reference_integrals(f, varying=())


def expand_reference_integrals(
    f: nodes.AbstractExpression, *, varying: tuple[nodes.Function, ...]
) -> nodes.AbstractExpression:
    """Expand full mesh integrals and expose product geometry when it varies."""

    def rule(node: nodes.AbstractExpression) -> nodes.AbstractExpression:
        if not requires_reference_integration(node, varying=varying):
            return node

        domain = node.integration_domain
        if isinstance(domain, nodes.DomainMap):
            return total(reference_integral(node.expression, cell) for cell in domain)

        # Differentiate in physical coordinates before sampling on the product cell.
        assert isinstance(domain, tuple)
        return reference_product(apply_gradients(node.expression), domain)

    if not contains_operation(f, nodes.Integral):
        return f

    return rewrite(f, rule)


def integrals_expanded(e: nodes.AbstractExpression) -> bool:
    return not any(map(requires_reference_integration, canonical_values(e)))
