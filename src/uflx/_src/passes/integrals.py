# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

from __future__ import annotations

from .. import nodes
from ..algorithms.rewriting import rewrite
from ..algorithms.traversal import contains_operation, everywhere
from ..arithmetic import total
from ..binding.occurrence import occurs
from ..rules.integration import reference_integral, reference_product


def expand_integrals(f: nodes.AbstractExpression) -> nodes.AbstractExpression:
    """Expand inner mesh integrals first, preserving free integrand indices."""
    return expand_reference_integrals(f, varying=())


def expand_reference_integrals(
    f: nodes.AbstractExpression, *, varying: tuple[nodes.Function, ...]
) -> nodes.AbstractExpression:
    """Expand full mesh integrals and expose product geometry when it varies."""

    def rule(node: nodes.AbstractExpression) -> nodes.AbstractExpression:
        match node:
            case nodes.Integral(integrand, nodes.Mesh() as mesh) if node.domain is None:
                slots = range(len(mesh.topology.cell_types))
                return total(reference_integral(integrand, mesh, slot) for slot in slots)
            case nodes.Integral(integrand, tuple() as domains) if node.domain is None and any(
                occurs(v, domains) for v in varying
            ):
                return reference_product(integrand, domains)
            case _:
                return node

    if not contains_operation(f, nodes.Integral):
        return f
    return rewrite(f, rule)


def integrals_expanded(e: nodes.AbstractExpression) -> bool:
    def holds(n: nodes.AbstractExpression) -> bool:
        match n:
            case nodes.Integral(_, nodes.Mesh()) if n.domain is None:
                return False
            case _:
                return True

    return everywhere(e, holds)
