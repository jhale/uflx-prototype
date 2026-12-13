# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

from __future__ import annotations

from typing import TYPE_CHECKING

from ..algorithms.occurrence import occurs
from ..algorithms.rewriting import rewrite
from ..algorithms.traversal import everywhere
from ..arithmetic import total
from ..nodes import Integral, Mesh
from ..rules.integration import reference_integral, reference_product

if TYPE_CHECKING:
    from ..nodes.expressions import AbstractExpression
    from ..nodes.forms import Function


def expand_integrals(f: AbstractExpression) -> AbstractExpression:
    """Expand inner mesh integrals first, preserving free integrand indices."""
    return expand_reference_integrals(f, varying=())


def expand_reference_integrals(
    f: AbstractExpression, *, varying: tuple[Function, ...]
) -> AbstractExpression:
    """Expand full mesh integrals and expose product geometry when it varies."""

    def rule(node: AbstractExpression) -> AbstractExpression:
        match node:
            case Integral(integrand, Mesh() as mesh) if node.domain is None:
                slots = range(len(mesh.topology.cell_types))
                return total(reference_integral(integrand, mesh, slot) for slot in slots)
            case Integral(integrand, tuple() as domains) if node.domain is None and any(
                occurs(v, domains) for v in varying
            ):
                return reference_product(integrand, domains)
            case _:
                return node

    return rewrite(f, rule)


def integrals_expanded(e: AbstractExpression) -> bool:
    def holds(n: AbstractExpression) -> bool:
        match n:
            case Integral(_, Mesh()) if n.domain is None:
                return False
            case _:
                return True

    return everywhere(e, holds)
