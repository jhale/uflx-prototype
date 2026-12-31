# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

from __future__ import annotations

from .. import nodes
from ..algorithms.rewriting import rewrite
from ..algorithms.traversal import canonical_values, contains_operation
from ..nodes.caching import cached
from ..rules.applications import expand_application, requires_application


def expand_applications(f: nodes.AbstractExpression) -> nodes.AbstractExpression:
    if not contains_operation(f, nodes.Application):
        return f

    return rewrite(f, expand_application)


def explicit_operator(a: nodes.Operator | nodes.Application) -> nodes.Operator:
    """Keep existing block keys or expose the remaining slots of an application."""
    return a if isinstance(a, nodes.Operator) else _remaining_operator(a)


@cached
def _remaining_operator(a: nodes.Application) -> nodes.Operator:
    # Each opening supplies the names used as block keys. Keep them stable
    # for the lifetime of the partially applied operator.
    result = expand_applications(a)
    if not isinstance(result, nodes.Operator):
        raise ValueError("Expected an operator with explicit argument slots")

    return result


def applications_expanded(e: nodes.AbstractExpression) -> bool:
    return not any(map(requires_application, canonical_values(e)))
