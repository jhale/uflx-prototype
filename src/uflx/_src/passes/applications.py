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
    if not contains_operation(f, nodes.Partial):
        return f

    return rewrite(f, expand_application)


def explicit_form(a: nodes.Form | nodes.Partial) -> nodes.Form:
    """Keep existing block keys or expose the remaining slots of an application."""
    return a if isinstance(a, nodes.Form) else _remaining_form(a)


@cached
def _remaining_form(a: nodes.Partial) -> nodes.Form:
    # Each opening supplies the names used as block keys. Keep them stable
    # for the lifetime of the partially applied form.
    result = expand_applications(a)
    if not isinstance(result, nodes.Form):
        raise ValueError("Expected a form with explicit argument slots")

    return result


def applications_expanded(e: nodes.AbstractExpression) -> bool:
    return not any(map(requires_application, canonical_values(e)))
