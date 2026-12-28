# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

from __future__ import annotations

from .. import nodes
from ..algorithms.rewriting import rewrite
from ..algorithms.traversal import canonical_values, contains_operation
from ..rules.normal_form import requires_application
from ..rules.structural import expand_application


def expand_applications(f: nodes.AbstractExpression) -> nodes.AbstractExpression:
    if not contains_operation(f, nodes.Partial):
        return f

    return rewrite(f, expand_application)


def applications_expanded(e: nodes.AbstractExpression) -> bool:
    return not any(map(requires_application, canonical_values(e)))
