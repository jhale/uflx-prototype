# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

from __future__ import annotations

from .. import nodes
from ..algorithms.rewriting import rewrite
from ..algorithms.traversal import contains_operation, everywhere
from ..rules.structural import application_retained, expand_application


def expand_applications(f: nodes.AbstractExpression) -> nodes.AbstractExpression:
    if not contains_operation(f, nodes.Partial):
        return f

    return rewrite(f, expand_application)


def applications_expanded(e: nodes.AbstractExpression) -> bool:
    return everywhere(
        e,
        lambda n: (
            not isinstance(n, nodes.Partial)
            or (() not in n.arguments and application_retained(n.form))
        ),
    )
