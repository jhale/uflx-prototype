# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

from __future__ import annotations

from typing import TYPE_CHECKING

from ..algorithms.rewriting import rewrite
from ..algorithms.traversal import everywhere
from ..nodes import Apply
from ..rules.structural import application_retained, expand_application

if TYPE_CHECKING:
    from ..nodes.expressions import AbstractExpression


def expand_applications(f: AbstractExpression) -> AbstractExpression:
    return rewrite(f, expand_application)


def applications_expanded(e: AbstractExpression) -> bool:
    return everywhere(e, lambda n: not isinstance(n, Apply) or application_retained(n.form))
