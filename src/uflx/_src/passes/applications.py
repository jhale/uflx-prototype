# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT

from __future__ import annotations

from typing import TYPE_CHECKING

from ..algorithms.rewriting import rewrite
from ..algorithms.traversal import everywhere
from ..forms import apply
from ..nodes import Apply
from ..rules.structural import application_retained, commute
from ..typing.nodes import SupportsApplication

if TYPE_CHECKING:
    from ..nodes.expressions import AbstractExpression


def expand_application(node: AbstractExpression) -> AbstractExpression:
    if not isinstance(node, Apply):
        return node

    f, arguments = node.form, node.arguments
    match f:
        case _ if application_retained(f):
            return node
        case SupportsApplication():
            return f.expand_application(arguments)
        case _ if f.commuting != ():
            return commute(
                f,
                lambda operand: apply(operand, arguments),
                arguments,
                lambda operand: operand.argument_spaces == (),
            )
        case _:
            raise TypeError(f"no application rule for {type(f).__name__}")


def expand_applications(f: AbstractExpression) -> AbstractExpression:
    return rewrite(f, expand_application)


def applications_expanded(e: AbstractExpression) -> bool:
    return everywhere(e, lambda n: not isinstance(n, Apply) or application_retained(n.form))
