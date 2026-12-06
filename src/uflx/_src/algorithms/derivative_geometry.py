# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Geometry preparation shared by forward and reverse differentiation."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..nodes.arguments import argument_leaves
from .occurrence import occurs_in_metadata

if TYPE_CHECKING:
    from ..nodes.expressions import AbstractExpression
    from ..nodes.forms import Function
    from ..typing import Argument


def prepare_derivative_body(
    body: AbstractExpression, variable: Argument[Function]
) -> AbstractExpression:
    """Expose dependence on geometry and spaces before testing value operands."""
    variables = argument_leaves(variable)
    if any(occurs_in_metadata(v, body) for v in variables):
        from ..passes.applications import expand_applications
        from ..passes.derivatives import apply_derivatives
        from ..passes.integrals import expand_integrals
        from ..passes.spatial import lower_spatial

        body = lower_spatial(expand_integrals(expand_applications(body)), apply_derivatives)
        if any(occurs_in_metadata(v, body) for v in variables):
            raise ValueError(
                "differentiation has unresolved geometry or space dependence; "
                "an explicit reference representation or derivative rule is required"
            )
    return body
