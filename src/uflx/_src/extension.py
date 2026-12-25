# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Internal interface for bundled extensions and finite element libraries.

Basix and uflx_extensions share these helpers without depending on the
layout of the core implementation. Keep the imports explicit and limited
to the operations those packages use.
"""

from .algorithms.reconstruction import map_values
from .algorithms.rewriting import complete_family, promote
from .derivative_geometry import prepare_derivative_body
from .indices import derived_index, derived_indices
from .nodes import AbstractExpression
from .nodes.arguments import argument_leaves, map_argument
from .nodes.forms import entry_function
from .nodes.static import free_indices, is_statically_empty_sum
from .nodes.structure import expression_operands

__all__ = [
    "argument_leaves",
    "complete_family",
    "derived_index",
    "derived_indices",
    "entry_function",
    "expression_operands",
    "free_indices",
    "in_core_normal_form",
    "is_statically_empty_sum",
    "map_argument",
    "map_values",
    "prepare_derivative_body",
    "promote",
]


def in_core_normal_form(expression: AbstractExpression) -> bool:
    """Load lowering checks only when discretisation requests them."""
    from .passes import contracts

    return contracts.in_core_normal_form(expression)
