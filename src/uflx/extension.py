# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Support for implementing UFLx extensions and finite element libraries.

Inspect immediate operands and argument slots, construct derived indices,
and preserve index families and scalar types when building expressions.
"""

from ._src.algorithms.derivative_geometry import prepare_derivative_body
from ._src.algorithms.names import derived_index, derived_indices
from ._src.algorithms.rewriting import complete_family, promote
from ._src.nodes.arguments import argument_leaves, map_argument
from ._src.nodes.forms import entry_function
from ._src.nodes.static import free_indices, is_statically_empty_sum
from ._src.nodes.structure import expression_operands

__all__ = [
    "argument_leaves",
    "complete_family",
    "derived_index",
    "derived_indices",
    "entry_function",
    "expression_operands",
    "free_indices",
    "is_statically_empty_sum",
    "map_argument",
    "prepare_derivative_body",
    "promote",
]
