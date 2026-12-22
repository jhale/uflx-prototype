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

from .algorithms.derivative_geometry import prepare_derivative_body
from .algorithms.names import derived_index, derived_indices
from .algorithms.rewriting import complete_family, promote
from .algorithms.substitution import freshen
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
    "freshen",
    "is_statically_empty_sum",
    "map_argument",
    "prepare_derivative_body",
    "promote",
]
