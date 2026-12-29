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

from .algorithms.completion import complete_family, promote
from .algorithms.reconstruction import map_values
from .derivative_geometry import prepare_derivative_body
from .geometry import facet_symbols
from .indices import derived_index, derived_indices
from .nodes.arguments import argument_leaves, map_argument
from .nodes.domains import is_coordinate_domain, is_point_domain
from .nodes.forms import entry_function
from .nodes.static import free_indices, is_statically_empty_sum
from .nodes.structure import value_operands
from .rules.applications import expand_application
from .rules.coordinates import transform_components
from .rules.normal_form import in_core_normal_form

__all__ = [
    "argument_leaves",
    "complete_family",
    "derived_index",
    "derived_indices",
    "entry_function",
    "expand_application",
    "facet_symbols",
    "free_indices",
    "in_core_normal_form",
    "is_coordinate_domain",
    "is_point_domain",
    "is_statically_empty_sum",
    "map_argument",
    "map_values",
    "prepare_derivative_body",
    "promote",
    "transform_components",
    "value_operands",
]
