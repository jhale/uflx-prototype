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

from .algorithms.completion import promote
from .algorithms.reconstruction import map_values
from .calculus import integrand_space
from .derivative_geometry import prepare_derivative_body
from .geometry import facet_symbols
from .indices import derived_index, derived_indices
from .nodes.arguments import argument_leaves, map_argument
from .nodes.domains import is_coordinate_domain, is_point_domain
from .nodes.static import free_indices, is_statically_empty_sum
from .nodes.structure import value_operands
from .optimisation.linearity import basis_columns, multilinear_body
from .passes.applications import explicit_form
from .rules.applications import expand_application
from .rules.coordinates import local_combination
from .rules.integration import reference_operator
from .rules.normal_form import allowed_in_core_normal_form, in_core_normal_form
from .tensors import pack_tensor

__all__ = [
    "allowed_in_core_normal_form",
    "argument_leaves",
    "basis_columns",
    "derived_index",
    "derived_indices",
    "expand_application",
    "explicit_form",
    "facet_symbols",
    "free_indices",
    "in_core_normal_form",
    "integrand_space",
    "is_coordinate_domain",
    "is_point_domain",
    "is_statically_empty_sum",
    "local_combination",
    "map_argument",
    "map_values",
    "multilinear_body",
    "pack_tensor",
    "prepare_derivative_body",
    "promote",
    "reference_operator",
    "value_operands",
]
