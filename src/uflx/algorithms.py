# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Traverse, compare and rewrite UFLx expression graphs.

Use walk for inspection and analyse for bottom-up analysis. Transform
expressions with bottom_up to accept replacements as supplied or rewrite
to check and visit them. All four follow value operands. Use substitute_values
for capture-avoiding substitution and occurs for free occurrence queries.
"""

from ._src.algorithms.alpha_equivalence import alpha_equivalent
from ._src.algorithms.alpha_hash import AlphaHasher
from ._src.algorithms.derivative_geometry import prepare_derivative_body
from ._src.algorithms.names import derived_index, derived_indices
from ._src.algorithms.occurrence import occurs, occurs_in_values
from ._src.algorithms.occurrence import occurs_in_values as depends_on
from ._src.algorithms.rewriting import complete_family, complete_indices, promote, rewrite
from ._src.algorithms.simplification import (
    expand_pseudoinverses,
    factor_measure,
    lower_optimised,
    optimise,
    reduce_tensors,
    simplify,
)
from ._src.algorithms.substitution import freshen, replace, substitute_values
from ._src.algorithms.substitution import substitute_values as at_point
from ._src.algorithms.traversal import analyse, bottom_up, map_fields, map_values, memoized, resolve
from ._src.algorithms.traversal import preorder as walk
from ._src.nodes.arguments import argument_leaves, map_argument
from ._src.nodes.forms import entry_function
from ._src.nodes.static import free_indices, is_statically_empty_sum
from ._src.nodes.structure import (
    dependencies,
    dependencies_without_labels,
    expression_operands,
    operands,
)

__all__ = [
    "AlphaHasher",
    "alpha_equivalent",
    "analyse",
    "argument_leaves",
    "at_point",
    "bottom_up",
    "complete_family",
    "complete_indices",
    "dependencies",
    "dependencies_without_labels",
    "depends_on",
    "derived_index",
    "derived_indices",
    "entry_function",
    "expand_pseudoinverses",
    "expression_operands",
    "factor_measure",
    "free_indices",
    "freshen",
    "is_statically_empty_sum",
    "lower_optimised",
    "map_argument",
    "map_fields",
    "map_values",
    "memoized",
    "occurs",
    "occurs_in_values",
    "operands",
    "optimise",
    "prepare_derivative_body",
    "promote",
    "reduce_tensors",
    "replace",
    "resolve",
    "rewrite",
    "simplify",
    "substitute_values",
    "walk",
]
