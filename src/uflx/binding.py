# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Compare bound expressions, find free occurrences and substitute without capture.

Use occurs and replace for construction dependencies. Use occurs_in_values
and substitute_values to operate on mathematical operands while preserving
labels and types.
"""

from ._src.binding.alpha_equivalence import alpha_equivalent
from ._src.binding.occurrence import occurs, occurs_in_values
from ._src.binding.scope import open_scope
from ._src.binding.substitution import replace, substitute_values

__all__ = [
    "alpha_equivalent",
    "occurs",
    "occurs_in_values",
    "open_scope",
    "replace",
    "substitute_values",
]
