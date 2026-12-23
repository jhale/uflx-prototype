# Copyright (C) 2026 Jack S. Hale
#
# This file is part of uflx-core-experimental (https://fenics.github.io/uflx/language/)
#
# SPDX-License-Identifier:    MIT
"""Find free occurrences and substitute without capture.

Use ``is`` to compare expressions up to renaming of bound variables.
Free names, labels and the order of operations still matter.

Use occurs and replace for construction dependencies. Use occurs_in_values
and substitute_values to operate on mathematical operands while preserving
labels and types.
"""

from ._src.binding.occurrence import occurs, occurs_in_values
from ._src.binding.scope import open_scope
from ._src.binding.substitution import replace, substitute_values

__all__ = [
    "occurs",
    "occurs_in_values",
    "open_scope",
    "replace",
    "substitute_values",
]
